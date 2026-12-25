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
//!
//! Three rung-level mechanisms, all exact (`pi_beta`-invariant kernels, `E[N_i] = M w_i`
//! resampling) and replayed verbatim by the frozen pass (`F-11`):
//!
//! * **Chart-stratified systematic resampling** — before `systematic_resample`, particles
//!   are ordered by basin chart (classification-EM refinement of the nearest
//!   [`Proposal::basin_centers`]) and, within a chart, by their projection on the chart's
//!   leading principal axis. Systematic resampling on *any* population-measurable order
//!   keeps `E[N_i] = M w_i`; on this order the offspring count of every chart (a contiguous
//!   block of cumulative weight) is `floor` or `ceil` of `M W_c`, so mode masses carry no
//!   resampling noise beyond one ancestor.
//! * **Adaptive move count** — each waste-free step runs `r` HMC transitions, where the
//!   pilot picks `r` at every rung by moving until the estimated lag-1 autocorrelation of
//!   the composite move, `rho = 1 - ESJD / (2 Var_pi)` (the stationary identity
//!   `E(f' - f)^2 = 2 Var f (1 - rho)`), drops to the e-folding level `1 / e`, or until the
//!   rung's share of the pilot budget is spent. The share reserves `ISLANDS` frozen replays
//!   ([`crate::tce::ISLANDS`]) and splits the rest over the remaining rungs predicted by
//!   `(1 - beta) / delta_beta` (an upper bound whenever the path Fisher information
//!   `Var_beta(ln pi - ln q0)` is non-increasing in `beta`).
//! * **Auxiliary-chart preconditioning** — when the per-chart covariances differ by more
//!   than the leapfrog harmonic stability factor (`eps omega < 2`, i.e. a variance ratio
//!   above `4` in some coordinate), no single metric/step pair is both stable in the
//!   sharpest chart and efficient in the broadest, so the moves cycle deterministically
//!   through the per-chart metrics. The chart of move `g` depends only on `g` (never on a
//!   particle's state), so every transition is a `pi_beta`-invariant HMC kernel and their
//!   composition is too.

use numenomics_core::rng::PhaseDomain;
use numenomics_core::rng::Substream;
use serde::{Deserialize, Serialize};

use crate::num::{cess_fraction, logsumexp, norm_quantile, normalize_log_weights, van_der_corput};
use crate::par::{par_for_each_mut, par_map};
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
    /// HMC transitions per waste-free step (`>= 1`; `1` = classic waste-free SMC).
    pub moves: usize,
    /// Auxiliary per-chart metrics cycled by move index (`charts[g % len]` for move `g`);
    /// empty = every move uses [`Self::metric`].
    pub charts: Vec<Metric>,
    /// Per-chart leapfrog step sizes cycled by move index (`chart_eps[g % len]` for move
    /// `g`); empty = every move uses [`Self::eps`].
    pub chart_eps: Vec<f64>,
}

impl StageParams {
    /// Single-metric stage with one transition per waste-free step.
    pub const fn new(beta: f64, eps: f64, metric: Metric) -> Self {
        Self {
            beta,
            eps,
            metric,
            moves: 1,
            charts: Vec::new(),
            chart_eps: Vec::new(),
        }
    }

    /// Metric of move `g` (`0`-based across the waste-free steps of the stage).
    pub fn metric_of_move(&self, g: usize) -> &Metric {
        if self.charts.is_empty() {
            &self.metric
        } else {
            &self.charts[g % self.charts.len()]
        }
    }

    /// Leapfrog step size of move `g` (`0`-based across the waste-free steps of the stage).
    pub fn eps_of_move(&self, g: usize) -> f64 {
        if self.chart_eps.is_empty() {
            self.eps
        } else {
            self.chart_eps[g % self.chart_eps.len()]
        }
    }

    /// Minimum leapfrog step size across all charts (equals `eps` when `chart_eps` is empty).
    pub fn min_eps(&self) -> f64 {
        if self.chart_eps.is_empty() {
            self.eps
        } else {
            self.chart_eps.iter().copied().fold(self.eps, f64::min)
        }
    }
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

/// Golden-ratio conjugate `(sqrt 5 - 1) / 2`. The Weyl rotation `frac(u0 + j phi)` is the
/// most uniformly equidistributed additive sequence (three-gap theorem); it jitters the
/// integration times of the extra transitions of one waste-free move.
const GOLDEN_CONJUGATE: f64 = 0.618_033_988_749_894_9;

/// Lag-1 autocorrelation at which a composite move counts as decorrelated: one e-folding,
/// the defining level of the exponential autocorrelation time (`rho^r = e^{-r / tau}`).
const DECORRELATED_LAG1: f64 = 1.0 / core::f64::consts::E;

/// Leapfrog harmonic stability factor: leapfrog on `omega^2 x` is stable iff
/// `eps omega < 2`. Charts whose scales differ by more than this cannot share one step
/// that is both stable in the sharpest and efficient in the broadest.
const LEAPFROG_STABILITY: f64 = 2.0;

/// Leapfrog count of transition `j` of waste-free move `k` (`1..P`) at mutation stage
/// `stage` (1-based): jittered integration time `~ U(0, pi)` (mean = quarter period) from
/// the van der Corput sequence (`j = 0`), rotated by the golden-ratio Weyl sequence for
/// `j >= 1`. The count is a **deterministic** function of `(stage, k, j, eps)`.
fn transition_leapfrogs(stage: u64, steps_per_lane: usize, k: usize, j: usize, eps: f64) -> usize {
    let u0 = van_der_corput(stage * steps_per_lane as u64 + k as u64);
    let u = if j == 0 {
        u0
    } else {
        (u0 + j as f64 * GOLDEN_CONJUGATE).fract()
    };
    ((2.0 * u * QUARTER_PERIOD) / eps).ceil().max(1.0) as usize
}

/// Per-lane leapfrogs of the `j`-th transition summed over the waste-free moves `1..P`.
fn move_layer_leapfrogs(steps_per_lane: usize, stage: u64, eps: f64, j: usize) -> usize {
    (1..steps_per_lane)
        .map(|k| transition_leapfrogs(stage, steps_per_lane, k, j, eps))
        .sum()
}

/// Deterministic worst-case evaluations of mutation stage `stage` (1-based) at step `eps`
/// with `moves` HMC transitions per waste-free step: `M` ancestor re-temperings plus
/// `M sum_k sum_j L_kj` leapfrog gradients (a divergent trajectory stops early, so the
/// realized cost never exceeds this).
pub fn stage_worst_case_evals_with_moves(
    settings: &SmcSettings,
    stage: u64,
    eps: f64,
    moves: usize,
) -> usize {
    stage_worst_case_evals_with_moves_raw(
        settings.lanes,
        settings.steps_per_lane,
        stage,
        eps,
        moves,
    )
}

fn stage_worst_case_evals_with_moves_raw(
    lanes: usize,
    steps_per_lane: usize,
    stage: u64,
    eps: f64,
    moves: usize,
) -> usize {
    let per_lane = (0..moves.max(1)).fold(0usize, |acc, j| {
        acc.saturating_add(move_layer_leapfrogs(steps_per_lane, stage, eps, j))
    });
    lanes.saturating_mul(per_lane.saturating_add(1))
}

/// [`stage_worst_case_evals_with_moves`] with one transition per waste-free step.
pub fn stage_worst_case_evals(settings: &SmcSettings, stage: u64, eps: f64) -> usize {
    stage_worst_case_evals_with_moves(settings, stage, eps, 1)
}

/// Deterministic worst-case evaluations of a stage given its frozen [`StageParams`],
/// accounting for per-chart step sizes `sp.eps_of_move(g)`.
fn stage_worst_case_evals_for_params(
    settings: &SmcSettings,
    stage: u64,
    sp: &StageParams,
) -> usize {
    if sp.chart_eps.is_empty() {
        return stage_worst_case_evals_with_moves(settings, stage, sp.eps, sp.moves);
    }
    let moves = sp.moves.max(1);
    let mut per_lane = 0usize;
    for k in 1..settings.steps_per_lane {
        for j in 0..moves {
            let g = (k - 1) * moves + j;
            per_lane = per_lane.saturating_add(transition_leapfrogs(
                stage,
                settings.steps_per_lane,
                k,
                j,
                sp.eps_of_move(g),
            ));
        }
    }
    settings.lanes.saturating_mul(per_lane.saturating_add(1))
}

/// Deterministic worst-case evaluations of a frozen-ladder pass (`F-11`): the initial
/// cloud (value + reference gradient per particle) plus every stage's
/// [`stage_worst_case_evals_with_moves`] at its frozen move count. Reserving this up front
/// means an island never stops mid-pass for budget, and islands never compete for each
/// other's budget.
pub fn frozen_pass_worst_case_evals(settings: &SmcSettings, ladder: &[StageParams]) -> usize {
    ladder
        .iter()
        .enumerate()
        .fold(2 * settings.n_particles(), |acc, (t, sp)| {
            acc.saturating_add(stage_worst_case_evals_for_params(
                settings,
                t as u64 + 1,
                sp,
            ))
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

/// Weighted mean and diagonal variance of `members` (uniform weights when their total
/// weight vanishes), with the Kish effective size of the weights.
fn weighted_moments(points: &[Point], w: &[f64], members: &[usize]) -> (Vec<f64>, Vec<f64>, f64) {
    let d = points.first().map_or(0, |p| p.x.len());
    let total: f64 = members.iter().map(|&i| w[i]).sum();
    let wt = |i: usize| {
        if total > 0.0 {
            w[i] / total
        } else {
            1.0 / members.len().max(1) as f64
        }
    };
    let mut mean = vec![0.0; d];
    let mut sq = 0.0;
    for &i in members {
        let wi = wt(i);
        sq += wi * wi;
        for (m, x) in mean.iter_mut().zip(&points[i].x) {
            *m += wi * x;
        }
    }
    let mut var = vec![0.0; d];
    for &i in members {
        let wi = wt(i);
        for ((v, x), m) in var.iter_mut().zip(&points[i].x).zip(&mean) {
            *v += wi * (x - m) * (x - m);
        }
    }
    let ess = if sq > 0.0 { 1.0 / sq } else { 0.0 };
    (mean, var, ess)
}

/// Chart label of every point: nearest basin centre, refined by **classification EM**
/// under per-chart diagonal Gaussians with the chart masses as mixing weights (so a sharp
/// spike nested in a broad slab is separated by scale, not only by distance). Chart
/// variances carry one pseudo-observation of the pooled variance (unit-information
/// prior), which keeps a chart of tied waste-free duplicates finite. A label only changes
/// on a strict likelihood gain, so the classification likelihood increases strictly and
/// the refinement terminates. Labels are compacted to `0..K` (empty charts dropped).
#[doc(hidden)]
pub fn basin_labels(points: &[Point], w: &[f64], centers: &[Vec<f64>]) -> Vec<usize> {
    let n = points.len();
    if centers.len() < 2 || n == 0 {
        return vec![0; n];
    }
    let k = centers.len();
    let d = points[0].x.len();
    if d == 0 {
        return vec![0; n];
    }

    // Flatten points and centers once into contiguous row-major storage.
    let mut flat_x = Vec::with_capacity(n * d);
    for p in points {
        flat_x.extend_from_slice(&p.x);
    }

    // Pooled weighted variance across all points.
    let total_w: f64 = w.iter().sum();
    let mut pooled_mean = vec![0.0; d];
    if total_w > 0.0 {
        let inv_total = 1.0 / total_w;
        for i in 0..n {
            let wi = w[i] * inv_total;
            let xi = &flat_x[i * d..(i + 1) * d];
            for j in 0..d {
                pooled_mean[j] += wi * xi[j];
            }
        }
    } else {
        let inv_n = 1.0 / n as f64;
        for i in 0..n {
            let xi = &flat_x[i * d..(i + 1) * d];
            for j in 0..d {
                pooled_mean[j] += inv_n * xi[j];
            }
        }
    }
    let mut pooled = vec![0.0; d];
    if total_w > 0.0 {
        let inv_total = 1.0 / total_w;
        for i in 0..n {
            let wi = w[i] * inv_total;
            let xi = &flat_x[i * d..(i + 1) * d];
            for j in 0..d {
                let diff = xi[j] - pooled_mean[j];
                pooled[j] += wi * diff * diff;
            }
        }
    } else {
        let inv_n = 1.0 / n as f64;
        for i in 0..n {
            let xi = &flat_x[i * d..(i + 1) * d];
            for j in 0..d {
                let diff = xi[j] - pooled_mean[j];
                pooled[j] += inv_n * diff * diff;
            }
        }
    }

    // Initial nearest-center assignment over contiguous `flat_x`.
    let mut labels = vec![0usize; n];
    for i in 0..n {
        let xi = &flat_x[i * d..(i + 1) * d];
        let mut best_c = 0usize;
        let mut best_d2 = f64::INFINITY;
        for (c, m) in centers.iter().enumerate() {
            let mut d2 = 0.0;
            for j in 0..d {
                let diff = xi[j] - m[j];
                d2 += diff * diff;
            }
            if d2.total_cmp(&best_d2) == core::cmp::Ordering::Less {
                best_d2 = d2;
                best_c = c;
            }
        }
        labels[i] = best_c;
    }

    // Reusable per-cluster buffers; `log_const[c]` and `inv_var[c * d + j]` are hoisted
    // outside the `(i, c, j)` assignment loop (Lean `basin_label_score_hoist`).
    let mut mass = vec![0.0; k];
    let mut sum_w2 = vec![0.0; k];
    let mut active = vec![false; k];
    let mut means = vec![0.0; k * d];
    let mut vars = vec![0.0; k * d];
    let mut log_const = vec![f64::NEG_INFINITY; k];
    let mut inv_var = vec![0.0; k * d];

    // Every pass that changes a label strictly increases a likelihood over finitely many
    // labelings; `n` passes bound the loop against floating-point ties.
    for _ in 0..n {
        mass.fill(0.0);
        sum_w2.fill(0.0);
        means.fill(0.0);
        vars.fill(0.0);

        for i in 0..n {
            let c = labels[i];
            let wi = w[i];
            mass[c] += wi;
            sum_w2[c] += wi * wi;
            let xi = &flat_x[i * d..(i + 1) * d];
            let mc = &mut means[c * d..(c + 1) * d];
            for j in 0..d {
                mc[j] += wi * xi[j];
            }
        }

        for c in 0..k {
            let m_c = mass[c];
            if m_c > 0.0 {
                active[c] = true;
                let inv_m = 1.0 / m_c;
                let mc = &mut means[c * d..(c + 1) * d];
                for v in mc.iter_mut() {
                    *v *= inv_m;
                }
            } else {
                active[c] = false;
                log_const[c] = f64::NEG_INFINITY;
            }
        }

        for i in 0..n {
            let c = labels[i];
            if !active[c] {
                continue;
            }
            let wi = w[i];
            let xi = &flat_x[i * d..(i + 1) * d];
            let mc = &means[c * d..(c + 1) * d];
            let vc = &mut vars[c * d..(c + 1) * d];
            for j in 0..d {
                let diff = xi[j] - mc[j];
                vc[j] += wi * diff * diff;
            }
        }

        for c in 0..k {
            if !active[c] {
                continue;
            }
            let m_c = mass[c];
            let inv_m = 1.0 / m_c;
            let sq = sum_w2[c] * inv_m * inv_m;
            let ess = if sq > 0.0 { 1.0 / sq } else { 0.0 };
            let denom = 1.0 / (ess + 1.0);
            let vc = &vars[c * d..(c + 1) * d];
            let ivc = &mut inv_var[c * d..(c + 1) * d];
            let mut sum_log_v = 0.0;
            for j in 0..d {
                let v = ((ess * (vc[j] * inv_m) + pooled[j]) * denom).max(f64::MIN_POSITIVE);
                sum_log_v += v.ln();
                ivc[j] = 1.0 / v;
            }
            log_const[c] = m_c.ln() - 0.5 * sum_log_v;
        }

        // Evaluate `ll(i, c)` once per active cluster (no double evaluation of `labels[i]`).
        let mut changed = false;
        for i in 0..n {
            let xi = &flat_x[i * d..(i + 1) * d];
            let cur_c = labels[i];
            let mut cur_ll = f64::NEG_INFINITY;
            let mut best_c = cur_c;
            let mut best_ll = f64::NEG_INFINITY;
            for c in 0..k {
                let score = if active[c] {
                    let mc = &means[c * d..(c + 1) * d];
                    let ivc = &inv_var[c * d..(c + 1) * d];
                    let mut q0 = 0.0;
                    let mut q1 = 0.0;
                    let mut q2 = 0.0;
                    let mut q3 = 0.0;
                    let mut j = 0usize;
                    while j + 4 <= d {
                        let d0 = xi[j] - mc[j];
                        let d1 = xi[j + 1] - mc[j + 1];
                        let d2 = xi[j + 2] - mc[j + 2];
                        let d3 = xi[j + 3] - mc[j + 3];
                        q0 += d0 * d0 * ivc[j];
                        q1 += d1 * d1 * ivc[j + 1];
                        q2 += d2 * d2 * ivc[j + 2];
                        q3 += d3 * d3 * ivc[j + 3];
                        j += 4;
                    }
                    let mut q = (q0 + q1) + (q2 + q3);
                    while j < d {
                        let dj = xi[j] - mc[j];
                        q += dj * dj * ivc[j];
                        j += 1;
                    }
                    log_const[c] - 0.5 * q
                } else {
                    f64::NEG_INFINITY
                };
                if c == cur_c {
                    cur_ll = score;
                }
                if c == 0 || score.total_cmp(&best_ll) != core::cmp::Ordering::Less {
                    best_ll = score;
                    best_c = c;
                }
            }
            if best_ll > cur_ll {
                labels[i] = best_c;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let mut remap = vec![usize::MAX; k];
    let mut next = 0;
    for l in &mut labels {
        if remap[*l] == usize::MAX {
            remap[*l] = next;
            next += 1;
        }
        *l = remap[*l];
    }
    labels
}

/// Projection of `members` on their leading weighted principal axis, by power iteration
/// on the deviations (`O(n d)` per iteration, no `d x d` matrix). Iteration stops once the
/// Rayleigh quotient moves by less than its own sampling standard error
/// `lambda sqrt(2 / n_eff)` (Anderson 1963), or after `d` iterations (Krylov dimension).
fn principal_projection(points: &[Point], w: &[f64], members: &[usize]) -> Vec<f64> {
    let (mean, var, ess) = weighted_moments(points, w, members);
    let d = mean.len();
    let devs: Vec<Vec<f64>> = members
        .iter()
        .map(|&i| points[i].x.iter().zip(&mean).map(|(x, m)| x - m).collect())
        .collect();
    let total: f64 = members.iter().map(|&i| w[i]).sum();
    let wt: Vec<f64> = members
        .iter()
        .map(|&i| {
            if total > 0.0 {
                w[i] / total
            } else {
                1.0 / members.len().max(1) as f64
            }
        })
        .collect();
    let mut v: Vec<f64> = var.iter().map(|s| s.max(0.0).sqrt()).collect();
    let norm = v.iter().map(|a| a * a).sum::<f64>().sqrt();
    if !(norm > 0.0 && norm.is_finite()) {
        return vec![0.0; members.len()];
    }
    for a in &mut v {
        *a /= norm;
    }
    let tol = (2.0 / ess.max(1.0)).sqrt();
    let mut lambda = f64::NAN;
    for _ in 1..d {
        let mut u = vec![0.0; d];
        for (y, &wi) in devs.iter().zip(&wt) {
            let s = wi * y.iter().zip(&v).map(|(a, b)| a * b).sum::<f64>();
            for (ui, yi) in u.iter_mut().zip(y) {
                *ui += s * yi;
            }
        }
        let l = u.iter().map(|a| a * a).sum::<f64>().sqrt();
        if !(l > 0.0 && l.is_finite()) {
            break;
        }
        v = u.into_iter().map(|a| a / l).collect();
        let converged = (l - lambda).abs() <= l * tol;
        lambda = l;
        if converged {
            break;
        }
    }
    devs.iter()
        .map(|y| y.iter().zip(&v).map(|(a, b)| a * b).sum())
        .collect()
}

/// Population order of the positive-weight particles for chart-stratified systematic
/// resampling: by chart label, then by projection on the chart's leading principal axis
/// (ties by index). The order is a function of the current population only, independent
/// of the resampling uniform.
fn stratified_order(points: &[Point], w: &[f64], labels: &[usize]) -> Vec<usize> {
    let n = points.len();
    let k = labels.iter().copied().max().map_or(0, |m| m + 1);
    let mut key = vec![0.0; n];
    for c in 0..k {
        let members: Vec<usize> = (0..n).filter(|&i| labels[i] == c && w[i] > 0.0).collect();
        for (&i, p) in members
            .iter()
            .zip(principal_projection(points, w, &members))
        {
            key[i] = p;
        }
    }
    let mut order: Vec<usize> = (0..n).filter(|&i| w[i] > 0.0).collect();
    order.sort_by(|&a, &b| {
        labels[a]
            .cmp(&labels[b])
            .then(key[a].total_cmp(&key[b]))
            .then(a.cmp(&b))
    });
    order
}

/// Systematic resampling of `m` ancestors with the particles laid out in `order`.
///
/// Exact for any population-measurable `order`: the offspring count of particle `i` is the
/// number of grid points `u0 + k / m` in its cumulative-weight interval of length `w_i`,
/// so `E[N_i] = m w_i` whatever the layout. Laid out by chart, every chart is one
/// contiguous interval of length `W_c`, which receives `floor(m W_c)` or `ceil(m W_c)`
/// ancestors (exact stratification of the mode masses).
fn chart_stratified_resample(
    rng: &mut Substream,
    w: &[f64],
    order: &[usize],
    m: usize,
) -> Vec<usize> {
    let ws: Vec<f64> = order.iter().map(|&i| w[i]).collect();
    sampling::systematic_resample(rng, &ws, m)
        .into_iter()
        .map(|s| order[s])
        .collect()
}

/// Per-chart metrics and weighted chart means (one per chart with at least two
/// positive-weight members) when some coordinate's chart variances differ by more than the
/// squared leapfrog stability factor `LEAPFROG_STABILITY^2`; empty when one metric serves
/// every chart.
fn chart_metrics(
    points: &[Point],
    w: &[f64],
    labels: &[usize],
    corr: f64,
) -> (Vec<Metric>, Vec<Vec<f64>>) {
    let k = labels.iter().copied().max().map_or(0, |m| m + 1);
    if k < 2 {
        return (Vec::new(), Vec::new());
    }
    let d_dim = points.first().map_or(0, |p| p.x.len());
    let mut charts = Vec::new();
    let mut means = Vec::new();
    for c in 0..k {
        let members: Vec<usize> = (0..points.len())
            .filter(|&i| labels[i] == c && w[i] > 0.0)
            .collect();
        if members.len() < 2 {
            continue;
        }
        let total: f64 = members.iter().map(|&i| w[i]).sum();
        let wn: Vec<f64> = members.iter().map(|&i| w[i] / total).collect();
        let refs: Vec<&[f64]> = members.iter().map(|&i| points[i].x.as_slice()).collect();
        let mut mean_c = vec![0.0; d_dim];
        for (x, &wi) in refs.iter().zip(&wn) {
            for (mc, &xj) in mean_c.iter_mut().zip(*x) {
                *mc += wi * xj;
            }
        }
        charts.push(Metric::from_samples_with_corr(&refs, Some(&wn), corr));
        means.push(mean_c);
    }
    if charts.len() < 2 {
        return (Vec::new(), Vec::new());
    }
    let vars: Vec<Vec<f64>> = charts.iter().map(Metric::diag_variances).collect();
    let d = vars[0].len();
    let heterogeneous = (0..d).any(|j| {
        let (lo, hi) = vars.iter().fold((f64::INFINITY, 0.0_f64), |(lo, hi), v| {
            (lo.min(v[j]), hi.max(v[j]))
        });
        hi > LEAPFROG_STABILITY * LEAPFROG_STABILITY * lo
    });
    if heterogeneous {
        (charts, means)
    } else {
        (Vec::new(), Vec::new())
    }
}

/// Reference within-chart variances and chart means used to compute chart-centered
/// lag-1 autocorrelation consistently with the pooled within-chart variance denominator.
struct Lag1Ref {
    var: Vec<f64>,
    chart_means: Vec<Vec<f64>>,
}

/// Pooled **within-chart** weighted variances `sum_c W_c Var_c(x_s)` of the coordinates of
/// the reweighted cloud under `pi_beta'`, together with the weighted chart means. The
/// between-chart part is excluded: chart masses are fixed by the stratified resampling,
/// and no local move can (or should) decorrelate them.
fn lag1_variances(cloud: &[Point], w: &[f64], labels: &[usize]) -> Lag1Ref {
    let d = cloud.first().map_or(0, |p| p.x.len());
    let k = labels.iter().copied().max().map_or(0, |m| m + 1);
    let mut sw = vec![0.0; k];
    let mut means = vec![vec![0.0; d]; k];
    for ((p, &wi), &c) in cloud.iter().zip(w).zip(labels) {
        if wi > 0.0 && p.x.iter().all(|v| v.is_finite()) {
            sw[c] += wi;
            for (ms, &xs) in means[c].iter_mut().zip(&p.x) {
                *ms += wi * xs;
            }
        }
    }
    let total: f64 = sw.iter().sum();
    for (mc, &sc) in means.iter_mut().zip(&sw) {
        if sc > 0.0 {
            for ms in mc.iter_mut() {
                *ms /= sc;
            }
        }
    }
    let var = if total > 0.0 {
        (0..d)
            .map(|s| {
                cloud
                    .iter()
                    .zip(w)
                    .zip(labels)
                    .map(|((p, &wi), &c)| {
                        let f = p.x[s];
                        if wi > 0.0 && f.is_finite() {
                            let diff = f - means[c][s];
                            wi * diff * diff
                        } else {
                            0.0
                        }
                    })
                    .sum::<f64>()
                    / total
            })
            .collect()
    } else {
        vec![0.0; d]
    };
    let chart_means: Vec<Vec<f64>> = means
        .into_iter()
        .zip(&sw)
        .filter(|(_, sc)| **sc > 0.0)
        .map(|(m, _)| m)
        .collect();
    Lag1Ref { var, chart_means }
}

/// One lane of a mutation: current state, its stage ancestor, kernel stream and chain.
struct Lane {
    cur: Point,
    anc: Point,
    rng: Substream,
    scratch: HmcScratch,
    chain: Vec<Point>,
    acc: f64,
    last_acc: f64,
    grads: usize,
    chart_acc: Vec<f64>,
    chart_cnt: Vec<usize>,
}

impl Lane {
    /// Transition `j` of waste-free move `k` (global move index `g`) at step `eps`.
    #[allow(clippy::too_many_arguments)]
    fn step(
        &mut self,
        pot: &dyn Potential,
        sp: &StageParams,
        eps: f64,
        chart_means: &[Vec<f64>],
        stage: u64,
        steps: usize,
        k: usize,
        j: usize,
        g: usize,
    ) {
        let step_eps = if sp.chart_eps.is_empty() {
            eps
        } else {
            sp.eps_of_move(g)
        };
        let n_steps = transition_leapfrogs(stage, steps, k, j, step_eps);
        let o = hmc_transition_with(
            pot,
            &self.cur,
            step_eps,
            n_steps,
            sp.metric_of_move(g),
            &mut self.rng,
            &mut self.scratch,
        );
        if !self.chart_acc.is_empty() && chart_means.len() == self.chart_acc.len() {
            let c = g % self.chart_acc.len();
            if nearest_chart_mean(&self.cur.x, chart_means) == c {
                self.chart_acc[c] += o.accept_prob;
                self.chart_cnt[c] += 1;
            }
        }
        self.last_acc = o.accept_prob;
        self.acc += o.accept_prob;
        self.grads += o.n_grads;
        self.cur = o.next;
    }
}

/// Index of the chart mean nearest to `x` in Euclidean distance.
fn nearest_chart_mean(x: &[f64], means: &[Vec<f64>]) -> usize {
    let mut best = 0;
    let mut best_d2 = f64::INFINITY;
    for (c, m) in means.iter().enumerate() {
        let d2: f64 = x.iter().zip(m).map(|(a, b)| (a - b) * (a - b)).sum();
        if d2 < best_d2 {
            best_d2 = d2;
            best = c;
        }
    }
    best
}

/// Lag-1 autocorrelation of the composite move from the stage ancestors to the current
/// states, averaged over coordinates: `1 - mean_s ESJD_s / (2 Var_s)` (the normalized
/// expected squared jump distance in diagonal-whitened units; `NaN` when no coordinate is
/// estimable). Coordinates are centered at their nearest chart mean so between-chart
/// jumps cannot inflate the numerator against the pooled within-chart variance denominator.
fn lag1_autocorrelation(lanes: &[Lane], stats: &Lag1Ref) -> f64 {
    let multi = stats.chart_means.len() > 1;
    let anc_c: Vec<usize> = if multi {
        lanes
            .iter()
            .map(|l| nearest_chart_mean(&l.anc.x, &stats.chart_means))
            .collect()
    } else {
        Vec::new()
    };
    let cur_c: Vec<usize> = if multi {
        lanes
            .iter()
            .map(|l| nearest_chart_mean(&l.cur.x, &stats.chart_means))
            .collect()
    } else {
        Vec::new()
    };
    let (mut sum_rho, mut n_rho) = (0.0, 0usize);
    for (s, &v) in stats.var.iter().enumerate() {
        if !(v > 0.0 && v.is_finite()) {
            continue;
        }
        let (mut sum, mut cnt) = (0.0, 0usize);
        for (i, l) in lanes.iter().enumerate() {
            let jump = if multi {
                (l.cur.x[s] - stats.chart_means[cur_c[i]][s])
                    - (l.anc.x[s] - stats.chart_means[anc_c[i]][s])
            } else {
                l.cur.x[s] - l.anc.x[s]
            };
            if jump.is_finite() {
                sum += jump * jump;
                cnt += 1;
            }
        }
        if cnt > 0 {
            sum_rho += 1.0 - sum / cnt as f64 / (2.0 * v);
            n_rho += 1;
        }
    }
    if n_rho == 0 {
        f64::NAN
    } else {
        sum_rho / n_rho as f64
    }
}

/// Step size whose predicted acceptance is the optimum `0.651`, from the acceptance `a`
/// measured at `eps`, under the high-dimensional leapfrog limit `a(eps) = 2 Phi(-kappa
/// eps^2)` (Beskos et al. 2013; the law behind the `d^{-1/4}` step scaling):
/// `eps* = eps sqrt(Phi^{-1}(0.651 / 2) / Phi^{-1}(a / 2))`. The acceptance is the Jeffreys
/// posterior mean `(sum + 1/2) / (M + 1)` over `M` lanes (never `0` or `1`); the result is
/// capped at the quarter period, like the inter-rung update.
fn beskos_rescaled_eps(eps: f64, acc_sum: f64, lanes: usize) -> f64 {
    let a = (acc_sum + 0.5) / (lanes as f64 + 1.0);
    let ratio = norm_quantile(0.5 * HMC_OPTIMAL_ACCEPT) / norm_quantile(0.5 * a);
    (eps * ratio.sqrt()).clamp(f64::MIN_POSITIVE, QUARTER_PERIOD)
}

/// How many transitions each waste-free step runs.
enum MovePlan<'a> {
    /// Frozen / fixed count.
    Fixed(usize),
    /// Pilot: probe on the first waste-free step until the lag-1 autocorrelation reaches
    /// `1 / e`, re-tuning the step after every undecorrelated probe transition; the frozen
    /// replay cost of the stage stays within `budget` and the pilot's own cost within
    /// `hard`.
    Adaptive {
        budget: usize,
        hard: usize,
        stats: &'a Lag1Ref,
    },
}

struct Mutation {
    particles: Vec<Point>,
    accept: f64,
    chart_accept: Vec<f64>,
    n_grads: usize,
    moves: usize,
    /// Step size for the frozen replay (the pilot probe may re-tune it).
    eps: f64,
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn mutate(
    pot: &dyn Potential,
    ancestors: &[Point],
    steps_per_lane: usize,
    sp: &StageParams,
    chart_means: &[Vec<f64>],
    plan: &MovePlan<'_>,
    seed: u64,
    phase: PhaseDomain,
    island: u64,
    stage: u64,
) -> Mutation {
    let n_lanes = ancestors.len();
    let n_charts = if sp.charts.len() >= 2 && chart_means.len() == sp.charts.len() {
        sp.charts.len()
    } else {
        0
    };
    let mut lanes: Vec<Lane> = ancestors
        .iter()
        .enumerate()
        .map(|(m, a)| {
            let lane = (island << 24) + m as u64;
            let mut chain = Vec::with_capacity(steps_per_lane);
            chain.push(a.clone());
            Lane {
                cur: a.clone(),
                anc: a.clone(),
                rng: sampling::stream(seed, phase, lane, StreamTag::Kernel, stage),
                scratch: HmcScratch::new(a.x.len()),
                chain,
                acc: 0.0,
                last_acc: 0.0,
                grads: 0,
                chart_acc: vec![0.0; n_charts],
                chart_cnt: vec![0; n_charts],
            }
        })
        .collect();
    let mut moves = match plan {
        MovePlan::Fixed(r) => (*r).max(1),
        MovePlan::Adaptive { .. } => 1,
    };
    let mut eps = sp.eps;
    let mut first_k = 1;
    if let MovePlan::Adaptive {
        budget,
        hard,
        stats,
    } = plan
        && steps_per_lane >= 2
    {
        // Probe on waste-free move k = 1 (global move index g = j for k = 1, whatever
        // the final count, so the frozen replay reproduces the same chart sequence).
        let lanes_x = |l: usize| n_lanes.saturating_mul(l);
        let mut spent = lanes_x(1);
        let mut r = 0;
        loop {
            let e = eps;
            par_for_each_mut(&mut lanes, |_, l| {
                l.step(pot, sp, e, chart_means, stage, steps_per_lane, 1, r, r);
            });
            spent = spent.saturating_add(lanes_x(transition_leapfrogs(
                stage,
                steps_per_lane,
                1,
                r,
                if sp.chart_eps.is_empty() {
                    e
                } else {
                    sp.eps_of_move(r)
                },
            )));
            r += 1;
            if !(lag1_autocorrelation(&lanes, stats) > DECORRELATED_LAG1) {
                break;
            }
            let acc: f64 = lanes.iter().map(|l| l.last_acc).sum();
            let tuned = beskos_rescaled_eps(eps, acc, n_lanes);
            // One more transition at step `e`: the frozen replay of the stage and the
            // rest of this pilot stage must both still fit, using the actual per-move
            // chart step sizes when `sp.chart_eps` is active.
            let fits = |e: f64| {
                let next_moves = r + 1;
                let eps_for = |g: usize| {
                    if sp.chart_eps.is_empty() {
                        e
                    } else {
                        sp.eps_of_move(g)
                    }
                };
                let replay = if sp.chart_eps.is_empty() {
                    stage_worst_case_evals_with_moves_raw(
                        n_lanes,
                        steps_per_lane,
                        stage,
                        e,
                        next_moves,
                    )
                } else {
                    let mut per_lane = 0usize;
                    for k in 1..steps_per_lane {
                        for j in 0..next_moves {
                            let g = (k - 1) * next_moves + j;
                            per_lane = per_lane.saturating_add(transition_leapfrogs(
                                stage,
                                steps_per_lane,
                                k,
                                j,
                                eps_for(g),
                            ));
                        }
                    }
                    lanes_x(per_lane)
                };
                let next_tr = transition_leapfrogs(stage, steps_per_lane, 1, r, eps_for(r));
                let mut rest = 0usize;
                for k in 2..steps_per_lane {
                    for j in 0..next_moves {
                        let g = (k - 1) * next_moves + j;
                        rest = rest.saturating_add(transition_leapfrogs(
                            stage,
                            steps_per_lane,
                            k,
                            j,
                            eps_for(g),
                        ));
                    }
                }
                let pilot = spent
                    .saturating_add(lanes_x(next_tr))
                    .saturating_add(lanes_x(rest));
                replay <= *budget && pilot <= *hard
            };
            if fits(tuned) {
                eps = tuned;
            } else if !fits(eps) {
                break;
            }
        }
        moves = r;
        for l in &mut lanes {
            l.chain.push(l.cur.clone());
        }
        first_k = 2;
    }
    let e = eps;
    par_for_each_mut(&mut lanes, |_, l| {
        for k in first_k..steps_per_lane {
            for j in 0..moves {
                l.step(
                    pot,
                    sp,
                    e,
                    chart_means,
                    stage,
                    steps_per_lane,
                    k,
                    j,
                    (k - 1) * moves + j,
                );
            }
            l.chain.push(l.cur.clone());
        }
    });
    let mut particles = Vec::with_capacity(n_lanes * steps_per_lane);
    let mut acc = 0.0;
    let mut n_grads = 0;
    let mut chart_acc = vec![0.0; n_charts];
    let mut chart_cnt = vec![0usize; n_charts];
    for l in lanes {
        particles.extend(l.chain);
        acc += l.acc;
        n_grads += l.grads;
        for c in 0..n_charts {
            chart_acc[c] += l.chart_acc[c];
            chart_cnt[c] += l.chart_cnt[c];
        }
    }
    let n_moves = (n_lanes * steps_per_lane.saturating_sub(1) * moves).max(1);
    let mean_acc = acc / n_moves as f64;
    let chart_accept = (0..n_charts)
        .map(|c| {
            if chart_cnt[c] > 0 {
                chart_acc[c] / chart_cnt[c] as f64
            } else {
                mean_acc
            }
        })
        .collect();
    Mutation {
        particles,
        accept: mean_acc,
        chart_accept,
        n_grads,
        moves,
        eps,
    }
}

fn lq_aux(p: &Point, beta: f64) -> (f64, f64) {
    if beta == 0.0 {
        (p.lp, p.aux)
    } else {
        (p.lp - beta * p.aux, p.aux)
    }
}

/// Which rung mechanisms a pass uses (all on in production; switches exist so tests can
/// measure each mechanism against the classic pass).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PassOptions {
    stratify: bool,
    adapt_moves: bool,
    charts: bool,
}

impl PassOptions {
    const FULL: Self = Self {
        stratify: true,
        adapt_moves: true,
        charts: true,
    };
}

/// Run one SMC pass. With `frozen = Some(params)` the ladder and kernels are replayed
/// exactly (unbiased production pass); otherwise they are adapted and returned.
///
/// Budget: a stage starts only if its deterministic worst-case cost
/// ([`stage_worst_case_evals_with_moves`]) still fits `settings.max_evals`, so a pass never
/// overshoots its budget mid-stage. The adaptive pass spends extra moves only from its
/// planning share `max_evals / (1 + ISLANDS)` (the frozen islands replay its ladder), split
/// evenly over the current and predicted remaining rungs. When the reference reports more
/// than one basin centre ([`Proposal::basin_centers`]), the adapted metric is the pooled
/// **within-cluster** covariance (particles assigned to their nearest basin), not the
/// between-mode one, and resampling is chart-stratified (see the module docs).
pub fn smc_pass(
    target: &dyn Target,
    q0: &dyn Proposal,
    settings: &SmcSettings,
    frozen: Option<&[StageParams]>,
    island: u64,
) -> (Vec<StageParams>, SmcRun) {
    smc_pass_with(target, q0, settings, frozen, island, PassOptions::FULL)
}

#[allow(clippy::too_many_lines)]
fn smc_pass_with(
    target: &dyn Target,
    q0: &dyn Proposal,
    settings: &SmcSettings,
    frozen: Option<&[StageParams]>,
    island: u64,
    opts: PassOptions,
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
    let mut chart_eps: Vec<f64> = Vec::new();
    // Basin centres are a fixed property of `q0`: the frozen pass derives the same chart
    // labels from its own population, so stratification never reads pilot randomness.
    let centers = q0.basin_centers();
    let plan_budget = settings.max_evals / (1 + crate::tce::ISLANDS);
    let mut t = 0usize;
    loop {
        if beta >= 1.0 || frozen.is_some_and(|fp| t >= fp.len()) {
            break;
        }
        let stage_cost = if let Some(fp) = frozen {
            stage_worst_case_evals_for_params(settings, t as u64 + 1, &fp[t])
        } else {
            let min_eps = chart_eps.iter().copied().fold(eps, f64::min);
            stage_worst_case_evals_with_moves(settings, t as u64 + 1, min_eps, 1)
        };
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
        // Chart-stratified systematic resampling of M ancestors.
        let labels = basin_labels(&cloud, &w, &centers);
        let order: Vec<usize> = if opts.stratify {
            stratified_order(&cloud, &w, &labels)
        } else {
            (0..n).collect()
        };
        let mut rrng = sampling::stream(
            settings.seed ^ (u64::from(phase.as_u32()) << 40),
            PhaseDomain::Resampling,
            island,
            StreamTag::Resample,
            t as u64,
        );
        let idx = chart_stratified_resample(&mut rrng, &w, &order, settings.lanes);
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
        let mut chart_means = Vec::new();
        let mut sp = if let Some(fp) = frozen {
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
            let mut sp = StageParams::new(new_beta, eps, metric);
            if opts.charts {
                let (charts, means) = chart_metrics(&cloud, &w, &labels, corr);
                if charts.len() >= 2 {
                    if chart_eps.len() != charts.len() {
                        chart_eps = vec![eps; charts.len()];
                    }
                    sp.charts = charts;
                    sp.chart_eps.clone_from(&chart_eps);
                    chart_means = means;
                }
            }
            sp
        };
        let fresh: Vec<Point> = par_map(uniq.len(), |k| retemper(&cloud[uniq[k]], &pot));
        let ancestors: Vec<Point> = idx
            .iter()
            .map(|i| fresh[uniq.binary_search(i).unwrap_or(0)].clone())
            .collect();
        let used = n_values + n_grads;
        n_grads += uniq.len();
        let lag1_stats;
        let plan = if frozen.is_some() || !opts.adapt_moves {
            MovePlan::Fixed(sp.moves)
        } else {
            lag1_stats = lag1_variances(&cloud, &w, &labels);
            // Rungs still to come, predicted by the current step (an upper bound while the
            // path Fisher information is non-increasing in beta).
            let remaining = if new_beta >= 1.0 {
                0
            } else {
                ((1.0 - new_beta) / db).ceil().min(usize::MAX as f64) as usize
            };
            let rung = plan_budget.saturating_sub(used) / remaining.saturating_add(1);
            let hard = settings.max_evals.saturating_sub(used);
            MovePlan::Adaptive {
                budget: rung.min(hard).max(stage_cost),
                hard,
                stats: &lag1_stats,
            }
        };
        let mutation = mutate(
            &pot,
            &ancestors,
            settings.steps_per_lane,
            &sp,
            &chart_means,
            &plan,
            settings.seed,
            phase,
            island,
            t as u64 + 1,
        );
        sp.moves = mutation.moves;
        sp.eps = mutation.eps;
        n_grads += mutation.n_grads;
        if frozen.is_none() {
            // Robbins–Monro step toward the optimal acceptance for the next stage, capped
            // at the quarter-period `pi / 2 < 2` (inside the whitened harmonic-oscillator
            // leapfrog stability limit) so easy low-beta stages cannot inflate `eps` beyond
            // stability before high-curvature stages near `beta = 1`.
            eps = (sp.eps * (mutation.accept - HMC_OPTIMAL_ACCEPT).exp())
                .clamp(f64::MIN_POSITIVE, QUARTER_PERIOD);
            if !sp.chart_eps.is_empty() && mutation.chart_accept.len() == sp.chart_eps.len() {
                chart_eps = sp
                    .chart_eps
                    .iter()
                    .zip(&mutation.chart_accept)
                    .map(|(&ce, &ca)| {
                        (ce * (ca - HMC_OPTIMAL_ACCEPT).exp())
                            .clamp(f64::MIN_POSITIVE, QUARTER_PERIOD)
                    })
                    .collect();
            } else {
                chart_eps.clear();
            }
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

#[cfg(test)]
mod tests {
    use numenomics_core::rng::PhaseDomain;

    use super::{
        PassOptions, Point, SmcSettings, basin_labels, chart_stratified_resample, smc_pass_with,
        stratified_order,
    };
    use crate::num::{HALF_LN_2PI, logsumexp, mean, variance};
    use crate::sampling::{self, StreamTag};
    use crate::target::{FnTarget, Target};
    use crate::tce::proposal::{GaussianProposal, MixtureProposal, Proposal};

    const NO_STRATIFY: PassOptions = PassOptions {
        stratify: false,
        ..PassOptions::FULL
    };
    const FIXED_MOVES: PassOptions = PassOptions {
        adapt_moves: false,
        ..PassOptions::FULL
    };

    /// Normalized isotropic 2D Gaussian mixture `sum_c w_c N(mu_c, s_c^2 I)`.
    fn mixture_target(mus: Vec<[f64; 2]>, sds: Vec<f64>, ws: Vec<f64>) -> impl Target {
        let comp = move |x: &[f64], grad: Option<&mut [f64]>| {
            let terms: Vec<f64> = mus
                .iter()
                .zip(&sds)
                .zip(&ws)
                .map(|((m, s), w)| {
                    let q = ((x[0] - m[0]).powi(2) + (x[1] - m[1]).powi(2)) / (s * s);
                    w.ln() - 0.5 * q - 2.0 * s.ln() - 2.0 * HALF_LN_2PI
                })
                .collect();
            let lse = logsumexp(&terms);
            if let Some(g) = grad {
                g.fill(0.0);
                for (((m, s), _), t) in mus.iter().zip(&sds).zip(&ws).zip(&terms) {
                    let r = (t - lse).exp();
                    g[0] -= r * (x[0] - m[0]) / (s * s);
                    g[1] -= r * (x[1] - m[1]) / (s * s);
                }
            }
            lse
        };
        let c2 = comp.clone();
        FnTarget::new(2, move |x| comp(x, None), move |x, g| c2(x, Some(g)))
    }

    fn settings(lanes: usize, seed: u64) -> SmcSettings {
        SmcSettings {
            lanes,
            steps_per_lane: 4,
            cess_fraction: 0.5,
            seed,
            max_evals: 100_000_000,
        }
    }

    fn point(x: Vec<f64>) -> Point {
        Point {
            grad: vec![0.0; x.len()],
            x,
            lp: 0.0,
            aux: 0.0,
        }
    }

    /// Chart-stratified systematic resampling keeps `E[N_i] = M w_i` exactly and pins the
    /// offspring count of each mode to `floor` / `ceil` of `M W_c`, while classic systematic
    /// resampling on the interleaved population order lets the mode count fluctuate.
    #[test]
    fn chart_stratified_resampling_is_unbiased_and_stratifies_modes() {
        let (n, m) = (64usize, 16usize);
        let mut r = sampling::stream(1, PhaseDomain::Pilot, 0, StreamTag::Proposal, 0);
        let pts: Vec<Point> = (0..n)
            .map(|i| {
                let c = if i % 2 == 0 { -4.0 } else { 4.0 };
                let z = sampling::std_normal_vec(&mut r, 2);
                point(vec![c + 0.5 * z[0], 0.5 * z[1]])
            })
            .collect();
        let raw: Vec<f64> = (0..n)
            .map(|i| (r.uniform_f64() + 0.05) * if i % 2 == 1 { 2.3 } else { 1.0 })
            .collect();
        let s: f64 = raw.iter().sum();
        let w: Vec<f64> = raw.iter().map(|v| v / s).collect();
        let centers = vec![vec![-4.0, 0.0], vec![4.0, 0.0]];
        let labels = basin_labels(&pts, &w, &centers);
        for (p, &l) in pts.iter().zip(&labels) {
            assert_eq!(
                l,
                usize::from(p.x[0] > 0.0),
                "chart labels follow the modes"
            );
        }
        let order = stratified_order(&pts, &w, &labels);
        let plain: Vec<usize> = (0..n).collect();
        let w_right: f64 = (0..n).filter(|i| i % 2 == 1).map(|i| w[i]).sum();
        let expect = m as f64 * w_right;
        let reps = 20_000u64;
        let (mut cs, mut cp) = (vec![0.0; n], vec![0.0; n]);
        let (mut vs, mut vp) = (0.0, 0.0);
        for rep in 0..reps {
            let mut ra = sampling::stream(2, PhaseDomain::Resampling, rep, StreamTag::Resample, 0);
            let mut rb = ra.clone();
            let is = chart_stratified_resample(&mut ra, &w, &order, m);
            let ip = chart_stratified_resample(&mut rb, &w, &plain, m);
            for &i in &is {
                cs[i] += 1.0;
            }
            for &i in &ip {
                cp[i] += 1.0;
            }
            let right_s = is.iter().filter(|&&i| i % 2 == 1).count();
            let right_p = ip.iter().filter(|&&i| i % 2 == 1).count() as f64;
            assert!(
                right_s == expect.floor() as usize || right_s == expect.ceil() as usize,
                "stratified mode count {right_s} vs M W = {expect}"
            );
            vs += (right_s as f64 - expect).powi(2) / reps as f64;
            vp += (right_p - expect).powi(2) / reps as f64;
        }
        // Systematic counts are floor/ceil of M w_i (variance <= 1/4): 5-sigma tolerance.
        let tol = 5.0 * 0.5 / (reps as f64).sqrt();
        for i in 0..n {
            let e = m as f64 * w[i];
            assert!((cs[i] / reps as f64 - e).abs() < tol, "E[N_{i}] stratified");
            assert!((cp[i] / reps as f64 - e).abs() < tol, "E[N_{i}] plain");
        }
        assert!(
            vs <= 0.25 && vs < vp / 2.0,
            "mode-count MSE: stratified {vs} vs plain {vp}"
        );
    }

    /// End to end on a separated bimodal target (`W_right = 0.7`): frozen islands with
    /// chart-stratified resampling estimate the mode mass with lower variance than classic
    /// systematic resampling, and `Z = 1` stays unbiased.
    #[test]
    fn stratified_smc_reduces_mode_mass_variance_and_stays_unbiased() {
        let t = mixture_target(
            vec![[-4.0, 0.0], [4.0, 0.0]],
            vec![0.5, 0.5],
            vec![0.3, 0.7],
        );
        let q0 = MixtureProposal::new(
            vec![
                Box::new(GaussianProposal::isotropic(vec![-4.0, 0.0], 1.0)),
                Box::new(GaussianProposal::isotropic(vec![4.0, 0.0], 1.0)),
            ],
            &[0.5, 0.5],
        )
        .unwrap();
        assert_eq!(q0.basin_centers().len(), 2);
        let s = settings(16, 3);
        let (ladder, pilot) = smc_pass_with(&t, &q0, &s, None, 0, PassOptions::FULL);
        assert!(pilot.reached_beta_one);
        let islands = 48;
        let run = |opts: PassOptions| {
            let (mass, z): (Vec<f64>, Vec<f64>) = (0..islands)
                .map(|i| {
                    let r = smc_pass_with(&t, &q0, &s, Some(&ladder), i + 1, opts).1;
                    let right = r.particles.iter().filter(|p| p.x[0] > 0.0).count();
                    (right as f64 / r.particles.len() as f64, r.log_z.exp())
                })
                .unzip();
            (mass, z)
        };
        let (ms, zs) = run(PassOptions::FULL);
        let (mp, _) = run(NO_STRATIFY);
        let se = (variance(&zs) / islands as f64).sqrt();
        assert!(
            (mean(&zs) - 1.0).abs() < 4.0 * se + 1e-3,
            "Z {} +- {se}",
            mean(&zs)
        );
        let mse = |v: &[f64]| v.iter().map(|x| (x - 0.7).powi(2)).sum::<f64>() / v.len() as f64;
        assert!(
            mse(&ms) < mse(&mp),
            "mode-mass MSE: stratified {} vs plain {}",
            mse(&ms),
            mse(&mp)
        );
    }

    /// Ring target `pi(x) ~ exp(-(|x| - 3)^2 / (2 0.15^2))` explored from an off-centre
    /// reference: the adaptive move count raises the moves per rung on the curved ridge and
    /// improves angular coverage, while on an easy Gaussian it stays at (about) one move.
    #[test]
    fn adaptive_moves_grow_on_a_curved_ridge_but_not_on_a_gaussian() {
        const R: f64 = 3.0;
        const S: f64 = 0.15;
        let donut = FnTarget::new(
            2,
            |x: &[f64]| -0.5 * ((x[0].hypot(x[1]) - R) / S).powi(2),
            |x: &[f64], g: &mut [f64]| {
                let r = x[0].hypot(x[1]).max(f64::MIN_POSITIVE);
                let f = -(r - R) / (S * S * r);
                g[0] = f * x[0];
                g[1] = f * x[1];
                -0.5 * ((r - R) / S).powi(2)
            },
        );
        let q_ring = GaussianProposal::isotropic(vec![R, 0.0], 1.5);
        // Angular coverage error |E cos th| + |E sin th| (0 under the ring law).
        let coverage = |ps: &[Point]| {
            let (c, s): (Vec<f64>, Vec<f64>) = ps
                .iter()
                .map(|p| {
                    let th = p.x[1].atan2(p.x[0]);
                    (th.cos(), th.sin())
                })
                .unzip();
            mean(&c).abs() + mean(&s).abs()
        };
        let seeds = 6u64;
        let (mut cov_a, mut cov_f, mut max_moves) = (0.0, 0.0, 0usize);
        for seed in 0..seeds {
            let s = settings(32, 10 + seed);
            let (la, ra) = smc_pass_with(&donut, &q_ring, &s, None, 0, PassOptions::FULL);
            let (_, rf) = smc_pass_with(&donut, &q_ring, &s, None, 0, FIXED_MOVES);
            assert!(ra.reached_beta_one && rf.reached_beta_one);
            max_moves = max_moves.max(la.iter().map(|p| p.moves).max().unwrap_or(1));
            cov_a += coverage(&ra.particles) / seeds as f64;
            cov_f += coverage(&rf.particles) / seeds as f64;
        }
        assert!(max_moves >= 2, "ring: max moves per rung {max_moves}");
        assert!(
            cov_a < cov_f,
            "angular coverage error: adaptive {cov_a} vs fixed {cov_f}"
        );

        let gauss = mixture_target(vec![[0.0, 0.0]], vec![1.0], vec![1.0]);
        let q_g = GaussianProposal::isotropic(vec![0.5, -0.5], 2.0);
        let s = settings(32, 4);
        let (lg, rg) = smc_pass_with(&gauss, &q_g, &s, None, 0, PassOptions::FULL);
        let (_, rgf) = smc_pass_with(&gauss, &q_g, &s, None, 0, FIXED_MOVES);
        let mean_moves = lg.iter().map(|p| p.moves as f64).sum::<f64>() / lg.len() as f64;
        assert!(
            mean_moves <= 1.5,
            "Gaussian: mean moves {mean_moves} ({lg:?})"
        );
        assert!(
            rg.n_grads * 2 <= rgf.n_grads * 3,
            "Gaussian cost: adaptive {} vs fixed {}",
            rg.n_grads,
            rgf.n_grads
        );
    }

    #[test]
    fn per_chart_eps_adapts_independently_on_spike_slab() {
        // Two separated modes with 20x scale ratio: 0.05 spike at (-4, -4) and 1.0 slab at (4, 4).
        let target = mixture_target(
            vec![[-4.0, -4.0], [4.0, 4.0]],
            vec![0.5, 0.5],
            vec![0.05, 1.0],
        );
        let q0 = MixtureProposal::new(
            vec![
                Box::new(GaussianProposal::isotropic(vec![-4.0, -4.0], 0.1)),
                Box::new(GaussianProposal::isotropic(vec![4.0, 4.0], 1.2)),
            ],
            &[0.5, 0.5],
        )
        .unwrap();
        let s = SmcSettings {
            lanes: 32,
            steps_per_lane: 4,
            cess_fraction: 0.7,
            seed: 42,
            max_evals: 200_000,
        };
        let (ladder, pilot) = super::smc_pass(&target, &q0, &s, None, 0);
        assert!(pilot.reached_beta_one, "pilot should reach beta=1");
        assert!(
            ladder.iter().any(|sp| sp.chart_eps.len() == 2),
            "expected per-chart step sizes on multi-scale spike-slab"
        );
        // Frozen replay must respect worst-case evals and remain unbiased.
        let worst = super::frozen_pass_worst_case_evals(&s, &ladder);
        let (_, prod) = super::smc_pass(&target, &q0, &s, Some(&ladder), 1);
        assert!(prod.reached_beta_one);
        assert!(
            prod.n_values + prod.n_grads <= worst,
            "frozen pass evals {} exceeded worst-case {}",
            prod.n_values + prod.n_grads,
            worst
        );
    }

    /// S1 regression: under a tight evaluation budget with heterogeneous per-chart step
    /// sizes, adaptive move selection must account for `chart_eps` so neither the pilot
    /// nor the admitted frozen ladder exceeds `max_evals`.
    #[test]
    fn tight_budget_heterogeneous_charts_never_exceeds_budget() {
        let target = mixture_target(
            vec![[-4.0, -4.0], [4.0, 4.0]],
            vec![0.5, 0.5],
            vec![0.05, 1.0],
        );
        let q0 = MixtureProposal::new(
            vec![
                Box::new(GaussianProposal::isotropic(vec![-4.0, -4.0], 0.1)),
                Box::new(GaussianProposal::isotropic(vec![4.0, 4.0], 1.2)),
            ],
            &[0.5, 0.5],
        )
        .unwrap();
        let s = SmcSettings {
            lanes: 16,
            steps_per_lane: 4,
            cess_fraction: 0.7,
            seed: 7,
            max_evals: 4_000,
        };
        let (ladder, pilot) = super::smc_pass(&target, &q0, &s, None, 0);
        let worst = super::frozen_pass_worst_case_evals(&s, &ladder);
        assert!(
            pilot.n_values + pilot.n_grads <= s.max_evals,
            "pilot evals {} exceeded budget {}",
            pilot.n_values + pilot.n_grads,
            s.max_evals
        );
        assert!(
            worst <= s.max_evals,
            "admitted frozen ladder worst-case {} exceeded budget {}",
            worst,
            s.max_evals
        );
    }
}
