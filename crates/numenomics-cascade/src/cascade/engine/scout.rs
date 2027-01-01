//! Fast parallel multi-start basin discovery, entropy-adjusted Laplace ELBO filtering,
//! and constant-Hessian screening for Cascade Layer-1.
//!
//! Strictly warmup-only (before the frozen-plan barrier):
//! - Runs `M` short parallel L-BFGS scouts across Rayon workers (bit-identical in WASM serial mode).
//! - Clusters converged endpoints by scale-normalized distance + midpoint valley check.
//! - Scores each cluster by an entropy-adjusted ELBO. It equals the log mass for a Gaussian
//!   with a diagonal covariance (`entropyAdjustedElbo_eq_log_Z` in
//!   `pudding/lean/src/Cascade/Transforms/MultiParentFunnelAndBasinV06.lean`). For correlated
//!   basins its error has no bound (`BasinEvidence.lean`, `scoreBias_unbounded`), so the
//!   sampler weighs the basins again before it commits to any (`basin_explorers`).
//! - Filters dead spurious local traps (e.g., collapsed HMM regimes `-35` nats or ODE
//!   flip-flop traps `-163` nats) via the `cargo-anneal` verified predicate
//!   [`numenomics_kernels::v06_schedule::v06_basin_elbo_dominates`], while preserving genuine
//!   equal-mass multimodal basins for `MultiChartBridge`.

use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::simd::dot;
use numenomics_kernels::v06_schedule::v06_basin_elbo_dominates;

use super::basin_evidence::{first_copies, keeps_basin};
use super::coordinate_symmetry::{CoordinateSymmetry, SignedPermutation};
use crate::linalg;
use crate::par::par_map;
use crate::sampling::{self, StreamTag};
use crate::target::Target;

/// Default dominance gap (in nats) for discarding a spurious dead local trap during warmup.
/// `15.0` nats corresponds to `< 3.1e-7` posterior probability mass ratio.
pub const DEAD_TRAP_ELBO_GAP_NATS: f64 = 15.0;

/// One discovered posterior basin from the parallel multi-start scout.
#[derive(Clone, Debug, PartialEq)]
pub struct DiscoveredBasin {
    /// Approximate mode (highest-`lp` iterate in this basin).
    pub mode: Vec<f64>,
    /// Positive per-coordinate local scale estimate (`sqrt(diag_inv_hess)`).
    pub diag_scale: Vec<f64>,
    /// Target log-density at `mode`.
    pub mode_lp: f64,
    /// Entropy-adjusted Laplace ELBO `mean(lp(mode + s * z)) + sum_j ln(s_j) + (d/2)*(ln(2pi)+1)`.
    pub elbo: f64,
    /// Normalized softmax weight over surviving basins.
    pub weight: f64,
    /// Number of scouts that landed in this cluster.
    pub hit_count: usize,
    /// `true` iff the cluster's anchor endpoint converged to a true stationary point.
    pub converged: bool,
    /// Local inverse-Hessian lower Cholesky factor `L` (row-major `d x d`) computed by
    /// `laplace_log_mass` when `d <= 32` and curvature is positive definite.
    /// Reused by transverse-score search and `MultiChartBridge` at zero extra evals.
    pub local_chol: Option<Vec<f64>>,
}

impl DiscoveredBasin {
    /// The copy of the basin to which a symmetry of the density maps it.
    fn image(&self, g: &SignedPermutation) -> Option<Self> {
        let d = self.mode.len();
        let local_chol = match &self.local_chol {
            None => None,
            Some(l) => {
                // `P L` is a root of the image of `L Lᵀ`, but not a triangular one.
                let columns: Vec<Vec<f64>> = (0..d)
                    .map(|k| g.apply(&(0..d).map(|i| l[i * d + k]).collect::<Vec<_>>()))
                    .collect();
                let mut image = vec![0.0; d * d];
                for c in &columns {
                    for i in 0..d {
                        for j in 0..d {
                            image[i * d + j] += c[i] * c[j];
                        }
                    }
                }
                numenomics_ir::linalg::cholesky_f64(&mut image, d).ok()?;
                Some(image)
            }
        };
        Some(Self {
            mode: g.apply(&self.mode),
            diag_scale: g.permute(&self.diag_scale),
            local_chol,
            ..self.clone()
        })
    }
}

/// Output of Phase-0 parallel multi-start basin discovery.
#[derive(Clone, Debug, PartialEq)]
pub struct ScoutReport {
    /// Surviving basins after dead-trap ELBO filtering (sorted by descending ELBO).
    pub basins: Vec<DiscoveredBasin>,
    /// Basins that scored too far below the best one. The score compares single points, so
    /// this is a guess: see `basin_explorers`.
    pub pruned: Vec<DiscoveredBasin>,
    /// Total distinct clusters found before dead-trap filtering.
    pub n_raw_clusters: usize,
    /// Number of spurious dead traps pruned by `v06_basin_elbo_dominates`.
    pub n_pruned_traps: usize,
    /// `true` iff two basins are separated modes of comparable mass (see
    /// [`run_parallel_scout`]).
    pub multimodal: bool,
    /// Largest log-density barrier measured between two basins, if any was.
    pub barrier_nats: Option<f64>,
    /// `true` iff the target has a constant Hessian (exact Gaussian within tolerance).
    pub constant_hessian: bool,
    /// Total target evaluations consumed by the scout.
    pub evals_used: usize,
}

impl ScoutReport {
    /// Keep one basin of each set of basins that are copies of each other under `symmetry`.
    pub(crate) fn fold_copies(
        &mut self,
        symmetry: &CoordinateSymmetry,
        log_density: impl FnMut(&[f64]) -> f64,
    ) {
        let n_basins = self.basins.len();
        let all: Vec<DiscoveredBasin> =
            self.basins.drain(..).chain(self.pruned.drain(..)).collect();
        let modes = all.iter().map(|b| b.mode.clone()).collect();
        let first = first_copies(modes, symmetry, log_density);
        for (i, basin) in all.iter().enumerate() {
            if first[i] == i {
                // Survivors come first, so a copy of one is a survivor.
                let copies = || all.iter().zip(&first).filter(|&(_, &f)| f == i);
                let folded = DiscoveredBasin {
                    weight: copies().map(|(b, _)| b.weight).sum(),
                    hit_count: copies().map(|(b, _)| b.hit_count).sum(),
                    ..basin.clone()
                };
                if i < n_basins {
                    self.basins.push(folded);
                } else {
                    self.pruned.push(folded);
                }
            }
        }
        let n_copies = all.len() - self.basins.len() - self.pruned.len();
        if n_copies > 0 {
            self.n_raw_clusters = self.n_raw_clusters.saturating_sub(n_copies).max(1);
            self.n_pruned_traps = self.n_pruned_traps.min(self.pruned.len());
            self.multimodal &= self.basins.len() >= 2;
        }
    }
}

/// Fast check whether `g` keeps `basin` in the same basin: short-circuits with 0 target
/// evaluations when `g(mode)` is within `1e-2` local `diag_scale` units of `mode` (e.g., a mode
/// fixed at the origin up to L-BFGS numerical tolerance).
pub(crate) fn keeps_basin_for_unfold(
    g: &SignedPermutation,
    basin: &DiscoveredBasin,
    log_density: &mut impl FnMut(&[f64]) -> f64,
) -> bool {
    let image = g.apply(&basin.mode);
    if image == basin.mode {
        return true;
    }
    let sq_dist: f64 = basin
        .mode
        .iter()
        .zip(&image)
        .zip(&basin.diag_scale)
        .map(|((&a, &b), &s)| {
            let d = (a - b) / s.max(1e-9);
            d * d
        })
        .sum();
    if sq_dist <= 1e-4 {
        return true;
    }
    keeps_basin(g, &basin.mode, log_density)
}

/// `basins` with every copy that `symmetry` implies, whether the scout saw it or not. `None` if there
/// are too many.
pub(crate) fn with_all_copies(
    basins: &[DiscoveredBasin],
    symmetry: &CoordinateSymmetry,
    mut log_density: impl FnMut(&[f64]) -> f64,
) -> Option<Vec<DiscoveredBasin>> {
    const MAX_ELEMENTS: usize = 128;
    const MAX_BASINS: usize = 24;
    let Some(elements) = symmetry.elements(MAX_ELEMENTS) else {
        // Large symmetry group (e.g. B_d for an isotropic unimodal target centered at 0):
        // if every basin is fixed by the entire group (`ln_copies == 0`), there are no
        // extra copies to unfold.
        let all_fixed = basins.iter().all(|b| {
            symmetry.ln_copies(&b.mode, |g| keeps_basin_for_unfold(g, b, &mut log_density)) <= 1e-6
        });
        return all_fixed.then(|| basins.to_vec());
    };
    let mut all = Vec::new();
    for basin in basins {
        let kept: Vec<bool> = elements
            .iter()
            .map(|g| keeps_basin_for_unfold(g, basin, &mut log_density))
            .collect();
        // `g` and `h` lead to the same copy if `h⁻¹ g` keeps the basin.
        let mut copies: Vec<&SignedPermutation> = Vec::new();
        for g in &elements {
            let known = copies.iter().any(|h| {
                let between = h.inverse().after(g);
                elements.iter().zip(&kept).any(|(e, &k)| k && *e == between)
            });
            if !known {
                copies.push(g);
            }
        }
        if all.len() + copies.len() > MAX_BASINS {
            return None;
        }
        for g in copies {
            all.push(basin.image(g)?);
        }
    }
    Some(all)
}

/// Configuration for [`run_parallel_scout`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScoutConfig {
    /// Number of parallel dispersed starts.
    pub n_starts: usize,
    /// Max L-BFGS iterations per start.
    pub max_iters: usize,
    /// Max gradient/value evaluations per start.
    pub max_evals_per_start: usize,
    /// Root RNG seed.
    pub seed: u64,
    /// Run starts in parallel on Rayon workers when available.
    pub parallel: bool,
}

impl ScoutConfig {
    /// Sensible default scout budget scaled to dimension `d` and available warmup evals.
    #[must_use]
    pub fn for_dim(dim: usize, warmup_eval_budget: usize, seed: u64, parallel: bool) -> Self {
        let base_starts = if dim <= 64 {
            16
        } else if dim <= 128 {
            12
        } else {
            8
        };
        let base_iters = if dim <= 64 { 45 } else { 35 };
        let base_evals = base_iters * 2 + 12;

        // If a tight finite warmup budget is active, shrink scout cleanly to <= 12% of warmup.
        let (n_starts, max_iters, max_evals_per_start) = if warmup_eval_budget > 0 {
            let cap = (warmup_eval_budget / 8).max(32);
            let starts = base_starts.min((cap / 24).max(2));
            let per_start = (cap / starts).clamp(16, base_evals);
            let iters = (per_start / 2).clamp(6, base_iters);
            (starts, iters, per_start)
        } else {
            (base_starts, base_iters, base_evals)
        };

        Self {
            n_starts,
            max_iters,
            max_evals_per_start,
            seed,
            parallel,
        }
    }

    fn limits(&self) -> AscentLimits {
        AscentLimits {
            iters: self.max_iters,
            evals: self.max_evals_per_start,
        }
    }
}

/// How long one ascent may take.
#[derive(Clone, Copy, Debug)]
pub(super) struct AscentLimits {
    pub(super) iters: usize,
    pub(super) evals: usize,
}

impl AscentLimits {
    fn at_most(self, iters: usize, evals: usize) -> Self {
        Self {
            iters: self.iters.min(iters),
            evals: self.evals.min(evals),
        }
    }
}

/// Where one ascent ended.
pub(super) struct RawScoutEndpoint {
    pub(super) mode: Vec<f64>,
    pub(super) diag_scale: Vec<f64>,
    /// Value of the objective at `mode`.
    pub(super) mode_lp: f64,
    evals: usize,
    /// The objective was finite somewhere on the way.
    valid: bool,
    pub(super) converged: bool,
    /// Evidence estimate at `mode` if the ascent found no mode.
    elbo: Option<f64>,
}

impl RawScoutEndpoint {
    /// An ascent that could not start, because the objective is not finite at `x`.
    fn stuck(x: Vec<f64>, evals: usize) -> Self {
        Self {
            diag_scale: vec![1.0; x.len()],
            mode: x,
            mode_lp: f64::NEG_INFINITY,
            evals,
            valid: false,
            converged: false,
            elbo: None,
        }
    }
}

/// Pairs of steps and gradient changes kept by the L-BFGS ascent.
const LBFGS_MEMORY: usize = 6;

/// Largest drop below the lower of two modes, in nats, that still counts as one basin.
///
/// Along one direction HMC has `chi^2_1 / 2` kinetic energy, so a trajectory climbs a barrier
/// `B` with probability `erfc(sqrt(B))`: 5% at 2 nats, 1.4% at 3 and 0.05% at 6. Beyond 2 nats
/// a few thousand transitions no longer estimate the mode weights, whether or not single
/// chains still cross.
pub const MERGE_BARRIER_NATS: f64 = 2.0;

/// One accepted iterate of an ascent, with the secant pair of the step that led to it.
struct PathPoint {
    x: Vec<f64>,
    lp: f64,
    secant: Option<(Vec<f64>, Vec<f64>)>,
}

/// Evidence estimates taken along an ascent path that found no mode.
const PATH_CANDIDATES: usize = 8;
const PATH_PROBES: usize = 8;

/// Where one ascent starts: a draw about `center` with per-coordinate sd `scale` (or
/// whitened Cholesky factor `chol` when available).
struct Start<'a> {
    center: &'a [f64],
    scale: &'a [f64],
    /// Optional lower-triangular Cholesky factor `L` (row-major `d x d`) for Mahalanobis starts.
    chol: Option<&'a [f64]>,
    /// Multiplies the draw. The two signs give an antithetic pair for one `stream`.
    radius: f64,
    /// When `true`, normalize the Gaussian draw onto the unit sphere `S^{d-1}` so `radius`
    /// controls the actual Mahalanobis distance independent of dimension `d`.
    normalize_by_dim: bool,
    /// RNG stream of the draw.
    stream: u64,
    /// RNG stream of the evidence probes.
    probe_stream: u64,
}

/// Radii, in units of the local scale, of the antithetic starts dispersed about a found mode.
///
/// The first starts are dispersed about the origin in absolute units, so two modes on the same
/// side of the origin, or closer to it than a unit, can leave every one of them in one basin.
/// Nothing measured inside a basin reveals another one, and chains that never leave it agree
/// perfectly. Starts dispersed in the basin's own units cover its surroundings in all
/// coordinate systems. Modes `m` sds apart are split by a boundary at about `m / 2` sds, which
/// one of a pair at radius `r` passes with probability `2 (1 - Phi(m / 2r))`, in any dimension.
const REDISPERSION_RADII: [f64; 4] = [8.0, 4.0, 16.0, 32.0];

/// Ascend from one dispersed start and return a point that represents its basin.
///
/// If the ascent converges, that is the mode. Otherwise the density has no mode in reach: a
/// funnel's density grows without bound (or nearly so) into a neck of vanishing mass, and
/// chains started there cannot leave it. The endpoint is then the iterate with the largest
/// local evidence estimate `E_q[lp] + H(q)`, as in Pathfinder, which accounts for volume.
#[allow(clippy::cast_precision_loss)]
fn lbfgs_scout_one<T: Target + ?Sized>(
    target: &T,
    start: &Start<'_>,
    cfg: ScoutConfig,
) -> RawScoutEndpoint {
    let d = target.dim();
    let mut rng = sampling::stream(
        cfg.seed,
        PhaseDomain::Pilot,
        start.stream,
        StreamTag::Fit,
        0,
    );

    let mut x = vec![0.0_f64; d];
    let mut g = vec![0.0_f64; d];
    let mut evals = 0_usize;
    let mut lp = f64::NEG_INFINITY;

    let mut z_draw = vec![0.0_f64; d];
    for attempt in 0..4 {
        let sc = start.radius * 0.5_f64.powi(attempt);
        for v in &mut z_draw {
            *v = rng.normal_f64();
        }
        if start.normalize_by_dim {
            let z_norm = dot(&z_draw, &z_draw).sqrt();
            if z_norm > 1e-12 && z_norm.is_finite() {
                let inv = z_norm.recip();
                for v in &mut z_draw {
                    *v *= inv;
                }
            }
        }
        if let Some(l) = start.chol {
            let step = linalg::mul_lower(l, d, &z_draw);
            for ((xi, c), dx) in x.iter_mut().zip(start.center).zip(step) {
                *xi = c + sc * dx;
            }
        } else {
            for ((xi, c), (s, &zj)) in x
                .iter_mut()
                .zip(start.center)
                .zip(start.scale.iter().zip(&z_draw))
            {
                *xi = c + zj * sc * s;
            }
        }
        lp = target.log_density_grad(&x, &mut g);
        evals += 1;
        if lp.is_finite() && g.iter().all(|v| v.is_finite()) {
            break;
        }
    }
    if !lp.is_finite() || !g.iter().all(|v| v.is_finite()) {
        x.copy_from_slice(start.center);
        lp = target.log_density_grad(&x, &mut g);
        evals += 1;
        if !lp.is_finite() || !g.iter().all(|v| v.is_finite()) {
            return RawScoutEndpoint::stuck(x, evals);
        }
    }

    let max_step = 4.0 * dot(start.scale, start.scale).sqrt();
    let mut path = Vec::new();
    let limits = cfg.limits();
    let mut end = lbfgs_ascend(target, x, lp, g, limits, max_step, evals, Some(&mut path));
    if !end.converged && path.len() > 1 {
        let mut probe_rng = sampling::stream(
            cfg.seed,
            PhaseDomain::Pilot,
            start.probe_stream,
            StreamTag::Fit,
            3,
        );
        let last = path.len() - 1;
        let picks: std::collections::BTreeSet<usize> = (0..PATH_CANDIDATES)
            .map(|k| k * last / (PATH_CANDIDATES - 1))
            .collect();
        let mut best_elbo = f64::NEG_INFINITY;
        for k in picks {
            let near = path[k.saturating_sub(LBFGS_MEMORY / 2)..]
                .iter()
                .take(LBFGS_MEMORY);
            let scale = secant_scale(near.filter_map(|p| p.secant.as_ref()), d);
            let (elbo, refined, used) = estimate_basin_elbo(
                target,
                &path[k].x,
                &scale,
                path[k].lp,
                PATH_PROBES,
                &mut probe_rng,
            );
            end.evals += used;
            if elbo > best_elbo {
                best_elbo = elbo;
                end.mode.clone_from(&path[k].x);
                end.mode_lp = path[k].lp;
                end.diag_scale = refined;
            }
        }
        end.elbo = Some(best_elbo);
    }
    end
}

/// Per-coordinate scales `sqrt(sum s^2 / sum s y)` from secant pairs with positive curvature.
fn secant_scale<'a>(pairs: impl Iterator<Item = &'a (Vec<f64>, Vec<f64>)>, d: usize) -> Vec<f64> {
    let mut num = vec![0.0_f64; d];
    let mut den = vec![0.0_f64; d];
    let mut fallback = 1.0;
    for (s, y) in pairs {
        let (sy, yy) = (dot(s, y), dot(y, y));
        if sy > 0.0 && yy > 0.0 {
            fallback = bounded_scale(sy / yy);
        }
        for j in 0..d {
            let sy_j = s[j] * y[j];
            if sy_j > 0.0 && sy_j.is_finite() {
                num[j] += s[j] * s[j];
                den[j] += sy_j;
            }
        }
    }
    num.iter()
        .zip(&den)
        .map(|(n, d)| {
            if *n > 0.0 && *d > 0.0 {
                bounded_scale(n / d)
            } else {
                fallback
            }
            .sqrt()
        })
        .collect()
}

/// Ascend `objective` from `x`: the log-density itself, its restriction to a hyperplane, or its
/// mean over a pair of points (`pair_search`). The first evaluation does not count towards
/// `limits`.
pub(super) fn ascend<T: Target + ?Sized>(
    objective: &T,
    x: Vec<f64>,
    limits: AscentLimits,
    max_step: f64,
) -> RawScoutEndpoint {
    let mut g = vec![0.0_f64; x.len()];
    let lp = objective.log_density_grad(&x, &mut g);
    if !lp.is_finite() || !g.iter().all(|v| v.is_finite()) {
        return RawScoutEndpoint::stuck(x, 1);
    }
    let mut end = lbfgs_ascend(objective, x, lp, g, limits, max_step, 0, None);
    end.evals += 1;
    end
}

/// Limited-memory BFGS ascent with Armijo backtracking from `x`, where the log-density is `lp`
/// and its gradient `g`. `evals` counts evaluations already spent of `limits.evals`.
///
/// A step may be `max_step` long, or four times the last one that was accepted. The
/// ascent thus cannot shoot into overflow regions on a bad secant, but still covers any
/// distance in logarithmically many steps, whatever the units of the parameters.
#[allow(
    clippy::cast_precision_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]
fn lbfgs_ascend<T: Target + ?Sized>(
    target: &T,
    mut x: Vec<f64>,
    mut lp: f64,
    mut g: Vec<f64>,
    limits: AscentLimits,
    max_step: f64,
    mut evals: usize,
    mut path: Option<&mut Vec<PathPoint>>,
) -> RawScoutEndpoint {
    const STEP_GROWTH: f64 = 4.0;
    const M: usize = LBFGS_MEMORY;
    let d = target.dim();
    if let Some(p) = &mut path {
        p.push(PathPoint {
            x: x.clone(),
            lp,
            secant: None,
        });
    }
    let mut longest = max_step;
    let mut best_x = x.clone();
    let mut best_lp = lp;
    let mut best_g = g.clone();

    // L-BFGS history rings (we maximize lp, i.e., minimize f = -lp, so y_k = -(g_{k+1} - g_k)).
    let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(M);
    let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(M);
    let mut rho_hist: Vec<f64> = Vec::with_capacity(M);
    let mut secants: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();

    let mut dir = vec![0.0_f64; d];
    let mut x_try = vec![0.0_f64; d];
    let mut g_try = vec![0.0_f64; d];
    let mut q_buf = vec![0.0_f64; d];
    // Scale-normalized fallback step length when `s_hist` is empty (non-convex heavy tails
    // where `sy <= 0` and `||g||` can be tiny). Expands when Armijo accepts at `step = 1.0`.
    let mut fallback_step = 1.0_f64;

    let initial_g_norm = dot(&g, &g).sqrt();
    for iter in 0..limits.iters {
        if evals + 2 > limits.evals {
            break;
        }
        let g_norm = dot(&g, &g).sqrt();
        // Stop cleanly at stationary points, or when gradient norm grows sharply into a
        // zero-volume funnel spike (scale-equivariant relative growth guard; never aborts at
        // iter < 3 so steep anisotropic targets can descend cleanly toward the mode).
        let funnel_spike =
            iter >= 3 && g_norm > 1e4 * (d as f64).sqrt() && g_norm > 10.0 * initial_g_norm;
        if !g_norm.is_finite() || g_norm < 1e-4 * (d as f64).sqrt() || funnel_spike {
            break;
        }

        // Two-loop L-BFGS ascent direction: q = -grad f = +g.
        q_buf.copy_from_slice(&g);
        let k_len = s_hist.len();
        let mut alphas = [0.0_f64; M];
        for i in (0..k_len).rev() {
            let a = rho_hist[i] * dot(&s_hist[i], &q_buf);
            alphas[i] = a;
            for j in 0..d {
                q_buf[j] -= a * y_hist[i][j];
            }
        }
        let gamma = if k_len > 0 {
            let s_last = &s_hist[k_len - 1];
            let y_last = &y_hist[k_len - 1];
            let yy = dot(y_last, y_last);
            let sy = dot(s_last, y_last);
            if yy > 0.0 && sy > 0.0 {
                bounded_scale(sy / yy)
            } else {
                fallback_step / g_norm.max(1e-30)
            }
        } else {
            // In flat/heavy-tail regions with empty curvature history, normalize the initial
            // step by `fallback_step / ||g||` rather than capping `gamma <= 1.0` on tiny `||g||`.
            (fallback_step / g_norm.max(1e-30)).min(longest / g_norm.max(1e-30))
        };
        for j in 0..d {
            dir[j] = gamma * q_buf[j];
        }
        for i in 0..k_len {
            let beta = rho_hist[i] * dot(&y_hist[i], &dir);
            let diff = alphas[i] - beta;
            for j in 0..d {
                dir[j] += diff * s_hist[i][j];
            }
        }

        // Ensure ascent direction (`g · dir > 0`); otherwise reset L-BFGS history to steepest ascent.
        let mut g_dot_d = dot(&g, &dir);
        if !g_dot_d.is_finite() || g_dot_d <= 0.0 {
            s_hist.clear();
            y_hist.clear();
            rho_hist.clear();
            let sc = (fallback_step / g_norm.max(1e-30)).min(longest / g_norm.max(1e-30));
            for j in 0..d {
                dir[j] = sc * g[j];
            }
            g_dot_d = dot(&g, &dir);
        }

        let d_norm = dot(&dir, &dir).sqrt();
        if d_norm > longest {
            let sc = longest / d_norm;
            for v in &mut dir {
                *v *= sc;
            }
            g_dot_d *= sc;
        }

        // Armijo backtracking line search (at most 5 halvings).
        let mut step = 1.0_f64;
        let mut accepted = false;
        let used_fallback = s_hist.is_empty();
        for bt in 0..5 {
            if evals >= limits.evals {
                break;
            }
            for j in 0..d {
                x_try[j] = x[j] + step * dir[j];
            }
            let lp_try = target.log_density_grad(&x_try, &mut g_try);
            evals += 1;
            if lp_try.is_finite()
                && g_try.iter().all(|v| v.is_finite())
                && lp_try >= lp + 1e-4 * step * g_dot_d
            {
                let mut s_vec = vec![0.0_f64; d];
                let mut y_vec = vec![0.0_f64; d];
                for j in 0..d {
                    s_vec[j] = x_try[j] - x[j];
                    y_vec[j] = g[j] - g_try[j]; // -Δgrad_lp = Δgrad(-lp)
                }
                let s_len = dot(&s_vec, &s_vec).sqrt();
                longest = max_step.max(STEP_GROWTH * s_len);
                let sy = dot(&s_vec, &y_vec);
                let secant = path.is_some().then(|| (s_vec.clone(), y_vec.clone()));
                if sy
                    > 1e-12
                        * (dot(&s_vec, &s_vec) * dot(&y_vec, &y_vec))
                            .sqrt()
                            .max(1e-12)
                {
                    secants.push((s_vec.clone(), y_vec.clone()));
                    if s_hist.len() == M {
                        s_hist.remove(0);
                        y_hist.remove(0);
                        rho_hist.remove(0);
                    }
                    s_hist.push(s_vec);
                    y_hist.push(y_vec);
                    rho_hist.push(sy.recip());
                } else if used_fallback {
                    // Curvature is still non-convex / flat: expand step aggressively on clean
                    // first-try Armijo accepts, shrink if backtracking was needed.
                    if bt == 0 {
                        fallback_step = (s_len * 2.0).max(fallback_step).min(longest);
                    } else {
                        fallback_step = s_len.max(1e-6);
                    }
                }
                x.copy_from_slice(&x_try);
                g.copy_from_slice(&g_try);
                lp = lp_try;
                let try_g_norm = dot(&g_try, &g_try).sqrt();
                let try_funnel_spike =
                    try_g_norm > 1e4 * (d as f64).sqrt() && try_g_norm > 10.0 * initial_g_norm;
                if !try_funnel_spike && lp > best_lp {
                    best_lp = lp;
                    best_x.copy_from_slice(&x);
                    best_g.copy_from_slice(&g);
                }
                if let Some(p) = &mut path {
                    p.push(PathPoint {
                        x: x.clone(),
                        lp,
                        secant,
                    });
                }
                accepted = true;
                break;
            }
            step *= 0.35;
        }
        if !accepted {
            break;
        }
    }

    let diag_scale = secant_scale(secants.iter(), d);
    // Stationarity in units of the local scale (the diagonal Newton decrement), so that it
    // means the same thing for a coefficient with sd `1e-3` as for one with sd `1`.
    let decrement_sq: f64 = best_g
        .iter()
        .zip(&diag_scale)
        .map(|(g, s)| (g * s) * (g * s))
        .sum();
    let converged = decrement_sq < 0.05 * 0.05 * (d as f64);

    RawScoutEndpoint {
        mode: best_x,
        diag_scale,
        mode_lp: best_lp,
        evals,
        valid: best_lp.is_finite(),
        converged,
        elbo: None,
    }
}

/// `target` in the units of a basin: `x = mode + diag_scale * z`.
pub(super) struct BasinUnits<'a, T: ?Sized> {
    pub(super) target: &'a T,
    pub(super) basin: &'a DiscoveredBasin,
}

impl<T: Target + ?Sized> BasinUnits<'_, T> {
    pub(super) fn point(&self, z: &[f64]) -> Vec<f64> {
        let units = self.basin.mode.iter().zip(&self.basin.diag_scale);
        units.zip(z).map(|((m, s), z)| m + s * z).collect()
    }
}

impl<T: Target + ?Sized> Target for BasinUnits<'_, T> {
    fn dim(&self) -> usize {
        self.basin.mode.len()
    }

    fn log_density(&self, z: &[f64]) -> f64 {
        self.target.log_density(&self.point(z))
    }

    fn log_density_grad(&self, z: &[f64], grad: &mut [f64]) -> f64 {
        let lp = self.target.log_density_grad(&self.point(z), grad);
        for (g, s) in grad.iter_mut().zip(&self.basin.diag_scale) {
            *g *= s;
        }
        lp
    }
}

/// Whether the ascent that led to `basin` reaches a mode if it goes on.
///
/// A scout start ends without one for two reasons. Its evaluations ran out, as they do if the
/// scales differ by orders of magnitude or the tails are heavy, or there is no mode in reach: the
/// density grows without bound into a neck. In the units of the basin the scales are alike, so
/// the first kind converges soon and the second still does not.
#[allow(clippy::cast_precision_loss)]
pub(super) fn reaches_a_mode<T: Target + ?Sized>(target: &T, basin: &DiscoveredBasin) -> bool {
    const LIMITS: AscentLimits = AscentLimits {
        iters: 400,
        evals: 400,
    };
    let d = basin.mode.len();
    let max_step = 4.0 * (d as f64).sqrt();
    ascend(
        &BasinUnits { target, basin },
        vec![0.0; d],
        LIMITS,
        max_step,
    )
    .converged
}

/// Target shifted to `origin` and scaled by per-coordinate positive `scale`:
/// `x = origin + scale * z`.
struct ScaledOrigin<'a, T: ?Sized> {
    target: &'a T,
    origin: &'a [f64],
    scale: &'a [f64],
}

impl<T: Target + ?Sized> ScaledOrigin<'_, T> {
    fn point(&self, z: &[f64]) -> Vec<f64> {
        self.origin
            .iter()
            .zip(self.scale)
            .zip(z)
            .map(|((&o, &s), &zi)| o + s * zi)
            .collect()
    }
}

impl<T: Target + ?Sized> Target for ScaledOrigin<'_, T> {
    fn dim(&self) -> usize {
        self.origin.len()
    }

    fn log_density(&self, z: &[f64]) -> f64 {
        self.target.log_density(&self.point(z))
    }

    fn log_density_grad(&self, z: &[f64], grad: &mut [f64]) -> f64 {
        let lp = self.target.log_density_grad(&self.point(z), grad);
        for (g, &s) in grad.iter_mut().zip(self.scale) {
            *g *= s;
        }
        lp
    }
}

/// Check that three interior points (`t in {0.5, 0.25, 0.75}`) along the straight chord
/// `a -> b` stay finite and within [`MERGE_BARRIER_NATS`] of `min(lp_a, lp_b)`.
fn chord_barrier_free<T: Target + ?Sized>(
    target: &T,
    a: &[f64],
    lp_a: f64,
    b: &[f64],
    lp_b: f64,
    mid: &mut [f64],
) -> bool {
    let floor = lp_a.min(lp_b) - MERGE_BARRIER_NATS;
    for &t in &[0.5_f64, 0.25, 0.75] {
        for j in 0..a.len() {
            mid[j] = a[j] + t * (b[j] - a[j]);
        }
        let lp = target.log_density(mid);
        if !lp.is_finite() || lp < floor {
            return false;
        }
    }
    true
}

/// Finite-chord heuristic check for whether an **unconverged** scout stall `candidate`
/// ascends into converged `anchor` without crossing a sampled barrier `> MERGE_BARRIER_NATS`.
///
/// Never merges already-converged scout basins (`candidate.converged` returns `false`
/// immediately). For an unconverged stall, runs a capped monotone uphill L-BFGS ascent from
/// `candidate.mode` in `anchor.diag_scale` units (avoiding both collapsed candidate neck scales
/// and inflated tail scales that ill-condition convergence around `anchor.mode`), fails closed
/// if the ascent does not converge cleanly before exhausting its iteration/evaluation budget,
/// and verifies finite-chord barrier freedom (`t in {0.5, 0.25, 0.75}`) along **every accepted
/// L-BFGS step chord** `(x_{k-1} -> x_k)` as well as the final endpoint-to-anchor chord
/// `(end_x -> anchor.mode)`.
///
/// Note: this is finite-point chord verification (not a universal topological proof); a narrow
/// barrier missed by `t in {0.25, 0.5, 0.75}` is possible in principle, though checking every
/// accepted step chord prevents L-BFGS from leaping across an intervening valley into another
/// basin.
#[allow(clippy::cast_precision_loss)]
pub(super) fn ascends_into_basin<T: Target + ?Sized>(
    target: &T,
    candidate: &DiscoveredBasin,
    anchor: &DiscoveredBasin,
) -> bool {
    const LIMITS: AscentLimits = AscentLimits {
        iters: 400,
        evals: 400,
    };
    if candidate.converged || !anchor.converged {
        return false;
    }
    let d = anchor.mode.len();
    if d == 0
        || candidate.mode.len() != d
        || candidate.diag_scale.len() != d
        || anchor.diag_scale.len() != d
        || !candidate.mode_lp.is_finite()
        || !anchor.mode_lp.is_finite()
    {
        return false;
    }
    let scale: Vec<f64> = anchor
        .diag_scale
        .iter()
        .map(|&s| if s.is_finite() && s > 0.0 { s } else { 1.0 })
        .collect();
    let scaled = ScaledOrigin {
        target,
        origin: &candidate.mode,
        scale: &scale,
    };
    let mut g0 = vec![0.0_f64; d];
    let z0 = vec![0.0_f64; d];
    let lp0 = scaled.log_density_grad(&z0, &mut g0);
    if !lp0.is_finite() || !g0.iter().all(|v| v.is_finite()) {
        return false;
    }
    let max_step = 4.0 * (d as f64).sqrt();
    let mut path: Vec<PathPoint> = Vec::with_capacity(32);
    let end = lbfgs_ascend(&scaled, z0, lp0, g0, LIMITS, max_step, 0, Some(&mut path));
    // Fail closed if the ascent did not reach stationarity cleanly before hitting budget,
    // dropped below the starting density, or aborted on a funnel spike before `path.last()`.
    if !end.valid
        || !end.converged
        || !end.mode_lp.is_finite()
        || end.evals + 2 > LIMITS.evals
        || path.len() > LIMITS.iters
        || end.mode_lp < candidate.mode_lp - 1e-6
    {
        return false;
    }
    let Some(last) = path.last() else {
        return false;
    };
    if last
        .x
        .iter()
        .zip(&end.mode)
        .any(|(&a, &b)| (a - b).abs() > 1e-12)
    {
        return false;
    }
    // Verify barrier freedom along EVERY accepted L-BFGS step chord so a large Armijo step
    // cannot leap over an intervening valley into another mode.
    let mut mid = vec![0.0_f64; d];
    for step_pair in path.windows(2) {
        let (prev, next) = (&step_pair[0], &step_pair[1]);
        if !chord_barrier_free(&scaled, &prev.x, prev.lp, &next.x, next.lp, &mut mid) {
            return false;
        }
    }
    let end_x = scaled.point(&end.mode);
    if !end_x.iter().all(|v| v.is_finite()) {
        return false;
    }
    // Always verify the final endpoint-to-anchor chord without a distance shortcut.
    chord_barrier_free(
        target,
        &end_x,
        end.mode_lp,
        &anchor.mode,
        anchor.mode_lp,
        &mut mid,
    )
}

/// Constant-Hessian probe around `anchor` (returns `(is_constant, evals)`).
///
/// Combines three quadratic invariants in `diag_scale`-whitened gradient coordinates:
/// 1. Local directional HVP agreement between `anchor` and `anchor2 = anchor + 0.75 * v`.
/// 2. 3-point skew symmetry `g(x + w) + g(x - w) == 2 * g(x)` (both locally at `±eps_fd * v`
///    with 0 extra evals and at far shells `±3.0 * v`, `±6.0 * v`).
/// 3. Far-shell linear scaling `g(anchor ± s * v) - g(anchor) == ±(s / 0.75) * (g(anchor + 0.75 * v) - g(anchor))`
///    at `s in {3.0, 6.0}`, catching separated modes, funnels, and heavy/skewed tails.
#[allow(clippy::too_many_lines)]
fn probe_constant_hessian<T: Target + ?Sized>(
    target: &T,
    anchor: &[f64],
    diag_scale: &[f64],
    seed: u64,
) -> (bool, usize) {
    let d = target.dim();
    if d == 0 || d > 1024 {
        return (false, 0);
    }
    let mut rng = sampling::stream(seed, PhaseDomain::Pilot, 999, StreamTag::Fit, 1);
    let mut evals = 0_usize;

    let mut g_anchor = vec![0.0_f64; d];
    let lp_anchor = target.log_density_grad(anchor, &mut g_anchor);
    evals += 1;
    if !lp_anchor.is_finite() || !g_anchor.iter().all(|x| x.is_finite()) {
        return (false, evals);
    }

    let whitened_rel_err = |a: &[f64], b: &[f64]| -> Option<f64> {
        let mut diff_sq = 0.0_f64;
        let mut ref_sq = 0.0_f64;
        for j in 0..d {
            let s = diag_scale[j];
            let wa = s * a[j];
            let wb = s * b[j];
            let diff = wa - wb;
            diff_sq += diff * diff;
            ref_sq += wa * wa + wb * wb;
        }
        if !diff_sq.is_finite() || !ref_sq.is_finite() || ref_sq <= 1e-18 {
            return None;
        }
        Some((diff_sq / (0.5 * ref_sq)).sqrt())
    };

    // Pick a second test point displaced by ~0.75 * diag_scale along a random unit vector.
    let mut delta = vec![0.0_f64; d];
    let mut dn_sq = 0.0_f64;
    for j in 0..d {
        let z = rng.normal_f64();
        delta[j] = z;
        dn_sq += z * z;
    }
    let inv_dn = dn_sq.sqrt().max(1e-12).recip();
    let mut anchor2 = vec![0.0_f64; d];
    for j in 0..d {
        anchor2[j] = anchor[j] + 0.75 * diag_scale[j] * delta[j] * inv_dn;
    }

    let mut g_p = vec![0.0_f64; d];
    let mut g_m = vec![0.0_f64; d];
    let mut x_p = vec![0.0_f64; d];
    let mut x_m = vec![0.0_f64; d];
    let mut hv1 = vec![0.0_f64; d];
    let mut hv2 = vec![0.0_f64; d];
    let mut d_base = vec![0.0_f64; d];
    let mut d_pos = vec![0.0_f64; d];
    let mut d_neg = vec![0.0_f64; d];
    let mut expected = vec![0.0_f64; d];
    let mut v = vec![0.0_f64; d];

    // 4 random directions: local HVPs + local 3-point skew symmetry + far-shell linearity/skew.
    let eps_fd = 1e-4;
    let rel_tol = 5e-4;
    let base_shell = 0.75_f64;
    for _dir in 0..4 {
        let mut vn_sq = 0.0_f64;
        for j in 0..d {
            let z = rng.normal_f64();
            v[j] = z;
            vn_sq += z * z;
        }
        let inv_vn = vn_sq.sqrt().max(1e-12).recip();
        for j in 0..d {
            v[j] *= inv_vn * diag_scale[j];
        }

        // HVP at anchor + local 3-point skew symmetry check (0 extra evals).
        for j in 0..d {
            x_p[j] = anchor[j] + eps_fd * v[j];
            x_m[j] = anchor[j] - eps_fd * v[j];
        }
        let lp1 = target.log_density_grad(&x_p, &mut g_p);
        let lm1 = target.log_density_grad(&x_m, &mut g_m);
        evals += 2;
        if !lp1.is_finite()
            || !lm1.is_finite()
            || !g_p.iter().all(|x| x.is_finite())
            || !g_m.iter().all(|x| x.is_finite())
        {
            return (false, evals);
        }
        let mut skew_sq = 0.0_f64;
        let mut lin_sq = 0.0_f64;
        for j in 0..d {
            let s = diag_scale[j];
            let sk = s * (g_p[j] + g_m[j] - 2.0 * g_anchor[j]);
            let ln = s * 0.5 * (g_p[j] - g_m[j]);
            skew_sq += sk * sk;
            lin_sq += ln * ln;
            hv1[j] = (g_p[j] - g_m[j]) / (2.0 * eps_fd);
        }
        if !skew_sq.is_finite() || !lin_sq.is_finite() || lin_sq <= 1e-24 {
            return (false, evals);
        }
        if (skew_sq / lin_sq).sqrt() > rel_tol {
            return (false, evals);
        }

        // HVP at anchor2
        for j in 0..d {
            x_p[j] = anchor2[j] + eps_fd * v[j];
            x_m[j] = anchor2[j] - eps_fd * v[j];
        }
        let lp2 = target.log_density_grad(&x_p, &mut g_p);
        let lm2 = target.log_density_grad(&x_m, &mut g_m);
        evals += 2;
        if !lp2.is_finite()
            || !lm2.is_finite()
            || !g_p.iter().all(|x| x.is_finite())
            || !g_m.iter().all(|x| x.is_finite())
        {
            return (false, evals);
        }
        for j in 0..d {
            hv2[j] = (g_p[j] - g_m[j]) / (2.0 * eps_fd);
        }
        let Some(rel_hv) = whitened_rel_err(&hv1, &hv2) else {
            return (false, evals);
        };
        if rel_hv > rel_tol {
            return (false, evals);
        }

        // Base macroscopic step at `0.75 * v`: verify agreement with local HVP.
        for j in 0..d {
            x_p[j] = anchor[j] + base_shell * v[j];
        }
        let lp_base = target.log_density_grad(&x_p, &mut g_p);
        evals += 1;
        if !lp_base.is_finite() || !g_p.iter().all(|x| x.is_finite()) {
            return (false, evals);
        }
        for j in 0..d {
            d_base[j] = g_p[j] - g_anchor[j];
            expected[j] = base_shell * hv1[j];
        }
        let Some(rel_base) = whitened_rel_err(&d_base, &expected) else {
            return (false, evals);
        };
        if rel_base > rel_tol {
            return (false, evals);
        }

        // Far-shell quadratic agreement & 3-point skew symmetry at dimension-scaled shells
        // spanning both the typical set (`>= sqrt(d)`, `>= 2 * sqrt(d)`) and far-outer shells
        // (`>= 4.5 * sqrt(d)`, `>= 8 * sqrt(d)`), catching narrow-central-mode + broad-background
        // Gaussian scale mixtures whose crossover radius `sqrt(2 d ln(sigma_broad / sigma_narrow))`
        // exceeds `6.0` local SDs at `d = 4..8`.
        let r_typ = (d as f64).sqrt();
        for shell in [
            3.0_f64.max(r_typ),
            6.0_f64.max(2.0 * r_typ),
            12.0_f64.max(4.5 * r_typ),
            24.0_f64.max(8.0 * r_typ),
        ] {
            for j in 0..d {
                x_p[j] = anchor[j] + shell * v[j];
                x_m[j] = anchor[j] - shell * v[j];
            }
            let lpp = target.log_density_grad(&x_p, &mut g_p);
            let lpm = target.log_density_grad(&x_m, &mut g_m);
            evals += 2;
            if !lpp.is_finite()
                || !lpm.is_finite()
                || !g_p.iter().all(|x| x.is_finite())
                || !g_m.iter().all(|x| x.is_finite())
            {
                return (false, evals);
            }
            let ratio = shell / base_shell;
            let mut far_skew_sq = 0.0_f64;
            let mut far_ref_sq = 0.0_f64;
            for j in 0..d {
                d_pos[j] = g_p[j] - g_anchor[j];
                d_neg[j] = g_m[j] - g_anchor[j];
                expected[j] = ratio * d_base[j];
                let s = diag_scale[j];
                let wp = s * d_pos[j];
                let wm = s * d_neg[j];
                let sk = wp + wm;
                far_skew_sq += sk * sk;
                far_ref_sq += wp * wp + wm * wm;
            }
            if !far_skew_sq.is_finite() || !far_ref_sq.is_finite() || far_ref_sq <= 1e-18 {
                return (false, evals);
            }
            if (far_skew_sq / (0.5 * far_ref_sq)).sqrt() > rel_tol {
                return (false, evals);
            }
            let Some(rel_pos) = whitened_rel_err(&d_pos, &expected) else {
                return (false, evals);
            };
            if rel_pos > rel_tol {
                return (false, evals);
            }
            for j in 0..d {
                expected[j] = -ratio * d_base[j];
            }
            let Some(rel_neg) = whitened_rel_err(&d_neg, &expected) else {
                return (false, evals);
            };
            if rel_neg > rel_tol {
                return (false, evals);
            }
        }
    }
    (true, evals)
}

/// Laplace approximation of the log mass around a mode, `lp + (d/2) ln 2pi - ln det(-H) / 2`,
/// the local inverse-Hessian lower Cholesky factor `L` (when `d <= 32`), and the evaluations spent.
/// Returns `(None, None, evals)` if the curvature is not positive definite or an evaluation leaves
/// the finite support.
///
/// Unlike the ELBO of a diagonal Gaussian this has no Monte Carlo noise and does not depend on
/// how correlated the basin is. The Hessian comes from gradient differences half a `scale`
/// away on either side, so it describes the bulk and not just a cusp at the mode.
#[allow(clippy::cast_precision_loss)]
pub(super) fn laplace_log_mass<T: Target + ?Sized>(
    target: &T,
    mode: &[f64],
    scale: &[f64],
    mode_lp: f64,
) -> (Option<f64>, Option<Vec<f64>>, usize) {
    const H: f64 = 0.5;
    let d = mode.len();
    let mut x = mode.to_vec();
    let mut up = vec![0.0_f64; d];
    let mut down = vec![0.0_f64; d];
    let mut curvature = vec![0.0_f64; d * d];
    for i in 0..d {
        x[i] = mode[i] + H * scale[i];
        let lp_up = target.log_density_grad(&x, &mut up);
        x[i] = mode[i] - H * scale[i];
        let lp_dn = target.log_density_grad(&x, &mut down);
        x[i] = mode[i];
        if !lp_up.is_finite()
            || !lp_dn.is_finite()
            || !up.iter().all(|v| v.is_finite())
            || !down.iter().all(|v| v.is_finite())
        {
            return (None, None, (i + 1) * 2);
        }
        for j in 0..d {
            let c = (down[j] - up[j]) * scale[j] / (4.0 * H);
            curvature[i * d + j] += c;
            curvature[j * d + i] += c;
        }
    }
    let evals = 2 * d;
    if !curvature.iter().all(|c| c.is_finite())
        || numenomics_ir::linalg::cholesky_f64(&mut curvature, d).is_err()
    {
        return (None, None, evals);
    }
    let half_log_det: f64 = (0..d)
        .map(|i| curvature[i * d + i].ln() - scale[i].ln())
        .sum();
    let log_mass = mode_lp + 0.5 * d as f64 * (2.0 * std::f64::consts::PI).ln() - half_log_det;
    if !log_mass.is_finite() {
        return (None, None, evals);
    }
    let local_chol = if d <= 96 {
        // `curvature` now holds L_c where D_s (-H) D_s = L_c L_c^T.
        // Thus (-H)^{-1} = D_s L_c^{-T} L_c^{-1} D_s.
        let mut cov = linalg::chol_inverse(&curvature, d);
        for i in 0..d {
            for j in 0..d {
                cov[i * d + j] *= scale[i] * scale[j];
            }
        }
        if cov.iter().all(|v| v.is_finite())
            && numenomics_ir::linalg::cholesky_f64(&mut cov, d).is_ok()
        {
            Some(cov)
        } else {
            None
        }
    } else {
        None
    };
    (Some(log_mass), local_chol, evals)
}

/// Estimate entropy-adjusted Laplace ELBO at one basin via `k_probes` common-random-number probes
/// around `mode` with diagonal scale `diag_scale` (choosing best global scale factor in `{0.35, 1.0}`).
#[allow(clippy::cast_precision_loss)]
fn estimate_basin_elbo<T: Target + ?Sized>(
    target: &T,
    mode: &[f64],
    diag_scale: &[f64],
    mode_lp: f64,
    k_probes: usize,
    rng: &mut Substream,
) -> (f64, Vec<f64>, usize) {
    let k_n = k_probes.max(8);
    let d = mode.len();
    let d_f = d as f64;
    let half_log_2pi_plus_1 = 0.5 * ((2.0 * std::f64::consts::PI).ln() + 1.0);

    // Pre-draw standard normal directions (common random numbers across scale factors).
    let mut zs = vec![0.0_f64; k_n * d];
    for v in &mut zs {
        *v = rng.normal_f64();
    }

    let mut best_elbo = f64::NEG_INFINITY;
    let mut best_scale_mult = 1.0_f64;
    let mut evals = 0_usize;
    let mut x = vec![0.0_f64; d];

    // Check scale multipliers 1.0 and 0.35 (in case L-BFGS secant scale slightly overshot).
    for &mult in &[1.0_f64, 0.35_f64] {
        let mut sum_lp = 0.0_f64;
        let mut valid_k = 0_usize;
        for k in 0..k_n {
            let z = &zs[k * d..(k + 1) * d];
            for j in 0..d {
                x[j] = mode[j] + mult * diag_scale[j] * z[j];
            }
            let lp = target.log_density(&x);
            evals += 1;
            if lp.is_finite() {
                sum_lp += lp;
                valid_k += 1;
            }
        }
        if valid_k >= k_n / 2 {
            let mean_lp = sum_lp / (valid_k as f64);
            let sum_log_s: f64 = diag_scale.iter().map(|&s| (mult * s).ln()).sum();
            let elbo = mean_lp + sum_log_s + d_f * half_log_2pi_plus_1;
            if elbo.is_finite() && elbo > best_elbo {
                best_elbo = elbo;
                best_scale_mult = mult;
            }
        }
    }

    // Fallback to analytic Laplace approximation at mode if all probes landed outside support.
    if !best_elbo.is_finite() {
        let sum_log_s: f64 = diag_scale.iter().map(|&s| s.ln()).sum();
        best_elbo = mode_lp + sum_log_s + 0.5 * d_f * (2.0 * std::f64::consts::PI).ln();
        best_scale_mult = 1.0;
    }

    let refined_scale: Vec<f64> = diag_scale.iter().map(|&s| s * best_scale_mult).collect();
    (best_elbo, refined_scale, evals)
}

/// Euclidean distance after dividing each coordinate by the larger of the two scales. Not
/// averaged over `d`, which would hide modes that separate along a few directions.
fn scaled_l2(xa: &[f64], sa: &[f64], xb: &[f64], sb: &[f64]) -> f64 {
    (0..xa.len())
        .map(|j| ((xa[j] - xb[j]) / sa[j].max(sb[j])).powi(2))
        .sum::<f64>()
        .sqrt()
}

fn scaled_distance(a: &RawScoutEndpoint, b: &RawScoutEndpoint) -> f64 {
    scaled_l2(&a.mode, &a.diag_scale, &b.mode, &b.diag_scale)
}

fn basin_distance(a: &DiscoveredBasin, b: &DiscoveredBasin) -> f64 {
    scaled_l2(&a.mode, &a.diag_scale, &b.mode, &b.diag_scale)
}

/// The target restricted to the hyperplane through `origin` orthogonal to the unit vector
/// `normal`, both in coordinates divided by `scale`.
struct OnHyperplane<'a, T: Target + ?Sized> {
    target: &'a T,
    origin: Vec<f64>,
    normal: Vec<f64>,
    scale: Vec<f64>,
}

impl<T: Target + ?Sized> OnHyperplane<'_, T> {
    fn point(&self, y: &[f64]) -> Vec<f64> {
        let along = dot(y, &self.normal);
        (0..y.len())
            .map(|j| self.origin[j] + self.scale[j] * (y[j] - along * self.normal[j]))
            .collect()
    }
}

impl<T: Target + ?Sized> Target for OnHyperplane<'_, T> {
    fn dim(&self) -> usize {
        self.origin.len()
    }

    fn log_density(&self, y: &[f64]) -> f64 {
        self.target.log_density(&self.point(y))
    }

    fn log_density_grad(&self, y: &[f64], grad: &mut [f64]) -> f64 {
        let lp = self.target.log_density_grad(&self.point(y), grad);
        for (g, s) in grad.iter_mut().zip(&self.scale) {
            *g *= s;
        }
        let along = dot(grad, &self.normal);
        for (g, n) in grad.iter_mut().zip(&self.normal) {
            *g -= along * n;
        }
        lp
    }
}

/// Classification returned by the finite-query separating-plane barrier check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BarrierStatus {
    Connected,
    Separated,
    Unknown,
}

/// Barrier in nats between basins `a` and `b`, optional constrained peak location on the
/// separating plane (for promoting a hidden 3rd mode lying between `a` and `b`), and the
/// evaluations spent.
///
/// NOTE: Finite-query hyperplane ascent is a geometric heuristic for detecting low-density
/// valleys between basins — NOT a certified global upper bound on the true barrier height `H`.
/// Every continuous path from `a` to `b` crosses each separating hyperplane, so when the true
/// supremum on the plane is found, `min(lp_a, lp_b) - sup_plane lp` is a lower bound on the drop
/// along any path (`barrier_lower_bound` in `PrincipledFixesV063.lean`). If the chord midpoint
/// lands on a stationary saddle (e.g., an annular ridge), up to 2 short tangential restarts on
/// the separating plane probe around the saddle.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn separating_barrier<T: Target + ?Sized>(
    target: &T,
    a: &DiscoveredBasin,
    b: &DiscoveredBasin,
    cfg: ScoutConfig,
) -> (BarrierStatus, f64, Option<Vec<f64>>, usize) {
    const CHORD_POINTS: usize = 9;
    let d = target.dim();
    let scale: Vec<f64> = (0..d)
        .map(|j| a.diag_scale[j].max(b.diag_scale[j]))
        .collect();
    let mut normal: Vec<f64> = (0..d).map(|j| (b.mode[j] - a.mode[j]) / scale[j]).collect();
    let len = dot(&normal, &normal).sqrt();
    if !(len > 0.0 && len.is_finite()) {
        return (BarrierStatus::Connected, 0.0, None, 0);
    }
    for v in &mut normal {
        *v /= len;
    }
    let top = a.mode_lp.min(b.mode_lp);
    let mut evals = 0;
    let mut lowest = (f64::INFINITY, a.mode.clone());
    let mut chord_pts: Vec<(f64, Vec<f64>)> = Vec::with_capacity(CHORD_POINTS);
    for k in 1..=CHORD_POINTS {
        let t = k as f64 / (CHORD_POINTS + 1) as f64;
        let x: Vec<f64> = (0..d)
            .map(|j| a.mode[j] + t * (b.mode[j] - a.mode[j]))
            .collect();
        let lp = target.log_density(&x);
        evals += 1;
        if lp.is_nan() {
            continue;
        }
        if lp < lowest.0 {
            lowest = (lp, x.clone());
        }
        chord_pts.push((lp, x));
    }
    if !lowest.0.is_finite() {
        return (BarrierStatus::Unknown, f64::INFINITY, None, evals);
    }
    // Track any interior local maximum along the chord (e.g., a 3rd collinear mode
    // sitting between two valleys, as in `student_t_mix_10d`).
    let mut chord_peak: Option<(f64, Vec<f64>)> = None;
    if chord_pts.len() >= 3 {
        for idx in 1..(chord_pts.len() - 1) {
            let cur = chord_pts[idx].0;
            if cur.is_finite()
                && cur > chord_pts[idx - 1].0
                && cur > chord_pts[idx + 1].0
                && cur - lowest.0 > MERGE_BARRIER_NATS
                && chord_peak.as_ref().is_none_or(|(best, _)| cur > *best)
            {
                chord_peak = Some((cur, chord_pts[idx].1.clone()));
            }
        }
    }
    if top - lowest.0 <= MERGE_BARRIER_NATS {
        return (
            BarrierStatus::Connected,
            top - lowest.0,
            Some(chord_peak.map_or(lowest.1, |(_, x)| x)),
            evals,
        );
    }
    let plane = OnHyperplane {
        target,
        origin: lowest.1,
        normal: normal.clone(),
        scale: scale.clone(),
    };
    let max_step = 4.0 * (d as f64).sqrt();
    let mut best_peak_lp = f64::NEG_INFINITY;
    let mut best_peak_x: Option<Vec<f64>> = None;
    let mut any_valid = false;
    let peak = ascend(&plane, vec![0.0_f64; d], cfg.limits(), max_step);
    evals += peak.evals;
    if peak.valid {
        best_peak_lp = peak.mode_lp;
        best_peak_x = Some(plane.point(&peak.mode));
        any_valid = true;
    }

    // Curved / annular ridge probe: if the chord-midpoint ascent still looks separated
    // (e.g., it sat on a stationary saddle at the center of a ring), launch perturbed starts
    // tangentially on the separating hyperplane.
    if d >= 2 && (!any_valid || top - best_peak_lp > MERGE_BARRIER_NATS) {
        let mut rng = sampling::stream(cfg.seed, PhaseDomain::Pilot, 888, StreamTag::Fit, 4);
        let radii = [1.0_f64, 2.5_f64];
        for (idx, &rad) in radii.iter().enumerate() {
            let mut t = vec![0.0_f64; d];
            for v in &mut t {
                *v = rng.normal_f64();
            }
            let along = dot(&t, &normal);
            for (v, &n) in t.iter_mut().zip(&normal) {
                *v -= along * n;
            }
            let t_norm = dot(&t, &t).sqrt();
            if !(t_norm > 1e-12 && t_norm.is_finite()) {
                continue;
            }
            let sign = if idx % 2 == 0 { 1.0 } else { -1.0 };
            let y: Vec<f64> = t.iter().map(|&v| sign * rad * v / t_norm).collect();
            let peak = ascend(&plane, y, cfg.limits().at_most(30, 64), max_step);
            evals += peak.evals;
            if peak.valid && peak.mode_lp > best_peak_lp {
                best_peak_lp = peak.mode_lp;
                best_peak_x = Some(plane.point(&peak.mode));
                any_valid = true;
            }
            if top - best_peak_lp <= MERGE_BARRIER_NATS {
                break;
            }
        }
    }

    if !any_valid {
        let barrier = top - lowest.0;
        return (
            if barrier > MERGE_BARRIER_NATS {
                BarrierStatus::Separated
            } else {
                BarrierStatus::Connected
            },
            barrier,
            Some(plane.origin),
            evals,
        );
    }
    let barrier = top - best_peak_lp;
    let status = if barrier.is_finite() {
        if barrier > MERGE_BARRIER_NATS {
            BarrierStatus::Separated
        } else {
            BarrierStatus::Connected
        }
    } else {
        BarrierStatus::Unknown
    };
    let promote_peak = match (&chord_peak, &best_peak_x) {
        (Some((clp, cx)), Some(_)) if !any_valid || *clp > best_peak_lp => Some(cx.clone()),
        (Some((_, cx)), None) => Some(cx.clone()),
        _ => best_peak_x,
    };
    (status, barrier, promote_peak, evals)
}

/// Orthonormalize `vecs` in place via modified Gram-Schmidt, dropping near-dependent vectors.
fn orthonormalize(vecs: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for mut v in vecs {
        for q in &basis {
            let p = dot(&v, q);
            for (vi, &qi) in v.iter_mut().zip(q) {
                *vi -= p * qi;
            }
        }
        let n = dot(&v, &v).sqrt();
        if n > 1e-8 && n.is_finite() {
            let inv = n.recip();
            for vi in &mut v {
                *vi *= inv;
            }
            basis.push(v);
        }
    }
    basis
}

/// Leading right singular vector `v` and singular value `sigma_1` of row matrix `rows`
/// via deterministic power iteration on `M^T (M v)`.
fn leading_right_singular_vector(rows: &[Vec<f64>], d: usize) -> Option<(Vec<f64>, f64)> {
    if rows.is_empty() || d == 0 {
        return None;
    }
    let mut best_row = &rows[0];
    let mut best_norm_sq = dot(best_row, best_row);
    for r in &rows[1..] {
        let ns = dot(r, r);
        if ns > best_norm_sq {
            best_norm_sq = ns;
            best_row = r;
        }
    }
    if !(best_norm_sq > 1e-16 && best_norm_sq.is_finite()) {
        return None;
    }
    let inv = best_norm_sq.sqrt().recip();
    let mut v: Vec<f64> = best_row.iter().map(|&x| x * inv).collect();
    let mut next = vec![0.0_f64; d];
    let mut sigma = 0.0_f64;
    for _ in 0..20 {
        next.fill(0.0);
        let mut norm_mv_sq = 0.0_f64;
        for r in rows {
            let c = dot(r, &v);
            norm_mv_sq += c * c;
            for (nj, &rj) in next.iter_mut().zip(r) {
                *nj += c * rj;
            }
        }
        let n = dot(&next, &next).sqrt();
        if !(n > 1e-16 && n.is_finite()) {
            return None;
        }
        sigma = norm_mv_sq.sqrt();
        let inv_n = n.recip();
        for (vj, &nj) in v.iter_mut().zip(&next) {
            *vj = nj * inv_n;
        }
    }
    Some((v, sigma))
}

/// Transverse-score mode discovery around `anchor` using its whitened local frame `L`
/// (reusing the Cholesky factor saved by `laplace_log_mass` when available, else diagonal
/// `diag_scale`).
///
/// - When only one mode is known so far (`all_modes.len() < 2`), probes 2 random orthogonal
///   frames and their antipodes around `anchor_mode` at scaled radii (`∝ sqrt(d)`), removes
///   the radial component, takes the leading right singular vector of the transverse scores,
///   and launches `±` ascents.
/// - Once `>= 2` distinct modes are known, switches to an affine-invariant search centered at
///   the **centroid** of known modes and scaled to the measured inter-mode whitened separation
///   `d_inter` (which automatically adapts to heavy-tail Laplace curvature shrinkage and
///   arbitrary affine salting):
///   1. Checks the residual centroid gradient orthogonal to `known_basis` (1 eval; points
///      directly at an orthogonal 3rd mode).
///   2. Probes an orthonormal frame strictly inside `known_basis^\perp` at radius
///      `0.85 * d_inter` with antipodes `±`, catching both direct basin hits (outward radial
///      score reversal, density exceeding centroid, or strong antipodal asymmetry) and
///      transverse-score SVD directions, launching ascents at `launch_rad = max(4.0, 0.85 * d_inter)`.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn transverse_score_discovery<T: Target + ?Sized>(
    target: &T,
    anchor_mode: &[f64],
    anchor_scale: &[f64],
    anchor_chol: Option<&[f64]>,
    known_modes: &[Vec<f64>],
    cfg: ScoutConfig,
    max_evals_budget: usize,
) -> (Vec<RawScoutEndpoint>, usize) {
    let d = target.dim();
    if d < 2 || max_evals_budget < 16 {
        return (Vec::new(), 0);
    }
    let mut rng = sampling::stream(cfg.seed, PhaseDomain::Pilot, 555, StreamTag::Fit, 5);
    let mut found: Vec<RawScoutEndpoint> = Vec::new();
    let mut all_modes: Vec<Vec<f64>> = known_modes.to_vec();
    let mut evals_used = 0_usize;
    let k_per_frame = d.clamp(2, 4);
    let frame_radii = [
        (2.0 * (d as f64).sqrt()).min(12.0),
        (3.8 * (d as f64).sqrt()).min(20.0),
    ];
    let apply_l = |u: &[f64]| -> Vec<f64> {
        if let Some(l) = anchor_chol {
            linalg::mul_lower(l, d, u)
        } else {
            u.iter().zip(anchor_scale).map(|(ui, s)| ui * s).collect()
        }
    };
    let apply_lt = |g: &[f64]| -> Vec<f64> {
        if let Some(l) = anchor_chol {
            linalg::mul_lower_t(l, d, g)
        } else {
            g.iter().zip(anchor_scale).map(|(gi, s)| gi * s).collect()
        }
    };
    let solve_l = |dx: &[f64]| -> Vec<f64> {
        if let Some(l) = anchor_chol {
            let mut u = dx.to_vec();
            linalg::solve_lower(l, d, &mut u);
            u
        } else {
            dx.iter()
                .zip(anchor_scale)
                .map(|(di, s)| di / s.max(1e-12))
                .collect()
        }
    };
    let mut g_buf = vec![0.0_f64; d];
    let limits = cfg.limits().at_most(35, 72);
    let max_step = 4.0 * dot(anchor_scale, anchor_scale).sqrt();

    let launch_from = |start_x: Vec<f64>,
                       lp_start: f64,
                       g_start: Vec<f64>,
                       all_modes: &mut Vec<Vec<f64>>,
                       found: &mut Vec<RawScoutEndpoint>,
                       evals_used: &mut usize|
     -> bool {
        let ep = lbfgs_ascend(
            target, start_x, lp_start, g_start, limits, max_step, 0, None,
        );
        *evals_used += ep.evals;
        if ep.valid && ep.converged {
            let is_new = all_modes
                .iter()
                .all(|m| scaled_l2(m, anchor_scale, &ep.mode, &ep.diag_scale) >= 1.5);
            if is_new {
                all_modes.push(ep.mode.clone());
                found.push(ep);
                return true;
            }
        }
        false
    };

    let launch_ray_pair = |center: &[f64],
                           unit_u: &[f64],
                           launch_rad: f64,
                           all_modes: &mut Vec<Vec<f64>>,
                           found: &mut Vec<RawScoutEndpoint>,
                           evals_used: &mut usize|
     -> bool {
        let dir_x = apply_l(unit_u);
        let mut added = false;
        for sign in [1.0_f64, -1.0_f64] {
            if *evals_used + 8 > max_evals_budget {
                break;
            }
            let start_x: Vec<f64> = center
                .iter()
                .zip(&dir_x)
                .map(|(c, dxi)| c + sign * launch_rad * dxi)
                .collect();
            let mut g_start = vec![0.0_f64; d];
            let lp_start = target.log_density_grad(&start_x, &mut g_start);
            *evals_used += 1;
            if !lp_start.is_finite() || !g_start.iter().all(|v| v.is_finite()) {
                continue;
            }
            if launch_from(start_x, lp_start, g_start, all_modes, found, evals_used) {
                added = true;
            }
        }
        added
    };

    for _round in 0..3 {
        // Centroid of currently discovered modes in x-space.
        let mut centroid = vec![0.0_f64; d];
        if all_modes.is_empty() {
            centroid.copy_from_slice(anchor_mode);
        } else {
            let inv_m = (all_modes.len() as f64).recip();
            for m in &all_modes {
                for (c, &mj) in centroid.iter_mut().zip(m) {
                    *c += mj * inv_m;
                }
            }
        }

        // Orthonormal basis of whitened displacements of already-discovered modes.
        let basis_origin = if all_modes.len() >= 2 {
            centroid.as_slice()
        } else {
            anchor_mode
        };
        let disp: Vec<Vec<f64>> = all_modes
            .iter()
            .filter_map(|m| {
                let dx: Vec<f64> = m.iter().zip(basis_origin).map(|(a, b)| a - b).collect();
                let u = solve_l(&dx);
                let n = dot(&u, &u).sqrt();
                (n > 0.5 && n.is_finite()).then_some(u)
            })
            .collect();
        let known_basis = orthonormalize(disp);

        if all_modes.len() >= 2 {
            // Measure inter-mode separation in L-whitened coordinates so both probe and launch
            // radii scale faithfully under heavy-tail Laplace shrinkage and affine salting.
            let mut d_inter = 0.0_f64;
            for i in 0..all_modes.len() {
                for j in (i + 1)..all_modes.len() {
                    let dx: Vec<f64> = all_modes[i]
                        .iter()
                        .zip(&all_modes[j])
                        .map(|(a, b)| a - b)
                        .collect();
                    let u = solve_l(&dx);
                    let n = dot(&u, &u).sqrt();
                    if n.is_finite() && n > d_inter {
                        d_inter = n;
                    }
                }
            }
            let d_inter = d_inter.clamp(4.0, 1e4);
            let launch_rad = (0.85 * d_inter).max(4.0);
            let comp_dim = d.saturating_sub(known_basis.len());
            if comp_dim == 0 {
                break;
            }

            // 1. Centroid residual gradient probe (1 eval): in the inter-mode valley, known
            //    modes are symmetrically attenuated and their span lies in `known_basis`, so
            //    any residual gradient orthogonal to `known_basis` points toward a missing mode.
            let mut lp_c = f64::NEG_INFINITY;
            if evals_used < max_evals_budget {
                let lp = target.log_density_grad(&centroid, &mut g_buf);
                evals_used += 1;
                if lp.is_finite() && g_buf.iter().all(|v| v.is_finite()) {
                    lp_c = lp;
                    let s_c = apply_lt(&g_buf);
                    let s_c_norm = dot(&s_c, &s_c).sqrt();
                    let mut s_perp = s_c;
                    for qb in &known_basis {
                        let p = dot(&s_perp, qb);
                        for (sj, &qbj) in s_perp.iter_mut().zip(qb) {
                            *sj -= p * qbj;
                        }
                    }
                    let s_perp_norm = dot(&s_perp, &s_perp).sqrt();
                    if s_perp_norm.is_finite()
                        && s_perp_norm > 0.02
                        && (s_c_norm <= 1e-12 || s_perp_norm / s_c_norm > 0.10)
                    {
                        let unit_u: Vec<f64> = s_perp.iter().map(|&v| v / s_perp_norm).collect();
                        if launch_ray_pair(
                            &centroid,
                            &unit_u,
                            launch_rad,
                            &mut all_modes,
                            &mut found,
                            &mut evals_used,
                        ) {
                            continue;
                        }
                    }
                }
            }

            // 2. Orthogonal-complement sphere probe around `centroid` at `0.85 * d_inter`.
            //    Every probe vector `q` lies strictly in `known_basis^\perp`, staying on the
            //    midplane equidistant from known modes where any undiscovered off-subspace mode
            //    breaks antipodal symmetry, reverses the radial score, or produces a strong
            //    transverse gradient.
            let k_ortho = comp_dim.min(10);
            if evals_used + 2 * k_ortho > max_evals_budget {
                break;
            }
            let mut raw_ortho: Vec<Vec<f64>> = Vec::with_capacity(k_ortho + 2);
            for _ in 0..(k_ortho + 2) {
                let mut v: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
                for qb in &known_basis {
                    let p = dot(&v, qb);
                    for (vj, &qbj) in v.iter_mut().zip(qb) {
                        *vj -= p * qbj;
                    }
                }
                raw_ortho.push(v);
            }
            let mut frame = orthonormalize(raw_ortho);
            frame.truncate(k_ortho);
            if frame.is_empty() {
                break;
            }

            let r_probe = (0.85 * d_inter).max(3.0);
            let mut rows: Vec<Vec<f64>> = Vec::new();
            let mut radial_sum = 0.0_f64;
            let mut radial_cnt = 0_usize;
            let mut best_direct: Option<(f64, Vec<f64>, Vec<f64>)> = None;

            for q in &frame {
                if evals_used + 2 > max_evals_budget {
                    break;
                }
                let u_pos: Vec<f64> = q.iter().map(|&qi| r_probe * qi).collect();
                let dx = apply_l(&u_pos);
                let x_pos: Vec<f64> = centroid.iter().zip(&dx).map(|(c, dxi)| c + dxi).collect();
                let x_neg: Vec<f64> = centroid.iter().zip(&dx).map(|(c, dxi)| c - dxi).collect();
                let mut g_pos = vec![0.0_f64; d];
                let mut g_neg = vec![0.0_f64; d];
                let lp_pos = target.log_density_grad(&x_pos, &mut g_pos);
                let lp_neg = target.log_density_grad(&x_neg, &mut g_neg);
                evals_used += 2;

                let pos_ok = lp_pos.is_finite() && g_pos.iter().all(|v| v.is_finite());
                let neg_ok = lp_neg.is_finite() && g_neg.iter().all(|v| v.is_finite());

                let uu = dot(&u_pos, &u_pos);
                if uu <= 1e-18 || !uu.is_finite() {
                    continue;
                }
                let uu_sqrt = uu.sqrt();

                let mut process_side =
                    |x: Vec<f64>, lp: f64, g: Vec<f64>, sign: f64, lp_opp: f64, opp_ok: bool| {
                        let mut s = apply_lt(&g);
                        let radial_dot = sign * dot(&s, &u_pos);
                        let radial = radial_dot / uu;
                        radial_sum += (radial * uu_sqrt).abs();
                        radial_cnt += 1;

                        let direct_hit = radial_dot > 0.0
                            || (lp_c.is_finite() && lp > lp_c + 0.5)
                            || (opp_ok && (lp - lp_opp) > 2.0);
                        if direct_hit && best_direct.as_ref().is_none_or(|(blp, _, _)| lp > *blp) {
                            best_direct = Some((lp, x, g));
                        }

                        for (sj, &uj) in s.iter_mut().zip(&u_pos) {
                            *sj -= radial * (sign * uj);
                        }
                        for qb in &known_basis {
                            let p = dot(&s, qb);
                            for (sj, &qbj) in s.iter_mut().zip(qb) {
                                *sj -= p * qbj;
                            }
                        }
                        if s.iter().all(|v| v.is_finite()) {
                            rows.push(s);
                        }
                    };

                if pos_ok {
                    process_side(x_pos, lp_pos, g_pos, 1.0, lp_neg, neg_ok);
                }
                if neg_ok {
                    process_side(x_neg, lp_neg, g_neg, -1.0, lp_pos, pos_ok);
                }
            }

            let mut added_this_round = false;
            if let Some((lp_best, x_best, g_best)) = best_direct
                && evals_used + 8 <= max_evals_budget
            {
                added_this_round = launch_from(
                    x_best,
                    lp_best,
                    g_best,
                    &mut all_modes,
                    &mut found,
                    &mut evals_used,
                );
            }
            if added_this_round {
                continue;
            }

            let Some((v1, sigma1)) = leading_right_singular_vector(&rows, d) else {
                break;
            };
            let avg_radial = (radial_sum / radial_cnt.max(1) as f64).max(1e-12);
            if sigma1 < 1e-2 || sigma1 / avg_radial < 0.02 {
                break;
            }
            if !launch_ray_pair(
                &centroid,
                &v1,
                launch_rad,
                &mut all_modes,
                &mut found,
                &mut evals_used,
            ) {
                break;
            }
            continue;
        }

        // Unimodal-so-far (`all_modes.len() < 2`): anchor-centered 2-radius transverse score scan.
        // At shell 1 (`rad1`), measure the mean whitened radial curvature `mean(-dot(s, u) / ||u||^2)`:
        // for a Gaussian it is ~1.0 (`tail_boost = 1.0`), whereas for heavy-tailed targets (where
        // Laplace curvature `L_lap` shrinks by `sqrt(nu / (nu + d))`) it is `< 1.0`, boosting
        // shell 2 and the launch radius to the true bulk scale at zero extra evaluations.
        if evals_used + 8 * k_per_frame > max_evals_budget {
            break;
        }

        let mut rows: Vec<Vec<f64>> = Vec::new();
        let mut radial_sum = 0.0_f64;
        let mut radial_cnt = 0_usize;
        let mut shell1_neg_curv_sum = 0.0_f64;
        let mut shell1_neg_curv_cnt = 0_usize;
        let mut best_uphill: Option<(f64, Vec<f64>, Vec<f64>)> = None;
        let mut outer_rad = frame_radii[1];

        for (shell_idx, &base_rad) in frame_radii.iter().enumerate() {
            let rad = if shell_idx == 1 && shell1_neg_curv_cnt > 0 {
                let mean_neg_curv = shell1_neg_curv_sum / (shell1_neg_curv_cnt as f64);
                let tail_boost = if mean_neg_curv.is_finite() && mean_neg_curv > 1e-4 {
                    mean_neg_curv.sqrt().recip().clamp(1.0, 2.5)
                } else {
                    1.0
                };
                outer_rad = base_rad * tail_boost;
                outer_rad
            } else {
                base_rad
            };
            let raw_vecs: Vec<Vec<f64>> = (0..k_per_frame)
                .map(|_| (0..d).map(|_| rng.normal_f64()).collect())
                .collect();
            let frame = orthonormalize(raw_vecs);
            for q in frame {
                for sign in [1.0_f64, -1.0_f64] {
                    if evals_used >= max_evals_budget {
                        break;
                    }
                    let u: Vec<f64> = q.iter().map(|&qi| sign * rad * qi).collect();
                    let dx = apply_l(&u);
                    let x: Vec<f64> = anchor_mode.iter().zip(&dx).map(|(a, b)| a + b).collect();
                    let lp = target.log_density_grad(&x, &mut g_buf);
                    evals_used += 1;
                    if !lp.is_finite() || !g_buf.iter().all(|v| v.is_finite()) {
                        continue;
                    }
                    let mut s = apply_lt(&g_buf);
                    let uu = dot(&u, &u);
                    if uu <= 1e-18 || !uu.is_finite() {
                        continue;
                    }
                    let radial_dot = dot(&s, &u);
                    let radial = radial_dot / uu;
                    radial_sum += (radial * uu.sqrt()).abs();
                    radial_cnt += 1;
                    if shell_idx == 0 && radial < 0.0 {
                        shell1_neg_curv_sum += -radial;
                        shell1_neg_curv_cnt += 1;
                    }
                    if radial_dot > 0.0 && best_uphill.as_ref().is_none_or(|(blp, _, _)| lp > *blp)
                    {
                        best_uphill = Some((lp, x, g_buf.clone()));
                    }
                    for (sj, &uj) in s.iter_mut().zip(&u) {
                        *sj -= radial * uj;
                    }
                    for qb in &known_basis {
                        let p = dot(&s, qb);
                        for (sj, &qbj) in s.iter_mut().zip(qb) {
                            *sj -= p * qbj;
                        }
                    }
                    if s.iter().all(|v| v.is_finite()) {
                        rows.push(s);
                    }
                }
            }
        }
        if let Some((lp_best, x_best, g_best)) = best_uphill
            && evals_used + 8 <= max_evals_budget
            && launch_from(
                x_best,
                lp_best,
                g_best,
                &mut all_modes,
                &mut found,
                &mut evals_used,
            )
        {
            continue;
        }
        let Some((v1, sigma1)) = leading_right_singular_vector(&rows, d) else {
            break;
        };
        let avg_radial = (radial_sum / radial_cnt.max(1) as f64).max(1e-12);
        if sigma1 < 1e-2 || sigma1 / avg_radial < 0.02 {
            break;
        }
        let launch_rad = if outer_rad > frame_radii[1] * 1.15 {
            (0.75 * outer_rad).max(4.0)
        } else {
            4.0_f64
        };
        if !launch_ray_pair(
            &centroid,
            &v1,
            launch_rad,
            &mut all_modes,
            &mut found,
            &mut evals_used,
        ) {
            break;
        }
    }
    (found, evals_used)
}

/// Run Phase-0 parallel multi-start basin discovery, entropy-adjusted ELBO scoring,
/// dead-trap pruning, and constant-Hessian screening.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub fn run_parallel_scout<T: Target + Sync + ?Sized>(target: &T, cfg: ScoutConfig) -> ScoutReport {
    let d = target.dim();
    let ascend_all = |starts: &[Start<'_>]| -> Vec<RawScoutEndpoint> {
        if cfg.parallel {
            par_map(starts.len(), |i| lbfgs_scout_one(target, &starts[i], cfg))
        } else {
            starts
                .iter()
                .map(|s| lbfgs_scout_one(target, s, cfg))
                .collect()
        }
    };
    let (origin, unit) = (vec![0.0_f64; d], vec![1.0_f64; d]);
    let starts: Vec<Start<'_>> = (0..cfg.n_starts)
        .map(|idx| Start {
            center: &origin,
            scale: &unit,
            chol: None,
            radius: match idx % 4 {
                0 if idx == 0 => 0.15,
                0 => 0.40,
                1 => 0.90,
                2 => 1.50,
                _ => 2.20,
            },
            normalize_by_dim: false,
            stream: idx as u64,
            probe_stream: idx as u64,
        })
        .collect();
    let raw = ascend_all(&starts);
    let mut evals_used: usize = raw.iter().map(|r| r.evals).sum();

    // Cluster the initial origin endpoints before deciding whether to run redispersion
    // and transverse-score search.
    let cluster_endpoints =
        |eps: Vec<RawScoutEndpoint>, evals_acc: &mut usize| -> Vec<(RawScoutEndpoint, usize)> {
            let mut valid: Vec<RawScoutEndpoint> = eps.into_iter().filter(|r| r.valid).collect();
            valid.sort_by(|a, b| b.mode_lp.total_cmp(&a.mode_lp));
            let mut clusters: Vec<(RawScoutEndpoint, usize)> = Vec::new();
            let mut mid = vec![0.0_f64; d];
            for ep in valid {
                let mut merged = false;
                for (cl, hits) in &mut clusters {
                    let same_basin = if scaled_distance(cl, &ep) < 1.5 {
                        true
                    } else {
                        // Check t = 0.5, then t = 0.25 and t = 0.75 if t = 0.5 looks high.
                        // A single midpoint test can falsely merge two outer modes in a collinear
                        // 3-mode mixture (e.g., -10, 0, +10) when t = 0.5 lands on the middle mode!
                        let thresh = cl.mode_lp.min(ep.mode_lp) - MERGE_BARRIER_NATS;
                        let mut connected = true;
                        for &t in &[0.5_f64, 0.25, 0.75] {
                            for j in 0..d {
                                mid[j] = cl.mode[j] + t * (ep.mode[j] - cl.mode[j]);
                            }
                            let lp_t = target.log_density(&mid);
                            *evals_acc += 1;
                            if !lp_t.is_finite() || lp_t < thresh {
                                connected = false;
                                break;
                            }
                        }
                        connected
                    };
                    if same_basin {
                        *hits += 1;
                        if let (Some(a), Some(b)) = (cl.elbo, ep.elbo)
                            && b > a
                        {
                            cl.mode.clone_from(&ep.mode);
                            cl.diag_scale.clone_from(&ep.diag_scale);
                            cl.mode_lp = ep.mode_lp;
                            cl.elbo = ep.elbo;
                        }
                        merged = true;
                        break;
                    }
                }
                if !merged {
                    clusters.push((ep, 1));
                }
            }
            clusters
        };

    let initial_clusters = cluster_endpoints(raw, &mut evals_used);
    if initial_clusters.is_empty() {
        return ScoutReport {
            basins: Vec::new(),
            pruned: Vec::new(),
            n_raw_clusters: 0,
            n_pruned_traps: 0,
            multimodal: false,
            barrier_nats: None,
            constant_hessian: false,
            evals_used,
        };
    }

    // Always run dispersed starts around the best converged mode in black-box scouting:
    // a locally quadratic mode cannot rule out a separated second mode (e.g., an unequal-scale
    // Gaussian mixture) without actually probing away from the first basin.
    let mut raw_extra: Vec<RawScoutEndpoint> = Vec::new();
    let mut cached_anchor_laplace: Option<(Vec<f64>, Option<f64>, Option<Vec<f64>>)> = None;
    let best_anchor = initial_clusters
        .iter()
        .map(|(ep, _)| ep)
        .filter(|r| r.valid && r.converged)
        .max_by(|a, b| a.mode_lp.total_cmp(&b.mode_lp))
        .map(|r| (r.mode.clone(), r.diag_scale.clone(), r.mode_lp));

    if let Some((center, scale, mode_lp)) = &best_anchor {
        // Compute anchor local Cholesky once (reused for redispersion, transverse-score
        // search, final basin scoring, and MultiChartBridge).
        let anchor_chol = if d <= 32 && 2 * d <= cfg.n_starts * cfg.max_evals_per_start {
            let (mass, chol, ev) = laplace_log_mass(target, center, scale, *mode_lp);
            evals_used += ev;
            cached_anchor_laplace = Some((center.clone(), mass, chol.clone()));
            chol
        } else {
            None
        };

        let anchor_chol_ref = anchor_chol.as_deref();
        let first = cfg.n_starts as u64;
        let again: Vec<Start<'_>> = REDISPERSION_RADII
            .iter()
            .take((cfg.n_starts / 2).min(REDISPERSION_RADII.len()))
            .zip(0_u64..)
            .flat_map(|(&r, k)| {
                [r, -r]
                    .into_iter()
                    .zip(0_u64..)
                    .map(move |(radius, side)| Start {
                        center,
                        scale,
                        chol: anchor_chol_ref,
                        radius,
                        normalize_by_dim: true,
                        stream: first + k,
                        probe_stream: first + 2 * k + side,
                    })
            })
            .collect();
        let redisp = ascend_all(&again);
        evals_used += redisp.iter().map(|r| r.evals).sum::<usize>();
        raw_extra.extend(redisp);

        // Origin-antipodal reflection probe: if all initial starts collapsed to a single
        // displaced mode `center` (e.g., an unequal-scale separated mixture where the wider
        // mode dominates near the origin), probe across the origin (`-center`, `-1.5 * center`)
        // so a narrower separated mode cannot hide in a small solid angle.
        if initial_clusters.len() == 1 && scaled_l2(center, scale, &origin, scale) >= 2.0 {
            let max_step = 4.0 * dot(scale, scale).sqrt();
            let limits = cfg.limits().at_most(35, 72);
            for &alpha in &[1.0_f64, 1.5_f64] {
                let start_x: Vec<f64> = center.iter().map(|&c| -alpha * c).collect();
                let ep = ascend(target, start_x, limits, max_step);
                evals_used += ep.evals;
                if ep.valid {
                    let found_distinct =
                        ep.converged && scaled_l2(center, scale, &ep.mode, &ep.diag_scale) >= 2.0;
                    raw_extra.push(ep);
                    if found_distinct {
                        break;
                    }
                }
            }
        }

        // Transverse-score discovery for rotated / elliptical mixtures.
        let ts_budget = (cfg.n_starts * cfg.max_evals_per_start / 2).max(32);
        let mut known_modes: Vec<Vec<f64>> = initial_clusters
            .iter()
            .filter(|(ep, _)| ep.converged)
            .map(|(ep, _)| ep.mode.clone())
            .collect();
        for ep in &raw_extra {
            if ep.valid
                && ep.converged
                && known_modes
                    .iter()
                    .all(|m| scaled_l2(m, scale, &ep.mode, &ep.diag_scale) >= 1.5)
            {
                known_modes.push(ep.mode.clone());
            }
        }
        let (ts_eps, ts_ev) = transverse_score_discovery(
            target,
            center,
            scale,
            anchor_chol.as_deref(),
            &known_modes,
            cfg,
            ts_budget,
        );
        evals_used += ts_ev;
        raw_extra.extend(ts_eps);

        // Collinear antipodal reflection probe: if distinct modes `a, b` were found,
        // transverse-score projection removes `span(b - a)` and would miss a 3rd collinear
        // mode lying beyond `a` at `2 a - b` (or beyond `b` at `2 b - a`).
        // Re-cluster first so a duplicate/unmerged endpoint never disables the probe.
        let mut refl_modes: Vec<Vec<f64>> = Vec::new();
        for m in &known_modes {
            if refl_modes
                .iter()
                .all(|rm| scaled_l2(rm, scale, m, scale) >= 2.5)
            {
                refl_modes.push(m.clone());
            }
        }
        for ep in &raw_extra {
            if ep.valid
                && ep.converged
                && refl_modes
                    .iter()
                    .all(|rm| scaled_l2(rm, scale, &ep.mode, &ep.diag_scale) >= 2.5)
            {
                refl_modes.push(ep.mode.clone());
            }
        }
        if (2..=4).contains(&refl_modes.len()) {
            let max_step = 4.0 * dot(scale, scale).sqrt();
            let limits = cfg.limits().at_most(35, 72);
            let m0 = &refl_modes[0];
            let m1 = &refl_modes[1];
            for (a, b) in [(m0, m1), (m1, m0)] {
                let start_x: Vec<f64> = a.iter().zip(b).map(|(ai, bi)| 2.0 * ai - bi).collect();
                let ep = ascend(target, start_x, limits, max_step);
                evals_used += ep.evals;
                if ep.valid {
                    raw_extra.push(ep);
                }
            }
        }
    }

    let mut clusters = if raw_extra.is_empty() {
        initial_clusters
    } else {
        let mut all_eps: Vec<RawScoutEndpoint> =
            initial_clusters.into_iter().map(|(ep, _)| ep).collect();
        all_eps.extend(raw_extra);
        cluster_endpoints(all_eps, &mut evals_used)
    };
    if clusters.is_empty() {
        return ScoutReport {
            basins: Vec::new(),
            pruned: Vec::new(),
            n_raw_clusters: 0,
            n_pruned_traps: 0,
            multimodal: false,
            barrier_nats: None,
            constant_hessian: false,
            evals_used,
        };
    }

    // Re-run scoring + dead-trap pruning + pairwise barriers helper (also invoked if a
    // constrained peak on a separating plane is promoted into a new mode).
    let k_probes = if cfg.max_evals_per_start >= 16 {
        d.clamp(8, 24)
    } else {
        8
    };
    let mut n_raw_clusters = clusters.len();
    let mut survivors: Vec<DiscoveredBasin>;
    let mut pruned: Vec<DiscoveredBasin>;
    let mut barrier_nats: Option<f64>;
    let mut multimodal: bool;

    // At most 2 promotion passes (e.g., collinear 3-mode mixture promotes the middle mode
    // on pass 0, then re-checks barriers on pass 1).
    for pass in 0..3 {
        n_raw_clusters = clusters.len();
        let affordable = 2 * d * n_raw_clusters <= cfg.n_starts * cfg.max_evals_per_start;
        let compute_all_laplace =
            n_raw_clusters >= 2 && affordable && clusters.iter().all(|(ep, _)| ep.converged);

        // Score each distinct cluster consistently (avoiding mixing Laplace masses and
        // diagonal ELBOs when pruning comparable converged basins).
        let mut scored: Vec<(DiscoveredBasin, Option<f64>)> = Vec::with_capacity(n_raw_clusters);
        for (cluster, hit_count) in &clusters {
            let mut probe_rng =
                sampling::stream(cfg.seed, PhaseDomain::Pilot, 777, StreamTag::Fit, 2);
            let (elbo, refined_scale, ev) = estimate_basin_elbo(
                target,
                &cluster.mode,
                &cluster.diag_scale,
                cluster.mode_lp,
                k_probes,
                &mut probe_rng,
            );
            evals_used += ev;
            let (lap_mass, local_chol) = if let Some((ref cm, cmass, ref cchol)) =
                cached_anchor_laplace
                && scaled_l2(cm, &refined_scale, &cluster.mode, &refined_scale) < 1e-6
            {
                (cmass, cchol.clone())
            } else if cluster.converged
                && (compute_all_laplace
                    || (n_raw_clusters == 1
                        && ((d <= 32 && affordable)
                            || (d <= 96 && 2 * d <= (cfg.n_starts * cfg.max_evals_per_start) / 4))))
            {
                let (m, l, ev_l) =
                    laplace_log_mass(target, &cluster.mode, &refined_scale, cluster.mode_lp);
                evals_used += ev_l;
                (m, l)
            } else {
                (None, None)
            };
            scored.push((
                DiscoveredBasin {
                    mode: cluster.mode.clone(),
                    diag_scale: refined_scale,
                    mode_lp: cluster.mode_lp,
                    elbo,
                    weight: 0.0,
                    hit_count: *hit_count,
                    converged: cluster.converged,
                    local_chol,
                },
                lap_mass,
            ));
        }

        // Only use Laplace for pruning when ALL clusters have finite Laplace masses;
        // otherwise compare ELBOs across all clusters consistently.
        let use_laplace_for_pruning = scored.len() >= 2 && scored.iter().all(|(_, m)| m.is_some());
        let score_of = |(b, m): &(DiscoveredBasin, Option<f64>)| -> f64 {
            if use_laplace_for_pruning {
                m.unwrap_or(b.elbo)
            } else {
                b.elbo
            }
        };
        scored.sort_by(|a, b| score_of(b).total_cmp(&score_of(a)));

        let best_score = score_of(&scored[0]);
        let thresh_nats = DEAD_TRAP_ELBO_GAP_NATS.max(0.35 * (d as f64));
        let thresh_milli = (thresh_nats * 1000.0) as i64;
        survivors = Vec::with_capacity(scored.len());
        let mut survivor_lap: Vec<Option<f64>> = Vec::with_capacity(scored.len());
        pruned = Vec::new();
        for (idx, item) in scored.into_iter().enumerate() {
            if idx == 0 {
                survivor_lap.push(item.1);
                survivors.push(item.0);
                continue;
            }
            let gap_nats = best_score - score_of(&item);
            let gap_milli = if gap_nats.is_finite() {
                (gap_nats.clamp(-1e9, 1e9) * 1000.0) as i64
            } else {
                i64::MAX
            };
            if v06_basin_elbo_dominates(gap_milli, thresh_milli, 1) == 1 {
                pruned.push(item.0);
            } else {
                survivor_lap.push(item.1);
                survivors.push(item.0);
            }
        }

        // Softmax weights across surviving basins (preferring Laplace mass whenever all
        // comparable converged survivors have it, else consistent ELBOs).
        let mut log_mass: Vec<f64> = Vec::with_capacity(survivors.len());
        let survivors_len = survivors.len();
        for (b, m) in survivors.iter_mut().zip(survivor_lap.iter_mut()) {
            if survivors_len >= 2 && b.converged && affordable && m.is_none() {
                let (nm, nl, ev_l) = laplace_log_mass(target, &b.mode, &b.diag_scale, b.mode_lp);
                evals_used += ev_l;
                *m = nm;
                if b.local_chol.is_none() {
                    b.local_chol = nl;
                }
            }
            log_mass.push(m.unwrap_or(b.elbo));
        }
        let all_surv_lap = survivors.len() >= 2 && survivor_lap.iter().all(Option::is_some);
        if !all_surv_lap {
            log_mass = survivors.iter().map(|b| b.elbo).collect();
        }
        let max_e = log_mass.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let raw_w: Vec<f64> = log_mass
            .iter()
            .map(|m| (m - max_e).clamp(-50.0, 0.0).exp())
            .collect();
        let sum_w: f64 = raw_w.iter().sum::<f64>().max(1e-300);
        for (b, w) in survivors.iter_mut().zip(raw_w) {
            b.weight = w / sum_w;
        }

        // Pairwise separating-plane barriers + constrained peak promotion (Astra P1 #5).
        // Include minority surviving basins down to 0.5% weight so separated asymmetric mixtures
        // (e.g. 96/4 or 98/2) are never silently dropped as unimodal.
        let modes: Vec<&DiscoveredBasin> = survivors
            .iter()
            .filter(|b| b.weight >= 0.005 && b.converged)
            .take(4)
            .collect();
        barrier_nats = None;
        let mut any_separated = false;
        let mut promoted: Option<RawScoutEndpoint> = None;
        'pairs: for (i, b) in modes.iter().enumerate() {
            for a in &modes[..i] {
                if basin_distance(a, b) < 2.5 {
                    continue;
                }
                let (status, barrier, peak_opt, used) = separating_barrier(target, a, b, cfg);
                evals_used += used;
                if barrier.is_finite() {
                    barrier_nats = Some(barrier_nats.map_or(barrier, |m| m.max(barrier)));
                }
                // Check if the constrained peak on the separating plane lies distant from all
                // existing basins and polishes to a new true local maximum (SPD negative Hessian).
                if promoted.is_none()
                    && let Some(peak_x) = peak_opt
                {
                    let ref_scale: Vec<f64> = (0..d)
                        .map(|j| a.diag_scale[j].max(b.diag_scale[j]))
                        .collect();
                    let distant = survivors
                        .iter()
                        .all(|s| scaled_l2(&peak_x, &ref_scale, &s.mode, &s.diag_scale) >= 1.5);
                    if distant {
                        let mut g_p = vec![0.0_f64; d];
                        let lp_p = target.log_density_grad(&peak_x, &mut g_p);
                        evals_used += 1;
                        if lp_p.is_finite() && g_p.iter().all(|v| v.is_finite()) {
                            let g_norm = dot(&g_p, &g_p).sqrt();
                            let small_grad = g_norm < 1.0 * (d as f64).sqrt();
                            if barrier <= MERGE_BARRIER_NATS || small_grad {
                                let max_step = 4.0 * dot(&ref_scale, &ref_scale).sqrt();
                                let limits = cfg.limits();
                                let polished = lbfgs_ascend(
                                    target, peak_x, lp_p, g_p, limits, max_step, 0, None,
                                );
                                evals_used += polished.evals;
                                if polished.valid && polished.converged {
                                    let still_distant = survivors.iter().all(|s| {
                                        scaled_l2(
                                            &polished.mode,
                                            &polished.diag_scale,
                                            &s.mode,
                                            &s.diag_scale,
                                        ) >= 1.5
                                    });
                                    if still_distant {
                                        // Require negative-definite Hessian so saddles are never
                                        // promoted as spurious modes.
                                        let (pmass, _pchol, ev_l) = laplace_log_mass(
                                            target,
                                            &polished.mode,
                                            &polished.diag_scale,
                                            polished.mode_lp,
                                        );
                                        evals_used += ev_l;
                                        if pmass.is_some() {
                                            promoted = Some(polished);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if status == BarrierStatus::Separated {
                    any_separated = true;
                    break 'pairs;
                }
            }
        }
        multimodal = any_separated;

        if pass < 2
            && let Some(new_mode) = promoted
        {
            clusters.push((new_mode, 1));
            continue;
        }

        // Constant-Hessian probe only for strictly single-basin unimodal targets after dispersed
        // scouting completes. Never certify `constant_hessian` when multiple basins survived.
        let constant_hessian = if !multimodal && survivors.len() == 1 {
            let (is_const, ev) = probe_constant_hessian(
                target,
                &survivors[0].mode,
                &survivors[0].diag_scale,
                cfg.seed,
            );
            evals_used += ev;
            is_const
        } else {
            false
        };

        return ScoutReport {
            basins: survivors,
            n_pruned_traps: pruned.len(),
            pruned,
            n_raw_clusters,
            multimodal,
            barrier_nats,
            constant_hessian,
            evals_used,
        };
    }

    ScoutReport {
        basins: Vec::new(),
        pruned: Vec::new(),
        n_raw_clusters,
        n_pruned_traps: 0,
        multimodal: false,
        barrier_nats: None,
        constant_hessian: false,
        evals_used,
    }
}

/// Keep a variance estimate inside the range where products with it cannot overflow. This is
/// deliberately not a prior on the size of a parameter, which would depend on its units.
fn bounded_scale(v: f64) -> f64 {
    v.clamp(1e-18, 1e18)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 10D target with two symmetric modes separated only along a single coordinate
    /// (plus 9 standard-normal nuisance dimensions) under a deterministic orthogonal rotation.
    /// Under the old `1/sqrt(d)` RMS metric, a 6-sigma separation in 10D diluted to
    /// `6 / sqrt(10) = 1.90 < 2.5` and missed `multimodal = true`.
    struct SubspaceBimodal10D {
        sep: f64,
        q: [[f64; 10]; 10],
    }

    impl SubspaceBimodal10D {
        fn new(sep: f64) -> Self {
            // Build an orthogonal matrix via a product of Givens rotations across all 10 coords.
            let mut q = [[0.0_f64; 10]; 10];
            for (i, row) in q.iter_mut().enumerate() {
                row[i] = 1.0;
            }
            for step in 0..9 {
                let theta = 0.53 + 0.17 * (step as f64);
                let (s, c) = theta.sin_cos();
                for col in 0..10 {
                    let a = q[step][col];
                    let b = q[step + 1][col];
                    q[step][col] = c * a - s * b;
                    q[step + 1][col] = s * a + c * b;
                }
            }
            Self { sep, q }
        }
    }

    impl Target for SubspaceBimodal10D {
        fn dim(&self) -> usize {
            10
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            let mut g = [0.0; 10];
            self.log_density_grad(x, &mut g)
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let mut w = [0.0_f64; 10];
            for i in 0..10 {
                let mut acc = 0.0;
                for j in 0..10 {
                    acc += self.q[i][j] * x[j];
                }
                w[i] = acc;
            }
            let a = -0.5 * (w[0] - self.sep).powi(2);
            let b = -0.5 * (w[0] + self.sep).powi(2);
            let m = a.max(b);
            let ea = (a - m).exp();
            let eb = (b - m).exp();
            let lse = m + (ea + eb).ln() - core::f64::consts::LN_2;
            let pa = ea / (ea + eb);
            let pb = eb / (ea + eb);

            let mut gw = [0.0_f64; 10];
            gw[0] = -pa * (w[0] - self.sep) - pb * (w[0] + self.sep);
            let mut lp = lse;
            for j in 1..10 {
                lp -= 0.5 * w[j] * w[j];
                gw[j] = -w[j];
            }
            for j in 0..10 {
                let mut acc = 0.0;
                for i in 0..10 {
                    acc += self.q[i][j] * gw[i];
                }
                grad[j] = acc;
            }
            lp
        }
    }

    #[test]
    fn scout_detects_rotated_subspace_bimodal_without_dim_dilution() {
        // Separation = 2 * 3.8 = 7.6 sigma along a single rotated direction in 10D
        // (fails the old 1/sqrt(d) RMS threshold, passes unscaled L2).
        let target = SubspaceBimodal10D::new(3.8);
        let cfg = ScoutConfig::for_dim(10, 0, 42, false);
        let report = run_parallel_scout(&target, cfg);
        assert!(
            report.basins.len() >= 2,
            "expected >= 2 basins, got {}",
            report.basins.len()
        );
        assert!(
            report.multimodal,
            "rotated 10D subspace bimodal target must set multimodal = true (basins={:?})",
            report.basins.len()
        );
    }

    #[test]
    fn scout_does_not_misclassify_96d_unimodal_banana_as_multimodal() {
        // Astra regression probe: x_0 ~ N(0, 3^2), x_1 | x_0 ~ N(x_0^2, 0.1^2),
        // x_{2..95} ~ N(0, 1) with seed 2. Previously, an unconverged anchor on the curved
        // ridge inherited `converged = true` from a merged endpoint and triggered multimodal.
        struct Banana96D;
        impl Target for Banana96D {
            fn dim(&self) -> usize {
                96
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                let mut g = [0.0; 96];
                self.log_density_grad(x, &mut g)
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                let x0 = x[0];
                let r = x[1] - x0 * x0;
                let inv_v0 = 1.0 / 9.0;
                let inv_v1 = 100.0;
                let mut lp = -0.5 * x0 * x0 * inv_v0 - 0.5 * r * r * inv_v1;
                grad[0] = -x0 * inv_v0 + 2.0 * x0 * r * inv_v1;
                grad[1] = -r * inv_v1;
                for i in 2..96 {
                    lp -= 0.5 * x[i] * x[i];
                    grad[i] = -x[i];
                }
                lp
            }
        }
        let cfg = ScoutConfig::for_dim(96, 0, 2, false);
        let report = run_parallel_scout(&Banana96D, cfg);
        assert!(
            !report.multimodal,
            "unimodal 96D banana must not set multimodal = true"
        );
    }

    /// Target given by its log-density and gradient.
    struct Density<F>(usize, F);

    impl<F: Fn(&[f64], &mut [f64]) -> f64 + Send + Sync> Target for Density<F> {
        fn dim(&self) -> usize {
            self.0
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            (self.1)(x, &mut vec![0.0; self.0])
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            (self.1)(x, grad)
        }
    }

    fn scout<T: Target + Sync>(target: &T, seed: u64) -> ScoutReport {
        run_parallel_scout(target, ScoutConfig::for_dim(target.dim(), 0, seed, false))
    }

    /// Equal mixture of two Gaussians with the given centers and common sds.
    fn mixture(
        a: Vec<f64>,
        b: Vec<f64>,
        sd: Vec<f64>,
    ) -> Density<impl Fn(&[f64], &mut [f64]) -> f64 + Send + Sync> {
        Density(sd.len(), move |x: &[f64], g: &mut [f64]| {
            let lp = |m: &[f64]| -> f64 {
                (0..x.len())
                    .map(|j| -0.5 * ((x[j] - m[j]) / sd[j]).powi(2))
                    .sum()
            };
            let (la, lb) = (lp(&a), lp(&b));
            let top = la.max(lb);
            let (wa, wb) = ((la - top).exp(), (lb - top).exp());
            for j in 0..x.len() {
                g[j] = (wa * (a[j] - x[j]) + wb * (b[j] - x[j])) / ((wa + wb) * sd[j] * sd[j]);
            }
            top + (wa + wb).ln()
        })
    }

    #[test]
    fn finds_a_mode_that_no_start_about_the_origin_reaches() {
        // Both modes lie on one side of the origin, so all of the first starts climb the nearer
        // one. Repeat in units where the modes are tiny and huge.
        for unit in [1e-2, 1.0, 1e2] {
            for seed in 0..12 {
                let t = mixture(
                    vec![6.0 * unit, 5.0 * unit],
                    vec![14.0 * unit, 5.0 * unit],
                    vec![unit; 2],
                );
                let report = scout(&t, seed);
                assert!(report.multimodal, "unit={unit} seed={seed}: {report:?}");
            }
        }
    }

    #[test]
    fn barrier_decides_and_matches_the_saddle() {
        // Modes at +-a: the saddle is at 0, `a^2 / 2 - ln 2` below them for a >> 1.
        for (a, multimodal) in [(1.9_f64, false), (2.6, true), (3.2, true)] {
            for seed in 0..8 {
                let (mut lo, mut hi) = (vec![0.0; 6], vec![0.0; 6]);
                (lo[2], hi[2]) = (-a, a);
                let report = scout(&mixture(lo, hi, vec![1.0; 6]), seed);
                assert_eq!(report.multimodal, multimodal, "a={a} seed={seed}");
                if multimodal {
                    let exact = a * a / 2.0 - std::f64::consts::LN_2;
                    let barrier = report.barrier_nats.expect("measured");
                    assert!((barrier - exact).abs() < 0.1, "{barrier} vs {exact}");
                    let share = report.basins[1].weight;
                    assert!((share - 0.5).abs() < 0.1, "weight {share} of an equal mode");
                }
            }
        }
    }

    #[test]
    fn unimodal_targets_are_not_multimodal() {
        let student = |d: usize| {
            Density(d, move |x: &[f64], g: &mut [f64]| {
                let nu = 3.0;
                let sd = |j: usize| 10f64.powi(j as i32 % 5 - 2);
                let q: f64 = (0..d).map(|j| (x[j] / sd(j)).powi(2)).sum();
                let k = (nu + d as f64) / (nu + q);
                for j in 0..d {
                    g[j] = -k * x[j] / sd(j).powi(2);
                }
                -0.5 * (nu + d as f64) * (q / nu).ln_1p()
            })
        };
        // Skewed: a Gaussian times a logistic tilt per coordinate.
        let skewed = Density(20, |x: &[f64], g: &mut [f64]| {
            let mut lp = 0.0;
            for j in 0..x.len() {
                let a = 4.0 + j as f64;
                let p = 1.0 / (1.0 + (a * x[j]).exp());
                lp += -0.5 * x[j] * x[j] - (-a * x[j]).exp().ln_1p();
                g[j] = -x[j] + a * p;
            }
            lp
        });
        for seed in 0..10 {
            for d in [2, 4, 16] {
                assert!(!scout(&student(d), seed).multimodal, "student {d} {seed}");
            }
            assert!(!scout(&skewed, seed).multimodal, "skewed {seed}");
        }
    }

    #[test]
    fn funnel_starts_lie_in_the_bulk_and_not_in_the_neck() {
        // Neal's funnel. The density rises without bound as the driver falls, but the mass sits
        // at `N(0, 3^2)`.
        let funnel = Density(10, |x: &[f64], g: &mut [f64]| {
            let r = 9.0;
            let ss: f64 = x[1..].iter().map(|v| v * v).sum();
            let k = (-x[0]).exp();
            g[0] = -x[0] / 9.0 - r / 2.0 + 0.5 * k * ss;
            for j in 1..10 {
                g[j] = -k * x[j];
            }
            -x[0] * x[0] / 18.0 - r * x[0] / 2.0 - 0.5 * k * ss
        });
        for seed in 0..20 {
            let report = scout(&funnel, seed);
            let driver = report.basins[0].mode[0];
            assert!(driver.abs() < 9.0, "seed {seed}: driver {driver}");
            assert!(!report.multimodal);
        }
    }

    #[test]
    fn laplace_mass_of_a_gaussian_is_exact() {
        // Precision [[2, 0.9, 0], [0.9, 1, -0.3], [0, -0.3, 0.5]], and badly guessed scales.
        let h = [[2.0, 0.9, 0.0], [0.9, 1.0, -0.3], [0.0, -0.3, 0.5]];
        let m = [1.0, -2.0, 30.0];
        let t = Density(3, |x: &[f64], g: &mut [f64]| {
            for i in 0..3 {
                g[i] = -(0..3).map(|j| h[i][j] * (x[j] - m[j])).sum::<f64>();
            }
            7.0 + 0.5 * (0..3).map(|i| g[i] * (x[i] - m[i])).sum::<f64>()
        });
        let det: f64 = 2.0 * (0.5 - 0.09) - 0.9 * 0.45;
        let exact = 7.0 + 1.5 * (2.0 * std::f64::consts::PI).ln() - 0.5 * det.ln();
        let (mass, chol, evals) = laplace_log_mass(&t, &m, &[0.1, 5.0, 40.0], 7.0);
        assert!((mass.expect("positive definite") - exact).abs() < 1e-9);
        assert!(chol.is_some());
        assert_eq!(evals, 6);
        let saddle = Density(2, |x: &[f64], g: &mut [f64]| {
            (g[0], g[1]) = (x[0], -x[1]);
            0.5 * (x[0] * x[0] - x[1] * x[1])
        });
        assert!(
            laplace_log_mass(&saddle, &[0.0; 2], &[1.0; 2], 0.0)
                .0
                .is_none()
        );
    }

    #[test]
    fn separating_barrier_promotes_collinear_third_mode() {
        // 3 equal Gaussian modes along axis 0 at -10, 0, +10 in 10D (like student_t_mix_10d).
        // Even if the initial scout only passes modes at -10 and +10, separating_barrier
        // must locate the 3rd mode at 0 on the separating plane.
        let t = Density(10, |x: &[f64], g: &mut [f64]| {
            let centers = [-10.0_f64, 0.0, 10.0];
            let mut lps = [0.0_f64; 3];
            for (k, &c) in centers.iter().enumerate() {
                let mut lp = -0.5 * (x[0] - c).powi(2);
                for j in 1..10 {
                    lp -= 0.5 * x[j] * x[j];
                }
                lps[k] = lp;
            }
            let top = lps[0].max(lps[1]).max(lps[2]);
            let ws: [f64; 3] = [
                (lps[0] - top).exp(),
                (lps[1] - top).exp(),
                (lps[2] - top).exp(),
            ];
            let sum_w = ws[0] + ws[1] + ws[2];
            g[0] = (0..3)
                .map(|k| (ws[k] / sum_w) * (centers[k] - x[0]))
                .sum::<f64>();
            for j in 1..10 {
                g[j] = -x[j];
            }
            top + sum_w.ln() - 3.0_f64.ln()
        });
        let make_basin = |c: f64| DiscoveredBasin {
            mode: {
                let mut m = vec![0.0; 10];
                m[0] = c;
                m
            },
            diag_scale: vec![1.0; 10],
            mode_lp: -(3.0_f64.ln()),
            elbo: 0.0,
            weight: 0.5,
            hit_count: 1,
            converged: true,
            local_chol: None,
        };
        let a = make_basin(-10.0);
        let b = make_basin(10.0);
        let cfg = ScoutConfig::for_dim(10, 0, 7, false);
        let (_status, barrier, peak_opt, _ev) = separating_barrier(&t, &a, &b, cfg);
        let peak = peak_opt.expect("must return constrained peak on separating plane");
        assert!(
            barrier > MERGE_BARRIER_NATS,
            "valley separating -10 from 0 and +10 has barrier ~8, got {barrier}"
        );
        assert!(
            peak[0].abs() < 0.25,
            "promoted interior peak should lie near x[0]=0, got {peak:?}"
        );
        let rest_norm: f64 = peak[1..].iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(
            rest_norm < 0.25,
            "rest coords should be near 0, got {rest_norm}"
        );
        // Also verify full scout discovers and retains all 3 collinear modes.
        let report = run_parallel_scout(&t, cfg);
        assert!(
            report.basins.len() >= 3,
            "expected all 3 collinear modes, got {} (raw={} pruned={} barrier={:?}): {:?}",
            report.basins.len(),
            report.n_raw_clusters,
            report.n_pruned_traps,
            report.barrier_nats,
            report
                .basins
                .iter()
                .map(|b| (b.mode[0], b.weight, b.elbo, b.converged))
                .collect::<Vec<_>>()
        );
        assert!(report.multimodal);
    }

    #[test]
    fn annular_ridge_is_not_fragmented_into_fake_modes() {
        // log p(x, y) = -100 * (x^2 + y^2 - 1)^2 - y^2:
        // Two peaks at (+-1, 0) with lp = 0 connected by a curved ring at (0, +-1) with lp = -1.
        // The straight chord hits the deep saddle (0, 0) at lp = -100, grad = 0.
        let t = Density(2, |x: &[f64], g: &mut [f64]| {
            let r2 = x[0] * x[0] + x[1] * x[1];
            let d = r2 - 1.0;
            g[0] = -400.0 * d * x[0];
            g[1] = -400.0 * d * x[1] - 2.0 * x[1];
            -100.0 * d * d - x[1] * x[1]
        });
        let a = DiscoveredBasin {
            mode: vec![-1.0, 0.0],
            diag_scale: vec![0.035, 0.7],
            mode_lp: 0.0,
            elbo: 0.0,
            weight: 0.5,
            hit_count: 1,
            converged: true,
            local_chol: None,
        };
        let b = DiscoveredBasin {
            mode: vec![1.0, 0.0],
            diag_scale: vec![0.035, 0.7],
            mode_lp: 0.0,
            elbo: 0.0,
            weight: 0.5,
            hit_count: 1,
            converged: true,
            local_chol: None,
        };
        let (status, barrier, _peak, _ev) =
            separating_barrier(&t, &a, &b, ScoutConfig::for_dim(2, 0, 11, false));
        assert_eq!(
            status,
            BarrierStatus::Connected,
            "annular ridge must be Connected, got {status:?} with barrier={barrier}"
        );
        assert!(barrier <= MERGE_BARRIER_NATS, "barrier={barrier}");
        // Also verify full scout does not classify it as multimodal.
        let report = scout(&t, 11);
        assert!(
            !report.multimodal,
            "annular ridge must not set multimodal = true (barrier={:?})",
            report.barrier_nats
        );
    }

    #[test]
    fn transverse_score_discovers_rotated_three_mode_elliptical_mixture() {
        // Rotated 3-mode elliptical mixture in 4D with modes forming an equilateral triangle
        // of side ~10 sigma (far enough apart that origin starts miss at least one mode).
        let mut q = [[0.0_f64; 4]; 4];
        for i in 0..4 {
            q[i][i] = 1.0;
        }
        for step in 0..3 {
            let (s, c) = (0.45 + 0.31 * step as f64).sin_cos();
            for col in 0..4 {
                let (a, b) = (q[step][col], q[step + 1][col]);
                q[step][col] = c * a - s * b;
                q[step + 1][col] = s * a + c * b;
            }
        }
        let centers_u = [
            [0.0_f64, 0.0, 0.0, 0.0],
            [8.0, 0.0, 0.0, 0.0],
            [4.0, 7.0, 0.0, 0.0],
        ];
        let scales_u = [1.0_f64, 0.8, 1.2, 0.9];
        let t = Density(4, move |x: &[f64], g: &mut [f64]| {
            let mut u = [0.0_f64; 4];
            for i in 0..4 {
                u[i] = (0..4).map(|j| q[i][j] * x[j]).sum();
            }
            let mut lps = [0.0_f64; 3];
            for k in 0..3 {
                lps[k] = (0..4)
                    .map(|j| -0.5 * ((u[j] - centers_u[k][j]) / scales_u[j]).powi(2))
                    .sum();
            }
            let top = lps[0].max(lps[1]).max(lps[2]);
            let ws = [
                (lps[0] - top).exp(),
                (lps[1] - top).exp(),
                (lps[2] - top).exp(),
            ];
            let sw = ws[0] + ws[1] + ws[2];
            let mut gu = [0.0_f64; 4];
            for j in 0..4 {
                let iv = 1.0 / (scales_u[j] * scales_u[j]);
                gu[j] = (0..3)
                    .map(|k| (ws[k] / sw) * (centers_u[k][j] - u[j]) * iv)
                    .sum();
            }
            for j in 0..4 {
                g[j] = (0..4).map(|i| q[i][j] * gu[i]).sum();
            }
            top + sw.ln()
        });
        let report = scout(&t, 42);
        assert!(
            report.basins.len() >= 3,
            "expected all 3 rotated elliptical modes, got {} ({:?})",
            report.basins.len(),
            report.basins.iter().map(|b| &b.mode).collect::<Vec<_>>()
        );
        assert!(report.multimodal);
    }

    #[test]
    fn constant_hessian_gaussian_certifies_after_redispersion() {
        // 32D ill-conditioned Gaussian and isotropic Gaussian: black-box scouting always runs
        // dispersed starts to guard against separated modes, and still certifies exact Gaussians
        // as constant-Hessian unimodal targets.
        let d = 32;
        let t = Density(d, move |x: &[f64], g: &mut [f64]| {
            let mut lp = 0.0;
            for j in 0..d {
                let sd = 10.0_f64.powf((j as f64) / (d as f64) - 0.5);
                let iv = 1.0 / (sd * sd);
                lp -= 0.5 * x[j] * x[j] * iv;
                g[j] = -x[j] * iv;
            }
            lp
        });
        let cfg = ScoutConfig::for_dim(d, 0, 5, false);
        let report = run_parallel_scout(&t, cfg);
        assert!(report.constant_hessian, "must certify constant Hessian");
        assert!(!report.multimodal);
        assert_eq!(report.basins.len(), 1);

        let iso = Density(d, move |x: &[f64], g: &mut [f64]| {
            let mut lp = 0.0;
            for j in 0..d {
                lp -= 0.5 * x[j] * x[j];
                g[j] = -x[j];
            }
            lp
        });
        let iso_report = run_parallel_scout(&iso, cfg);
        assert!(iso_report.constant_hessian);
        assert!(!iso_report.multimodal);
        assert_eq!(iso_report.basins.len(), 1);
    }
}
