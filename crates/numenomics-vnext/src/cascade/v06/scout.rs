//! Fast parallel multi-start basin discovery, entropy-adjusted Laplace ELBO filtering,
//! and constant-Hessian screening for Cascade v0.6 Layer-1.
//!
//! Strictly warmup-only (before the frozen-plan barrier):
//! - Runs `M` short parallel L-BFGS scouts across Rayon workers (bit-identical in WASM serial mode).
//! - Clusters converged endpoints by scale-normalized distance + midpoint valley check.
//! - Scores each cluster via the scale-invariant entropy-adjusted ELBO proved in
//!   `pudding/lean/src/Cascade/Transforms/MultiParentFunnelAndBasinV06.lean`
//!   (`entropyAdjustedElbo_eq_log_Z`).
//! - Filters dead spurious local traps (e.g., collapsed HMM regimes `-35` nats or ODE
//!   flip-flop traps `-163` nats) via the `cargo-anneal` verified predicate
//!   [`numenomics_kernels::v06_schedule::v06_basin_elbo_dominates`], while preserving genuine
//!   equal-mass multimodal basins for `MultiChartBridge`.

use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_kernels::v06_schedule::v06_basin_elbo_dominates;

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
}

/// Output of Phase-0 parallel multi-start basin discovery.
#[derive(Clone, Debug, PartialEq)]
pub struct ScoutReport {
    /// Surviving basins after dead-trap ELBO filtering (sorted by descending ELBO).
    pub basins: Vec<DiscoveredBasin>,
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
}

struct RawScoutEndpoint {
    mode: Vec<f64>,
    diag_scale: Vec<f64>,
    mode_lp: f64,
    evals: usize,
    valid: bool,
    converged: bool,
    /// Evidence estimate at `mode` if the ascent found no mode.
    elbo: Option<f64>,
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

/// Where one ascent starts: a normal draw about `center` with per-coordinate sd `scale`.
struct Start<'a> {
    center: &'a [f64],
    scale: &'a [f64],
    /// Multiplies the draw. The two signs give an antithetic pair for one `stream`.
    radius: f64,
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

    for attempt in 0..4 {
        let sc = start.radius * 0.5_f64.powi(attempt);
        for ((xi, c), s) in x.iter_mut().zip(start.center).zip(start.scale) {
            *xi = c + rng.normal_f64() * sc * s;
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
            return RawScoutEndpoint {
                mode: x,
                diag_scale: vec![1.0; d],
                mode_lp: f64::NEG_INFINITY,
                evals,
                valid: false,
                converged: false,
                elbo: None,
            };
        }
    }

    let max_step = 4.0 * dot(start.scale, start.scale).sqrt();
    let mut path = Vec::new();
    let mut end = lbfgs_ascend(target, x, lp, g, cfg, max_step, evals, Some(&mut path));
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

/// Limited-memory BFGS ascent with Armijo backtracking from `x`, where the log-density is `lp`
/// and its gradient `g`. `evals` counts evaluations already spent of `cfg.max_evals_per_start`.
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
    cfg: ScoutConfig,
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

    for _iter in 0..cfg.max_iters {
        if evals + 2 > cfg.max_evals_per_start {
            break;
        }
        let g_norm = dot(&g, &g).sqrt();
        // Stop cleanly both at stationary points and before diving into zero-volume funnel spikes.
        if !g_norm.is_finite()
            || g_norm < 1e-4 * (d as f64).sqrt()
            || g_norm > 1e4 * (d as f64).sqrt()
        {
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
                1.0
            }
        } else {
            (1.0 / g_norm.max(1.0)).clamp(1e-4, 1.0)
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
            let sc = (1.0 / g_norm.max(1.0)).clamp(1e-4, 1.0);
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
        for _bt in 0..5 {
            if evals >= cfg.max_evals_per_start {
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
                longest = max_step.max(STEP_GROWTH * dot(&s_vec, &s_vec).sqrt());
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
                }
                x.copy_from_slice(&x_try);
                g.copy_from_slice(&g_try);
                lp = lp_try;
                let try_g_norm = dot(&g_try, &g_try).sqrt();
                if try_g_norm <= 1e4 * (d as f64).sqrt() && lp > best_lp {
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

/// Fast 16-eval Stage-0 constant-Hessian probe around `anchor` (returns `(is_constant, evals)`).
fn probe_constant_hessian<T: Target + ?Sized>(
    target: &T,
    anchor: &[f64],
    diag_scale: &[f64],
    seed: u64,
) -> (bool, usize) {
    let d = target.dim();
    if d == 0 || d > 256 {
        return (false, 0);
    }
    let mut rng = sampling::stream(seed, PhaseDomain::Pilot, 999, StreamTag::Fit, 1);
    let mut evals = 0_usize;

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
    let mut v = vec![0.0_f64; d];

    // 4 directional central-difference HVPs at anchor and anchor2 (16 gradient evals total).
    let eps_fd = 1e-4;
    let rel_tol = if d >= 40 { 1e-3 } else { 5e-4 };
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

        // HVP at anchor
        for j in 0..d {
            x_p[j] = anchor[j] + eps_fd * v[j];
            x_m[j] = anchor[j] - eps_fd * v[j];
        }
        let lp1 = target.log_density_grad(&x_p, &mut g_p);
        let lm1 = target.log_density_grad(&x_m, &mut g_m);
        evals += 2;
        if !lp1.is_finite() || !lm1.is_finite() {
            return (false, evals);
        }
        for j in 0..d {
            hv1[j] = (g_p[j] - g_m[j]) / (2.0 * eps_fd);
        }

        // HVP at anchor2
        for j in 0..d {
            x_p[j] = anchor2[j] + eps_fd * v[j];
            x_m[j] = anchor2[j] - eps_fd * v[j];
        }
        let lp2 = target.log_density_grad(&x_p, &mut g_p);
        let lm2 = target.log_density_grad(&x_m, &mut g_m);
        evals += 2;
        if !lp2.is_finite() || !lm2.is_finite() {
            return (false, evals);
        }
        for j in 0..d {
            hv2[j] = (g_p[j] - g_m[j]) / (2.0 * eps_fd);
        }

        let mut diff_sq = 0.0_f64;
        let mut ref_sq = 0.0_f64;
        for j in 0..d {
            let diff = hv1[j] - hv2[j];
            diff_sq += diff * diff;
            ref_sq += hv1[j] * hv1[j] + hv2[j] * hv2[j];
        }
        if !diff_sq.is_finite() || ref_sq <= 1e-18 {
            return (false, evals);
        }
        let rel = (diff_sq / (0.5 * ref_sq)).sqrt();
        if rel > rel_tol {
            return (false, evals);
        }
    }
    (true, evals)
}

/// Laplace approximation of the log mass around a mode, `lp + (d/2) ln 2pi - ln det(-H) / 2`,
/// and the evaluations spent. `None` if the curvature is not positive definite.
///
/// Unlike the ELBO of a diagonal Gaussian this has no Monte Carlo noise and does not depend on
/// how correlated the basin is. The Hessian comes from gradient differences half a `scale`
/// away on either side, so it describes the bulk and not just a cusp at the mode.
#[allow(clippy::cast_precision_loss)]
fn laplace_log_mass<T: Target + ?Sized>(
    target: &T,
    mode: &[f64],
    scale: &[f64],
    mode_lp: f64,
) -> (Option<f64>, usize) {
    const H: f64 = 0.5;
    let d = mode.len();
    let mut x = mode.to_vec();
    let mut up = vec![0.0_f64; d];
    let mut down = vec![0.0_f64; d];
    let mut curvature = vec![0.0_f64; d * d];
    for i in 0..d {
        x[i] = mode[i] + H * scale[i];
        target.log_density_grad(&x, &mut up);
        x[i] = mode[i] - H * scale[i];
        target.log_density_grad(&x, &mut down);
        x[i] = mode[i];
        for j in 0..d {
            let c = (down[j] - up[j]) * scale[j] / (4.0 * H);
            curvature[i * d + j] += c;
            curvature[j * d + i] += c;
        }
    }
    let evals = 2 * d;
    if !curvature.iter().all(|c| c.is_finite()) || linalg::cholesky(&mut curvature, d).is_err() {
        return (None, evals);
    }
    let half_log_det: f64 = (0..d)
        .map(|i| curvature[i * d + i].ln() - scale[i].ln())
        .sum();
    let log_mass = mode_lp + 0.5 * d as f64 * (2.0 * std::f64::consts::PI).ln() - half_log_det;
    (log_mass.is_finite().then_some(log_mass), evals)
}

/// Estimate entropy-adjusted Laplace ELBO at one basin via `k_probes` common-random-number probes
/// around `mode` with diagonal scale `diag_scale` (choosing best global scale factor in `{0.5, 1.0}`).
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

/// Barrier in nats between basins `a` and `b`, and the evaluations spent.
///
/// Every continuous path from `a` to `b` crosses each hyperplane that separates them, so
/// `min(lp_a, lp_b) - sup_plane lp` is a lower bound on the drop along *any* path
/// (`barrier_lower_bound` in `PrincipledFixesV063.lean`). The straight chord alone only gives
/// an upper bound, which mistakes curved ridges for two modes. The plane is placed at the
/// lowest of a few chord points, and its supremum is found by ascent within the plane.
#[allow(clippy::cast_precision_loss)]
fn separating_barrier<T: Target + ?Sized>(
    target: &T,
    a: &DiscoveredBasin,
    b: &DiscoveredBasin,
    cfg: ScoutConfig,
) -> (f64, usize) {
    const CHORD_POINTS: usize = 9;
    let d = target.dim();
    let scale: Vec<f64> = (0..d)
        .map(|j| a.diag_scale[j].max(b.diag_scale[j]))
        .collect();
    let mut normal: Vec<f64> = (0..d).map(|j| (b.mode[j] - a.mode[j]) / scale[j]).collect();
    let len = dot(&normal, &normal).sqrt();
    for v in &mut normal {
        *v /= len;
    }
    let top = a.mode_lp.min(b.mode_lp);
    let mut evals = 0;
    let mut lowest = (f64::INFINITY, a.mode.clone());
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
            lowest = (lp, x);
        }
    }
    if top - lowest.0 <= MERGE_BARRIER_NATS {
        return (top - lowest.0, evals);
    }
    let plane = OnHyperplane {
        target,
        origin: lowest.1,
        normal,
        scale,
    };
    let y = vec![0.0_f64; d];
    let mut g = vec![0.0_f64; d];
    let lp = plane.log_density_grad(&y, &mut g);
    evals += 1;
    if !lp.is_finite() || !g.iter().all(|v| v.is_finite()) {
        return (top - lowest.0, evals);
    }
    let peak = lbfgs_ascend(&plane, y, lp, g, cfg, 4.0 * (d as f64).sqrt(), 0, None);
    (top - peak.mode_lp, evals + peak.evals)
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
            radius: match idx % 4 {
                0 if idx == 0 => 0.15,
                0 => 0.40,
                1 => 0.90,
                2 => 1.50,
                _ => 2.20,
            },
            stream: idx as u64,
            probe_stream: idx as u64,
        })
        .collect();
    let mut raw = ascend_all(&starts);

    // Look for further modes around the best one found, in its own units.
    let found = raw
        .iter()
        .filter(|r| r.valid && r.converged)
        .max_by(|a, b| a.mode_lp.total_cmp(&b.mode_lp))
        .map(|r| (r.mode.clone(), r.diag_scale.clone()));
    if let Some((center, scale)) = &found {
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
                        radius,
                        stream: first + k,
                        probe_stream: first + 2 * k + side,
                    })
            })
            .collect();
        raw.extend(ascend_all(&again));
    }

    let mut evals_used: usize = raw.iter().map(|r| r.evals).sum();
    let mut valid_eps: Vec<RawScoutEndpoint> = raw.into_iter().filter(|r| r.valid).collect();
    if valid_eps.is_empty() {
        return ScoutReport {
            basins: Vec::new(),
            n_raw_clusters: 0,
            n_pruned_traps: 0,
            multimodal: false,
            barrier_nats: None,
            constant_hessian: false,
            evals_used,
        };
    }

    // Sort descending by mode_lp so the highest-density representative anchors each cluster.
    valid_eps.sort_by(|a, b| b.mode_lp.total_cmp(&a.mode_lp));

    // Cluster endpoints: merge two endpoints if their scale-normalized Euclidean distance is
    // < 1.5 OR the midpoint is at most `MERGE_BARRIER_NATS` below the lower of them.
    // Using unscaled L2 rather than RMS avoids 1/sqrt(d) dilution when modes separate along a
    // low-dimensional subspace embedded in higher dimension.
    let mut clusters: Vec<(RawScoutEndpoint, usize)> = Vec::new();
    let mut mid = vec![0.0_f64; d];
    for ep in valid_eps {
        let mut merged = false;
        for (cl, hits) in &mut clusters {
            let same_basin = if scaled_distance(cl, &ep) < 1.5 {
                true
            } else {
                // Midpoint valley test (1 density eval): no barrier => same basin.
                for j in 0..d {
                    mid[j] = 0.5 * (cl.mode[j] + ep.mode[j]);
                }
                let lp_mid = target.log_density(&mid);
                evals_used += 1;
                lp_mid.is_finite() && lp_mid >= cl.mode_lp.min(ep.mode_lp) - MERGE_BARRIER_NATS
            };
            if same_basin {
                *hits += 1;
                // Without a mode the evidence, not the density, ranks representatives.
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

    let n_raw_clusters = clusters.len();

    // Scale probe count with dimension when budget permits (matching adaptive_walnuts.rs).
    let k_probes = if cfg.max_evals_per_start >= 16 {
        d.clamp(8, 24)
    } else {
        8
    };

    // Score each distinct cluster with entropy-adjusted Laplace ELBO.
    let mut scored: Vec<DiscoveredBasin> = Vec::with_capacity(n_raw_clusters);
    for (cluster, hit_count) in clusters {
        let RawScoutEndpoint {
            mode,
            diag_scale,
            mode_lp,
            converged,
            ..
        } = cluster;
        // Only differences between basins matter, so all of them get the same probes.
        let mut probe_rng = sampling::stream(cfg.seed, PhaseDomain::Pilot, 777, StreamTag::Fit, 2);
        let (elbo, refined_scale, ev) = estimate_basin_elbo(
            target,
            &mode,
            &diag_scale,
            mode_lp,
            k_probes,
            &mut probe_rng,
        );
        evals_used += ev;
        scored.push(DiscoveredBasin {
            mode,
            diag_scale: refined_scale,
            mode_lp,
            elbo,
            weight: 0.0,
            hit_count,
            converged,
        });
    }
    scored.sort_by(|a, b| b.elbo.total_cmp(&a.elbo));

    // Prune spurious dead local traps using the Anneal-verified dominance predicate.
    // Scale threshold with dimension (matching `adaptive_walnuts.rs:582`).
    let best_elbo = scored[0].elbo;
    let thresh_nats = DEAD_TRAP_ELBO_GAP_NATS.max(0.35 * (d as f64));
    let thresh_milli = (thresh_nats * 1000.0) as i64;
    let mut survivors: Vec<DiscoveredBasin> = Vec::with_capacity(scored.len());
    let mut n_pruned_traps = 0_usize;
    for (idx, b) in scored.into_iter().enumerate() {
        if idx == 0 {
            survivors.push(b);
            continue;
        }
        let gap_nats = best_elbo - b.elbo;
        let gap_milli = if gap_nats.is_finite() {
            (gap_nats.clamp(-1e9, 1e9) * 1000.0) as i64
        } else {
            i64::MAX
        };
        if v06_basin_elbo_dominates(gap_milli, thresh_milli, 1) == 1 {
            n_pruned_traps += 1;
        } else {
            survivors.push(b);
        }
    }

    // Softmax weights across surviving basins. The mass of a mode is its Laplace mass, unless
    // that would cost more than the ascents did.
    let affordable = 2 * d * survivors.len() <= cfg.n_starts * cfg.max_evals_per_start;
    let log_mass: Vec<f64> = survivors
        .iter()
        .map(|b| {
            if survivors.len() < 2 || !b.converged || !affordable {
                return b.elbo;
            }
            let (mass, ev) = laplace_log_mass(target, &b.mode, &b.diag_scale, b.mode_lp);
            evals_used += ev;
            mass.unwrap_or(b.elbo)
        })
        .collect();
    let max_e = log_mass.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let raw_w: Vec<f64> = log_mass
        .iter()
        .map(|m| (m - max_e).clamp(-50.0, 0.0).exp())
        .collect();
    let sum_w: f64 = raw_w.iter().sum::<f64>().max(1e-300);
    for (b, w) in survivors.iter_mut().zip(raw_w) {
        b.weight = w / sum_w;
    }

    // Two basins are separate modes if both are stationary, carry comparable mass, lie apart,
    // and every path between them has to cross a barrier that a chain rarely climbs. The
    // measured barrier is a lower bound, so one separated pair is enough: a third mode near the
    // plane between two others hides the barrier of that pair but not those of its own.
    let modes: Vec<&DiscoveredBasin> = survivors
        .iter()
        .filter(|b| b.weight >= 0.05 && b.converged)
        .take(4)
        .collect();
    let mut barrier_nats: Option<f64> = None;
    'pairs: for (i, b) in modes.iter().enumerate() {
        for a in &modes[..i] {
            if basin_distance(a, b) < 2.5 {
                continue;
            }
            let (barrier, used) = separating_barrier(target, a, b, cfg);
            evals_used += used;
            barrier_nats = Some(barrier_nats.map_or(barrier, |m| m.max(barrier)));
            if barrier > MERGE_BARRIER_NATS {
                break 'pairs;
            }
        }
    }
    let multimodal = barrier_nats.is_some_and(|b| b > MERGE_BARRIER_NATS);

    // Fast constant-Hessian probe only for unimodal targets (Gaussian fast path -> ROW-MHMC).
    let constant_hessian = if !multimodal && !survivors.is_empty() {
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

    ScoutReport {
        basins: survivors,
        n_raw_clusters,
        n_pruned_traps,
        multimodal,
        barrier_nats,
        constant_hessian,
        evals_used,
    }
}

/// Keep a variance estimate inside the range where products with it cannot overflow. This is
/// deliberately not a prior on the size of a parameter, which would depend on its units.
fn bounded_scale(v: f64) -> f64 {
    v.clamp(1e-18, 1e18)
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    numenomics_core::simd::dot(a, b)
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
        let (mass, evals) = laplace_log_mass(&t, &m, &[0.1, 5.0, 40.0], 7.0);
        assert!((mass.expect("positive definite") - exact).abs() < 1e-9);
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
}
