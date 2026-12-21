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
    /// `true` iff 2+ genuinely separated basins survive with comparable mass (`weight >= 0.02`).
    pub multimodal: bool,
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
}

/// Lightweight limited-memory BFGS (m = 6) with Armijo backtracking and diagonal inverse-Hessian
/// tracking for one dispersed starting point.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn lbfgs_scout_one<T: Target + ?Sized>(
    target: &T,
    start_idx: usize,
    cfg: ScoutConfig,
) -> RawScoutEndpoint {
    const M: usize = 6;
    let d = target.dim();
    let mut rng = sampling::stream(
        cfg.seed,
        PhaseDomain::Pilot,
        start_idx as u64,
        StreamTag::Fit,
        0,
    );

    // Mix initialization scales across starts: narrow (0.35), medium (1.0), broad (2.0), plus origin for start 0.
    let init_scale = match start_idx % 4 {
        0 if start_idx == 0 => 0.15,
        0 => 0.40,
        1 => 0.90,
        2 => 1.50,
        _ => 2.20,
    };

    let mut x = vec![0.0_f64; d];
    let mut g = vec![0.0_f64; d];
    let mut evals = 0_usize;
    let mut lp = f64::NEG_INFINITY;

    for attempt in 0..4 {
        let sc = init_scale * 0.5_f64.powi(attempt);
        for xi in &mut x {
            *xi = rng.normal_f64() * sc;
        }
        lp = target.log_density_grad(&x, &mut g);
        evals += 1;
        if lp.is_finite() && g.iter().all(|v| v.is_finite()) {
            break;
        }
    }
    if !lp.is_finite() || !g.iter().all(|v| v.is_finite()) {
        // Fallback to origin.
        x.fill(0.0);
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
            };
        }
    }

    let mut best_x = x.clone();
    let mut best_lp = lp;
    let mut best_g_norm = dot(&g, &g).sqrt();

    // L-BFGS history rings (we maximize lp, i.e., minimize f = -lp, so y_k = -(g_{k+1} - g_k)).
    let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(M);
    let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(M);
    let mut rho_hist: Vec<f64> = Vec::with_capacity(M);
    // Running diagonal inverse-Hessian estimate (initialized from secant updates).
    let mut h_diag_num = vec![0.0_f64; d];
    let mut h_diag_den = vec![0.0_f64; d];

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
            if yy > 1e-18 && sy > 1e-18 {
                (sy / yy).clamp(1e-6, 1e4)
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

        // Cap max single-step displacement to prevent shooting into overflow regions.
        let d_norm = dot(&dir, &dir).sqrt();
        let max_step = 4.0 * (d as f64).sqrt();
        if d_norm > max_step {
            let sc = max_step / d_norm;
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
                let sy = dot(&s_vec, &y_vec);
                if sy
                    > 1e-12
                        * (dot(&s_vec, &s_vec) * dot(&y_vec, &y_vec))
                            .sqrt()
                            .max(1e-12)
                {
                    // Accumulate per-coordinate positive secant curvature for diagonal scale estimate.
                    for j in 0..d {
                        let sy_j = s_vec[j] * y_vec[j];
                        if sy_j > 0.0 && sy_j.is_finite() {
                            h_diag_num[j] += s_vec[j] * s_vec[j];
                            h_diag_den[j] += sy_j;
                        }
                    }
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
                    best_g_norm = try_g_norm;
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

    // Build positive per-coordinate scale estimate from secant curvature (fallback to last gamma).
    let fallback_var = if let (Some(sl), Some(yl)) = (s_hist.last(), y_hist.last()) {
        let sy = dot(sl, yl);
        let yy = dot(yl, yl);
        if sy > 1e-12 && yy > 1e-12 {
            (sy / yy).clamp(1e-4, 1e4)
        } else {
            1.0
        }
    } else {
        1.0
    };
    let mut diag_scale = vec![1.0_f64; d];
    for j in 0..d {
        let var_j = if h_diag_den[j] > 1e-12 && h_diag_num[j] > 1e-12 {
            (h_diag_num[j] / h_diag_den[j]).clamp(1e-4, 1e4)
        } else {
            fallback_var
        };
        diag_scale[j] = var_j.sqrt().clamp(1e-2, 1e2);
    }

    RawScoutEndpoint {
        mode: best_x,
        diag_scale,
        mode_lp: best_lp,
        evals,
        valid: best_lp.is_finite(),
        converged: best_g_norm.is_finite() && best_g_norm < 0.05 * (d as f64).sqrt(),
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

    let refined_scale: Vec<f64> = diag_scale
        .iter()
        .map(|&s| (s * best_scale_mult).clamp(1e-3, 1e2))
        .collect();
    (best_elbo, refined_scale, evals)
}

/// Run Phase-0 parallel multi-start basin discovery, entropy-adjusted ELBO scoring,
/// dead-trap pruning, and constant-Hessian screening.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub fn run_parallel_scout<T: Target + Sync + ?Sized>(target: &T, cfg: ScoutConfig) -> ScoutReport {
    let d = target.dim();
    let raw: Vec<RawScoutEndpoint> = if cfg.parallel {
        par_map(cfg.n_starts, |idx| lbfgs_scout_one(target, idx, cfg))
    } else {
        (0..cfg.n_starts)
            .map(|idx| lbfgs_scout_one(target, idx, cfg))
            .collect()
    };

    let mut evals_used: usize = raw.iter().map(|r| r.evals).sum();
    let mut valid_eps: Vec<RawScoutEndpoint> = raw.into_iter().filter(|r| r.valid).collect();
    if valid_eps.is_empty() {
        return ScoutReport {
            basins: Vec::new(),
            n_raw_clusters: 0,
            n_pruned_traps: 0,
            multimodal: false,
            constant_hessian: false,
            evals_used,
        };
    }

    // Sort descending by mode_lp so the highest-density representative anchors each cluster.
    valid_eps.sort_by(|a, b| b.mode_lp.total_cmp(&a.mode_lp));

    // Cluster endpoints: merge two endpoints if their scale-normalized Euclidean distance is
    // < 1.5 OR the midpoint between them has no genuine valley dip (>= min(lp_a, lp_b) - 2.0).
    // Using unscaled L2 rather than RMS avoids 1/sqrt(d) dilution when modes separate along a
    // low-dimensional subspace embedded in higher dimension.
    let mut clusters: Vec<(Vec<f64>, Vec<f64>, f64, usize, bool)> = Vec::new();
    let mut mid = vec![0.0_f64; d];
    for ep in valid_eps {
        let mut merged = false;
        for cl in &mut clusters {
            let mut l2_sq = 0.0_f64;
            for j in 0..d {
                let sc = cl.1[j].max(ep.diag_scale[j]).max(1e-2);
                let diff = (ep.mode[j] - cl.0[j]) / sc;
                l2_sq += diff * diff;
            }
            let l2_sep = l2_sq.sqrt();
            let same_basin = if l2_sep < 1.5 {
                true
            } else {
                // Midpoint valley test (1 density eval): no barrier => same basin.
                for j in 0..d {
                    mid[j] = 0.5 * (cl.0[j] + ep.mode[j]);
                }
                let lp_mid = target.log_density(&mid);
                evals_used += 1;
                lp_mid.is_finite() && lp_mid >= cl.2.min(ep.mode_lp) - 2.0
            };
            if same_basin {
                cl.3 += 1;
                merged = true;
                break;
            }
        }
        if !merged {
            clusters.push((ep.mode, ep.diag_scale, ep.mode_lp, 1, ep.converged));
        }
    }

    let n_raw_clusters = clusters.len();
    let mut elbo_rng = sampling::stream(cfg.seed, PhaseDomain::Pilot, 777, StreamTag::Fit, 2);

    // Scale probe count with dimension when budget permits (matching adaptive_walnuts.rs).
    let k_probes = if cfg.max_evals_per_start >= 16 {
        d.clamp(8, 24)
    } else {
        8
    };

    // Score each distinct cluster with entropy-adjusted Laplace ELBO.
    let mut scored: Vec<DiscoveredBasin> = Vec::with_capacity(n_raw_clusters);
    for (mode, diag_scale, mode_lp, hit_count, converged) in clusters {
        let (elbo, refined_scale, ev) =
            estimate_basin_elbo(target, &mode, &diag_scale, mode_lp, k_probes, &mut elbo_rng);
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

    // Softmax weights across surviving basins.
    let max_e = survivors[0].elbo;
    let raw_w: Vec<f64> = survivors
        .iter()
        .map(|b| (b.elbo - max_e).clamp(-50.0, 0.0).exp())
        .collect();
    let sum_w: f64 = raw_w.iter().sum::<f64>().max(1e-300);
    for (b, w) in survivors.iter_mut().zip(raw_w) {
        b.weight = w / sum_w;
    }

    // Verify genuine multimodality: at least 2 converged stationary modes with comparable mass
    // (`weight >= 0.05`), genuine scale-normalized L2 separation (`l2_sep >= 2.5`), and a deep
    // valley barrier (`> 6.0 nats`) so curved unimodal funnel ridges never falsely trigger
    // MultiChartBridge, while subspace-separated modes in higher dimension are not diluted by
    // `1/sqrt(d)`.
    let mut multimodal = false;
    if survivors.len() >= 2
        && survivors[1].weight >= 0.05
        && survivors[0].converged
        && survivors[1].converged
    {
        let mut l2_sq = 0.0_f64;
        for j in 0..d {
            let sc = survivors[0].diag_scale[j]
                .max(survivors[1].diag_scale[j])
                .max(1e-2);
            let diff = (survivors[0].mode[j] - survivors[1].mode[j]) / sc;
            l2_sq += diff * diff;
            mid[j] = 0.5 * (survivors[0].mode[j] + survivors[1].mode[j]);
        }
        let l2_sep = l2_sq.sqrt();
        if l2_sep >= 2.5 {
            let lp_mid = target.log_density(&mid);
            evals_used += 1;
            if !lp_mid.is_finite() || lp_mid < survivors[0].mode_lp.min(survivors[1].mode_lp) - 6.0
            {
                multimodal = true;
            }
        }
    }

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
        constant_hessian,
        evals_used,
    }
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
}
