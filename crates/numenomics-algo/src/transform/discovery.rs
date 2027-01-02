//! Phase 1A typical-set scouting and Phase 1B black-box funnel discovery.
//!
//! Owns [`Phase1Options`], `ScoutSummary`, feasible-start fallback probing,
//! physical-unit diagonal precision estimation, and low-d / high-d funnel discovery.

use numenomics_core::oracle::{EvalOutcome, GradEvaluator, OracleError};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::simd::dot;
use numenomics_core::special::log_add_exp;
use serde::{Deserialize, Serialize};

use super::CountingEval;
use super::funnel::{FunnelChild, FunnelTransform};
use super::{STAGE_FUNNEL, STAGE_SCOUT, stage_chain_id};

// ============================================================================
// Phase 1 Builder: Scout -> Funnel -> Chart -> Whiten -> Shear
// ============================================================================

/// Options controlling Phase 1 geometry construction.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Phase1Options {
    /// Whether to run Phase 1B black-box funnel discovery (`T_nc`).
    pub enable_funnel_transform: bool,
    /// Whether to run Phase 1C isolated ridge shear (`T_qtm`).
    pub enable_quadratic_shear: bool,
    /// Optional evaluation cap (0 = automatic budget).
    pub max_evals: usize,
}

impl Default for Phase1Options {
    fn default() -> Self {
        Self {
            enable_funnel_transform: true,
            enable_quadratic_shear: true,
            max_evals: 0,
        }
    }
}

/// Output of Phase 1A typical-set scout.
pub(super) struct ScoutSummary {
    pub(super) center: Vec<f64>,
    pub(super) center_lp: f64,
    pub(super) center_grad: Vec<f64>,
    pub(super) scales: Vec<f64>,
    pub(super) probe_eligible: Vec<bool>,
    pub(super) starts: Vec<Vec<f64>>,
    pub(super) diag_prec_est: Vec<f64>,
    pub(super) init_grad_inf: f64,
}

/// Model-agnostic fallback feasible-start finder invoked ONLY when the initial origin-centered
/// scout finds zero finite points (e.g., hard-wall domain constraints or shifted priors).
///
/// 1. Coordinate-axis rays `±c * e_j` for `c in [1.0, 3.0, 6.0, 12.0]`, scanning `j = 0..dim`
///    in deterministic order and stopping immediately on the first finite point (`O(d)` evals).
/// 2. Expanding-scale isotropic Gaussian draws (`sigma in [1.0, 3.0, 8.0, 20.0]`, 16 draws each)
///    from a disjoint Philox substream.
fn find_feasible_start_fallback<E: GradEvaluator>(
    eval: &mut CountingEval<'_, E>,
    dim: usize,
    seed: u64,
    theta_out: &mut [f64],
    grad_out: &mut [f64],
) -> Result<Option<f64>, OracleError> {
    // 1. Coordinate-axis rays ±c * e_j for c in [1.0, 3.0, 6.0, 12.0].
    theta_out.fill(0.0);
    for &c in &[1.0_f64, 3.0, 6.0, 12.0] {
        for j in 0..dim {
            theta_out[j] = c;
            if let EvalOutcome::Finite(v) = eval.eval_grad(theta_out, grad_out)? {
                return Ok(Some(v));
            }
            theta_out[j] = -c;
            if let EvalOutcome::Finite(v) = eval.eval_grad(theta_out, grad_out)? {
                return Ok(Some(v));
            }
            theta_out[j] = 0.0;
        }
    }

    // 2. Expanding-scale isotropic Gaussian draws (16 draws per sigma).
    let mut rng = Substream::new(
        seed,
        PhaseDomain::Pilot,
        stage_chain_id(STAGE_SCOUT, 0x000F_0000),
        0,
    );
    for &sigma in &[1.0_f64, 3.0, 8.0, 20.0] {
        for _ in 0..16 {
            for x in theta_out.iter_mut() {
                *x = rng.normal_f64() * sigma;
            }
            if let EvalOutcome::Finite(v) = eval.eval_grad(theta_out, grad_out)? {
                return Ok(Some(v));
            }
        }
    }

    Ok(None)
}

/// Phase 1A: Bounded typical-set scout (`STAGE_SCOUT`, 2-4 starts, <= 8 trust-region steps).
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub(super) fn run_typical_set_scout<E: GradEvaluator>(
    eval: &mut CountingEval<'_, E>,
    dim: usize,
    seed: u64,
) -> Result<ScoutSummary, OracleError> {
    let n_starts = if dim <= 64 { 4 } else { 2 };
    let mut visited: Vec<Vec<f64>> = Vec::new();
    let mut best_lp = f64::NEG_INFINITY;
    let mut best_center: Vec<f64> = Vec::new();
    let mut best_grad: Vec<f64> = Vec::new();
    let mut max_abs_grad = vec![0.0_f64; dim];
    let mut grad_sq_sum = vec![0.0_f64; dim];
    let mut grad_count = 0_usize;
    let mut starts_out: Vec<Vec<f64>> = Vec::with_capacity(n_starts);
    let mut init_grad_inf = 1.0_f64;

    let mut grad = vec![0.0; dim];
    let mut cand = vec![0.0; dim];
    let mut cand_grad = vec![0.0; dim];

    let mut record_and_ascend = |eval: &mut CountingEval<'_, E>,
                                 theta: &mut [f64],
                                 grad: &mut [f64],
                                 mut lp: f64,
                                 record_init_grad: bool|
     -> Result<(), OracleError> {
        if record_init_grad {
            init_grad_inf = grad.iter().map(|g| g.abs()).fold(1.0_f64, f64::max);
        }

        visited.push(theta.to_vec());
        if visited.len() == 1 || lp.total_cmp(&best_lp).is_ge() {
            best_lp = lp;
            best_center.clear();
            best_center.extend_from_slice(theta);
            best_grad.clear();
            best_grad.extend_from_slice(grad);
        }
        for j in 0..dim {
            let ag = grad[j].abs();
            if ag > max_abs_grad[j] {
                max_abs_grad[j] = ag;
            }
            grad_sq_sum[j] += ag * ag;
        }
        grad_count += 1;

        // Up to 8 trust-region-capped ascent steps (never collapsing into a degenerate funnel neck).
        let mut trust_radius = 1.0_f64;
        for _step in 0..8 {
            let g_norm = dot(grad, grad).sqrt();
            if g_norm < 1e-6 || !g_norm.is_finite() {
                break;
            }
            let step_scale = (trust_radius / g_norm).min(1.0);
            let mut accepted = false;
            let mut alpha = step_scale;
            for _bt in 0..4 {
                for j in 0..dim {
                    cand[j] = theta[j] + alpha * grad[j];
                }
                if let EvalOutcome::Finite(lp_c) = eval.eval_grad(&cand, &mut cand_grad)?
                    && lp_c > lp
                {
                    theta.copy_from_slice(&cand);
                    grad.copy_from_slice(&cand_grad);
                    lp = lp_c;
                    accepted = true;
                    break;
                }
                alpha *= 0.35;
            }
            if accepted {
                visited.push(theta.to_vec());
                if lp.total_cmp(&best_lp).is_ge() {
                    best_lp = lp;
                    best_center.clear();
                    best_center.extend_from_slice(theta);
                    best_grad.clear();
                    best_grad.extend_from_slice(grad);
                }
                for j in 0..dim {
                    let ag = grad[j].abs();
                    if ag > max_abs_grad[j] {
                        max_abs_grad[j] = ag;
                    }
                    grad_sq_sum[j] += ag * ag;
                }
                grad_count += 1;
                trust_radius = (trust_radius * 1.25).min(2.0);
            } else {
                trust_radius *= 0.5;
                if trust_radius < 1e-3 {
                    break;
                }
            }
        }
        starts_out.push(theta.to_vec());
        Ok(())
    };

    let mut any_found = false;
    for s in 0..n_starts {
        let mut rng = Substream::new(
            seed,
            PhaseDomain::Pilot,
            stage_chain_id(STAGE_SCOUT, s as u32),
            0,
        );
        // Find a finite overdispersed start.
        let mut theta = vec![0.0; dim];
        let mut lp = f64::NEG_INFINITY;
        let mut found = false;
        for attempt in 0..16 {
            let spread = if s == 0 && attempt == 0 {
                // Tiny deterministic jitter off exact [0.0; d] for d <= 64 so symmetric origin
                // saddles never falsely report g_norm == 0 -> converged = true.
                if dim <= 64 { 1e-2 } else { 0.0 }
            } else if attempt < 4 {
                1.5 / ((dim as f64) / 10.0).sqrt().max(1.0)
            } else {
                0.25 / ((dim as f64) / 10.0).sqrt().max(1.0)
            };
            for x in &mut theta {
                *x = rng.normal_f64() * spread;
            }
            if let EvalOutcome::Finite(v) = eval.eval_grad(&theta, &mut grad)? {
                lp = v;
                found = true;
                break;
            }
        }
        if !found {
            continue;
        }
        any_found = true;
        record_and_ascend(eval, &mut theta, &mut grad, lp, s == 0)?;
    }

    // Fallback: ONLY when the initial scout found zero finite points.
    if !any_found {
        let mut theta = vec![0.0; dim];
        if let Some(lp) = find_feasible_start_fallback(eval, dim, seed, &mut theta, &mut grad)? {
            record_and_ascend(eval, &mut theta, &mut grad, lp, true)?;
        }
    }

    if visited.is_empty() {
        return Err(OracleError::DomainError {
            message: "Cascade Phase 1A scout failed to find any finite point".to_owned(),
        });
    }

    // Typical-set center: best visited scout point (with cached lp and gradient).
    let center = best_center;
    let center_lp = best_lp;
    let center_grad = best_grad;

    // Unit-equivariant coordinate scales s_k (NO absolute clip!).
    let n_v = visited.len() as f64;
    let mut scales = vec![1.0; dim];
    let mut probe_eligible = vec![false; dim];
    let mut diag_prec_est = vec![1.0; dim];

    for j in 0..dim {
        let mean_j = visited.iter().map(|v| v[j]).sum::<f64>() / n_v;
        let var_j = if visited.len() > 1 {
            visited
                .iter()
                .map(|v| (v[j] - mean_j) * (v[j] - mean_j))
                .sum::<f64>()
                / (n_v - 1.0)
        } else {
            0.0
        };
        let sd_j = var_j.sqrt();
        if sd_j > 0.0 && sd_j.is_finite() {
            scales[j] = sd_j;
            probe_eligible[j] = true;
            diag_prec_est[j] = 1.0 / (sd_j * sd_j);
        } else if max_abs_grad[j] > 0.0 && max_abs_grad[j].is_finite() {
            let inv_g = 1.0 / max_abs_grad[j];
            scales[j] = inv_g;
            probe_eligible[j] = true;
            diag_prec_est[j] = max_abs_grad[j] * max_abs_grad[j];
        } else {
            scales[j] = 1.0;
            probe_eligible[j] = false;
            diag_prec_est[j] = 1.0;
        }
        if grad_count > 0 && grad_sq_sum[j] > 0.0 {
            let rms_g = (grad_sq_sum[j] / (grad_count as f64)).sqrt();
            if rms_g.is_finite() && rms_g > 0.0 && !var_j.is_normal() {
                diag_prec_est[j] = rms_g * rms_g;
            }
        }
    }

    Ok(ScoutSummary {
        center,
        center_lp,
        center_grad,
        scales,
        probe_eligible,
        starts: starts_out,
        diag_prec_est,
        init_grad_inf,
    })
}

/// Fit `P_ii(x) ~ A * exp(-2 alpha x) + B` (`A > 0, B >= 0`) on 5 strictly monotonic points
/// `(xs, ys)` (`ys > 0`), returning `(alpha, log_a, log_b_opt, r2)`.
fn fit_precision_exp_plus_const(
    xs: &[f64; 5],
    ys: &[f64; 5],
) -> Option<(f64, f64, Option<f64>, f64)> {
    let mut log_ys = [0.0; 5];
    for m in 0..5 {
        if !ys[m].is_finite() || ys[m] <= 0.0 {
            return None;
        }
        log_ys[m] = ys[m].ln();
    }
    let mean_x = xs.iter().sum::<f64>() / 5.0;
    let var_x: f64 = xs.iter().map(|&x| (x - mean_x) * (x - mean_x)).sum();
    if var_x <= 0.0 || !var_x.is_finite() {
        return None;
    }
    let mean_ly = log_ys.iter().sum::<f64>() / 5.0;
    let ss_tot: f64 = log_ys
        .iter()
        .map(|&ly| (ly - mean_ly) * (ly - mean_ly))
        .sum();
    if ss_tot <= 1e-18 || !ss_tot.is_finite() {
        return None;
    }

    // Helper: given B in [0, min_y), fit log(y - B) = log_a - 2*alpha*x by OLS,
    // and return (sse_log_y, alpha, log_a).
    let eval_b = |b: f64| -> (f64, f64, f64) {
        let mut z = [0.0; 5];
        for m in 0..5 {
            let diff = ys[m] - b;
            if diff <= 0.0 || !diff.is_finite() {
                return (f64::INFINITY, 0.0, 0.0);
            }
            z[m] = diff.ln();
        }
        let mean_z = z.iter().sum::<f64>() / 5.0;
        let cov_xz: f64 = xs
            .iter()
            .zip(z.iter())
            .map(|(&x, &zm)| (x - mean_x) * (zm - mean_z))
            .sum();
        let slope = cov_xz / var_x;
        let alpha = -0.5 * slope;
        let log_a = mean_z - slope * mean_x;
        let mut sse = 0.0;
        for m in 0..5 {
            let pred_log = if b > 0.0 {
                log_add_exp(log_a - 2.0 * alpha * xs[m], b.ln())
            } else {
                log_a - 2.0 * alpha * xs[m]
            };
            let err = log_ys[m] - pred_log;
            sse += err * err;
        }
        (sse, alpha, log_a)
    };

    // 1. Exact B = 0 fit (early-exit only when machine-precision pure exponential).
    let (sse0, alpha0, log_a0) = eval_b(0.0);
    let r2_0 = 1.0 - sse0 / ss_tot;
    if sse0 <= 1e-12 * ss_tot && alpha0.is_finite() && log_a0.is_finite() {
        return Some((alpha0, log_a0, None, r2_0));
    }

    // 2. 1D golden-section search over B in [0, 0.999 * min_y].
    let min_y = ys.iter().copied().fold(f64::INFINITY, f64::min);
    let mut lo = 0.0_f64;
    let mut hi = 0.999 * min_y;
    let inv_phi = 0.5 * (5.0_f64.sqrt() - 1.0);
    let mut c = hi - inv_phi * (hi - lo);
    let mut d = lo + inv_phi * (hi - lo);
    let mut fc = eval_b(c).0;
    let mut fd = eval_b(d).0;
    for _ in 0..48 {
        if fc < fd {
            hi = d;
            d = c;
            fd = fc;
            c = hi - inv_phi * (hi - lo);
            fc = eval_b(c).0;
        } else {
            lo = c;
            c = d;
            fc = fd;
            d = lo + inv_phi * (hi - lo);
            fd = eval_b(d).0;
        }
    }
    let b_best = f64::midpoint(lo, hi);
    let (sse_b, alpha_b, log_a_b) = eval_b(b_best);
    let r2_b = 1.0 - sse_b / ss_tot;

    // Snap to exact B = 0 only if B > 0 does not meaningfully reduce SSE or is negligible.
    if sse_b >= 0.5 * sse0 || b_best <= 1e-6 * min_y {
        if alpha0.is_finite() && log_a0.is_finite() {
            Some((alpha0, log_a0, None, r2_0))
        } else {
            None
        }
    } else if alpha_b.is_finite() && log_a_b.is_finite() && b_best > 0.0 {
        Some((alpha_b, log_a_b, Some(b_best.ln()), r2_b))
    } else {
        None
    }
}

/// Estimate diagonal precision vector `P_ii(theta)` via Rademacher or coordinate central-diff.
pub(super) fn estimate_diag_precision_at<E: GradEvaluator>(
    eval: &mut CountingEval<'_, E>,
    theta: &[f64],
    scales: &[f64],
    rng: &mut Substream,
    use_exact_coords: bool,
) -> Result<Option<Vec<f64>>, OracleError> {
    let d = theta.len();
    let mut g_plus = vec![0.0; d];
    let mut g_minus = vec![0.0; d];
    let mut pt = theta.to_vec();

    if use_exact_coords {
        let mut prec = vec![0.0; d];
        for i in 0..d {
            let h = (1e-4 * scales[i].max(theta[i].abs()).max(1e-2)).clamp(1e-6, 1e-2);
            pt[i] = theta[i] + h;
            let r_p = eval.eval_grad(&pt, &mut g_plus)?;
            pt[i] = theta[i] - h;
            let r_m = eval.eval_grad(&pt, &mut g_minus)?;
            pt[i] = theta[i];
            match (r_p, r_m) {
                (EvalOutcome::Finite(_), EvalOutcome::Finite(_)) => {
                    prec[i] = -(g_plus[i] - g_minus[i]) / (2.0 * h);
                }
                _ => return Ok(None),
            }
        }
        return Ok(Some(prec));
    }

    // Hutchinson/Rademacher diagonal estimator (4 probes = 8 grad evals).
    let n_probes = 4_usize;
    let mut acc = vec![0.0; d];
    let mut v = vec![0.0; d];
    for _ in 0..n_probes {
        for j in 0..d {
            v[j] = if rng.uniform_f64() < 0.5 { 1.0 } else { -1.0 };
        }
        let h = 1e-4;
        for j in 0..d {
            pt[j] = theta[j] + h * v[j];
        }
        let r_p = eval.eval_grad(&pt, &mut g_plus)?;
        for j in 0..d {
            pt[j] = theta[j] - h * v[j];
        }
        let r_m = eval.eval_grad(&pt, &mut g_minus)?;
        match (r_p, r_m) {
            (EvalOutcome::Finite(_), EvalOutcome::Finite(_)) => {
                for j in 0..d {
                    let hv_j = -(g_plus[j] - g_minus[j]) / (2.0 * h);
                    acc[j] += v[j] * hv_j;
                }
            }
            _ => return Ok(None),
        }
    }
    #[allow(clippy::cast_precision_loss)]
    for x in &mut acc {
        *x /= n_probes as f64;
    }
    Ok(Some(acc))
}

/// Phase 1B: Single-budget black-box funnel discovery (`STAGE_FUNNEL`).
///
/// Charges all funnel probing work (prescreen, 5-point stencils, hub demotion, Laplace anchor
/// fitting, and deep-neck location coupling) against a single shared `funnel_budget`.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub(super) fn discover_funnel_transform<E: GradEvaluator>(
    eval: &mut CountingEval<'_, E>,
    scout: &ScoutSummary,
    seed: u64,
    funnel_budget: usize,
) -> Result<FunnelTransform, OracleError> {
    let d = scout.center.len();
    if d < 2 || funnel_budget < 4 {
        return Ok(FunnelTransform::identity(d));
    }
    let start_evals = eval.eval_count;
    let prescreen_budget = (4 * d).min(256).min(funnel_budget);
    let mut rng = Substream::new(seed, PhaseDomain::Pilot, stage_chain_id(STAGE_FUNNEL, 0), 0);

    // 1. Pre-screen candidate parents (capped at top-16 scout variance when d > 32,
    // and top-8 candidate parents after 2-point curvature-variation pre-screen).
    let mut candidate_coords: Vec<usize> = (0..d).filter(|&k| scout.probe_eligible[k]).collect();
    if candidate_coords.len() > 16 {
        candidate_coords.sort_by(|&a, &b| scout.scales[b].total_cmp(&scout.scales[a]));
        candidate_coords.truncate(16);
    }

    // Fast 2-point Rademacher curvature-variation pre-screen capped at <= min(4d, 256) grad evals.
    // Uses 1 paired Rademacher probe (with v_k = 0) at +/- 1.5 * s_k (4 grad evals per parent),
    // so all d <= 64 candidates are screened within min(4d, 256) evals, and non-funnel targets
    // exit immediately without running any 5-point stencil.
    let mut prescreen_scores: Vec<(usize, f64)> = Vec::new();
    let mut g_p = vec![0.0; d];
    let mut g_m = vec![0.0; d];
    let mut pt = scout.center.clone();
    let mut p_plus = vec![0.0; d];
    let mut p_minus = vec![0.0; d];

    let mut base_rad = vec![0.0; d];
    for x in &mut base_rad {
        *x = if rng.uniform_f64() < 0.5 { 1.0 } else { -1.0 };
    }

    for &k in &candidate_coords {
        if eval.eval_count.saturating_sub(start_evals) + 4 > prescreen_budget {
            break;
        }
        p_plus.fill(0.0);
        p_minus.fill(0.0);
        let mut ok = true;
        for (sign, target) in [(1.5_f64, &mut p_plus), (-1.5_f64, &mut p_minus)] {
            let h = 1e-4;
            for j in 0..d {
                let vj = if j == k { 0.0 } else { base_rad[j] };
                pt[j] = scout.center[j] + h * vj;
            }
            pt[k] = scout.center[k] + sign * scout.scales[k];
            let rp = eval.eval_grad(&pt, &mut g_p)?;
            for j in 0..d {
                let vj = if j == k { 0.0 } else { base_rad[j] };
                pt[j] = scout.center[j] - h * vj;
            }
            pt[k] = scout.center[k] + sign * scout.scales[k];
            let rm = eval.eval_grad(&pt, &mut g_m)?;
            if matches!((rp, rm), (EvalOutcome::Finite(_), EvalOutcome::Finite(_))) {
                for j in 0..d {
                    if j != k {
                        target[j] = (-(g_p[j] - g_m[j]) / (2.0 * h)) * base_rad[j];
                    }
                }
            } else {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        let mut max_delta = 0.0_f64;
        for i in 0..d {
            if i == k {
                continue;
            }
            if p_plus[i] > 0.0 && p_minus[i] > 0.0 {
                let delta = (p_plus[i].ln() - p_minus[i].ln()).abs();
                if delta.is_finite() && delta > max_delta {
                    max_delta = delta;
                }
            }
        }
        if max_delta > 0.5 {
            prescreen_scores.push((k, max_delta));
        }
    }

    if prescreen_scores.is_empty() {
        return Ok(FunnelTransform::identity(d));
    }
    prescreen_scores.sort_by(|a, b| b.1.total_cmp(&a.1));
    prescreen_scores.truncate(4);

    // 2. Physical-unit 5-point stencil theta_k(t) = theta_k^(0) + t * s_k, t in {-2,-1,0,1,2}.
    // Use exact coordinate diagonal Hessian for small d <= 16, else 4-probe Rademacher.
    #[allow(clippy::items_after_statements)]
    struct CandidateEdge {
        parent: usize,
        child: usize,
        alpha: f64,
        log_a: f64,
        log_b: Option<f64>,
        r2: f64,
        strength: f64, // s_k * |d/d(theta_k) log P_ii|
    }

    let mut parent_stencils: Vec<(usize, [f64; 5], Vec<[f64; 5]>)> = Vec::new();
    let use_exact = d <= 16;

    for &(k, _) in &prescreen_scores {
        let used = eval.eval_count.saturating_sub(start_evals);
        let exact_this = use_exact && used + 10 * d <= funnel_budget;
        let est_cost = if exact_this { 10 * d } else { 40 };
        if used + est_cost > funnel_budget {
            break;
        }
        let ts = [-2.0_f64, -1.0, 0.0, 1.0, 2.0];
        let mut xs = [0.0; 5];
        let mut p_table = vec![[0.0; 5]; d];
        let mut ok = true;
        for (m, &t) in ts.iter().enumerate() {
            let mut st = scout.center.clone();
            st[k] += t * scout.scales[k];
            xs[m] = st[k];
            let mut probe_rng = Substream::new(
                seed,
                PhaseDomain::Pilot,
                stage_chain_id(STAGE_FUNNEL, (k as u32) + 1),
                0,
            );
            if let Some(prec) =
                estimate_diag_precision_at(eval, &st, &scout.scales, &mut probe_rng, exact_this)?
            {
                for i in 0..d {
                    p_table[i][m] = prec[i];
                }
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            parent_stencils.push((k, xs, p_table));
        }
    }

    if parent_stencils.is_empty() {
        return Ok(FunnelTransform::identity(d));
    }

    // Lookup for reverse sensitivity s_i * |d/d(theta_i) log P_kk|.
    let sensitivity = |p_idx: usize, c_idx: usize| -> f64 {
        for (k, _xs, p_table) in &parent_stencils {
            if *k == p_idx {
                let ym = p_table[c_idx][0];
                let yp = p_table[c_idx][4];
                if ym > 0.0 && yp > 0.0 {
                    // s_k * |(log P(+2) - log P(-2)) / (4 s_k)| = |log P(+2) - log P(-2)| / 4
                    return (yp.ln() - ym.ln()).abs() * 0.25;
                }
            }
        }
        0.0
    };

    let mut edges: Vec<CandidateEdge> = Vec::new();
    for &(k, ref xs, ref p_table) in &parent_stencils {
        for i in 0..d {
            if i == k {
                continue;
            }
            let ys = &p_table[i];
            if ys.iter().any(|&v| !v.is_finite() || v <= 0.0) {
                continue;
            }
            // 1. Strict 5-point monotonicity.
            let strictly_inc = ys.windows(2).all(|w| w[1] > w[0]);
            let strictly_dec = ys.windows(2).all(|w| w[1] < w[0]);
            if !strictly_inc && !strictly_dec {
                continue;
            }
            let log_p_m2 = ys[0].ln();
            let log_p_0 = ys[2].ln();
            let log_p_p2 = ys[4].ln();
            let delta = log_p_p2 - log_p_m2;
            if delta.abs() <= 1.5 {
                continue;
            }
            // 2. One-sided non-concavity: log P(+2) + log P(-2) - 2 log P(0) >= -0.35 |delta|.
            if log_p_p2 + log_p_m2 - 2.0 * log_p_0 < -0.35 * delta.abs() {
                continue;
            }
            // 3. Physical-unit fit P_ii(theta_k) ~ A_i e^{-2 alpha_i theta_k} + B_i, R^2 >= 0.90.
            let Some((alpha, log_a, log_b, r2)) = fit_precision_exp_plus_const(xs, ys) else {
                continue;
            };
            if r2 < 0.90 || !alpha.is_finite() || alpha.abs() < 1e-4 {
                continue;
            }
            // 4. Unit-invariant asymmetry: s_k |d_k log P_ii| > 3 s_i |d_i log P_kk|.
            let fwd_sens = delta.abs() * 0.25;
            let rev_sens = sensitivity(i, k);
            if fwd_sens <= 3.0 * rev_sens {
                continue;
            }
            edges.push(CandidateEdge {
                parent: k,
                child: i,
                alpha,
                log_a,
                log_b,
                r2,
                strength: fwd_sens,
            });
        }
    }

    if edges.is_empty() {
        return Ok(FunnelTransform::identity(d));
    }

    // Greedy descending cycle-free DAG selection (at most one scale parent per child).
    edges.sort_by(|a, b| b.strength.total_cmp(&a.strength));
    let mut parent_of: Vec<Option<usize>> = vec![None; d];
    let mut selected: Vec<CandidateEdge> = Vec::new();
    for edge in edges {
        if parent_of[edge.child].is_some() {
            continue;
        }
        // Check cycle: walk ancestors of `edge.parent`; if we reach `edge.child`, reject.
        let mut cur = Some(edge.parent);
        let mut creates_cycle = false;
        while let Some(node) = cur {
            if node == edge.child {
                creates_cycle = true;
                break;
            }
            cur = parent_of[node];
        }
        if !creates_cycle {
            parent_of[edge.child] = Some(edge.parent);
            selected.push(edge);
        }
    }

    if selected.is_empty() {
        return Ok(FunnelTransform::identity(d));
    }

    // Demote shared hierarchical location hubs (e.g. group mean `mu` coupled to J >= 2 leaves
    // with H_{mu,mu} ~ sum_j |H_{mu,j}|) from C back into R so only true scale-children remain
    // in C and hubs become location parents in R.
    let mut parent_list: Vec<usize> = selected.iter().map(|e| e.parent).collect();
    parent_list.sort_unstable();
    parent_list.dedup();
    let mut demoted = vec![false; d];
    for &k in &parent_list {
        let mut ch_idx: Vec<usize> = selected
            .iter()
            .enumerate()
            .filter(|(_, e)| e.parent == k)
            .map(|(idx, _)| idx)
            .collect();
        if ch_idx.len() < 3 {
            continue;
        }
        let avg_alpha =
            ch_idx.iter().map(|&idx| selected[idx].alpha).sum::<f64>() / (ch_idx.len() as f64);
        let mut theta_neck = scout.center.clone();
        theta_neck[k] += if avg_alpha > 0.0 {
            -2.0 * scout.scales[k]
        } else {
            2.0 * scout.scales[k]
        };
        let eval_neck_prec = |e: &CandidateEdge| -> f64 {
            let log_p = match e.log_b {
                None => e.log_a - 2.0 * e.alpha * theta_neck[k],
                Some(lb) => log_add_exp(e.log_a - 2.0 * e.alpha * theta_neck[k], lb),
            };
            log_p.exp()
        };
        // Sort candidate children descending by deep-neck precision (a shared hub of J leaves
        // has ~J times higher precision than each leaf).
        ch_idx.sort_by(|&a, &b| {
            eval_neck_prec(&selected[b]).total_cmp(&eval_neck_prec(&selected[a]))
        });
        let n_check = ch_idx.len().min(3);
        for &cand_edge_idx in ch_idx.iter().take(n_check) {
            if eval.eval_count.saturating_sub(start_evals) + 2 > funnel_budget {
                break;
            }
            let a = selected[cand_edge_idx].child;
            let p_aa = eval_neck_prec(&selected[cand_edge_idx]);
            if !p_aa.is_finite() || p_aa <= 0.0 {
                continue;
            }
            let h = (1e-4 * scout.scales[a].max(theta_neck[a].abs()).max(1e-2)).clamp(1e-6, 1e-2);
            let mut pt_p = theta_neck.clone();
            let mut pt_m = theta_neck.clone();
            pt_p[a] += h;
            pt_m[a] -= h;
            let rp = eval.eval_grad(&pt_p, &mut g_p)?;
            let rm = eval.eval_grad(&pt_m, &mut g_m)?;
            if !matches!((rp, rm), (EvalOutcome::Finite(_), EvalOutcome::Finite(_))) {
                continue;
            }
            let mut strong_neighbors = 0_usize;
            let mut sum_abs_h = 0.0_f64;
            for &other_idx in &ch_idx {
                let j = selected[other_idx].child;
                if j == a || demoted[j] {
                    continue;
                }
                let h_ja = ((g_p[j] - g_m[j]) / (2.0 * h)).abs();
                let p_jj = eval_neck_prec(&selected[other_idx]);
                if h_ja.is_finite() && p_jj > 0.0 && p_jj.is_finite() {
                    let corr = h_ja / (p_aa * p_jj).sqrt();
                    if corr > 0.20 {
                        strong_neighbors += 1;
                        sum_abs_h += h_ja;
                    }
                }
            }
            if strong_neighbors >= 2 && (sum_abs_h / p_aa) > 0.50 {
                demoted[a] = true;
            }
        }
    }
    selected.retain(|e| !demoted[e.child]);

    if selected.is_empty() {
        return Ok(FunnelTransform::identity(d));
    }

    // Rebuild parent_of after hub demotion.
    let mut parent_of_post: Vec<Option<usize>> = vec![None; d];
    for e in &selected {
        parent_of_post[e.child] = Some(e.parent);
    }

    // Pass 2 (3-level nested funnel DAG discovery, e.g. hyper_sd -> group_sd_j -> theta_jk):
    // Probe newly discovered Pass-1 children as candidate parents of unassigned coordinates
    // while reserving >= 40% of funnel_budget for Laplace anchor fitting & location discovery.
    let pass2_eval_cap = (funnel_budget * 3) / 5;
    let mut probed_parents = vec![false; d];
    for &(k, _, _) in &parent_stencils {
        probed_parents[k] = true;
    }
    let mut pass2_candidates: Vec<usize> = selected
        .iter()
        .map(|e| e.child)
        .filter(|&c| !probed_parents[c])
        .collect();
    pass2_candidates.sort_unstable();
    pass2_candidates.dedup();
    pass2_candidates.truncate(8);

    if !pass2_candidates.is_empty()
        && eval.eval_count.saturating_sub(start_evals) + 8 <= pass2_eval_cap
    {
        let mut pass2_prescreen: Vec<(usize, f64, f64)> = Vec::new();
        for &k in &pass2_candidates {
            if eval.eval_count.saturating_sub(start_evals) + 4 > pass2_eval_cap {
                break;
            }
            let eff_scale = scout.scales[k].clamp(0.5, 5.0);
            let mut p_plus = vec![0.0; d];
            let mut p_minus = vec![0.0; d];
            let mut ok = true;
            for (sign, target) in [(1.5_f64, &mut p_plus), (-1.5_f64, &mut p_minus)] {
                let h = 1e-4;
                for j in 0..d {
                    let vj = if j == k { 0.0 } else { base_rad[j] };
                    pt[j] = scout.center[j] + h * vj;
                }
                pt[k] = scout.center[k] + sign * eff_scale;
                let rp = eval.eval_grad(&pt, &mut g_p)?;
                for j in 0..d {
                    let vj = if j == k { 0.0 } else { base_rad[j] };
                    pt[j] = scout.center[j] - h * vj;
                }
                pt[k] = scout.center[k] + sign * eff_scale;
                let rm = eval.eval_grad(&pt, &mut g_m)?;
                if matches!((rp, rm), (EvalOutcome::Finite(_), EvalOutcome::Finite(_))) {
                    for j in 0..d {
                        if j != k {
                            target[j] = (-(g_p[j] - g_m[j]) / (2.0 * h)) * base_rad[j];
                        }
                    }
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            let mut max_delta = 0.0_f64;
            for i in 0..d {
                if i == k || parent_of_post[i].is_some() || demoted[i] {
                    continue;
                }
                if p_plus[i] > 0.0 && p_minus[i] > 0.0 {
                    let delta = (p_plus[i].ln() - p_minus[i].ln()).abs();
                    if delta.is_finite() && delta > max_delta {
                        max_delta = delta;
                    }
                }
            }
            if max_delta > 1.2 {
                pass2_prescreen.push((k, max_delta, eff_scale));
            }
        }

        pass2_prescreen.sort_by(|a, b| b.1.total_cmp(&a.1));
        pass2_prescreen.truncate(2);

        let mut pass2_stencils: Vec<(usize, [f64; 5], Vec<[f64; 5]>)> = Vec::new();
        for &(k, _, eff_scale) in &pass2_prescreen {
            let used = eval.eval_count.saturating_sub(start_evals);
            let exact_this = false;
            let est_cost = 40;
            if used + est_cost > pass2_eval_cap {
                break;
            }
            let ts = [-2.0_f64, -1.0, 0.0, 1.0, 2.0];
            let mut xs = [0.0; 5];
            let mut p_table = vec![[0.0; 5]; d];
            let mut ok = true;
            for (m, &t) in ts.iter().enumerate() {
                let mut st = scout.center.clone();
                st[k] += t * eff_scale;
                xs[m] = st[k];
                let mut probe_rng = Substream::new(
                    seed,
                    PhaseDomain::Pilot,
                    stage_chain_id(STAGE_FUNNEL, (d + k) as u32 + 1),
                    0,
                );
                if let Some(prec) = estimate_diag_precision_at(
                    eval,
                    &st,
                    &scout.scales,
                    &mut probe_rng,
                    exact_this,
                )? {
                    for i in 0..d {
                        p_table[i][m] = prec[i];
                    }
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                pass2_stencils.push((k, xs, p_table));
            }
        }

        if !pass2_stencils.is_empty() {
            let all_stencils_sensitivity = |p_idx: usize, c_idx: usize| -> f64 {
                for (k, _xs, p_table) in parent_stencils.iter().chain(pass2_stencils.iter()) {
                    if *k == p_idx {
                        let ym = p_table[c_idx][0];
                        let yp = p_table[c_idx][4];
                        if ym > 0.0 && yp > 0.0 {
                            return (yp.ln() - ym.ln()).abs() * 0.25;
                        }
                    }
                }
                0.0
            };

            let mut pass2_edges: Vec<CandidateEdge> = Vec::new();
            for &(k, ref xs, ref p_table) in &pass2_stencils {
                for i in 0..d {
                    if i == k || parent_of_post[i].is_some() || demoted[i] {
                        continue;
                    }
                    let ys = &p_table[i];
                    if ys.iter().any(|&v| !v.is_finite() || v <= 0.0) {
                        continue;
                    }
                    let strictly_inc = ys.windows(2).all(|w| w[1] > w[0]);
                    let strictly_dec = ys.windows(2).all(|w| w[1] < w[0]);
                    if !strictly_inc && !strictly_dec {
                        continue;
                    }
                    let log_p_m2 = ys[0].ln();
                    let log_p_0 = ys[2].ln();
                    let log_p_p2 = ys[4].ln();
                    let delta = log_p_p2 - log_p_m2;
                    if delta.abs() <= 1.5 {
                        continue;
                    }
                    if log_p_p2 + log_p_m2 - 2.0 * log_p_0 < -0.35 * delta.abs() {
                        continue;
                    }
                    let Some((alpha, log_a, log_b, r2)) = fit_precision_exp_plus_const(xs, ys)
                    else {
                        continue;
                    };
                    if r2 < 0.90 || !alpha.is_finite() || alpha.abs() < 1e-4 {
                        continue;
                    }
                    let fwd_sens = delta.abs() * 0.25;
                    let rev_sens = all_stencils_sensitivity(i, k);
                    if fwd_sens <= 3.0 * rev_sens {
                        continue;
                    }
                    pass2_edges.push(CandidateEdge {
                        parent: k,
                        child: i,
                        alpha,
                        log_a,
                        log_b,
                        r2,
                        strength: fwd_sens,
                    });
                }
            }

            pass2_edges.sort_by(|a, b| b.strength.total_cmp(&a.strength));
            for edge in pass2_edges {
                if parent_of_post[edge.child].is_some() {
                    continue;
                }
                let mut cur = Some(edge.parent);
                let mut creates_cycle = false;
                while let Some(node) = cur {
                    if node == edge.child {
                        creates_cycle = true;
                        break;
                    }
                    cur = parent_of_post[node];
                }
                if !creates_cycle {
                    parent_of_post[edge.child] = Some(edge.parent);
                    selected.push(edge);
                }
            }
        }
    }

    // Track scale children `C` so R = {0..d} \ C is fixed during Laplace anchor & neck probing.
    let mut is_child = vec![false; d];
    for e in &selected {
        is_child[e.child] = true;
    }

    // Group children by parent for 1D Laplace-marginalized anchor c_k.
    let mut unique_parents: Vec<usize> = selected.iter().map(|e| e.parent).collect();
    unique_parents.sort_unstable();
    unique_parents.dedup();

    let mut parent_anchors = vec![0.0_f64; d];
    let mut parent_r_modes = scout.center.clone();
    let mut child_cond_modes = scout.center.clone();

    for &k in &unique_parents {
        let ch_edges: Vec<&CandidateEdge> = selected.iter().filter(|e| e.parent == k).collect();
        let step_k = scout.scales[k].max(0.5);
        let mut lo_k = scout.center[k] - 4.0 * step_k;
        let mut hi_k = scout.center[k] + 4.0 * step_k;

        // Evaluate 1D Laplace-marginalized objective:
        // g_k(theta_k) = l_u(theta_hat(theta_k)) - 0.5 * sum_{i in ch(k)} log P_ii(theta_k)
        // solving the conditional mode over both ch(k) and non-child coordinates R \ {k}.
        let non_k_r: Vec<usize> = (0..d).filter(|&i| !is_child[i] && i != k).collect();
        let optimize_cond_at = |eval: &mut CountingEval<'_, E>,
                                tk: f64|
         -> Result<(Vec<f64>, f64, f64), OracleError> {
            let mut pt_k = scout.center.clone();
            pt_k[k] = tk;
            let mut g = vec![0.0; d];
            let mut sum_log_p = 0.0;
            let mut p_ch = Vec::with_capacity(ch_edges.len());
            for e in &ch_edges {
                let log_p_ii = match e.log_b {
                    None => e.log_a - 2.0 * e.alpha * tk,
                    Some(lb) => log_add_exp(e.log_a - 2.0 * e.alpha * tk, lb),
                };
                sum_log_p += log_p_ii;
                p_ch.push((e.child, log_p_ii.exp()));
            }

            // First solve children given initial R, then optimize R \ {k} + ch(k) jointly via
            // damped coordinate Newton with Barzilai-Borwein secant steps on R \ {k}.
            let mut prev_r: Option<(Vec<f64>, Vec<f64>)> = None;
            let mut best_lp = f64::NEG_INFINITY;
            let mut best_pt = pt_k.clone();

            let n_iters = if !non_k_r.is_empty() && non_k_r.len() <= 16 {
                8
            } else {
                2
            };
            for iter in 0..n_iters {
                if eval.eval_count.saturating_sub(start_evals) >= funnel_budget {
                    break;
                }
                let lp_cur = match eval.eval_grad(&pt_k, &mut g)? {
                    EvalOutcome::Finite(v) => v,
                    EvalOutcome::OutsideSupport => {
                        return Ok((best_pt, f64::NEG_INFINITY, sum_log_p));
                    }
                };
                if lp_cur > best_lp {
                    best_lp = lp_cur;
                    best_pt.clone_from(&pt_k);
                }
                if iter + 1 == n_iters {
                    break;
                }
                // Exact 1-step conditional Newton on children given current R.
                for &(ci, p_ii) in &p_ch {
                    if p_ii > 0.0 && p_ii.is_finite() {
                        let step =
                            (g[ci] / p_ii).clamp(-50.0 * scout.scales[ci], 50.0 * scout.scales[ci]);
                        pt_k[ci] += step;
                    }
                }
                if !non_k_r.is_empty() && non_k_r.len() <= 16 {
                    if eval.eval_count.saturating_sub(start_evals) >= funnel_budget {
                        break;
                    }
                    // Re-evaluate gradient at updated children so g[ri] is the exact profile gradient
                    // d/d(theta_r) l_u(theta_r, theta_hat_C(theta_r)) by the Envelope Theorem!
                    let EvalOutcome::Finite(lp_after_c) = eval.eval_grad(&pt_k, &mut g)? else {
                        break;
                    };
                    if lp_after_c > best_lp {
                        best_lp = lp_after_c;
                        best_pt.clone_from(&pt_k);
                    }
                    let cur_r: Vec<f64> = non_k_r.iter().map(|&ri| pt_k[ri]).collect();
                    let cur_gr: Vec<f64> = non_k_r.iter().map(|&ri| g[ri]).collect();
                    let step_scale = if let Some((ref pr, ref pgr)) = prev_r {
                        let mut ss = 0.0;
                        let mut sy = 0.0;
                        for idx in 0..non_k_r.len() {
                            let dr = cur_r[idx] - pr[idx];
                            let dg = pgr[idx] - cur_gr[idx];
                            ss += dr * dr;
                            sy += dr * dg;
                        }
                        if sy > 1e-12 && ss > 1e-18 {
                            (ss / sy).clamp(1e-3, 100.0)
                        } else {
                            1.0
                        }
                    } else {
                        1.0
                    };
                    prev_r = Some((cur_r, cur_gr.clone()));
                    let mut max_step = 0.0_f64;
                    for (idx, &ri) in non_k_r.iter().enumerate() {
                        let delta = (step_scale * cur_gr[idx])
                            .clamp(-25.0 * scout.scales[ri], 25.0 * scout.scales[ri]);
                        pt_k[ri] += delta;
                        max_step = max_step.max(delta.abs());
                    }
                    if max_step < 1e-5 {
                        break;
                    }
                }
            }
            Ok((best_pt, best_lp, sum_log_p))
        };

        let eval_laplace = |eval: &mut CountingEval<'_, E>, tk: f64| -> Result<f64, OracleError> {
            if eval.eval_count.saturating_sub(start_evals) >= funnel_budget {
                return Ok(f64::NEG_INFINITY);
            }
            let (_pt, best_lp, sum_log_p) = optimize_cond_at(eval, tk)?;
            if !best_lp.is_finite() {
                return Ok(f64::NEG_INFINITY);
            }
            Ok(best_lp - 0.5 * sum_log_p)
        };

        // If shared funnel budget is already exhausted, anchor at scout center without extra probes.
        if eval.eval_count.saturating_sub(start_evals) >= funnel_budget {
            parent_anchors[k] = scout.center[k];
            continue;
        }

        // Expand bracket if scout drifted into the funnel neck so the marginal mode is interior.
        let mut f_lo = eval_laplace(eval, lo_k)?;
        let mut f_mid = eval_laplace(eval, f64::midpoint(lo_k, hi_k))?;
        let mut f_hi = eval_laplace(eval, hi_k)?;
        for _ in 0..6 {
            if eval.eval_count.saturating_sub(start_evals) >= funnel_budget {
                break;
            }
            let span = hi_k - lo_k;
            if f_hi > f_mid && f_hi >= f_lo {
                lo_k = f64::midpoint(lo_k, hi_k);
                f_lo = f_mid;
                f_mid = f_hi;
                hi_k += span;
                f_hi = eval_laplace(eval, hi_k)?;
            } else if f_lo > f_mid && f_lo > f_hi {
                hi_k = f64::midpoint(lo_k, hi_k);
                f_hi = f_mid;
                f_mid = f_lo;
                lo_k -= span;
                f_lo = eval_laplace(eval, lo_k)?;
            } else {
                break;
            }
        }

        // Golden-section maximization of g_k(theta_k) on [lo_k, hi_k].
        let inv_phi = 0.5 * (5.0_f64.sqrt() - 1.0);
        let mut a = lo_k;
        let mut b = hi_k;
        let mut c = b - inv_phi * (b - a);
        let mut d_pt = a + inv_phi * (b - a);
        let mut fc = eval_laplace(eval, c)?;
        let mut fd = eval_laplace(eval, d_pt)?;
        for _ in 0..16 {
            if eval.eval_count.saturating_sub(start_evals) >= funnel_budget {
                break;
            }
            if fc > fd {
                b = d_pt;
                d_pt = c;
                fd = fc;
                c = b - inv_phi * (b - a);
                fc = eval_laplace(eval, c)?;
            } else {
                a = c;
                c = d_pt;
                fc = fd;
                d_pt = a + inv_phi * (b - a);
                fd = eval_laplace(eval, d_pt)?;
            }
        }
        let c_k = f64::midpoint(a, b);
        parent_anchors[k] = c_k;

        // Record conditional mode of R at c_k as location anchor theta_a^*.
        if eval.eval_count.saturating_sub(start_evals) < funnel_budget {
            let (pt_at_ck, _, _) = optimize_cond_at(eval, c_k)?;
            for &ri in &non_k_r {
                parent_r_modes[ri] = pt_at_ck[ri];
            }
        }

        // Compute conditional child modes at deep neck (eliminates O(1) offset in the narrow neck).
        let avg_alpha = ch_edges.iter().map(|e| e.alpha).sum::<f64>() / (ch_edges.len() as f64);
        let mut pt_neck = parent_r_modes.clone();
        pt_neck[k] = c_k
            + if avg_alpha > 0.0 {
                -5.0 * step_k
            } else {
                5.0 * step_k
            };
        let mut g = vec![0.0; d];
        if eval.eval_count.saturating_sub(start_evals) < funnel_budget
            && let EvalOutcome::Finite(_) = eval.eval_grad(&pt_neck, &mut g)?
        {
            for e in &ch_edges {
                let log_p_ii = match e.log_b {
                    None => e.log_a - 2.0 * e.alpha * pt_neck[k],
                    Some(lb) => log_add_exp(e.log_a - 2.0 * e.alpha * pt_neck[k], lb),
                };
                let p_ii = log_p_ii.exp();
                if p_ii > 0.0 && p_ii.is_finite() {
                    let step = (g[e.child] / p_ii)
                        .clamp(-50.0 * scout.scales[e.child], 50.0 * scout.scales[e.child]);
                    child_cond_modes[e.child] = pt_neck[e.child] + step;
                }
            }
        }
    }

    // Independent deep-neck location-parent discovery for a in R \ {p(i)}.
    let r_coords: Vec<usize> = (0..d).filter(|&i| !is_child[i]).collect();
    let mut loc_map: Vec<Vec<(usize, f64, f64)>> = vec![Vec::new(); d];

    // Probe columns of H(theta_neck) for candidate location parents a in R (capped at 16).
    for &k in &unique_parents {
        let ch_edges: Vec<&CandidateEdge> = selected.iter().filter(|e| e.parent == k).collect();
        if ch_edges.is_empty() {
            continue;
        }
        let step_k = scout.scales[k].max(0.5);
        let avg_alpha = ch_edges.iter().map(|e| e.alpha).sum::<f64>() / (ch_edges.len() as f64);
        let mut theta_neck = parent_r_modes.clone();
        // Move parent k deep into the narrow neck (high precision side).
        theta_neck[k] = parent_anchors[k]
            + if avg_alpha > 0.0 {
                -5.0 * step_k
            } else {
                5.0 * step_k
            };

        let loc_candidates: Vec<usize> = r_coords
            .iter()
            .copied()
            .filter(|&a| a != k)
            .take(16)
            .collect();

        for a in loc_candidates {
            if eval.eval_count.saturating_sub(start_evals) + 2 > funnel_budget {
                break;
            }
            let h = (1e-4 * scout.scales[a].max(theta_neck[a].abs()).max(1e-2)).clamp(1e-6, 1e-2);
            let mut pt_p = theta_neck.clone();
            let mut pt_m = theta_neck.clone();
            pt_p[a] += h;
            pt_m[a] -= h;
            let rp = eval.eval_grad(&pt_p, &mut g_p)?;
            let rm = eval.eval_grad(&pt_m, &mut g_m)?;
            if !matches!((rp, rm), (EvalOutcome::Finite(_), EvalOutcome::Finite(_))) {
                continue;
            }
            for e in &ch_edges {
                let i = e.child;
                let h_ia = (g_p[i] - g_m[i]) / (2.0 * h); // d^2 l / d(theta_i) d(theta_a)
                let log_p_ii = match e.log_b {
                    None => e.log_a - 2.0 * e.alpha * theta_neck[k],
                    Some(lb) => log_add_exp(e.log_a - 2.0 * e.alpha * theta_neck[k], lb),
                };
                let p_ii = log_p_ii.exp(); // = -H_ii
                if p_ii > 0.0 && p_ii.is_finite() && h_ia.is_finite() {
                    let w_ia = h_ia / p_ii; // = -H_ia / H_ii
                    if w_ia.is_finite()
                        && w_ia.abs() * (scout.scales[a] / scout.scales[i].max(1e-12)) > 0.10
                    {
                        loc_map[i].push((a, w_ia, parent_r_modes[a]));
                    }
                }
            }
        }
    }

    // Topological sort over both scale-parent and location-parent DAG edges, with R strictly before C.
    let mut edge_pairs = Vec::with_capacity(selected.len());
    for e in &selected {
        edge_pairs.push((e.parent, e.child));
        for &(a, _, _) in &loc_map[e.child] {
            edge_pairs.push((a, e.child));
        }
    }
    let order = funnel_topological_order(d, &edge_pairs);

    let mut children = Vec::with_capacity(selected.len());
    for e in selected {
        children.push(FunnelChild {
            child_idx: e.child,
            parent_idx: e.parent,
            alpha: e.alpha,
            anchor_c: parent_anchors[e.parent],
            log_a: e.log_a,
            log_b: e.log_b,
            fit_r2: e.r2,
            loc_offset: child_cond_modes[e.child],
            loc_parents: std::mem::take(&mut loc_map[e.child]),
        });
    }

    Ok(FunnelTransform::from_parts(d, order, children))
}

/// Partition `{0..d}` with all roots `R = {0..d} \ C` strictly before children `C`,
/// followed by `C` in parent-before-child topological order via `O(d + E)` Kahn's queue
/// over all scale-parent and location-parent edges.
pub(super) fn funnel_topological_order(d: usize, edges: &[(usize, usize)]) -> Vec<usize> {
    let mut in_deg = vec![0_usize; d];
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); d];
    for &(parent, child) in edges {
        if parent < d && child < d && !adj[parent].contains(&child) {
            in_deg[child] += 1;
            adj[parent].push(child);
        }
    }
    let mut order = Vec::with_capacity(d);
    let mut queue = std::collections::VecDeque::with_capacity(d);
    for (i, &deg) in in_deg.iter().enumerate() {
        if deg == 0 {
            order.push(i);
            queue.push_back(i);
        }
    }
    while let Some(u) = queue.pop_front() {
        for &ch in &adj[u] {
            in_deg[ch] = in_deg[ch].saturating_sub(1);
            if in_deg[ch] == 0 {
                order.push(ch);
                queue.push_back(ch);
            }
        }
    }
    order
}

/// Phase 1B (High-D, `dim >= 256`): `O(1)`-budget (`<= 40` evals) black-box funnel detector.
///
/// Uses a 4-stage pipeline with strictly linear `O(d)` flops and memory:
/// - Stage 1 (8 evals): 3rd-order Hutchinson trace-gradient (`R = 4`, `h = 1e-3`) + Gate #1
///   (`max_k score[k] < 0.5` exits in 8 evals on any correlated Gaussian).
/// - Stage 2 (4 evals): 1 shared Rademacher central-diff pair at `theta^(0) +/- 1.5 s_k e_k` +
///   Gate #2 (`n_strong < 2 && max_score < 5.0 * median_score` exits in 12 evals on uniform
///   coordinatewise non-Gaussian targets such as Sinh-Arcsinh).
/// - Stage 3 (19 evals): Hub exclusion (`score[runner_up] > 15.0 * median_score` -> `v[hub] = 0`)
///   and `R_f = 3` matched forward-difference probes at `t in {-2, -1, 0, +1, +2}` reusing cached
///   `g_0` at `t = 0`, followed by strict 5-point monotonicity, `|Delta log P| > 1.5`,
///   one-sided non-concavity, and `fit_precision_exp_plus_const` (`R^2 >= 0.90`).
/// - Stage 4 (<= 9 evals): 1D Laplace anchor `c_k` at `t in {-2, 0, +2}` with 1 Newton step on
///   children + deep-neck `loc_offset` and optional `hub_suspect` location coupling `w_{i, hub}`.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub(super) fn discover_funnel_transform_highd<E: GradEvaluator>(
    eval: &mut CountingEval<'_, E>,
    scout: &ScoutSummary,
    seed: u64,
    budget: usize,
) -> Result<FunnelTransform, OracleError> {
    let d = scout.center.len();
    let max_budget = budget.min(40);
    if d < 2 || max_budget < 8 {
        return Ok(FunnelTransform::identity(d));
    }
    let start_evals = eval.eval_count;
    let mut rng = Substream::new(seed, PhaseDomain::Pilot, stage_chain_id(STAGE_FUNNEL, 0), 0);

    let safe_scale = |j: usize| -> f64 {
        let s = scout.scales[j];
        if s.is_finite() && s > 0.0 { s } else { 1.0 }
    };

    // Reuse cached scout gradient at `scout.center` (0 extra evals).
    let mut g0 = vec![0.0_f64; d];
    let mut lp0 = scout.center_lp;
    if scout.center_grad.len() == d {
        g0.copy_from_slice(&scout.center_grad);
    } else {
        if eval.eval_count.saturating_sub(start_evals) + 1 > max_budget {
            return Ok(FunnelTransform::identity(d));
        }
        match eval.eval_grad(&scout.center, &mut g0)? {
            EvalOutcome::Finite(v) => lp0 = v,
            EvalOutcome::OutsideSupport => return Ok(FunnelTransform::identity(d)),
        }
    }

    // =========================================================================
    // Stage 1 (8 grad evals): 3rd-order Hutchinson trace-gradient (R = 4, h = 1e-3).
    // =========================================================================
    if eval.eval_count.saturating_sub(start_evals) + 8 > max_budget {
        return Ok(FunnelTransform::identity(d));
    }
    let r_stage1 = 4_usize;
    let h1 = 1e-3_f64;
    let inv_h1_sq = 1.0 / (h1 * h1);
    let mut t_acc = vec![0.0_f64; d];
    let mut v_tilde = vec![0.0_f64; d];
    let mut pt = vec![0.0_f64; d];
    let mut g_p = vec![0.0_f64; d];
    let mut g_m = vec![0.0_f64; d];

    for _ in 0..r_stage1 {
        for j in 0..d {
            let sign = if rng.uniform_f64() < 0.5 { 1.0 } else { -1.0 };
            v_tilde[j] = sign * safe_scale(j);
        }
        for j in 0..d {
            pt[j] = scout.center[j] + h1 * v_tilde[j];
        }
        let rp = eval.eval_grad(&pt, &mut g_p)?;
        for j in 0..d {
            pt[j] = scout.center[j] - h1 * v_tilde[j];
        }
        let rm = eval.eval_grad(&pt, &mut g_m)?;
        if !matches!((rp, rm), (EvalOutcome::Finite(_), EvalOutcome::Finite(_))) {
            return Ok(FunnelTransform::identity(d));
        }
        for k in 0..d {
            t_acc[k] += (g_p[k] + g_m[k] - 2.0 * g0[k]) * inv_h1_sq;
        }
    }

    let mut scores = vec![0.0_f64; d];
    let mut max_score = 0.0_f64;
    for k in 0..d {
        let t_k = t_acc[k] / (r_stage1 as f64);
        let sc = safe_scale(k) * t_k.abs();
        if sc.is_finite() && scout.probe_eligible[k] {
            scores[k] = sc;
            if sc > max_score {
                max_score = sc;
            }
        }
    }

    // False-Positive Gate #1 (at 8 evals): any correlated Gaussian exits here.
    if max_score < 0.5 {
        return Ok(FunnelTransform::identity(d));
    }

    // True O(d) selection for the median and top-3 parent candidates (no O(d log d) full sort).
    let mut ranked: Vec<usize> = (0..d).collect();
    let mid = d / 2;
    let (_, &mut med_hi_idx, _) =
        ranked.select_nth_unstable_by(mid, |&a, &b| scores[b].total_cmp(&scores[a]));
    let median_score = if d.is_multiple_of(2) {
        let mut med_lo = f64::INFINITY;
        for &idx in &ranked[..mid] {
            if scores[idx] < med_lo {
                med_lo = scores[idx];
            }
        }
        f64::midpoint(med_lo, scores[med_hi_idx])
    } else {
        scores[med_hi_idx]
    };

    // =========================================================================
    // Stage 2 (4 grad evals): top_m <= 3 candidates, shared Rademacher pair on cands[0].
    // =========================================================================
    let top_m = d.min(3);
    let mut top_cands = [0_usize; 3];
    let mut top_scores = [f64::NEG_INFINITY; 3];
    for (idx, &sc) in scores.iter().enumerate() {
        for slot in 0..top_m {
            if sc > top_scores[slot] {
                for shift in (slot + 1..top_m).rev() {
                    top_scores[shift] = top_scores[shift - 1];
                    top_cands[shift] = top_cands[shift - 1];
                }
                top_scores[slot] = sc;
                top_cands[slot] = idx;
                break;
            }
        }
    }
    let cands = &top_cands[..top_m];
    let mut rad_s2 = vec![0.0_f64; d];
    for x in &mut rad_s2 {
        *x = if rng.uniform_f64() < 0.5 { 1.0 } else { -1.0 };
    }

    let mut count_strong_for_parent =
        |eval: &mut CountingEval<'_, E>, k: usize| -> Result<Option<usize>, OracleError> {
            if eval.eval_count.saturating_sub(start_evals) + 4 > max_budget {
                return Ok(None);
            }
            let s_k = safe_scale(k);
            let h2 = 1e-4_f64;
            let mut p_plus = vec![0.0_f64; d];
            let mut p_minus = vec![0.0_f64; d];
            for (sign, target) in [(1.5_f64, &mut p_plus), (-1.5_f64, &mut p_minus)] {
                for j in 0..d {
                    let vj = if j == k { 0.0 } else { rad_s2[j] };
                    pt[j] = scout.center[j] + h2 * vj;
                }
                pt[k] = scout.center[k] + sign * s_k;
                let rp = eval.eval_grad(&pt, &mut g_p)?;
                for j in 0..d {
                    let vj = if j == k { 0.0 } else { rad_s2[j] };
                    pt[j] = scout.center[j] - h2 * vj;
                }
                pt[k] = scout.center[k] + sign * s_k;
                let rm = eval.eval_grad(&pt, &mut g_m)?;
                if !matches!((rp, rm), (EvalOutcome::Finite(_), EvalOutcome::Finite(_))) {
                    return Ok(None);
                }
                for j in 0..d {
                    if j != k {
                        target[j] = (-(g_p[j] - g_m[j]) / (2.0 * h2)) * rad_s2[j];
                    }
                }
            }
            let mut n_strong = 0_usize;
            for i in 0..d {
                if i == k {
                    continue;
                }
                if p_plus[i] > 0.0 && p_minus[i] > 0.0 {
                    let delta = (p_plus[i].ln() - p_minus[i].ln()).abs();
                    if delta.is_finite() && delta > 1.0 {
                        n_strong += 1;
                    }
                }
            }
            Ok(Some(n_strong))
        };

    let Some(n_strong_0) = count_strong_for_parent(eval, cands[0])? else {
        return Ok(FunnelTransform::identity(d));
    };

    let chosen_parent = if n_strong_0 >= 2 {
        Some(cands[0])
    } else {
        // False-Positive Gate #2 (at 12 evals): uniform coordinatewise non-Gaussian targets exit here.
        if max_score < 5.0 * median_score {
            return Ok(FunnelTransform::identity(d));
        }
        // Only if a candidate is a strong outlier (> 5x median) do we test remaining top_m candidates
        // (e.g., if a hierarchical location hub briefly outranked the scale parent in Stage 1).
        let mut found_parent = None;
        for &cand in &cands[1..] {
            if scores[cand] < 5.0 * median_score || scores[cand] < 0.5 {
                break;
            }
            if let Some(n_strong) = count_strong_for_parent(eval, cand)?
                && n_strong >= 2
            {
                found_parent = Some(cand);
                break;
            }
        }
        found_parent
    };

    let Some(k) = chosen_parent else {
        return Ok(FunnelTransform::identity(d));
    };

    // =========================================================================
    // Stage 3 (19 grad evals): Hub exclusion + R_f = 3 matched forward-diff 5-point stencil.
    // =========================================================================
    // Select the top two non-parent coordinates from strictly ordered `top_cands`.
    let mut non_parent_scores = [0.0_f64; 2];
    let mut runner_up = None;
    let mut np_count = 0_usize;
    for &idx in cands {
        if idx == k {
            continue;
        }
        if np_count == 0 {
            runner_up = Some(idx);
        }
        if np_count < 2 {
            non_parent_scores[np_count] = scores[idx];
            np_count += 1;
        }
    }
    let third_score = non_parent_scores[1];
    let hub_suspect = match runner_up {
        Some(ru)
            if scores[ru] > 15.0 * median_score
                && scores[ru] > 5.0 * third_score
                && scores[ru] > 0.5 =>
        {
            Some(ru)
        }
        _ => None,
    };

    if eval.eval_count.saturating_sub(start_evals) + 19 > max_budget {
        return Ok(FunnelTransform::identity(d));
    }

    let r_f = 3_usize;
    let mut probes: Vec<Vec<f64>> = Vec::with_capacity(r_f);
    for _ in 0..r_f {
        let mut pv = vec![0.0_f64; d];
        for j in 0..d {
            if j == k || hub_suspect == Some(j) {
                pv[j] = 0.0;
            } else {
                pv[j] = if rng.uniform_f64() < 0.5 { 1.0 } else { -1.0 };
            }
        }
        probes.push(pv);
    }

    let s_k = safe_scale(k);
    let ts = [-2.0_f64, -1.0, 0.0, 1.0, 2.0];
    let mut xs = [0.0_f64; 5];
    let mut p_table = vec![[0.0_f64; 5]; d];
    let h_f = 1e-4_f64;
    let mut st = scout.center.clone();
    let mut g_base = vec![0.0_f64; d];

    for (m, &t) in ts.iter().enumerate() {
        st.copy_from_slice(&scout.center);
        st[k] = scout.center[k] + t * s_k;
        xs[m] = st[k];

        if m == 2 {
            // Reuse cached g_0 at t = 0 (saves 1 eval: 3 + 4 * 4 = 19 evals total).
            g_base.copy_from_slice(&g0);
        } else {
            let EvalOutcome::Finite(_) = eval.eval_grad(&st, &mut g_base)? else {
                return Ok(FunnelTransform::identity(d));
            };
        }

        for pv in &probes {
            for j in 0..d {
                pt[j] = st[j] + h_f * pv[j];
            }
            let EvalOutcome::Finite(_) = eval.eval_grad(&pt, &mut g_p)? else {
                return Ok(FunnelTransform::identity(d));
            };
            for j in 0..d {
                if j == k || hub_suspect == Some(j) {
                    continue;
                }
                let hv_j = -(g_p[j] - g_base[j]) / h_f;
                p_table[j][m] += pv[j] * hv_j;
            }
        }
        let inv_rf = 1.0 / (r_f as f64);
        for j in 0..d {
            p_table[j][m] *= inv_rf;
        }
    }

    #[allow(clippy::items_after_statements)]
    struct HighdEdge {
        child: usize,
        alpha: f64,
        log_a: f64,
        log_b: Option<f64>,
        r2: f64,
    }

    let mut selected: Vec<HighdEdge> = Vec::new();
    for i in 0..d {
        if i == k || hub_suspect == Some(i) {
            continue;
        }
        let ys = &p_table[i];
        if ys.iter().any(|&v| !v.is_finite() || v <= 0.0) {
            continue;
        }
        // 1. Strict 5-point monotonicity.
        let strictly_inc = ys.windows(2).all(|w| w[1] > w[0]);
        let strictly_dec = ys.windows(2).all(|w| w[1] < w[0]);
        if !strictly_inc && !strictly_dec {
            continue;
        }
        let log_p_m2 = ys[0].ln();
        let log_p_0 = ys[2].ln();
        let log_p_p2 = ys[4].ln();
        let delta = log_p_p2 - log_p_m2;
        if delta.abs() <= 1.5 {
            continue;
        }
        // 2. One-sided non-concavity: log P(+2) + log P(-2) - 2 log P(0) >= -0.35 |delta|.
        if log_p_p2 + log_p_m2 - 2.0 * log_p_0 < -0.35 * delta.abs() {
            continue;
        }
        // 3. Physical-unit fit P_ii(theta_k) ~ A_i e^{-2 alpha_i theta_k} + B_i, R^2 >= 0.90.
        let Some((alpha, log_a, log_b, r2)) = fit_precision_exp_plus_const(&xs, ys) else {
            continue;
        };
        if r2 < 0.90 || !alpha.is_finite() || alpha.abs() < 1e-4 || alpha.abs() > 1.25 {
            continue;
        }
        // Reject heteroscedastic likelihood precision terms where a strong constant precision
        // `B_i` dominates the supposed exponential prior-funnel term `A_i`.
        if log_b.is_some_and(|lb| lb > 1.5 && lb > log_a - 1.0) {
            continue;
        }
        selected.push(HighdEdge {
            child: i,
            alpha,
            log_a,
            log_b,
            r2,
        });
    }

    if selected.is_empty() {
        return Ok(FunnelTransform::identity(d));
    }

    // =========================================================================
    // Stage 4 (<= 9 evals): 1D Laplace anchor c_k (<= 6 evals) + deep-neck
    // loc_offset & optional hub_suspect location coupling w_{i, hub} (<= 3 evals).
    // =========================================================================
    let mut eval_laplace_1step = |eval: &mut CountingEval<'_, E>,
                                  tk: f64,
                                  use_cached_t0: bool|
     -> Result<f64, OracleError> {
        let mut sum_log_p = 0.0_f64;
        let mut p_ch = Vec::with_capacity(selected.len());
        for e in &selected {
            let log_p_ii = match e.log_b {
                None => e.log_a - 2.0 * e.alpha * tk,
                Some(lb) => log_add_exp(e.log_a - 2.0 * e.alpha * tk, lb),
            };
            sum_log_p += log_p_ii;
            p_ch.push((e.child, log_p_ii.exp()));
        }
        let mut pt_k = scout.center.clone();
        pt_k[k] = tk;
        let lp_base = if use_cached_t0 && lp0.is_finite() {
            g_base.copy_from_slice(&g0);
            lp0
        } else {
            if eval.eval_count.saturating_sub(start_evals) + 1 > max_budget {
                return Ok(f64::NEG_INFINITY);
            }
            match eval.eval_grad(&pt_k, &mut g_base)? {
                EvalOutcome::Finite(v) => v,
                EvalOutcome::OutsideSupport => return Ok(f64::NEG_INFINITY),
            }
        };
        for &(ci, p_ii) in &p_ch {
            if p_ii > 0.0 && p_ii.is_finite() {
                let s_ci = safe_scale(ci);
                let step_ci = (g_base[ci] / p_ii).clamp(-50.0 * s_ci, 50.0 * s_ci);
                pt_k[ci] += step_ci;
            }
        }
        let lp_after = if eval.eval_count.saturating_sub(start_evals) < max_budget {
            match eval.eval_lp(&pt_k)? {
                EvalOutcome::Finite(v) => v,
                EvalOutcome::OutsideSupport => f64::NEG_INFINITY,
            }
        } else {
            f64::NEG_INFINITY
        };
        let best_lp = lp_base.max(lp_after);
        if best_lp.is_finite() {
            Ok(best_lp - 0.5 * sum_log_p)
        } else {
            Ok(f64::NEG_INFINITY)
        }
    };

    let x_m = xs[0];
    let x_0 = xs[2];
    let x_p = xs[4];
    let step_2 = 2.0 * s_k;
    let f_m = eval_laplace_1step(eval, x_m, false)?;
    let f_0 = eval_laplace_1step(eval, x_0, true)?;
    let f_p = eval_laplace_1step(eval, x_p, false)?;

    let c_k = if f_m.is_finite() && f_0.is_finite() && f_p.is_finite() {
        let denom = f_p - 2.0 * f_0 + f_m;
        if denom < -1e-12 {
            let raw_c = x_0 - 0.5 * step_2 * (f_p - f_m) / denom;
            raw_c.clamp(x_0 - 10.0 * step_2, x_0 + 10.0 * step_2)
        } else if f_p >= f_0 && f_p >= f_m {
            x_p
        } else if f_m >= f_0 && f_m >= f_p {
            x_m
        } else {
            x_0
        }
    } else {
        let mut best_x = x_0;
        let mut best_f = f_0;
        if f_m > best_f {
            best_f = f_m;
            best_x = x_m;
        }
        if f_p > best_f {
            best_x = x_p;
        }
        best_x
    };

    // Deep-neck conditional child modes `loc_offset` (1 eval).
    let avg_alpha = selected.iter().map(|e| e.alpha).sum::<f64>() / (selected.len() as f64);
    let step_k = s_k.max(0.5);
    let neck_shift = (5.0 * step_k).min(20.0 / avg_alpha.abs().max(1e-6));
    let mut pt_neck = scout.center.clone();
    pt_neck[k] = c_k
        + if avg_alpha > 0.0 {
            -neck_shift
        } else {
            neck_shift
        };
    let mut child_cond_modes = scout.center.clone();
    if eval.eval_count.saturating_sub(start_evals) < max_budget
        && let EvalOutcome::Finite(_) = eval.eval_grad(&pt_neck, &mut g_base)?
    {
        for e in &selected {
            let log_p_ii = match e.log_b {
                None => e.log_a - 2.0 * e.alpha * pt_neck[k],
                Some(lb) => log_add_exp(e.log_a - 2.0 * e.alpha * pt_neck[k], lb),
            };
            let p_ii = log_p_ii.exp();
            if p_ii > 0.0 && p_ii.is_finite() {
                let s_ci = safe_scale(e.child);
                let step_ci = (g_base[e.child] / p_ii).clamp(-50.0 * s_ci, 50.0 * s_ci);
                child_cond_modes[e.child] = pt_neck[e.child] + step_ci;
            }
        }
    }

    // Reject linear-extrapolation explosions where the deep-neck conditional mode shifts
    // unreasonably far from `scout.center[child]` relative to the local coordinate scale.
    selected.retain(|e| {
        let local_scale = safe_scale(e.child).max(1.0);
        (child_cond_modes[e.child] - scout.center[e.child]).abs() <= 5.0 * local_scale
    });
    if selected.is_empty() {
        return Ok(FunnelTransform::identity(d));
    }

    // Optional `hub_suspect` location coupling `w_{i, hub}` at deep neck (2 evals).
    // Guard `!selected.iter().any(|e| e.child == hub)` (M2-F4) so a scale child is
    // never attached as a location parent.
    let mut loc_map: Vec<Vec<(usize, f64, f64)>> = vec![Vec::new(); d];
    if let Some(hub) = hub_suspect
        && hub != k
        && !selected.iter().any(|e| e.child == hub)
        && eval.eval_count.saturating_sub(start_evals) + 2 <= max_budget
    {
        let s_hub = safe_scale(hub);
        let h_hub = (1e-4 * s_hub.max(pt_neck[hub].abs()).max(1e-2)).clamp(1e-6, 1e-2);
        let mut pt_p = pt_neck.clone();
        let mut pt_m = pt_neck.clone();
        pt_p[hub] += h_hub;
        pt_m[hub] -= h_hub;
        let rp = eval.eval_grad(&pt_p, &mut g_p)?;
        let rm = eval.eval_grad(&pt_m, &mut g_m)?;
        if matches!((rp, rm), (EvalOutcome::Finite(_), EvalOutcome::Finite(_))) {
            for e in &selected {
                let i = e.child;
                let h_ia = (g_p[i] - g_m[i]) / (2.0 * h_hub);
                let log_p_ii = match e.log_b {
                    None => e.log_a - 2.0 * e.alpha * pt_neck[k],
                    Some(lb) => log_add_exp(e.log_a - 2.0 * e.alpha * pt_neck[k], lb),
                };
                let p_ii = log_p_ii.exp();
                if p_ii > 0.0 && p_ii.is_finite() && h_ia.is_finite() {
                    let w_ia = h_ia / p_ii;
                    if w_ia.is_finite() && w_ia.abs() * (s_hub / safe_scale(i).max(1e-12)) > 0.10 {
                        loc_map[i].push((hub, w_ia, pt_neck[hub]));
                    }
                }
            }
        }
    }

    // Build FunnelTransform using O(d + E) Kahn's topological order over both scale-parent
    // and location-parent edges.
    let mut edge_pairs: Vec<(usize, usize)> = Vec::with_capacity(selected.len() * 2);
    for e in &selected {
        edge_pairs.push((k, e.child));
        for &(a, _, _) in &loc_map[e.child] {
            edge_pairs.push((a, e.child));
        }
    }
    let order = funnel_topological_order(d, &edge_pairs);
    let mut children = Vec::with_capacity(selected.len());
    for e in selected {
        children.push(FunnelChild {
            child_idx: e.child,
            parent_idx: k,
            alpha: e.alpha,
            anchor_c: c_k,
            log_a: e.log_a,
            log_b: e.log_b,
            fit_r2: e.r2,
            loc_offset: child_cond_modes[e.child],
            loc_parents: std::mem::take(&mut loc_map[e.child]),
        });
    }

    Ok(FunnelTransform::from_parts(d, order, children))
}
