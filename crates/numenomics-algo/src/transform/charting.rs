//! Pulled-back L-BFGS charting and Pathfinder typical-set checkpoint selection (`STAGE_CHART`).
//!
//! Owns `PathfinderPick`, L-BFGS ascent in pulled-back `u`-space, and ELBO-ranked
//! checkpoint selection for overdispersed typical-set initializations.

use numenomics_core::oracle::{EvalOutcome, GradEvaluator, OracleError};
use numenomics_core::rng::Substream;
use numenomics_core::simd::dot;

use super::CountingEval;
use super::funnel::{
    FunnelScratch, FunnelTransform, eval_pulled_back_u_lp_with_scratch,
    eval_pulled_back_u_with_scratch,
};

// ============================================================================
// Pulled-Back L-BFGS Charting (STAGE_CHART)
// ============================================================================

/// Winning Pathfinder typical-set pick along a single L-BFGS trajectory in `u`-space.
pub(super) struct PathfinderPick {
    /// Highest importance-weight finite draw `u_typ` from the best-ELBO checkpoint.
    pub(super) u_typ: Vec<f64>,
    /// Pulled-back log-density `l_tilde_u(u_typ)`.
    pub(super) lp_typ: f64,
    /// Checkpoint center `x_best` (mean of the best-ELBO Gaussian).
    pub(super) x_best: Vec<f64>,
    /// Pulled-back log-density `l_tilde_u(x_best)`.
    pub(super) lp_x_best: f64,
    /// Estimated ELBO of the winning checkpoint.
    pub(super) elbo: f64,
}

/// Compact Pathfinder typical-set tuple `(u_typ, lp_typ)`.
pub(super) type PathfinderTuple = (Vec<f64>, f64);

/// Evaluate Pathfinder ELBO across up to 6 evenly spaced L-BFGS trajectory checkpoints
/// (always including the final iterate) using `K = 3` cheap scalar `eval_pulled_back_u_lp`
/// draws per checkpoint.
#[allow(clippy::cast_precision_loss)]
fn evaluate_pathfinder_checkpoints<E: GradEvaluator>(
    eval: &mut CountingEval<'_, E>,
    funnel: &FunnelTransform,
    checkpoints: &[(Vec<f64>, f64, Vec<f64>)],
    eval_cap: Option<usize>,
    rng: &mut Substream,
    elbo_eval_budget: usize,
    f_scratch: &mut FunnelScratch,
) -> Result<Option<PathfinderPick>, OracleError> {
    const MAX_CKPTS: usize = 6;
    const K_DRAWS: usize = 3;

    if checkpoints.is_empty() || elbo_eval_budget < K_DRAWS {
        return Ok(None);
    }
    let cap_rem = eval_cap.map_or(usize::MAX, |cap| cap.saturating_sub(eval.eval_count));
    let budget = elbo_eval_budget.min(cap_rem);
    let max_ckpts = (budget / K_DRAWS).min(MAX_CKPTS);
    if max_ckpts == 0 {
        return Ok(None);
    }

    let n_ckpts = checkpoints.len();
    let m = n_ckpts.min(max_ckpts);
    let d = checkpoints[0].0.len();

    let log_tau = std::f64::consts::TAU.ln();
    let half_d_log_tau = 0.5 * (d as f64) * log_tau;
    let entropy_const = 0.5 * (d as f64) * (1.0 + log_tau);

    let mut s_l = vec![1.0_f64; d];
    let mut u_draw = vec![0.0_f64; d];
    let mut best_elbo = f64::NEG_INFINITY;
    let mut best_pick: Option<PathfinderPick> = None;

    for slot in 0..m {
        if eval_cap.is_some_and(|cap| eval.eval_count + K_DRAWS > cap) {
            break;
        }
        let idx = if m == 1 {
            n_ckpts - 1
        } else {
            (slot * (n_ckpts - 1)) / (m - 1)
        };
        let (ref x_l, lp_l, ref dprec_l) = checkpoints[idx];
        if !lp_l.is_finite() || !x_l.iter().all(|v| v.is_finite()) {
            continue;
        }

        let mut sum_log_s = 0.0_f64;
        for j in 0..d {
            let p = dprec_l[j];
            let s = if p.is_finite() && p > 0.0 {
                (1.0 / p).sqrt().clamp(0.05, 5.0)
            } else {
                1.0
            };
            s_l[j] = s;
            sum_log_s += s.ln();
        }
        if !sum_log_s.is_finite() {
            continue;
        }

        let mut sum_lp = 0.0_f64;
        let mut n_valid = 0_usize;
        let mut ckpt_best_lw = f64::NEG_INFINITY;
        let mut ckpt_best_u = Vec::new();
        let mut ckpt_best_lp = f64::NEG_INFINITY;

        for _k in 0..K_DRAWS {
            if eval_cap.is_some_and(|cap| eval.eval_count >= cap) {
                break;
            }
            let mut eps_sq = 0.0_f64;
            for j in 0..d {
                let eps = rng.normal_f64();
                eps_sq += eps * eps;
                u_draw[j] = x_l[j] + s_l[j] * eps;
            }
            let log_q = -half_d_log_tau - sum_log_s - 0.5 * eps_sq;
            if let EvalOutcome::Finite(lp_k) =
                eval_pulled_back_u_lp_with_scratch(eval, funnel, &u_draw, f_scratch)?
                && lp_k.is_finite()
            {
                sum_lp += lp_k;
                n_valid += 1;
                let lw = lp_k - log_q;
                if lw.is_finite() && lw > ckpt_best_lw {
                    ckpt_best_lw = lw;
                    ckpt_best_lp = lp_k;
                    ckpt_best_u.clear();
                    ckpt_best_u.extend_from_slice(&u_draw);
                }
            }
        }

        if n_valid == K_DRAWS && !ckpt_best_u.is_empty() {
            let elbo = (sum_lp / (K_DRAWS as f64)) + sum_log_s + entropy_const;
            if elbo.is_finite() && elbo > best_elbo {
                best_elbo = elbo;
                best_pick = Some(PathfinderPick {
                    u_typ: ckpt_best_u,
                    lp_typ: ckpt_best_lp,
                    x_best: x_l.clone(),
                    lp_x_best: lp_l,
                    elbo,
                });
            }
        }
    }

    Ok(best_pick)
}

/// Core L-BFGS ascent on `l_tilde_u(u)` with optional Pathfinder ELBO checkpoint evaluation.
#[allow(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::cast_precision_loss,
    clippy::type_complexity
)]
pub(super) fn lbfgs_ascent_u_core<E: GradEvaluator>(
    eval: &mut CountingEval<'_, E>,
    funnel: &FunnelTransform,
    start: &[f64],
    max_iters: usize,
    init_grad_inf: f64,
    lbfgs_eval_cap: Option<usize>,
    total_eval_cap: Option<usize>,
    pf_rng: Option<&mut Substream>,
    elbo_eval_budget: usize,
) -> Result<(Vec<f64>, f64, bool, Vec<f64>, Option<PathfinderPick>), OracleError> {
    const M_HIST: usize = 8;
    let d = start.len();
    let mut x = start.to_vec();
    if lbfgs_eval_cap.is_some_and(|cap| eval.eval_count >= cap) {
        return Ok((x, f64::NEG_INFINITY, false, vec![1.0; d], None));
    }
    let mut f_scratch = FunnelScratch::new(funnel);
    let mut g = vec![0.0; d];
    let mut fx = match eval_pulled_back_u_with_scratch(eval, funnel, &x, &mut g, &mut f_scratch)? {
        EvalOutcome::Finite(v) => v,
        EvalOutcome::OutsideSupport => {
            return Ok((x, f64::NEG_INFINITY, false, vec![1.0; d], None));
        }
    };

    let capture_pf = pf_rng.is_some() && elbo_eval_budget >= 3;
    let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(M_HIST);
    let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(M_HIST);
    let mut rho_hist: Vec<f64> = Vec::with_capacity(M_HIST);
    let mut diag_prec = vec![1.0_f64; d];
    let mut converged = false;

    let mut checkpoints: Vec<(Vec<f64>, f64, Vec<f64>)> = Vec::new();
    if capture_pf {
        checkpoints.push((x.clone(), fx, diag_prec.clone()));
    }

    let grad_tol = 1e-4 * init_grad_inf.max(1.0);
    let mut x_new = vec![0.0; d];
    let mut g_new = vec![0.0; d];
    let mut probe_v = vec![0.0; d];
    let mut q = vec![0.0; d];
    let mut dir = vec![0.0; d];
    let mut s_buf = vec![0.0; d];
    let mut y_buf = vec![0.0; d];
    let mut saddle_escapes = 0_usize;
    let mut unbounded = false;

    for _iter in 0..max_iters {
        let g_inf = g.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if g_inf < grad_tol {
            // Verify negative-semidefinite directional curvature along up to 4 probe directions
            // so symmetric saddles / local minima are rejected or escaped rather than marked converged.
            let mut escape_dir_found = false;
            let mut is_saddle = false;
            let n_probes = if d == 1 { 1 } else { 4 };
            let h_probe = 1e-3_f64;
            for p_idx in 0..n_probes {
                if lbfgs_eval_cap.is_some_and(|cap| eval.eval_count >= cap) {
                    break;
                }
                probe_v.fill(0.0);
                match p_idx {
                    0 => probe_v[0] = 1.0,
                    1 => probe_v[1.min(d - 1)] = 1.0,
                    2 => {
                        let inv = 1.0 / (d as f64).sqrt();
                        probe_v.fill(inv);
                    }
                    _ => {
                        let inv = 1.0 / (d as f64).sqrt();
                        for (j, vj) in probe_v.iter_mut().enumerate() {
                            *vj = if j.is_multiple_of(2) { inv } else { -inv };
                        }
                    }
                }
                for j in 0..d {
                    x_new[j] = x[j] + h_probe * probe_v[j];
                }
                if let EvalOutcome::Finite(_) = eval_pulled_back_u_with_scratch(
                    eval,
                    funnel,
                    &x_new,
                    &mut g_new,
                    &mut f_scratch,
                )? {
                    let mut dg_v = 0.0;
                    for j in 0..d {
                        dg_v += (g_new[j] - g[j]) * probe_v[j];
                    }
                    let curv = dg_v / h_probe;
                    if curv.is_finite() && curv > 1e-3 {
                        is_saddle = true;
                        if saddle_escapes < 2 {
                            // Perturb along +/- probe_v to escape the saddle toward higher log-density.
                            for &sign in &[0.25_f64, -0.25_f64] {
                                if lbfgs_eval_cap.is_some_and(|cap| eval.eval_count >= cap) {
                                    break;
                                }
                                for j in 0..d {
                                    x_new[j] = x[j] + sign * probe_v[j];
                                }
                                if let EvalOutcome::Finite(lp_esc) =
                                    eval_pulled_back_u_with_scratch(
                                        eval,
                                        funnel,
                                        &x_new,
                                        &mut g_new,
                                        &mut f_scratch,
                                    )?
                                    && lp_esc > fx
                                {
                                    x.copy_from_slice(&x_new);
                                    g.copy_from_slice(&g_new);
                                    fx = lp_esc;
                                    s_hist.clear();
                                    y_hist.clear();
                                    rho_hist.clear();
                                    saddle_escapes += 1;
                                    if capture_pf {
                                        checkpoints.push((x.clone(), fx, diag_prec.clone()));
                                    }
                                    escape_dir_found = true;
                                    break;
                                }
                            }
                        }
                        break;
                    }
                }
            }
            if escape_dir_found {
                continue;
            }
            converged = !is_saddle;
            break;
        }

        // Two-loop L-BFGS direction for maximization (minimizing -f, so y_k = -(g_{k+1} - g_k)).
        q.copy_from_slice(&g);
        let k_len = s_hist.len();
        let mut alphas = [0.0_f64; M_HIST];
        for i in (0..k_len).rev() {
            let a_i = rho_hist[i] * dot(&s_hist[i], &q);
            alphas[i] = a_i;
            for (qj, &yj) in q.iter_mut().zip(y_hist[i].iter()) {
                *qj -= a_i * yj;
            }
        }
        let gamma = if let (Some(sl), Some(yl)) = (s_hist.last(), y_hist.last()) {
            let yy = dot(yl, yl);
            if yy > 1e-20 {
                (dot(sl, yl) / yy).clamp(1e-6, 1e6)
            } else {
                1.0
            }
        } else {
            (1.0 / g_inf.max(1.0)).min(1.0)
        };
        for (dj, &qj) in dir.iter_mut().zip(q.iter()) {
            *dj = gamma * qj;
        }
        for i in 0..k_len {
            let beta = rho_hist[i] * dot(&y_hist[i], &dir);
            let coef = alphas[i] - beta;
            for (dj, &sj) in dir.iter_mut().zip(s_hist[i].iter()) {
                *dj += sj * coef;
            }
        }

        // Ensure ascent direction.
        let mut dg = dot(&dir, &g);
        if dg <= 0.0 || !dg.is_finite() {
            dir.copy_from_slice(&g);
            let gn = dot(&dir, &dir).sqrt();
            if gn > 1.0 {
                let inv_gn = 1.0 / gn;
                for v in &mut dir {
                    *v *= inv_gn;
                }
            }
            dg = dot(&dir, &g);
        }

        // Cap step norm to prevent unbounded jumps.
        let d_norm = dot(&dir, &dir).sqrt();
        if d_norm > 20.0 {
            let sc = 20.0 / d_norm;
            for v in &mut dir {
                *v *= sc;
            }
            dg *= sc;
        }

        let mut step = 1.0_f64;
        let mut accepted = false;
        for _bt in 0..10 {
            if lbfgs_eval_cap.is_some_and(|cap| eval.eval_count >= cap) {
                break;
            }
            for ((xn, &xj), &dj) in x_new.iter_mut().zip(x.iter()).zip(dir.iter()) {
                *xn = xj + step * dj;
            }
            if let EvalOutcome::Finite(f_new) =
                eval_pulled_back_u_with_scratch(eval, funnel, &x_new, &mut g_new, &mut f_scratch)?
                && f_new >= fx + 1e-4 * step * dg
            {
                for j in 0..d {
                    s_buf[j] = x_new[j] - x[j];
                    y_buf[j] = g[j] - g_new[j];
                }
                let sy = dot(&s_buf, &y_buf);
                if sy > 1e-12 * dot(&s_buf, &s_buf).sqrt() * dot(&y_buf, &y_buf).sqrt() {
                    if s_hist.len() == M_HIST {
                        let mut recycled_s = s_hist.remove(0);
                        let mut recycled_y = y_hist.remove(0);
                        rho_hist.remove(0);
                        recycled_s.copy_from_slice(&s_buf);
                        recycled_y.copy_from_slice(&y_buf);
                        s_hist.push(recycled_s);
                        y_hist.push(recycled_y);
                    } else {
                        s_hist.push(s_buf.clone());
                        y_hist.push(y_buf.clone());
                    }
                    rho_hist.push(1.0 / sy);
                    for j in 0..d {
                        if s_buf[j].abs() > 1e-8 && (y_buf[j] / s_buf[j]) > 0.0 {
                            let est = (y_buf[j] / s_buf[j]).clamp(1e-6, 1e6);
                            diag_prec[j] = 0.5 * diag_prec[j] + 0.5 * est;
                        }
                    }
                }
                x.copy_from_slice(&x_new);
                g.copy_from_slice(&g_new);
                fx = f_new;
                accepted = true;
                break;
            }
            step *= 0.4;
        }
        if !accepted {
            break;
        }
        // Guard against unbounded ascent (evaluate earlier valid checkpoints for Pathfinder).
        if dot(&x, &x).sqrt() > 1e4 {
            unbounded = true;
            break;
        }
        if capture_pf {
            checkpoints.push((x.clone(), fx, diag_prec.clone()));
        }
    }

    let pf_pick = if let Some(rng) = pf_rng {
        evaluate_pathfinder_checkpoints(
            eval,
            funnel,
            &checkpoints,
            total_eval_cap,
            rng,
            elbo_eval_budget,
            &mut f_scratch,
        )?
    } else {
        None
    };

    if unbounded {
        return Ok((
            start.to_vec(),
            f64::NEG_INFINITY,
            false,
            vec![1.0; d],
            pf_pick,
        ));
    }

    let g_inf = g.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if g_inf < 1e-3 * init_grad_inf.max(1.0) {
        converged = true;
    }

    Ok((x, fx, converged, diag_prec, pf_pick))
}

/// Compact L-BFGS ascent on `l_tilde_u(u)` with Pathfinder ELBO typical-set selection.
///
/// Captures up to 6 evenly spaced trajectory checkpoints (including the final iterate),
/// scores each local diagonal Gaussian `N(x_l, diag(s_l^2))` using `K = 3` cheap scalar
/// `eval_pulled_back_u_lp` draws, and returns `(x_end, fx_end, converged, diag_prec, Option<(u_typ, lp_typ)>)`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(super) fn lbfgs_ascent_pathfinder_u<E: GradEvaluator>(
    eval: &mut CountingEval<'_, E>,
    funnel: &FunnelTransform,
    start: &[f64],
    max_iters: usize,
    init_grad_inf: f64,
    eval_cap: Option<usize>,
    rng: &mut Substream,
    elbo_eval_budget: usize,
) -> Result<(Vec<f64>, f64, bool, Vec<f64>, Option<PathfinderTuple>), OracleError> {
    let (x, fx, conv, dprec, pick) = lbfgs_ascent_u_core(
        eval,
        funnel,
        start,
        max_iters,
        init_grad_inf,
        eval_cap,
        eval_cap,
        Some(rng),
        elbo_eval_budget,
    )?;
    let tuple = pick.map(|p| (p.u_typ, p.lp_typ));
    Ok((x, fx, conv, dprec, tuple))
}

/// Compact L-BFGS ascent on `l_tilde_u(u)` with two-loop recursion and Armijo backtracking.
pub(super) fn lbfgs_ascent_u<E: GradEvaluator>(
    eval: &mut CountingEval<'_, E>,
    funnel: &FunnelTransform,
    start: &[f64],
    max_iters: usize,
    init_grad_inf: f64,
    eval_cap: Option<usize>,
) -> Result<(Vec<f64>, f64, bool, Vec<f64>), OracleError> {
    let (x, fx, conv, dprec, _) = lbfgs_ascent_u_core(
        eval,
        funnel,
        start,
        max_iters,
        init_grad_inf,
        eval_cap,
        eval_cap,
        None,
        0,
    )?;
    Ok((x, fx, conv, dprec))
}

/// Filter and deterministically order multi-path Pathfinder typical-set picks into physical
/// `pathfinder_starts` (up to 4).
#[allow(clippy::cast_precision_loss)]
pub(super) fn finalize_pathfinder_tuples(
    candidates: &[(usize, Vec<f64>, f64)],
    funnel: &FunnelTransform,
    dim: usize,
) -> Vec<Vec<f64>> {
    let mut valid: Vec<(usize, Vec<f64>, f64)> = Vec::new();
    for (path_idx, u_typ, lp_typ) in candidates {
        if !lp_typ.is_finite() || u_typ.len() != dim || !u_typ.iter().all(|v| v.is_finite()) {
            continue;
        }
        let (theta, _) = funnel.forward(u_typ);
        if theta.len() == dim && theta.iter().all(|v| v.is_finite()) {
            valid.push((*path_idx, theta, *lp_typ));
        }
    }
    if valid.is_empty() {
        return Vec::new();
    }

    let best_typ_lp = valid.iter().map(|v| v.2).fold(f64::NEG_INFINITY, f64::max);
    let min_lp = best_typ_lp - (2.0 * (dim as f64)).max(50.0);
    valid.retain(|v| v.2 >= min_lp);
    if valid.is_empty() {
        return Vec::new();
    }

    // If more than 4 paths passed, keep the 4 highest-density typical-set draws,
    // then sort deterministically by path index.
    if valid.len() > 4 {
        valid.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
        valid.truncate(4);
    }
    valid.sort_by_key(|v| v.0);

    valid.into_iter().map(|v| v.1).collect()
}
