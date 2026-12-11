//! Zero-Variance (ZV) Langevin Stein Control Variates (`Assaraf–Caffarel`).
//!
//! Uses gradients `grad log pi(theta)` already evaluated during sampling or IS polish
//! to construct zero-expectation control variates:
//!
//! - **ZV-1** (`degree = 1`, `p = d`): `phi_m(theta) = theta_m`,
//!   `A_pi phi_m(theta) = d/dtheta_m log pi(theta)`.
//! - **ZV-2** (`degree = 2`, `p = d(d+3)/2`): adds quadratic potentials
//!   `1/2 theta_i^2` and `theta_i theta_j` (`i < j`), giving
//!   `A_pi phi(theta) = tr(B) + (B theta + a)^T grad log pi(theta)`.
//!
//! ## Pilot-Only Selection & Unbiasedness
//!
//! - All admissibility checks (linear and quadratic Stein identities, tail-index
//!   `tail_nu > 2` for means and `tail_nu > 4` for variances/ZV-2, Pareto `k_hat < 0.5`),
//!   degree selection, coefficient fitting `(a, B)` with ridge `lambda_zv = p_zv / N_eff`,
//!   and the binary activation decision (via internal pilot cross-validation) are
//!   determined **strictly** on the pilot/fit fold without inspecting evaluation draws.
//! - On the evaluation fold, the frozen pilot-selected control variates are applied
//!   unconditionally.
//! - For unweighted i.i.d. draws, fixed-pilot ZV and 2-fold cross-fitted ZV are **exact
//!   finite-sample unbiased**; for self-normalized importance sampling (SNIS), ZV is
//!   **consistent and variance-reduced** (not exact finite-sample unbiased due to weight
//!   normalization).

use serde::{Deserialize, Serialize};

use crate::linalg::{chol_solve, cholesky};
use crate::num::{kish_ess, norm_quantile, weighted_mean_var};
use crate::tce::polish::estimate_tail_nu_weighted;

/// `O(p^3)` Cholesky compute bound for dense ZV Gram-matrix solves; beyond this
/// basis dimension we fall back to coordinate-wise 1-parameter ZV.
const MAX_ZV_CHOLESKY_BASIS: usize = 256;

/// Diagnostics for Zero-Variance Stein control-variate moment reduction.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ZvSteinDiagnostics {
    /// Polynomial degree of the Stein potential (`1` = linear, `2` = quadratic).
    pub degree: usize,
    /// Number of Stein basis functions `p_zv` per coordinate model.
    pub n_basis: usize,
    /// Geometric-mean variance reduction ratio `Var_raw / Var_zv` across improved
    /// mean coordinates (`> 1.0` when active).
    pub mean_var_reduction_ratio: f64,
    /// Number of coordinates whose posterior mean variance was strictly reduced.
    pub n_coords_improved: usize,
}

/// Output of ZV-Stein control-variate moment estimation.
#[derive(Clone, Debug)]
pub struct ZvSteinResult {
    /// ZV-adjusted posterior marginal means.
    pub mean: Vec<f64>,
    /// ZV-adjusted posterior marginal variances.
    pub var: Vec<f64>,
    /// Diagnostics summarizing degree, basis size, and variance reduction.
    pub diagnostics: ZvSteinDiagnostics,
}

/// Number of ZV-2 basis functions for dimension `d`: `d + d*(d+1)/2 = d*(d+3)/2`.
#[inline]
const fn zv2_basis_len(d: usize) -> usize {
    d + d * (d + 1) / 2
}

/// Evaluate Stein basis functions `g(theta) = (A_pi phi_1(theta), ..., A_pi phi_p(theta))`
/// into `out` (resized to `p`).
fn eval_stein_basis(theta: &[f64], grad: &[f64], degree: usize, out: &mut Vec<f64>) {
    let d = theta.len();
    out.clear();
    // Degree-1: A_pi(theta_m) = grad_m
    out.extend_from_slice(grad);
    if degree >= 2 {
        // Diagonal degree-2: A_pi(0.5 * theta_i^2) = 1 + theta_i * grad_i
        for i in 0..d {
            out.push(1.0 + theta[i] * grad[i]);
        }
        // Off-diagonal degree-2: A_pi(theta_i * theta_j) = theta_j * grad_i + theta_i * grad_j
        for i in 0..d {
            for j in (i + 1)..d {
                out.push(theta[j] * grad[i] + theta[i] * grad[j]);
            }
        }
    }
}

/// Boundary-decay and finite-moment admissibility check on `(draws, grads, weights)`.
///
/// Rejects if `k_hat >= 0.5`, if `tail_nu <= 2.0` (infinite variance, e.g. Cauchy),
/// or if either the linear Stein identity `E_pi[grad_j log pi] = 0` or the diagonal
/// quadratic Stein identity `E_pi[1 + (theta_j - mu_j) * grad_j log pi] = 0` fails
/// a Bonferroni-corrected `alpha`-level z-test (including exact nonzero constants
/// when `se == 0.0`).
fn passes_stein_guards(
    draws: &[Vec<f64>],
    grads: &[Vec<f64>],
    weights: &[f64],
    ess: f64,
    k_hat: Option<f64>,
    alpha: f64,
) -> bool {
    let d = draws.first().map_or(0, Vec::len);
    if d == 0 || draws.len() < 4 || grads.len() != draws.len() || weights.len() != draws.len() {
        return false;
    }
    if !ess.is_finite() || ess < 4.0 {
        return false;
    }
    if matches!(k_hat, Some(k) if !k.is_finite() || k >= 0.5) {
        return false;
    }

    // Verify all positive-weight draws and gradients are finite.
    for ((x, g), &w) in draws.iter().zip(grads).zip(weights) {
        if x.len() != d || g.len() != d {
            return false;
        }
        if w > 0.0
            && (!w.is_finite()
                || x.iter().any(|v| !v.is_finite())
                || g.iter().any(|v| !v.is_finite()))
        {
            return false;
        }
    }

    // Require finite second moments (tail_nu > 2.0) for mean ZV admissibility.
    let tail_nu = estimate_tail_nu_weighted(draws, weights);
    if !tail_nu.is_finite() || tail_nu <= 2.0 {
        return false;
    }

    // Test both linear and diagonal-quadratic Stein identities (2*d two-sided tests).
    let z_crit = norm_quantile(1.0 - alpha.clamp(1e-12, 0.5) / (4.0 * d as f64));
    let mut g_col = vec![0.0_f64; draws.len()];
    let mut x_col = vec![0.0_f64; draws.len()];
    let mut q_col = vec![0.0_f64; draws.len()];
    for j in 0..d {
        for (i, ((x, g), &w)) in draws.iter().zip(grads).zip(weights).enumerate() {
            if w > 0.0 && w.is_finite() {
                x_col[i] = x[j];
                g_col[i] = g[j];
            } else {
                x_col[i] = 0.0;
                g_col[i] = 0.0;
            }
        }
        let (mg, vg) = weighted_mean_var(&g_col, weights);
        if !mg.is_finite() || !vg.is_finite() {
            return false;
        }
        let seg = (vg.max(0.0) / ess).sqrt();
        if (seg == 0.0 && mg.abs() > 0.0) || (seg > 0.0 && mg.abs() > z_crit * seg) {
            return false;
        }

        let (mu_j, _) = weighted_mean_var(&x_col, weights);
        if !mu_j.is_finite() {
            return false;
        }
        for i in 0..draws.len() {
            if weights[i] > 0.0 && weights[i].is_finite() {
                q_col[i] = 1.0 + (x_col[i] - mu_j) * g_col[i];
            } else {
                q_col[i] = 0.0;
            }
        }
        let (mq, vq) = weighted_mean_var(&q_col, weights);
        if !mq.is_finite() || !vq.is_finite() {
            return false;
        }
        let seq = (vq.max(0.0) / ess).sqrt();
        if (seq == 0.0 && mq.abs() > 0.0) || (seq > 0.0 && mq.abs() > z_crit * seq) {
            return false;
        }
    }
    true
}

/// Fit ridge-regularized Stein control-variate coefficients on `(fit_draws, fit_grads, fit_w)`
/// for all `2*d` target moments (`theta_0..theta_{d-1}` and `theta_0^2..theta_{d-1}^2`).
///
/// Returns `coeffs[moment_idx][basis_idx]` for the unscaled basis `g(theta)`.
fn fit_ridge_cv_coeffs(
    fit_draws: &[&[f64]],
    fit_grads: &[&[f64]],
    fit_w: &[f64],
    fit_ess: f64,
    degree: usize,
) -> Option<Vec<Vec<f64>>> {
    let n = fit_draws.len();
    let d = fit_draws.first()?.len();
    let p = if degree >= 2 { zv2_basis_len(d) } else { d };
    if n < 2 || d == 0 || p == 0 {
        return None;
    }

    // Evaluate Stein basis on fitting fold.
    let mut basis_rows: Vec<Vec<f64>> = Vec::with_capacity(n);
    let mut scratch = Vec::with_capacity(p);
    for (x, g) in fit_draws.iter().zip(fit_grads) {
        eval_stein_basis(x, g, degree, &mut scratch);
        basis_rows.push(scratch.clone());
    }

    // RMS scaling per basis column (uncentered, preserving E[g] = 0).
    let mut rms = vec![0.0_f64; p];
    for (row, &w) in basis_rows.iter().zip(fit_w) {
        if w > 0.0 {
            for m in 0..p {
                rms[m] += w * row[m] * row[m];
            }
        }
    }
    let inv_rms: Vec<f64> = rms
        .iter()
        .map(|&r| {
            if r > f64::MIN_POSITIVE {
                1.0 / r.sqrt()
            } else {
                0.0
            }
        })
        .collect();

    // Weighted means of the 2*d target functions f_m.
    let n_targets = 2 * d;
    let mut f_mean = vec![0.0_f64; n_targets];
    for (&x, &w) in fit_draws.iter().zip(fit_w) {
        if w > 0.0 {
            for j in 0..d {
                f_mean[j] += w * x[j];
                f_mean[d + j] += w * x[j] * x[j];
            }
        }
    }

    // Coordinate-wise fallback when p exceeds the Cholesky compute bound or statistical DoF (fit_ess / 2).
    if p > MAX_ZV_CHOLESKY_BASIS || (p as f64) > fit_ess * 0.5 {
        let lam = 1.0 / fit_ess.max(1.0);
        let mut coeffs = vec![vec![0.0_f64; p]; n_targets];
        for j in 0..d {
            let mut g_var = 0.0_f64;
            let mut cov1 = 0.0_f64;
            let mut cov2 = 0.0_f64;
            for ((x, row), &w) in fit_draws.iter().zip(&basis_rows).zip(fit_w) {
                if w > 0.0 {
                    let g_scaled = row[j] * inv_rms[j];
                    g_var += w * g_scaled * g_scaled;
                    cov1 += w * (x[j] - f_mean[j]) * g_scaled;
                    cov2 += w * (x[j] * x[j] - f_mean[d + j]) * g_scaled;
                }
            }
            let denom = g_var + lam;
            if denom > 0.0 && inv_rms[j] > 0.0 {
                coeffs[j][j] = (cov1 / denom) * inv_rms[j];
                coeffs[d + j][j] = (cov2 / denom) * inv_rms[j];
            }
        }
        return Some(coeffs);
    }

    // Full p x p Gram matrix: G = sum_i w_i g_scaled_i g_scaled_i^T + lambda * I.
    let lam = p as f64 / fit_ess.max(1.0);
    let mut gram = vec![0.0_f64; p * p];
    for (row, &w) in basis_rows.iter().zip(fit_w) {
        if w > 0.0 {
            for a in 0..p {
                let ga = row[a] * inv_rms[a];
                if ga == 0.0 {
                    continue;
                }
                let wga = w * ga;
                for b in 0..=a {
                    gram[a * p + b] += wga * (row[b] * inv_rms[b]);
                }
            }
        }
    }
    for a in 0..p {
        for b in 0..a {
            gram[b * p + a] = gram[a * p + b];
        }
        gram[a * p + a] += lam;
    }

    let mut chol = gram;
    if cholesky(&mut chol, p).is_err() {
        return None;
    }

    // Solve for all 2*d target moments using the shared Cholesky factor.
    let mut rhs = vec![vec![0.0_f64; p]; n_targets];
    for ((&x, row), &w) in fit_draws.iter().zip(&basis_rows).zip(fit_w) {
        if w > 0.0 {
            for j in 0..d {
                let df1 = w * (x[j] - f_mean[j]);
                let df2 = w * (x[j] * x[j] - f_mean[d + j]);
                for m in 0..p {
                    let gm = row[m] * inv_rms[m];
                    rhs[j][m] += df1 * gm;
                    rhs[d + j][m] += df2 * gm;
                }
            }
        }
    }

    let mut coeffs = Vec::with_capacity(n_targets);
    for r in &rhs {
        let mut c = chol_solve(&chol, p, r);
        for m in 0..p {
            c[m] *= inv_rms[m];
            if !c[m].is_finite() {
                c[m] = 0.0;
            }
        }
        coeffs.push(c);
    }
    Some(coeffs)
}

/// Evaluate ZV-adjusted values on `eval_draws`, returning `(zv_mean, zv_var, raw_mean, raw_var)`
/// for each of the `2*d` target moments.
fn eval_cv_fold(
    eval_draws: &[&[f64]],
    eval_grads: &[&[f64]],
    eval_w: &[f64],
    coeffs: &[Vec<f64>],
    degree: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = eval_draws.len();
    let d = eval_draws[0].len();
    let n_targets = 2 * d;
    let p = if degree >= 2 { zv2_basis_len(d) } else { d };
    let mut basis = Vec::with_capacity(p);

    let mut raw_cols = vec![vec![0.0_f64; n]; n_targets];
    let mut zv_cols = vec![vec![0.0_f64; n]; n_targets];

    for i in 0..n {
        if !(eval_w[i] > 0.0 && eval_w[i].is_finite()) {
            continue;
        }
        let x = eval_draws[i];
        let g = eval_grads[i];
        eval_stein_basis(x, g, degree, &mut basis);
        for j in 0..d {
            let f1 = x[j];
            let f2 = x[j] * x[j];
            raw_cols[j][i] = f1;
            raw_cols[d + j][i] = f2;

            let mut cv1 = 0.0_f64;
            let mut cv2 = 0.0_f64;
            let c1 = &coeffs[j];
            let c2 = &coeffs[d + j];
            for m in 0..p {
                cv1 += c1[m] * basis[m];
                cv2 += c2[m] * basis[m];
            }
            zv_cols[j][i] = f1 - cv1;
            zv_cols[d + j][i] = f2 - cv2;
        }
    }

    let mut zv_mean = Vec::with_capacity(n_targets);
    let mut zv_var = Vec::with_capacity(n_targets);
    let mut raw_mean = Vec::with_capacity(n_targets);
    let mut raw_var = Vec::with_capacity(n_targets);
    for m in 0..n_targets {
        let (zm, zv) = weighted_mean_var(&zv_cols[m], eval_w);
        let (rm, rv) = weighted_mean_var(&raw_cols[m], eval_w);
        zv_mean.push(zm);
        zv_var.push(zv);
        raw_mean.push(rm);
        raw_var.push(rv);
    }
    (zv_mean, zv_var, raw_mean, raw_var)
}

/// Choose ZV polynomial degree (`1` or `2`) from `ess_half`, Cholesky compute bound,
/// and unclamped tail index `tail_nu > 4.0` (finite fourth moments for ZV-2).
fn choose_degree(d: usize, ess_half: f64, tail_nu: f64) -> usize {
    let p2 = zv2_basis_len(d);
    if p2 <= MAX_ZV_CHOLESKY_BASIS && ess_half >= p2 as f64 && tail_nu > 4.0 {
        2
    } else {
        1
    }
}

/// Frozen ZV-Stein control-variate plan selected strictly from a pilot fold.
struct PilotZvPlan {
    degree: usize,
    n_basis: usize,
    /// `active_coeffs[m]` is `Some(c)` iff internal pilot CV strictly reduced variance
    /// for moment `m` (`0..d` = means, `d..2*d` = second moments when `tail_nu > 4.0`).
    active_coeffs: Vec<Option<Vec<f64>>>,
    n_coords_improved: usize,
    mean_var_reduction_ratio: f64,
}

/// Split a pilot fold into two internal sub-folds and select admissibility, degree,
/// active coordinates, and coefficients strictly from `(fit_draws, fit_grads, fit_weights)`.
fn fit_pilot_zv_plan(
    fit_draws: &[Vec<f64>],
    fit_grads: &[Vec<f64>],
    fit_weights: &[f64],
    fit_ess: f64,
    k_hat: Option<f64>,
    alpha: f64,
) -> Option<PilotZvPlan> {
    if !passes_stein_guards(fit_draws, fit_grads, fit_weights, fit_ess, k_hat, alpha) {
        return None;
    }
    let n = fit_draws.len();
    let d = fit_draws[0].len();
    if n < 8 {
        return None;
    }

    let tail_nu = estimate_tail_nu_weighted(fit_draws, fit_weights);
    let degree = choose_degree(d, fit_ess * 0.5, tail_nu);
    let allow_var_zv = tail_nu > 4.0;

    // Internal strided K-fold CV strictly within the pilot sample to decide activation.
    // K = 5 (coprime to Halton bases 2 and 3) avoids parity-splitting correlations on
    // QMC batches while remaining invariant to sorted quantile grids.
    let k_folds = if n >= 20 { 5 } else { 2 };
    let mut fold_zv_num = vec![0.0_f64; 2 * d];
    let mut fold_rv_num = vec![0.0_f64; 2 * d];
    let mut fold_w_sum = 0.0_f64;

    for fold in 0..k_folds {
        let mut train_x: Vec<&[f64]> = Vec::with_capacity(n);
        let mut train_g: Vec<&[f64]> = Vec::with_capacity(n);
        let mut train_raw_w: Vec<f64> = Vec::with_capacity(n);

        let mut val_x: Vec<&[f64]> = Vec::with_capacity(n / k_folds + 1);
        let mut val_g: Vec<&[f64]> = Vec::with_capacity(n / k_folds + 1);
        let mut val_raw_w: Vec<f64> = Vec::with_capacity(n / k_folds + 1);

        for i in 0..n {
            let w = fit_weights[i];
            if !(w > 0.0 && w.is_finite()) {
                continue;
            }
            if i % k_folds == fold {
                val_x.push(&fit_draws[i]);
                val_g.push(&fit_grads[i]);
                val_raw_w.push(w);
            } else {
                train_x.push(&fit_draws[i]);
                train_g.push(&fit_grads[i]);
                train_raw_w.push(w);
            }
        }

        let sum_tr: f64 = train_raw_w.iter().sum();
        let sum_va: f64 = val_raw_w.iter().sum();
        if !(sum_tr > 0.0 && sum_va > 0.0) {
            return None;
        }
        let w_tr: Vec<f64> = train_raw_w.iter().map(|&w| w / sum_tr).collect();
        let w_va: Vec<f64> = val_raw_w.iter().map(|&w| w / sum_va).collect();
        let ess_tr = kish_ess(&w_tr);
        let ess_va = kish_ess(&w_va);
        if ess_tr < 2.0 || ess_va < 1.0 {
            return None;
        }

        let coeffs_tr = fit_ridge_cv_coeffs(&train_x, &train_g, &w_tr, ess_tr, degree)?;
        let (_, zv_va, _, rv_va) = eval_cv_fold(&val_x, &val_g, &w_va, &coeffs_tr, degree);
        for m in 0..(2 * d) {
            fold_zv_num[m] += sum_va * zv_va[m];
            fold_rv_num[m] += sum_va * rv_va[m];
        }
        fold_w_sum += sum_va;
    }

    if !(fold_w_sum > 0.0) {
        return None;
    }

    let mut active_mean = vec![false; d];
    let mut active_m2 = vec![false; d];
    let mut n_coords_improved = 0usize;
    let mut log_ratio_sum = 0.0_f64;

    for j in 0..d {
        let raw_v = fold_rv_num[j] / fold_w_sum;
        let zv_v = fold_zv_num[j] / fold_w_sum;
        if zv_v.is_finite() && raw_v.is_finite() && zv_v >= 0.0 && zv_v < raw_v {
            active_mean[j] = true;
            n_coords_improved += 1;
            let ratio = if zv_v > 0.0 {
                (raw_v / zv_v).max(1.0)
            } else {
                fit_ess
            };
            log_ratio_sum += ratio.ln();
        }

        if allow_var_zv {
            let raw_v2 = fold_rv_num[d + j] / fold_w_sum;
            let zv_v2 = fold_zv_num[d + j] / fold_w_sum;
            if zv_v2.is_finite() && raw_v2.is_finite() && zv_v2 >= 0.0 && zv_v2 < raw_v2 {
                active_m2[j] = true;
            }
        }
    }

    if n_coords_improved == 0 {
        return None;
    }

    // Fit final coefficients on the full pilot fold for all pilot-approved moments.
    let fit_x: Vec<&[f64]> = fit_draws.iter().map(Vec::as_slice).collect();
    let fit_g: Vec<&[f64]> = fit_grads.iter().map(Vec::as_slice).collect();
    let full_coeffs = fit_ridge_cv_coeffs(&fit_x, &fit_g, fit_weights, fit_ess, degree)?;

    let mut active_coeffs = vec![None; 2 * d];
    for j in 0..d {
        if active_mean[j] {
            active_coeffs[j] = Some(full_coeffs[j].clone());
        }
        if active_m2[j] {
            active_coeffs[d + j] = Some(full_coeffs[d + j].clone());
        }
    }

    let n_basis = if degree >= 2 { zv2_basis_len(d) } else { d };
    let mean_var_reduction_ratio = (log_ratio_sum / n_coords_improved as f64).exp();

    Some(PilotZvPlan {
        degree,
        n_basis,
        active_coeffs,
        n_coords_improved,
        mean_var_reduction_ratio,
    })
}

/// Apply a frozen pilot-selected ZV plan unconditionally to `(eval_draws, eval_grads, eval_weights)`.
///
/// Never inspects `eval_*` to decide activation or degree. Returns `(mean, m2)` of length `d` each.
fn apply_pilot_zv_plan(
    plan: Option<&PilotZvPlan>,
    eval_draws: &[&[f64]],
    eval_grads: &[&[f64]],
    eval_weights: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let n = eval_draws.len();
    let d = eval_draws[0].len();
    let n_targets = 2 * d;
    let mut cols = vec![vec![0.0_f64; n]; n_targets];

    if let Some(p) = plan {
        let p_len = if p.degree >= 2 { zv2_basis_len(d) } else { d };
        let mut basis = Vec::with_capacity(p_len);
        for i in 0..n {
            if !(eval_weights[i] > 0.0 && eval_weights[i].is_finite()) {
                continue;
            }
            let x = eval_draws[i];
            let g = eval_grads[i];
            eval_stein_basis(x, g, p.degree, &mut basis);
            for j in 0..d {
                let f1 = x[j];
                cols[j][i] = if let Some(ref c1) = p.active_coeffs[j] {
                    let cv1: f64 = c1.iter().zip(&basis).map(|(a, b)| a * b).sum();
                    f1 - cv1
                } else {
                    f1
                };
                let f2 = x[j] * x[j];
                cols[d + j][i] = if let Some(ref c2) = p.active_coeffs[d + j] {
                    let cv2: f64 = c2.iter().zip(&basis).map(|(a, b)| a * b).sum();
                    f2 - cv2
                } else {
                    f2
                };
            }
        }
    } else {
        for i in 0..n {
            if !(eval_weights[i] > 0.0 && eval_weights[i].is_finite()) {
                continue;
            }
            let x = eval_draws[i];
            for j in 0..d {
                cols[j][i] = x[j];
                cols[d + j][i] = x[j] * x[j];
            }
        }
    }

    let mut out_mean = Vec::with_capacity(d);
    let mut out_m2 = Vec::with_capacity(d);
    for j in 0..d {
        let (m1, _) = weighted_mean_var(&cols[j], eval_weights);
        let (m2, _) = weighted_mean_var(&cols[d + j], eval_weights);
        out_mean.push(m1);
        out_m2.push(m2);
    }
    (out_mean, out_m2)
}

/// Apply 2-fold cross-fitted ZV-Stein control variates to importance-weighted draws.
///
/// Each fold's Stein guards, degree, active coordinates, and coefficients `(a, B)` are
/// decided **strictly** on the opposite fold (zero evaluation-fold peeking) and applied
/// unconditionally. Exact finite-sample unbiased for unweighted i.i.d. draws; consistent
/// and variance-reduced for self-normalized IS.
///
/// Returns `None` if neither fold's pilot approves any coordinate.
pub fn try_zv_stein_weighted(
    draws: &[Vec<f64>],
    grads: &[Vec<f64>],
    weights: &[f64],
    ess: f64,
    k_hat: Option<f64>,
    alpha: f64,
) -> Option<ZvSteinResult> {
    let d = draws.first().map_or(0, Vec::len);
    let n = draws.len();
    if d == 0 || n < 16 || grads.len() != n || weights.len() != n {
        return None;
    }
    if !ess.is_finite() || ess < 8.0 {
        return None;
    }

    // Split into interleaved even (Fold A) and odd (Fold B) folds.
    let mut draws_a: Vec<Vec<f64>> = Vec::with_capacity(n.div_ceil(2));
    let mut grads_a: Vec<Vec<f64>> = Vec::with_capacity(n.div_ceil(2));
    let mut raw_w_a: Vec<f64> = Vec::with_capacity(n.div_ceil(2));

    let mut draws_b: Vec<Vec<f64>> = Vec::with_capacity(n / 2);
    let mut grads_b: Vec<Vec<f64>> = Vec::with_capacity(n / 2);
    let mut raw_w_b: Vec<f64> = Vec::with_capacity(n / 2);

    for i in 0..n {
        if i % 2 == 0 {
            draws_a.push(draws[i].clone());
            grads_a.push(grads[i].clone());
            raw_w_a.push(weights[i].max(0.0));
        } else {
            draws_b.push(draws[i].clone());
            grads_b.push(grads[i].clone());
            raw_w_b.push(weights[i].max(0.0));
        }
    }

    let sum_a: f64 = raw_w_a.iter().sum();
    let sum_b: f64 = raw_w_b.iter().sum();
    if !(sum_a > 0.0 && sum_b > 0.0) {
        return None;
    }
    let total_w = sum_a + sum_b;
    let frac_a = sum_a / total_w;
    let frac_b = sum_b / total_w;

    let w_a: Vec<f64> = raw_w_a.iter().map(|&w| w / sum_a).collect();
    let w_b: Vec<f64> = raw_w_b.iter().map(|&w| w / sum_b).collect();
    let ess_a = kish_ess(&w_a);
    let ess_b = kish_ess(&w_b);

    // Strictly independent pilot decisions on each fold.
    let plan_a = fit_pilot_zv_plan(&draws_a, &grads_a, &w_a, ess_a, k_hat, alpha);
    let plan_b = fit_pilot_zv_plan(&draws_b, &grads_b, &w_b, ess_b, k_hat, alpha);
    if plan_a.is_none() && plan_b.is_none() {
        return None;
    }

    let ref_x_a: Vec<&[f64]> = draws_a.iter().map(Vec::as_slice).collect();
    let ref_g_a: Vec<&[f64]> = grads_a.iter().map(Vec::as_slice).collect();
    let ref_x_b: Vec<&[f64]> = draws_b.iter().map(Vec::as_slice).collect();
    let ref_g_b: Vec<&[f64]> = grads_b.iter().map(Vec::as_slice).collect();

    // Unconditional out-of-fold evaluation: A -> B and B -> A.
    let (mean_b, m2_b) = apply_pilot_zv_plan(plan_a.as_ref(), &ref_x_b, &ref_g_b, &w_b);
    let (mean_a, m2_a) = apply_pilot_zv_plan(plan_b.as_ref(), &ref_x_a, &ref_g_a, &w_a);

    let mut out_mean = Vec::with_capacity(d);
    let mut out_m2 = Vec::with_capacity(d);
    for j in 0..d {
        out_mean.push(frac_a * mean_a[j] + frac_b * mean_b[j]);
        out_m2.push(frac_a * m2_a[j] + frac_b * m2_b[j]);
    }

    // Compute raw marginal variances as safe fallback when m2_zv - mean_zv^2 <= 0.
    let mut out_var = Vec::with_capacity(d);
    let mut col = vec![0.0_f64; n];
    for j in 0..d {
        let v_zv = out_m2[j] - out_mean[j] * out_mean[j];
        if v_zv.is_finite() && v_zv > 0.0 {
            out_var.push(v_zv);
        } else {
            for i in 0..n {
                col[i] = draws[i][j];
            }
            let (_, v_raw) = weighted_mean_var(&col, weights);
            out_var.push(v_raw.max(0.0));
        }
    }

    let (degree, n_basis, n_coords_improved, mean_var_reduction_ratio) = match (&plan_a, &plan_b) {
        (Some(pa), Some(pb)) => (
            pa.degree.max(pb.degree),
            pa.n_basis.max(pb.n_basis),
            pa.n_coords_improved.max(pb.n_coords_improved),
            (pa.mean_var_reduction_ratio * pb.mean_var_reduction_ratio).sqrt(),
        ),
        (Some(p), None) | (None, Some(p)) => (
            p.degree,
            p.n_basis,
            p.n_coords_improved,
            p.mean_var_reduction_ratio,
        ),
        (None, None) => unreachable!(),
    };

    Some(ZvSteinResult {
        mean: out_mean,
        var: out_var,
        diagnostics: ZvSteinDiagnostics {
            degree,
            n_basis,
            mean_var_reduction_ratio,
            n_coords_improved,
        },
    })
}

/// Apply 2-fold cross-fitted ZV-Stein control variates to unweighted draws.
///
/// Exact finite-sample unbiased because each fold's guards, degree, activation, and
/// coefficients depend strictly on the opposite fold.
pub fn try_zv_stein_unweighted(
    draws: &[Vec<f64>],
    grads: &[Vec<f64>],
    ess: f64,
    alpha: f64,
) -> Option<ZvSteinResult> {
    if draws.is_empty() {
        return None;
    }
    let w = vec![1.0 / draws.len() as f64; draws.len()];
    try_zv_stein_weighted(draws, grads, &w, ess, None, alpha)
}

/// Fit ZV-Stein guards, degree, activation, and coefficients **strictly** on `fit_*`
/// (Pilot / Half A) and apply unconditionally to `eval_*` (fresh Half B / Production).
///
/// Zero evaluation-sample peeking: exact finite-sample unbiased for unweighted i.i.d.
/// draws, and consistent/variance-reduced for self-normalized IS.
#[allow(clippy::too_many_arguments)]
pub fn fit_and_apply_zv_split(
    fit_draws: &[Vec<f64>],
    fit_grads: &[Vec<f64>],
    fit_weights: &[f64],
    fit_ess: f64,
    eval_draws: &[Vec<f64>],
    eval_grads: &[Vec<f64>],
    eval_weights: &[f64],
    _eval_ess: f64,
    k_hat: Option<f64>,
    alpha: f64,
) -> Option<ZvSteinResult> {
    let plan = fit_pilot_zv_plan(fit_draws, fit_grads, fit_weights, fit_ess, k_hat, alpha)?;
    let d = fit_draws[0].len();
    if eval_draws.is_empty()
        || eval_grads.len() != eval_draws.len()
        || eval_weights.len() != eval_draws.len()
        || eval_draws.iter().any(|x| x.len() != d)
        || eval_grads.iter().any(|g| g.len() != d)
    {
        return None;
    }

    let eval_x: Vec<&[f64]> = eval_draws.iter().map(Vec::as_slice).collect();
    let eval_g: Vec<&[f64]> = eval_grads.iter().map(Vec::as_slice).collect();
    let (out_mean, out_m2) = apply_pilot_zv_plan(Some(&plan), &eval_x, &eval_g, eval_weights);

    let mut out_var = Vec::with_capacity(d);
    let mut col = vec![0.0_f64; eval_draws.len()];
    for j in 0..d {
        let v_zv = out_m2[j] - out_mean[j] * out_mean[j];
        if v_zv.is_finite() && v_zv > 0.0 {
            out_var.push(v_zv);
        } else {
            for i in 0..eval_draws.len() {
                col[i] = eval_draws[i][j];
            }
            let (_, v_raw) = weighted_mean_var(&col, eval_weights);
            out_var.push(v_raw.max(0.0));
        }
    }

    Some(ZvSteinResult {
        mean: out_mean,
        var: out_var,
        diagnostics: ZvSteinDiagnostics {
            degree: plan.degree,
            n_basis: plan.n_basis,
            mean_var_reduction_ratio: plan.mean_var_reduction_ratio,
            n_coords_improved: plan.n_coords_improved,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling::{self, StreamTag};
    use numenomics_core::rng::{PhaseDomain, Substream};

    #[test]
    fn zv_stein_reduces_gaussian_variance_dramatically() {
        // Anisotropic 4D Gaussian N(mu, diag(sigma^2)): score is -(x - mu) / sigma^2.
        let mu = [1.5, -2.0, 0.5, 3.0];
        let sd = [0.5, 2.0, 1.0, 3.0];
        let d = 4;
        let n = 400;
        let mut rng = sampling::stream(123, PhaseDomain::Production, 0, StreamTag::Proposal, 1);

        let mut draws = Vec::with_capacity(n);
        let mut grads = Vec::with_capacity(n);
        for _ in 0..n {
            let z = sampling::std_normal_vec(&mut rng, d);
            let mut x = Vec::with_capacity(d);
            let mut g = Vec::with_capacity(d);
            for j in 0..d {
                let xj = mu[j] + sd[j] * z[j];
                x.push(xj);
                g.push(-(xj - mu[j]) / (sd[j] * sd[j]));
            }
            draws.push(x);
            grads.push(g);
        }

        let res = try_zv_stein_unweighted(&draws, &grads, n as f64, 0.05)
            .expect("ZV Stein should activate on Gaussian draws");
        assert_eq!(res.diagnostics.degree, 2);
        assert_eq!(res.diagnostics.n_coords_improved, d);
        assert!(
            res.diagnostics.mean_var_reduction_ratio > 50.0,
            "expected >50x variance reduction on Gaussian, got {}",
            res.diagnostics.mean_var_reduction_ratio
        );
        for j in 0..d {
            assert!(
                (res.mean[j] - mu[j]).abs() < 0.02 * sd[j],
                "coord {j}: expected {}, got {}",
                mu[j],
                res.mean[j]
            );
            assert!(
                (res.var[j] - sd[j] * sd[j]).abs() < 0.05 * sd[j] * sd[j],
                "var {j}: expected {}, got {}",
                sd[j] * sd[j],
                res.var[j]
            );
        }
    }

    #[test]
    fn zv_stein_rejects_boundary_violation() {
        // Exponential(1) on (0, inf) has pi(0) = 1 != 0, so E[grad log pi] = -1 != 0.
        let n = 300;
        let mut rng = sampling::stream(9, PhaseDomain::Production, 0, StreamTag::Proposal, 2);
        let mut draws = Vec::with_capacity(n);
        let mut grads = Vec::with_capacity(n);
        for _ in 0..n {
            let u = rng.uniform_f64().clamp(1e-12, 1.0 - 1e-12);
            let x = -u.ln();
            draws.push(vec![x]);
            grads.push(vec![-1.0]);
        }
        assert!(
            try_zv_stein_unweighted(&draws, &grads, n as f64, 0.05).is_none(),
            "ZV Stein must reject non-zero boundary score"
        );
    }

    #[test]
    fn zv_stein_split_is_unbiased_on_curved_banana() {
        // 2D Rosenbrock-like banana: x0 ~ N(0, 1), x1 | x0 ~ N(x0^2 - 1, 0.25^2).
        // Exact E[x0] = 0, E[x1] = 0.
        let s1 = 0.25_f64;
        let n_half = 400;
        let mut rng = sampling::stream(77, PhaseDomain::Pilot, 0, StreamTag::Proposal, 3);
        let sample_banana = |rng: &mut Substream, n: usize| -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
            let mut xs = Vec::with_capacity(n);
            let mut gs = Vec::with_capacity(n);
            for _ in 0..n {
                let z = sampling::std_normal_vec(rng, 2);
                let x0 = z[0];
                let x1 = (x0 * x0 - 1.0) + s1 * z[1];
                let r1 = x1 - (x0 * x0 - 1.0);
                // grad log pi(x0, x1) = [-x0 + (r1 / s1^2) * 2*x0, -r1 / s1^2]
                let g1 = -r1 / (s1 * s1);
                let g0 = -x0 - g1 * 2.0 * x0;
                xs.push(vec![x0, x1]);
                gs.push(vec![g0, g1]);
            }
            (xs, gs)
        };
        let (fit_x, fit_g) = sample_banana(&mut rng, n_half);
        let (eval_x, eval_g) = sample_banana(&mut rng, n_half);
        let w = vec![1.0 / n_half as f64; n_half];

        let res = fit_and_apply_zv_split(
            &fit_x,
            &fit_g,
            &w,
            n_half as f64,
            &eval_x,
            &eval_g,
            &w,
            n_half as f64,
            None,
            0.05,
        )
        .expect("ZV Stein should activate on smooth banana");
        assert!(
            res.diagnostics.mean_var_reduction_ratio > 1.0,
            "expected variance reduction > 1.0, got {}",
            res.diagnostics.mean_var_reduction_ratio
        );
        assert!(res.mean[0].abs() < 0.05, "mean[0]={}", res.mean[0]);
        assert!(res.mean[1].abs() < 0.05, "mean[1]={}", res.mean[1]);
    }

    #[test]
    fn zv_stein_rejects_truncated_normal() {
        use crate::num::norm_cdf;
        let n = 1024usize;
        let a = norm_cdf(-1.0);
        let b = norm_cdf(1.0);
        let x: Vec<Vec<f64>> = (0..n)
            .map(|i| vec![norm_quantile(a + (b - a) * (i as f64 + 0.5) / n as f64)])
            .collect();
        let g: Vec<Vec<f64>> = x.iter().map(|v| vec![-v[0]]).collect();
        assert!(
            try_zv_stein_unweighted(&x, &g, n as f64, 0.05).is_none(),
            "ZV Stein must reject truncated N(0,1) on [-1,1] via quadratic Stein identity"
        );
    }

    #[test]
    fn zv_stein_rejects_cauchy() {
        let n = 1024usize;
        let x: Vec<Vec<f64>> = (0..n)
            .map(|i| vec![(std::f64::consts::PI * ((i as f64 + 0.5) / n as f64 - 0.5)).tan()])
            .collect();
        let g: Vec<Vec<f64>> = x
            .iter()
            .map(|v| vec![-2.0 * v[0] / (1.0 + v[0] * v[0])])
            .collect();
        assert!(
            try_zv_stein_unweighted(&x, &g, n as f64, 0.05).is_none(),
            "ZV Stein must reject Cauchy via tail_nu <= 2.0"
        );
    }

    #[test]
    fn zv_stein_rejects_exact_constant_exponential_score() {
        let n = 1024;
        let x: Vec<Vec<f64>> = (0..n)
            .map(|i| vec![-((i as f64 + 0.5) / n as f64).ln()])
            .collect();
        let g = vec![vec![-1.0]; n];
        assert!(
            try_zv_stein_unweighted(&x, &g, n as f64, 0.05).is_none(),
            "ZV Stein must reject exact constant nonzero score even when se == 0.0"
        );
    }

    #[test]
    fn zv_stein_gamma_unbiased_monte_carlo() {
        // Gamma(3, 1): E[X] = 3.0, grad log pi(x) = 2/x - 1.
        let mut fit = Vec::with_capacity(512);
        for i in 0..512usize {
            let p = (i as f64 + 0.5) / 512.0;
            let (mut lo, mut hi) = (0.0_f64, 30.0_f64);
            for _ in 0..60 {
                let mid = f64::midpoint(lo, hi);
                if 1.0 - (-mid).exp() * (1.0 + mid + 0.5 * mid * mid) < p {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            fit.push(vec![f64::midpoint(lo, hi)]);
        }
        let fg: Vec<Vec<f64>> = fit.iter().map(|x| vec![2.0 / x[0] - 1.0]).collect();
        let fw = vec![1.0 / 512.0; 512];

        let reps = 2_000usize;
        let m = 16usize;
        let ew = vec![1.0 / m as f64; m];
        let mut rng = sampling::stream(42, PhaseDomain::Production, 0, StreamTag::Proposal, 9);

        let mut cf_sum = 0.0_f64;
        let mut cf_sum2 = 0.0_f64;
        let mut split_delta_sum = 0.0_f64;
        let mut split_delta_sum2 = 0.0_f64;
        let mut split_active = 0usize;

        for _ in 0..reps {
            let mut x = Vec::with_capacity(m);
            let mut g = Vec::with_capacity(m);
            let mut raw_sum = 0.0_f64;
            for _ in 0..m {
                let u1 = rng.uniform_f64().clamp(1e-12, 1.0 - 1e-12);
                let u2 = rng.uniform_f64().clamp(1e-12, 1.0 - 1e-12);
                let u3 = rng.uniform_f64().clamp(1e-12, 1.0 - 1e-12);
                let v = -(u1 * u2 * u3).ln();
                raw_sum += v;
                x.push(vec![v]);
                g.push(vec![2.0 / v - 1.0]);
            }
            let raw = raw_sum / m as f64;

            let cf_est = try_zv_stein_unweighted(&x, &g, m as f64, 0.05).map_or(raw, |r| r.mean[0]);
            cf_sum += cf_est;
            cf_sum2 += cf_est * cf_est;

            let split_est = match fit_and_apply_zv_split(
                &fit, &fg, &fw, 512.0, &x, &g, &ew, m as f64, None, 0.05,
            ) {
                Some(r) => {
                    split_active += 1;
                    r.mean[0]
                }
                None => raw,
            };
            let delta = split_est - raw;
            split_delta_sum += delta;
            split_delta_sum2 += delta * delta;
        }

        assert!(split_active == reps, "fixed pilot should always activate");
        let r = reps as f64;
        let delta_mean = split_delta_sum / r;
        let delta_se = ((split_delta_sum2 / r - delta_mean * delta_mean) / r).sqrt();
        assert!(
            delta_mean.abs() <= 2.5 * delta_se,
            "fixed-pilot split bias {delta_mean} exceeds 2.5 SE ({delta_se})"
        );

        let cf_mean = cf_sum / r;
        let cf_se = ((cf_sum2 / r - cf_mean * cf_mean) / r).sqrt();
        assert!(
            (cf_mean - 3.0).abs() <= 2.5 * cf_se,
            "crossfit mean {cf_mean} differs from 3.0 by > 2.5 SE ({cf_se})"
        );
    }

    #[test]
    fn zv_stein_rejects_shifted_cauchy_importance_weights() {
        let mut rng = Substream::new(0x54C4, PhaseDomain::Pilot, 0, 1);
        let n = 4096usize;
        let mut draws = Vec::with_capacity(n);
        let mut grads = Vec::with_capacity(n);
        let mut log_w = Vec::with_capacity(n);
        for _ in 0..n {
            let u = rng.uniform_f64().clamp(1e-12, 1.0 - 1e-12);
            let x = 50.0 + 50.0 * (std::f64::consts::PI * (u - 0.5)).tan();
            let log_pi = -(1.0 + x * x).ln();
            let log_q = -50.0_f64.ln() - (1.0 + ((x - 50.0) / 50.0).powi(2)).ln();
            draws.push(vec![x]);
            grads.push(vec![-2.0 * x / (1.0 + x * x)]);
            log_w.push(log_pi - log_q);
        }
        let max_lw = log_w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut w: Vec<f64> = log_w.iter().map(|&lw| (lw - max_lw).exp()).collect();
        let ws: f64 = w.iter().sum();
        for wi in &mut w {
            *wi /= ws;
        }
        let nu = crate::tce::polish::estimate_tail_nu_weighted(&draws, &w);
        assert!(
            nu <= 2.0,
            "weighted Hill nu on Cauchy(0,1) via Cauchy(50,50) must be <= 2.0, got {nu}"
        );
        let res = try_zv_stein_weighted(&draws, &grads, &w, kish_ess(&w), Some(0.12), 0.05);
        assert!(
            res.is_none(),
            "Cauchy(0,1) sampled through Cauchy(50,50) must be rejected by mean-ZV admissibility"
        );
    }

    #[test]
    fn zv_stein_skips_zero_weight_nan_score_rows() {
        let mut rng = Substream::new(0x58A8, PhaseDomain::Pilot, 0, 2);
        let sample_gamma3 = |rng: &mut Substream| -> f64 {
            let mut s = 0.0;
            for _ in 0..3 {
                let u = rng.uniform_f64().clamp(1e-12, 1.0 - 1e-12);
                s += -u.ln();
            }
            s
        };
        let n_fit = 512usize;
        let mut fit = Vec::with_capacity(n_fit + 1);
        let mut fg = Vec::with_capacity(n_fit + 1);
        let mut fw = vec![1.0 / n_fit as f64; n_fit];
        for _ in 0..n_fit {
            let v = sample_gamma3(&mut rng);
            fit.push(vec![v]);
            fg.push(vec![2.0 / v - 1.0]);
        }
        // Append an outside-support zero-weight row with NaN score to pilot too.
        fit.push(vec![-1.0]);
        fg.push(vec![f64::NAN]);
        fw.push(0.0);

        let n_eval = 64usize;
        let mut eval = Vec::with_capacity(n_eval + 1);
        let mut eg = Vec::with_capacity(n_eval + 1);
        let mut ew = vec![1.0 / n_eval as f64; n_eval];
        for _ in 0..n_eval {
            let v = sample_gamma3(&mut rng);
            eval.push(vec![v]);
            eg.push(vec![2.0 / v - 1.0]);
        }
        eval.push(vec![-1.0]);
        eg.push(vec![f64::NAN]);
        ew.push(0.0);

        let res = fit_and_apply_zv_split(
            &fit,
            &fg,
            &fw,
            n_fit as f64,
            &eval,
            &eg,
            &ew,
            n_eval as f64,
            None,
            0.05,
        )
        .expect("valid Gamma fold with zero-weight NaN row should succeed");
        assert!(
            res.mean[0].is_finite() && res.var[0].is_finite(),
            "zero-weight NaN row poisoned output: mean={:?}, var={:?}",
            res.mean,
            res.var
        );
    }
}
