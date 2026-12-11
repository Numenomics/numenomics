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
//! ## F-11 Unbiasedness & Zero Magic Numbers
//!
//! - Coefficients `(a, B)` are fit via ridge-regularized OLS with
//!   `lambda_zv = p_zv / N_eff` strictly on an independent fold (Pilot / Half A)
//!   and applied **only** to out-of-fold draws (Half B / Production), or via
//!   2-fold cross-fitting (`A -> B`, `B -> A`).
//! - Boundary-decay / finite-variance guards reject ZV whenever Pareto `k_hat >= 0.5`
//!   or the empirical Stein identity `E[grad log pi] = 0` fails a Bonferroni-corrected
//!   `alpha`-level z-test.
//! - Each moment `f_m` is upgraded only when out-of-fold ZV variance is strictly
//!   lower than raw variance (`Var_zv < Var_raw`).

use serde::{Deserialize, Serialize};

use crate::linalg::{chol_solve, cholesky};
use crate::num::{kish_ess, norm_quantile, weighted_mean_var};
use crate::tce::polish::estimate_tail_nu;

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

/// Boundary-decay and finite-variance check on `(draws, grads, weights)`.
///
/// Rejects if `k_hat >= 0.5` or if the empirical Stein identity `E_pi[grad log pi] = 0`
/// is rejected at Bonferroni-corrected level `alpha`.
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

    // Boundary-decay test: E_pi[grad_j log pi(theta)] == 0 for every coordinate j.
    let z_crit = norm_quantile(1.0 - alpha.clamp(1e-12, 0.5) / (2.0 * d as f64));
    let mut col = vec![0.0_f64; draws.len()];
    for j in 0..d {
        for (i, g) in grads.iter().enumerate() {
            col[i] = g[j];
        }
        let (m, v) = weighted_mean_var(&col, weights);
        if !m.is_finite() || !v.is_finite() {
            return false;
        }
        let se = (v / ess).sqrt();
        if se > 0.0 && m.abs() > z_crit * se {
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
        .map(|&r| if r > 1e-24 { 1.0 / r.sqrt() } else { 0.0 })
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

    // Coordinate-wise fallback when p > 256 (high-D): 1-parameter ZV per coordinate.
    if p > 256 {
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

/// Choose ZV polynomial degree (`1` or `2`) from `ess_half` and tail heaviness without magic numbers.
fn choose_degree(d: usize, ess_half: f64, draws: &[Vec<f64>]) -> usize {
    let p2 = zv2_basis_len(d);
    if p2 <= 256 && ess_half >= p2 as f64 && estimate_tail_nu(draws) >= 3.0 - f64::EPSILON {
        2
    } else {
        1
    }
}

/// Apply 2-fold cross-fitted ZV-Stein control variates to importance-weighted draws.
///
/// Fits `(a, B)` on Half A -> evaluates on Half B, and fits on Half B -> evaluates on Half A,
/// preserving exact F-11 unbiasedness while utilizing 100% of the sample.
/// Returns `None` if Stein guards fail or if no coordinate sees a strict variance reduction.
pub fn try_zv_stein_weighted(
    draws: &[Vec<f64>],
    grads: &[Vec<f64>],
    weights: &[f64],
    ess: f64,
    k_hat: Option<f64>,
    alpha: f64,
) -> Option<ZvSteinResult> {
    if !passes_stein_guards(draws, grads, weights, ess, k_hat, alpha) {
        return None;
    }
    let d = draws[0].len();
    let n = draws.len();

    // Split into interleaved even (Half A) and odd (Half B) folds.
    let mut draws_a: Vec<&[f64]> = Vec::with_capacity(n.div_ceil(2));
    let mut grads_a: Vec<&[f64]> = Vec::with_capacity(n.div_ceil(2));
    let mut raw_w_a: Vec<f64> = Vec::with_capacity(n.div_ceil(2));

    let mut draws_b: Vec<&[f64]> = Vec::with_capacity(n / 2);
    let mut grads_b: Vec<&[f64]> = Vec::with_capacity(n / 2);
    let mut raw_w_b: Vec<f64> = Vec::with_capacity(n / 2);

    for i in 0..n {
        if i % 2 == 0 {
            draws_a.push(&draws[i]);
            grads_a.push(&grads[i]);
            raw_w_a.push(weights[i].max(0.0));
        } else {
            draws_b.push(&draws[i]);
            grads_b.push(&grads[i]);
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
    if ess_a < 2.0 || ess_b < 2.0 {
        return None;
    }

    let degree = choose_degree(d, ess_a.min(ess_b), draws);
    let coeffs_a = fit_ridge_cv_coeffs(&draws_a, &grads_a, &w_a, ess_a, degree)?;
    let coeffs_b = fit_ridge_cv_coeffs(&draws_b, &grads_b, &w_b, ess_b, degree)?;

    // Out-of-fold evaluation: A -> B and B -> A.
    let (zm_b, zv_b, rm_b, rv_b) = eval_cv_fold(&draws_b, &grads_b, &w_b, &coeffs_a, degree);
    let (zm_a, zv_a, rm_a, rv_a) = eval_cv_fold(&draws_a, &grads_a, &w_a, &coeffs_b, degree);

    let mut out_mean = Vec::with_capacity(d);
    let mut out_m2 = Vec::with_capacity(d);
    let mut n_coords_improved = 0usize;
    let mut log_ratio_sum = 0.0_f64;

    for j in 0..d {
        let raw_m = frac_a * rm_a[j] + frac_b * rm_b[j];
        let raw_v = frac_a * rv_a[j] + frac_b * rv_b[j];
        let zv_m = frac_a * zm_a[j] + frac_b * zm_b[j];
        let zv_v = frac_a * zv_a[j] + frac_b * zv_b[j];

        if zv_m.is_finite() && zv_v.is_finite() && zv_v < raw_v && zv_v >= 0.0 {
            out_mean.push(zv_m);
            n_coords_improved += 1;
            let ratio = if zv_v > 0.0 {
                (raw_v / zv_v).max(1.0)
            } else {
                // Exact zero-variance match (e.g. quadratic log-density with ZV-1/2).
                ess
            };
            log_ratio_sum += ratio.ln();
        } else {
            out_mean.push(raw_m);
        }

        let raw_m2 = frac_a * rm_a[d + j] + frac_b * rm_b[d + j];
        let raw_v2 = frac_a * rv_a[d + j] + frac_b * rv_b[d + j];
        let zv_m2 = frac_a * zm_a[d + j] + frac_b * zm_b[d + j];
        let zv_v2 = frac_a * zv_a[d + j] + frac_b * zv_b[d + j];
        if zv_m2.is_finite() && zv_v2.is_finite() && zv_v2 < raw_v2 {
            out_m2.push(zv_m2);
        } else {
            out_m2.push(raw_m2);
        }
    }

    if n_coords_improved == 0 {
        return None;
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

    let n_basis = if degree >= 2 { zv2_basis_len(d) } else { d };
    let mean_var_reduction_ratio = (log_ratio_sum / n_coords_improved as f64).exp();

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

/// Fit ZV-Stein coefficients strictly on `fit_*` (Pilot / Half A) and apply ONLY to
/// `eval_*` (fresh Half B / Production) for strict one-way F-11 unbiasedness.
#[allow(clippy::too_many_arguments)]
pub fn fit_and_apply_zv_split(
    fit_draws: &[Vec<f64>],
    fit_grads: &[Vec<f64>],
    fit_weights: &[f64],
    fit_ess: f64,
    eval_draws: &[Vec<f64>],
    eval_grads: &[Vec<f64>],
    eval_weights: &[f64],
    eval_ess: f64,
    k_hat: Option<f64>,
    alpha: f64,
) -> Option<ZvSteinResult> {
    if !passes_stein_guards(fit_draws, fit_grads, fit_weights, fit_ess, k_hat, alpha)
        || !passes_stein_guards(eval_draws, eval_grads, eval_weights, eval_ess, k_hat, alpha)
    {
        return None;
    }
    let d = fit_draws[0].len();
    if eval_draws[0].len() != d {
        return None;
    }
    let degree = choose_degree(d, fit_ess, fit_draws);

    let fit_x: Vec<&[f64]> = fit_draws.iter().map(Vec::as_slice).collect();
    let fit_g: Vec<&[f64]> = fit_grads.iter().map(Vec::as_slice).collect();
    let coeffs = fit_ridge_cv_coeffs(&fit_x, &fit_g, fit_weights, fit_ess, degree)?;

    let eval_x: Vec<&[f64]> = eval_draws.iter().map(Vec::as_slice).collect();
    let eval_g: Vec<&[f64]> = eval_grads.iter().map(Vec::as_slice).collect();
    let (zm, zv, rm, rv) = eval_cv_fold(&eval_x, &eval_g, eval_weights, &coeffs, degree);

    let mut out_mean = Vec::with_capacity(d);
    let mut out_m2 = Vec::with_capacity(d);
    let mut n_coords_improved = 0usize;
    let mut log_ratio_sum = 0.0_f64;

    for j in 0..d {
        if zm[j].is_finite() && zv[j].is_finite() && zv[j] < rv[j] && zv[j] >= 0.0 {
            out_mean.push(zm[j]);
            n_coords_improved += 1;
            let ratio = if zv[j] > 0.0 {
                (rv[j] / zv[j]).max(1.0)
            } else {
                eval_ess
            };
            log_ratio_sum += ratio.ln();
        } else {
            out_mean.push(rm[j]);
        }

        if zm[d + j].is_finite() && zv[d + j].is_finite() && zv[d + j] < rv[d + j] {
            out_m2.push(zm[d + j]);
        } else {
            out_m2.push(rm[d + j]);
        }
    }

    if n_coords_improved == 0 {
        return None;
    }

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

    let n_basis = if degree >= 2 { zv2_basis_len(d) } else { d };
    let mean_var_reduction_ratio = (log_ratio_sum / n_coords_improved as f64).exp();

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
}
