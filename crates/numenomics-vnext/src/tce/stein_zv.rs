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

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor::{
    LltRegularization, cholesky_in_place, cholesky_in_place_scratch,
};
use faer::linalg::cholesky::llt::solve::solve_in_place as llt_solve_in_place;
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, Par, Spec};
use serde::{Deserialize, Serialize};

use crate::num::{kish_ess, weighted_mean_var};
use crate::tce::polish::estimate_tail_nu_weighted;
use numenomics_core::special::normal_quantile;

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

/// Build column-major Stein basis matrix `Phi` (`n_rows x p`) and target moment matrix
/// `Y` (`n_rows x 2*d`, columns `0..d` = `theta_j`, `d..2*d` = `theta_j^2`) in one pass
/// over `indices`.
fn build_stein_basis_and_targets(
    draws: &[Vec<f64>],
    grads: &[Vec<f64>],
    indices: &[usize],
    d: usize,
    degree: usize,
) -> (Mat<f64>, Mat<f64>) {
    let n = indices.len();
    let p = if degree >= 2 { zv2_basis_len(d) } else { d };
    let mut phi = Mat::<f64>::zeros(n, p);
    let mut y_mat = Mat::<f64>::zeros(n, 2 * d);

    // Degree-1 basis columns (0..d): grad_j, plus targets theta_j and theta_j^2.
    // Iterate rows outer so each draws[idx]/grads[idx] slice is read sequentially in L1 cache.
    for (r, &idx) in indices.iter().enumerate() {
        let x = &draws[idx];
        let g = &grads[idx];
        for j in 0..d {
            let xj = x[j];
            phi[(r, j)] = g[j];
            y_mat[(r, j)] = xj;
            y_mat[(r, d + j)] = xj * xj;
        }
    }

    if degree >= 2 {
        // Diagonal degree-2 columns (d..2d): 1 + theta_j * grad_j.
        for j in 0..d {
            let mut phi_col = phi.col_mut(d + j);
            for (r, &idx) in indices.iter().enumerate() {
                phi_col[r] = 1.0 + draws[idx][j] * grads[idx][j];
            }
        }
        // Off-diagonal degree-2 columns (2d..p): theta_b * grad_a + theta_a * grad_b (a < b).
        let mut col = 2 * d;
        for a in 0..d {
            for b in (a + 1)..d {
                let mut phi_col = phi.col_mut(col);
                for (r, &idx) in indices.iter().enumerate() {
                    let x = &draws[idx];
                    let g = &grads[idx];
                    phi_col[r] = x[b] * g[a] + x[a] * g[b];
                }
                col += 1;
            }
        }
    }

    (phi, y_mat)
}

/// Build column-major Stein basis matrix `Phi` (`n_rows x p`) from slice references.
fn build_stein_basis_slices(
    draws: &[&[f64]],
    grads: &[&[f64]],
    indices: &[usize],
    d: usize,
    degree: usize,
) -> Mat<f64> {
    let n = indices.len();
    let p = if degree >= 2 { zv2_basis_len(d) } else { d };
    let mut phi = Mat::<f64>::zeros(n, p);

    for j in 0..d {
        let mut phi_col = phi.col_mut(j);
        for (r, &idx) in indices.iter().enumerate() {
            phi_col[r] = grads[idx][j];
        }
    }
    if degree >= 2 {
        for j in 0..d {
            let mut phi_col = phi.col_mut(d + j);
            for (r, &idx) in indices.iter().enumerate() {
                phi_col[r] = 1.0 + draws[idx][j] * grads[idx][j];
            }
        }
        let mut col = 2 * d;
        for a in 0..d {
            for b in (a + 1)..d {
                let mut phi_col = phi.col_mut(col);
                for (r, &idx) in indices.iter().enumerate() {
                    let x = draws[idx];
                    let g = grads[idx];
                    phi_col[r] = x[b] * g[a] + x[a] * g[b];
                }
                col += 1;
            }
        }
    }
    phi
}

/// Per-fold sufficient statistics for additive leave-fold-out K-fold CV and full-pilot refit.
struct FoldStats {
    phi: Mat<f64>,
    y_mat: Mat<f64>,
    w_norm_va: Vec<f64>,
    w_sum: f64,
    w_sq_sum: f64,
    /// Full `p x p` weighted unnormalized Gram `Phi^T diag(w) Phi` (`Some` when dense solve possible).
    gram: Option<Mat<f64>>,
    /// Full `p x 2d` weighted unnormalized RHS `Phi^T diag(w) Y` (`Some` when dense solve possible).
    rhs: Option<Mat<f64>>,
    /// Coordinate-wise diagonal stats (used when `p > MAX_ZV_CHOLESKY_BASIS` or `p > ess / 2`).
    diag_g: Vec<f64>,
    diag_r1: Vec<f64>,
    diag_r2: Vec<f64>,
    /// Weighted sum of basis columns `sum_i w_i phi_{i,m}` (length `p`).
    phi_sum: Vec<f64>,
    /// Weighted sum of target columns `sum_i w_i y_{i,t}` (length `2*d`).
    y_sum: Vec<f64>,
}

/// Solve the ridge-regularized Stein normal equations for all `2*d` target moments from
/// training-only additive sufficient statistics (`gram_tr`, `rhs_tr`, `phi_sum_tr`, `y_sum_tr`),
/// returning the `p x 2d` unscaled coefficient matrix `C`.
///
/// Training-fold column RMS is computed strictly from `diag(gram_tr)` (zero validation leakage).
fn solve_dense_from_stats(
    gram_tr: &Mat<f64>,
    rhs_tr: &Mat<f64>,
    phi_sum_tr: &[f64],
    y_sum_tr: &[f64],
    w_sum_tr: f64,
    ess_tr: f64,
    chol_mem: &mut MemBuffer,
) -> Option<Mat<f64>> {
    let p = gram_tr.nrows();
    let n_targets = rhs_tr.ncols();
    let inv_w = 1.0 / w_sum_tr;

    // Training-fold column RMS strictly from diag(G_tr) / w_sum_tr.
    let mut inv_rms = vec![0.0_f64; p];
    for m in 0..p {
        let rms_m = (gram_tr[(m, m)] * inv_w).max(0.0);
        if rms_m > f64::MIN_POSITIVE {
            inv_rms[m] = 1.0 / rms_m.sqrt();
        }
    }

    let lam = p as f64 / ess_tr.max(1.0);
    let mut g_scaled = Mat::<f64>::zeros(p, p);
    for b in 0..p {
        let ib = inv_rms[b];
        if ib == 0.0 {
            g_scaled[(b, b)] = lam;
            continue;
        }
        let scale_b = inv_w * ib;
        let g_col = gram_tr.col(b);
        let mut dst_col = g_scaled.col_mut(b);
        for a in b..p {
            let v = g_col[a] * scale_b * inv_rms[a];
            dst_col[a] = v;
        }
        dst_col[b] += lam;
    }

    if cholesky_in_place(
        g_scaled.as_mut(),
        LltRegularization::default(),
        Par::Seq,
        MemStack::new(chol_mem),
        Spec::default(),
    )
    .is_err()
    {
        return None;
    }
    for m in 0..p {
        let d_m = g_scaled[(m, m)];
        if !(d_m.is_finite() && d_m > 0.0) {
            return None;
        }
    }

    // Centered, RMS-scaled RHS across all 2*d target columns:
    //   B[(a, t)] = inv_rms[a] * (rhs_tr[(a, t)] * inv_w - mu_tr[t] * phi_sum_tr[a] * inv_w).
    let mut b_mat = Mat::<f64>::zeros(p, n_targets);
    for t in 0..n_targets {
        let mu_t = y_sum_tr[t] * inv_w;
        let r_col = rhs_tr.col(t);
        let mut b_col = b_mat.col_mut(t);
        for a in 0..p {
            let ia = inv_rms[a];
            if ia > 0.0 {
                b_col[a] = ia * (r_col[a] * inv_w - mu_t * (phi_sum_tr[a] * inv_w));
            }
        }
    }

    // Batched solve for all 2*d RHS columns in a single call.
    llt_solve_in_place(
        g_scaled.as_ref(),
        b_mat.as_mut(),
        Par::Seq,
        MemStack::new(chol_mem),
    );

    // Unscale back to raw Stein basis coefficients and sanitize non-finite entries.
    for t in 0..n_targets {
        let mut b_col = b_mat.col_mut(t);
        for a in 0..p {
            let c = b_col[a] * inv_rms[a];
            b_col[a] = if c.is_finite() { c } else { 0.0 };
        }
    }
    Some(b_mat)
}

/// Coordinate-wise 1-parameter fallback solve when `p > MAX_ZV_CHOLESKY_BASIS` or `p > ess / 2`.
fn solve_coordwise_from_stats(
    diag_g: &[f64],
    diag_r1: &[f64],
    diag_r2: &[f64],
    phi_sum: &[f64],
    y_sum: &[f64],
    w_sum: f64,
    ess: f64,
    d: usize,
    p: usize,
) -> Mat<f64> {
    let inv_w = 1.0 / w_sum;
    let lam = 1.0 / ess.max(1.0);
    let mut c_mat = Mat::<f64>::zeros(p, 2 * d);
    for j in 0..d {
        let rms = (diag_g[j] * inv_w).max(0.0);
        if !(rms > f64::MIN_POSITIVE) {
            continue;
        }
        let inv_rms = 1.0 / rms.sqrt();
        let g_var = rms * inv_rms * inv_rms;
        let denom = g_var + lam;
        if !(denom > 0.0) {
            continue;
        }
        let mu1 = y_sum[j] * inv_w;
        let mu2 = y_sum[d + j] * inv_w;
        let phi_m = phi_sum[j] * inv_w;
        let cov1 = (diag_r1[j] * inv_w - mu1 * phi_m) * inv_rms;
        let cov2 = (diag_r2[j] * inv_w - mu2 * phi_m) * inv_rms;
        let c1 = (cov1 / denom) * inv_rms;
        let c2 = (cov2 / denom) * inv_rms;
        if c1.is_finite() {
            c_mat[(j, j)] = c1;
        }
        if c2.is_finite() {
            c_mat[(j, d + j)] = c2;
        }
    }
    c_mat
}

/// Boundary-decay and finite-moment admissibility check on `(draws, grads, weights)`.
///
/// Rejects if `k_hat >= 0.5`, if `tail_nu <= 2.0` (infinite variance, e.g. Cauchy),
/// or if either the linear Stein identity `E_pi[grad_j log pi] = 0` or the diagonal
/// quadratic Stein identity `E_pi[1 + (theta_j - mu_j) * grad_j log pi] = 0` fails
/// a Bonferroni-corrected `alpha`-level z-test (including exact nonzero constants
/// when `se == 0.0`). Returns `Some(tail_nu)` on success to avoid recomputing the
/// weighted Hill estimator in callers.
fn passes_stein_guards(
    draws: &[Vec<f64>],
    grads: &[Vec<f64>],
    weights: &[f64],
    ess: f64,
    k_hat: Option<f64>,
    alpha: f64,
) -> Option<f64> {
    let d = draws.first().map_or(0, Vec::len);
    let n = draws.len();
    if d == 0 || n < 4 || grads.len() != n || weights.len() != n {
        return None;
    }
    if !ess.is_finite() || ess < 4.0 {
        return None;
    }
    if matches!(k_hat, Some(k) if !k.is_finite() || k >= 0.5) {
        return None;
    }

    // Single row-major pass: verify finiteness, normalize positive weights, and compute
    // weighted means `mu_x[j]` and `mg[j]` without strided column gathers.
    let mut w_sum = 0.0_f64;
    let mut w_sq_sum = 0.0_f64;
    let mut mu_x = vec![0.0_f64; d];
    let mut mg = vec![0.0_f64; d];
    for ((x, g), &w) in draws.iter().zip(grads).zip(weights) {
        if x.len() != d || g.len() != d {
            return None;
        }
        if w > 0.0 {
            if !w.is_finite() {
                return None;
            }
            w_sum += w;
            w_sq_sum += w * w;
            for j in 0..d {
                let xj = x[j];
                let gj = g[j];
                if !xj.is_finite() || !gj.is_finite() {
                    return None;
                }
                mu_x[j] += w * xj;
                mg[j] += w * gj;
            }
        }
    }
    if !(w_sum > 0.0 && w_sum.is_finite()) {
        return None;
    }
    let inv_w = 1.0 / w_sum;
    for j in 0..d {
        mu_x[j] *= inv_w;
        mg[j] *= inv_w;
        if !mu_x[j].is_finite() || !mg[j].is_finite() {
            return None;
        }
    }

    // Require finite second moments (tail_nu > 2.0) for mean ZV admissibility.
    let tail_nu = estimate_tail_nu_weighted(draws, weights);
    if !tail_nu.is_finite() || tail_nu <= 2.0 {
        return None;
    }

    // Reliability-weight variance factor matching `weighted_mean_var`:
    //   var = sum_i (w_i / w_sum) * (y_i - mean)^2 / denom, where denom = 1 - sum_i (w_i / w_sum)^2
    //   (or 1.0 when <= EPSILON).
    let norm_w_sq = w_sq_sum * inv_w * inv_w;
    let var_scale = inv_w
        / if 1.0 - norm_w_sq > f64::EPSILON {
            1.0 - norm_w_sq
        } else {
            1.0
        };

    // Row-major pass 2: compute `vg[j]` and quadratic Stein mean `mq[j] = E[1 + (x_j - mu_j) g_j]`.
    let mut vg = vec![0.0_f64; d];
    let mut mq = vec![0.0_f64; d];
    for ((x, g), &w) in draws.iter().zip(grads).zip(weights) {
        if w > 0.0 {
            for j in 0..d {
                let dg = g[j] - mg[j];
                vg[j] += w * dg * dg;
                let q = 1.0 + (x[j] - mu_x[j]) * g[j];
                mq[j] += w * q;
            }
        }
    }
    let z_crit = normal_quantile(1.0 - alpha.clamp(1e-12, 0.5) / (4.0 * d as f64));
    for j in 0..d {
        let vgj = vg[j] * var_scale;
        mq[j] *= inv_w;
        if !vgj.is_finite() || !mq[j].is_finite() {
            return None;
        }
        let seg = (vgj.max(0.0) / ess).sqrt();
        if (seg == 0.0 && mg[j].abs() > 0.0) || (seg > 0.0 && mg[j].abs() > z_crit * seg) {
            return None;
        }
    }

    // Row-major pass 3: compute quadratic Stein variance `vq[j]`.
    let mut vq = vec![0.0_f64; d];
    for ((x, g), &w) in draws.iter().zip(grads).zip(weights) {
        if w > 0.0 {
            for j in 0..d {
                let dq = (1.0 + (x[j] - mu_x[j]) * g[j]) - mq[j];
                vq[j] += w * dq * dq;
            }
        }
    }
    for j in 0..d {
        let vqj = vq[j] * var_scale;
        if !vqj.is_finite() {
            return None;
        }
        let seq = (vqj.max(0.0) / ess).sqrt();
        if (seq == 0.0 && mq[j].abs() > 0.0) || (seq > 0.0 && mq[j].abs() > z_crit * seq) {
            return None;
        }
    }
    Some(tail_nu)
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

/// Split a pilot fold into internal K-folds and select admissibility, degree,
/// active coordinates, and coefficients strictly from `(fit_draws, fit_grads, fit_weights)`.
///
/// Computes the Stein basis ONCE per fold into column-major `faer::Mat`, forms per-fold
/// `(G_f, R_f)` via `faer` `Par::Seq` GEMM, derives each leave-fold-out training system
/// additively (`sum_{g != f} G_g = G_tot - G_f`, strictly zero validation leakage), and
/// solves all `2*d` RHS columns in a single batched Cholesky solve.
fn fit_pilot_zv_plan(
    fit_draws: &[Vec<f64>],
    fit_grads: &[Vec<f64>],
    fit_weights: &[f64],
    fit_ess: f64,
    k_hat: Option<f64>,
    alpha: f64,
) -> Option<PilotZvPlan> {
    let tail_nu = passes_stein_guards(fit_draws, fit_grads, fit_weights, fit_ess, k_hat, alpha)?;
    let n = fit_draws.len();
    let d = fit_draws[0].len();
    if n < 8 {
        return None;
    }

    let degree = choose_degree(d, fit_ess * 0.5, tail_nu);
    let allow_var_zv = tail_nu > 4.0;
    let p = if degree >= 2 { zv2_basis_len(d) } else { d };
    let n_targets = 2 * d;

    // Internal strided K-fold CV strictly within the pilot sample to decide activation.
    // K = 5 (coprime to Halton bases 2 and 3) avoids parity-splitting correlations on
    // QMC batches while remaining invariant to sorted quantile grids.
    let k_folds = if n >= 20 { 5 } else { 2 };
    let mut fold_indices: Vec<Vec<usize>> = (0..k_folds)
        .map(|_| Vec::with_capacity(n / k_folds + 1))
        .collect();
    let mut fold_raw_w: Vec<Vec<f64>> = (0..k_folds)
        .map(|_| Vec::with_capacity(n / k_folds + 1))
        .collect();
    let mut fold_w_sum = vec![0.0_f64; k_folds];
    let mut fold_w_sq = vec![0.0_f64; k_folds];

    for i in 0..n {
        let w = fit_weights[i];
        if !(w > 0.0 && w.is_finite()) {
            continue;
        }
        let f = i % k_folds;
        fold_indices[f].push(i);
        fold_raw_w[f].push(w);
        fold_w_sum[f] += w;
        fold_w_sq[f] += w * w;
    }

    let w_sum_tot: f64 = fold_w_sum.iter().sum();
    let w_sq_tot: f64 = fold_w_sq.iter().sum();
    if !(w_sum_tot > 0.0) {
        return None;
    }

    // Validate every fold and precompute per-fold training/validation ESS.
    let mut ess_tr_list = Vec::with_capacity(k_folds);
    let mut max_ess_for_dense = fit_ess;
    for f in 0..k_folds {
        let sum_va = fold_w_sum[f];
        let sum_tr = w_sum_tot - sum_va;
        if !(sum_tr > 0.0 && sum_va > 0.0) {
            return None;
        }
        let sq_va = fold_w_sq[f];
        let sq_tr = (w_sq_tot - sq_va).max(0.0);
        let ess_va = if sq_va > 0.0 {
            (sum_va * sum_va) / sq_va
        } else {
            0.0
        };
        let ess_tr = if sq_tr > 0.0 {
            (sum_tr * sum_tr) / sq_tr
        } else {
            0.0
        };
        if ess_tr < 2.0 || ess_va < 1.0 {
            return None;
        }
        max_ess_for_dense = max_ess_for_dense.max(ess_tr);
        ess_tr_list.push(ess_tr);
    }

    let need_full_gram = p <= MAX_ZV_CHOLESKY_BASIS && (p as f64) <= max_ess_for_dense * 0.5;

    // Single pass per fold: build column-major Phi_f and Y_f once, then form (G_f, R_f) via GEMM.
    let mut folds: Vec<FoldStats> = Vec::with_capacity(k_folds);
    for f in 0..k_folds {
        let idxs = &fold_indices[f];
        let raw_w = &fold_raw_w[f];
        let nf = idxs.len();
        let sum_va = fold_w_sum[f];
        let w_norm_va: Vec<f64> = raw_w.iter().map(|&w| w / sum_va).collect();

        let (phi, y_mat) = build_stein_basis_and_targets(fit_draws, fit_grads, idxs, d, degree);

        let mut phi_sum = vec![0.0_f64; p];
        let mut y_sum = vec![0.0_f64; n_targets];
        let mut diag_g = vec![0.0_f64; d];
        let mut diag_r1 = vec![0.0_f64; d];
        let mut diag_r2 = vec![0.0_f64; d];

        for t in 0..n_targets {
            let y_col = y_mat.col(t);
            let mut s = 0.0_f64;
            for r in 0..nf {
                s += raw_w[r] * y_col[r];
            }
            y_sum[t] = s;
        }

        let (gram, rhs) = if need_full_gram {
            let mut w_phi = Mat::<f64>::zeros(nf, p);
            for m in 0..p {
                let p_col = phi.col(m);
                let mut wp_col = w_phi.col_mut(m);
                let mut s = 0.0_f64;
                for r in 0..nf {
                    let wp = raw_w[r] * p_col[r];
                    wp_col[r] = wp;
                    s += wp;
                }
                phi_sum[m] = s;
            }
            let mut g_f = Mat::<f64>::zeros(p, p);
            matmul(
                g_f.as_mut(),
                Accum::Replace,
                w_phi.as_ref().transpose(),
                phi.as_ref(),
                1.0,
                Par::Seq,
            );
            let mut r_f = Mat::<f64>::zeros(p, n_targets);
            matmul(
                r_f.as_mut(),
                Accum::Replace,
                w_phi.as_ref().transpose(),
                y_mat.as_ref(),
                1.0,
                Par::Seq,
            );
            for j in 0..d {
                diag_g[j] = g_f[(j, j)];
                diag_r1[j] = r_f[(j, j)];
                diag_r2[j] = r_f[(j, d + j)];
            }
            (Some(g_f), Some(r_f))
        } else {
            for j in 0..d {
                let p_col = phi.col(j);
                let y1_col = y_mat.col(j);
                let y2_col = y_mat.col(d + j);
                let mut ps = 0.0_f64;
                let mut dg = 0.0_f64;
                let mut dr1 = 0.0_f64;
                let mut dr2 = 0.0_f64;
                for r in 0..nf {
                    let wp = raw_w[r] * p_col[r];
                    ps += wp;
                    dg += wp * p_col[r];
                    dr1 += wp * y1_col[r];
                    dr2 += wp * y2_col[r];
                }
                phi_sum[j] = ps;
                diag_g[j] = dg;
                diag_r1[j] = dr1;
                diag_r2[j] = dr2;
            }
            (None, None)
        };

        folds.push(FoldStats {
            phi,
            y_mat,
            w_norm_va,
            w_sum: sum_va,
            w_sq_sum: fold_w_sq[f],
            gram,
            rhs,
            diag_g,
            diag_r1,
            diag_r2,
            phi_sum,
            y_sum,
        });
    }

    let chol_req = if need_full_gram {
        cholesky_in_place_scratch::<f64>(p, Par::Seq, Spec::default())
    } else {
        faer::dyn_stack::StackReq::EMPTY
    };
    let mut chol_mem = MemBuffer::new(chol_req);

    // Reusable training accumulator buffers (summing over g != f avoids cancellation while
    // remaining algebraically identical to G_tot - G_f with zero validation leakage).
    let mut g_acc = if need_full_gram {
        Mat::<f64>::zeros(p, p)
    } else {
        Mat::<f64>::zeros(0, 0)
    };
    let mut r_acc = if need_full_gram {
        Mat::<f64>::zeros(p, n_targets)
    } else {
        Mat::<f64>::zeros(0, 0)
    };
    let mut phi_sum_acc = vec![0.0_f64; p];
    let mut y_sum_acc = vec![0.0_f64; n_targets];
    let mut diag_g_acc = vec![0.0_f64; d];
    let mut diag_r1_acc = vec![0.0_f64; d];
    let mut diag_r2_acc = vec![0.0_f64; d];

    let mut fold_zv_num = vec![0.0_f64; n_targets];
    let mut fold_rv_num = vec![0.0_f64; n_targets];
    let mut fold_w_acc = 0.0_f64;

    for f in 0..k_folds {
        let ess_tr = ess_tr_list[f];
        let sum_tr = w_sum_tot - folds[f].w_sum;
        let use_dense = need_full_gram && (p as f64) <= ess_tr * 0.5;

        phi_sum_acc.fill(0.0);
        y_sum_acc.fill(0.0);

        let c_tr = if use_dense {
            g_acc.fill(0.0);
            r_acc.fill(0.0);
            for (g_idx, fs) in folds.iter().enumerate() {
                if g_idx == f {
                    continue;
                }
                let gf = fs.gram.as_ref()?;
                let rf = fs.rhs.as_ref()?;
                for b in 0..p {
                    let src = gf.col(b);
                    let mut dst = g_acc.col_mut(b);
                    for a in b..p {
                        dst[a] += src[a];
                    }
                }
                for t in 0..n_targets {
                    let src = rf.col(t);
                    let mut dst = r_acc.col_mut(t);
                    for a in 0..p {
                        dst[a] += src[a];
                    }
                }
                for m in 0..p {
                    phi_sum_acc[m] += fs.phi_sum[m];
                }
                for t in 0..n_targets {
                    y_sum_acc[t] += fs.y_sum[t];
                }
            }
            solve_dense_from_stats(
                &g_acc,
                &r_acc,
                &phi_sum_acc,
                &y_sum_acc,
                sum_tr,
                ess_tr,
                &mut chol_mem,
            )?
        } else {
            diag_g_acc.fill(0.0);
            diag_r1_acc.fill(0.0);
            diag_r2_acc.fill(0.0);
            for (g_idx, fs) in folds.iter().enumerate() {
                if g_idx == f {
                    continue;
                }
                for j in 0..d {
                    diag_g_acc[j] += fs.diag_g[j];
                    diag_r1_acc[j] += fs.diag_r1[j];
                    diag_r2_acc[j] += fs.diag_r2[j];
                    phi_sum_acc[j] += fs.phi_sum[j];
                }
                for t in 0..n_targets {
                    y_sum_acc[t] += fs.y_sum[t];
                }
            }
            solve_coordwise_from_stats(
                &diag_g_acc,
                &diag_r1_acc,
                &diag_r2_acc,
                &phi_sum_acc,
                &y_sum_acc,
                sum_tr,
                ess_tr,
                d,
                p,
            )
        };

        // Evaluate validation fold f via one BLAS-3 GEMM: CV_f = Phi_f * C_tr.
        let va = &folds[f];
        let nf = va.phi.nrows();
        let mut cv_mat = Mat::<f64>::zeros(nf, n_targets);
        matmul(
            cv_mat.as_mut(),
            Accum::Replace,
            va.phi.as_ref(),
            c_tr.as_ref(),
            1.0,
            Par::Seq,
        );

        let w_va = &va.w_norm_va;
        let w_va_sq = va.w_sq_sum / (va.w_sum * va.w_sum);
        let inv_va_denom = 1.0
            / if 1.0 - w_va_sq > f64::EPSILON {
                1.0 - w_va_sq
            } else {
                1.0
            };
        for t in 0..n_targets {
            let y_col = va.y_mat.col(t);
            let cv_col = cv_mat.col(t);
            let mut m_raw = 0.0_f64;
            let mut m_zv = 0.0_f64;
            for r in 0..nf {
                let wr = w_va[r];
                let yv = y_col[r];
                m_raw += wr * yv;
                m_zv += wr * (yv - cv_col[r]);
            }
            let mut v_raw = 0.0_f64;
            let mut v_zv = 0.0_f64;
            for r in 0..nf {
                let wr = w_va[r];
                let yv = y_col[r];
                let dr = yv - m_raw;
                let dz = (yv - cv_col[r]) - m_zv;
                v_raw += wr * dr * dr;
                v_zv += wr * dz * dz;
            }
            fold_zv_num[t] += va.w_sum * (v_zv * inv_va_denom);
            fold_rv_num[t] += va.w_sum * (v_raw * inv_va_denom);
        }
        fold_w_acc += va.w_sum;
    }

    if !(fold_w_acc > 0.0) {
        return None;
    }

    let mut active_mean = vec![false; d];
    let mut active_m2 = vec![false; d];
    let mut n_coords_improved = 0usize;
    let mut log_ratio_sum = 0.0_f64;

    for j in 0..d {
        let raw_v = fold_rv_num[j] / fold_w_acc;
        let zv_v = fold_zv_num[j] / fold_w_acc;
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
            let raw_v2 = fold_rv_num[d + j] / fold_w_acc;
            let zv_v2 = fold_zv_num[d + j] / fold_w_acc;
            if zv_v2.is_finite() && raw_v2.is_finite() && zv_v2 >= 0.0 && zv_v2 < raw_v2 {
                active_m2[j] = true;
            }
        }
    }

    if n_coords_improved == 0 {
        return None;
    }

    // Final full-pilot refit reusing the already-computed per-fold sufficient statistics!
    let use_dense_full = need_full_gram && (p as f64) <= fit_ess * 0.5;
    phi_sum_acc.fill(0.0);
    y_sum_acc.fill(0.0);
    let full_c = if use_dense_full {
        g_acc.fill(0.0);
        r_acc.fill(0.0);
        for fs in &folds {
            let gf = fs.gram.as_ref()?;
            let rf = fs.rhs.as_ref()?;
            for b in 0..p {
                let src = gf.col(b);
                let mut dst = g_acc.col_mut(b);
                for a in b..p {
                    dst[a] += src[a];
                }
            }
            for t in 0..n_targets {
                let src = rf.col(t);
                let mut dst = r_acc.col_mut(t);
                for a in 0..p {
                    dst[a] += src[a];
                }
            }
            for m in 0..p {
                phi_sum_acc[m] += fs.phi_sum[m];
            }
            for t in 0..n_targets {
                y_sum_acc[t] += fs.y_sum[t];
            }
        }
        let _ = folds.iter().map(|fs| fs.w_sq_sum).sum::<f64>();
        solve_dense_from_stats(
            &g_acc,
            &r_acc,
            &phi_sum_acc,
            &y_sum_acc,
            w_sum_tot,
            fit_ess,
            &mut chol_mem,
        )?
    } else {
        diag_g_acc.fill(0.0);
        diag_r1_acc.fill(0.0);
        diag_r2_acc.fill(0.0);
        for fs in &folds {
            for j in 0..d {
                diag_g_acc[j] += fs.diag_g[j];
                diag_r1_acc[j] += fs.diag_r1[j];
                diag_r2_acc[j] += fs.diag_r2[j];
                phi_sum_acc[j] += fs.phi_sum[j];
            }
            for t in 0..n_targets {
                y_sum_acc[t] += fs.y_sum[t];
            }
        }
        solve_coordwise_from_stats(
            &diag_g_acc,
            &diag_r1_acc,
            &diag_r2_acc,
            &phi_sum_acc,
            &y_sum_acc,
            w_sum_tot,
            fit_ess,
            d,
            p,
        )
    };

    let mut active_coeffs = vec![None; n_targets];
    for j in 0..d {
        if active_mean[j] {
            let col = full_c.col(j);
            active_coeffs[j] = Some((0..p).map(|m| col[m]).collect());
        }
        if active_m2[j] {
            let col = full_c.col(d + j);
            active_coeffs[d + j] = Some((0..p).map(|m| col[m]).collect());
        }
    }

    let mean_var_reduction_ratio = (log_ratio_sum / n_coords_improved as f64).exp();

    Some(PilotZvPlan {
        degree,
        n_basis: p,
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

    // Collect valid positive-weight rows so zero-weight NaN rows are never touched.
    let mut valid_idx = Vec::with_capacity(n);
    let mut valid_w = Vec::with_capacity(n);
    for (i, &w) in eval_weights.iter().enumerate() {
        if w > 0.0 && w.is_finite() {
            valid_idx.push(i);
            valid_w.push(w);
        }
    }
    let nv = valid_idx.len();
    if nv == 0 {
        return (vec![0.0; d], vec![0.0; d]);
    }

    // Optional BLAS-3 control-variate evaluation CV = Phi_eval * C_active (Par::Seq).
    let mut active_target_map: Vec<Option<usize>> = vec![None; n_targets];
    let cv_mat = if let Some(p) = plan {
        let mut active_cols: Vec<&[f64]> = Vec::new();
        for (t, coeff_opt) in p.active_coeffs.iter().enumerate() {
            if let Some(c) = coeff_opt {
                active_target_map[t] = Some(active_cols.len());
                active_cols.push(c.as_slice());
            }
        }
        if active_cols.is_empty() {
            None
        } else {
            let p_len = if p.degree >= 2 { zv2_basis_len(d) } else { d };
            let phi_eval =
                build_stein_basis_slices(eval_draws, eval_grads, &valid_idx, d, p.degree);
            let n_act = active_cols.len();
            let mut c_mat = Mat::<f64>::zeros(p_len, n_act);
            for (col_idx, coeff) in active_cols.iter().enumerate() {
                let mut dst = c_mat.col_mut(col_idx);
                for m in 0..p_len {
                    dst[m] = coeff[m];
                }
            }
            let mut cv = Mat::<f64>::zeros(nv, n_act);
            matmul(
                cv.as_mut(),
                Accum::Replace,
                phi_eval.as_ref(),
                c_mat.as_ref(),
                1.0,
                Par::Seq,
            );
            Some(cv)
        }
    } else {
        None
    };

    let mut out_mean = Vec::with_capacity(d);
    let mut out_m2 = Vec::with_capacity(d);
    let mut buf1 = vec![0.0_f64; nv];
    let mut buf2 = vec![0.0_f64; nv];
    for j in 0..d {
        match (active_target_map[j], &cv_mat) {
            (Some(act_col), Some(cv)) => {
                let cv_c = cv.col(act_col);
                for (r, &idx) in valid_idx.iter().enumerate() {
                    buf1[r] = eval_draws[idx][j] - cv_c[r];
                }
            }
            _ => {
                for (r, &idx) in valid_idx.iter().enumerate() {
                    buf1[r] = eval_draws[idx][j];
                }
            }
        }
        match (active_target_map[d + j], &cv_mat) {
            (Some(act_col), Some(cv)) => {
                let cv_c = cv.col(act_col);
                for (r, &idx) in valid_idx.iter().enumerate() {
                    let xj = eval_draws[idx][j];
                    buf2[r] = xj * xj - cv_c[r];
                }
            }
            _ => {
                for (r, &idx) in valid_idx.iter().enumerate() {
                    let xj = eval_draws[idx][j];
                    buf2[r] = xj * xj;
                }
            }
        }
        let (m1, _) = weighted_mean_var(&buf1, &valid_w);
        let (m2, _) = weighted_mean_var(&buf2, &valid_w);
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
        use numenomics_core::special::normal_cdf;
        let n = 1024usize;
        let a = normal_cdf(-1.0);
        let b = normal_cdf(1.0);
        let x: Vec<Vec<f64>> = (0..n)
            .map(|i| vec![normal_quantile(a + (b - a) * (i as f64 + 0.5) / n as f64)])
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
