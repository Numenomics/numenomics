//! Unified `StateGraph`: MBAR over arbitrary state collections plus weighted GLS
//! reconciliation of pairwise log-ratios with the exact cycle-residual chi-square.
//!
//! States can be tempering rungs, split halves, independent islands, or mapped mode charts
//! — anything with an evaluable unnormalized log-density `ln q_k`.
//!
//! * [`mbar`] solves the self-consistent MBAR equations (Shirts & Chodera 2008; the
//!   reverse-logistic-regression MLE of Geyer 1994) by gauge-fixed Newton iteration on the
//!   convex dual, returning `ln Z_k`, relative masses, the asymptotic covariance
//!   `Theta = W^T (I - W N W^T)^+ W` and per-state importance weights.
//! * [`StateGraph::solve`] reconciles independent pairwise estimates `r_ij ~ ln Z_j - ln Z_i`
//!   with variances `v_ij` by weighted least squares on the graph Laplacian. The residual
//!   sum of squares is the **holonomy** of the estimates around cycles: under correct,
//!   independent, Gaussian edge estimators it is exactly `chi^2_{E - (V - C)}`
//!   (`C` connected components), so the reported `p_value` is a calibrated consistency test.

use faer::diag::Diag;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor::{
    LltRegularization, cholesky_in_place, cholesky_in_place_scratch,
};
use faer::linalg::cholesky::llt::solve::solve_in_place as llt_solve_in_place;
use faer::linalg::evd::{
    ComputeEigenvectors, SelfAdjointEvdParams, self_adjoint_evd, self_adjoint_evd_scratch,
};
use faer::linalg::matmul::matmul;
use faer::{Accum, Auto, Mat, MatRef, Par, Spec};
use serde::{Deserialize, Serialize};

use crate::error::VNextError;
use crate::linalg;
use crate::num::chi2_sf;
use numenomics_core::special::log_sum_exp;

/// Divide-and-conquer recursion threshold for `faer::linalg::evd::self_adjoint_evd`.
const FAER_DC_THRESHOLD: usize = 32;

/// MBAR solution.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MbarSolution {
    /// `ln Z_k` up to the gauge `ln Z_0 = log_z0` (the value supplied to [`mbar`]).
    pub log_z: Vec<f64>,
    /// Asymptotic covariance of `ln Z` (`K x K`, row-major; gauge-invariant differences).
    pub cov: Vec<f64>,
    /// Relative masses `Z_k / sum_j Z_j`.
    pub masses: Vec<f64>,
    /// Newton iterations used.
    pub iterations: usize,
    /// Final max-norm of the self-consistency residual (relative to counts).
    pub residual: f64,
}

impl MbarSolution {
    /// Number of states.
    pub fn n_states(&self) -> usize {
        self.log_z.len()
    }

    /// Variance of `ln Z_j - ln Z_i`.
    pub fn var_diff(&self, i: usize, j: usize) -> f64 {
        let k = self.n_states();
        (self.cov[i * k + i] + self.cov[j * k + j] - 2.0 * self.cov[i * k + j]).max(0.0)
    }
}

/// Solve MBAR for `K` states from pooled samples.
///
/// `log_q[k][n]` is `ln q_k(x_n)` for every pooled sample `n` (samples from all states
/// concatenated); `counts[k]` is the number of samples drawn from state `k`. The gauge is
/// `ln Z_0 = log_z0` (pass the known log-normalizer of state 0, or `0` for ratios).
///
/// The Newton solver is fused and allocation-free after one `n x K` weight buffer:
/// weights and the dual objective are recomputed in place with streaming log-sum-exp
/// (no per-sample `Vec` per iteration or line-search trial), and iteration stops when
/// a full-rank (Cholesky) Newton step satisfies both the decrement certificate
/// `lambda^2 / 2 <= gap_tol` and the derived step bound
/// `||delta f||_inf <= sqrt(2 * gap_tol)` (see [`mbar_with_gap_tol`]); a singular
/// Hessian can therefore never certify convergence.
///
/// # Errors
/// Returns [`VNextError::InvalidInput`] on shape errors and [`VNextError::Numerical`] if the
/// Newton iteration fails to converge (disconnected states with zero overlap).
pub fn mbar(log_q: &[Vec<f64>], counts: &[usize], log_z0: f64) -> Result<MbarSolution, VNextError> {
    mbar_with_gap_tol(log_q, counts, log_z0, f64::EPSILON)
}

/// [`mbar`] with an explicit objective-gap tolerance for the Newton-decrement
/// stopping rule `lambda^2 / 2 <= gap_tol`, additionally requiring the Newton
/// step `||delta f||_inf <= sqrt(2 * gap_tol)` from a full-rank Cholesky solve
/// (the decrement alone does not bound `||f - f*||` under flat curvature).
/// Contract callers pass half their `ln Z` variance budget,
/// `alpha * eps^2 / 2` (half the budget for optimisation error, half for
/// statistics), which makes the step bound `eps * sqrt(alpha)`; the default
/// [`mbar`] tolerance is unit roundoff.
///
/// # Errors
/// Returns [`VNextError::InvalidInput`] on shape errors, a negative/non-finite
/// `gap_tol`, or [`VNextError::Numerical`] on non-convergence.
pub fn mbar_with_gap_tol(
    log_q: &[Vec<f64>],
    counts: &[usize],
    log_z0: f64,
    gap_tol: f64,
) -> Result<MbarSolution, VNextError> {
    if !(gap_tol.is_finite() && gap_tol >= 0.0) {
        return Err(VNextError::InvalidInput(
            "mbar: gap tolerance must be finite and nonnegative".into(),
        ));
    }
    mbar_inner(log_q, counts, log_z0, gap_tol)
}

/// Symmetric eigendecomposition of a `k x k` `faer::Mat<f64>` using explicit `Par::Seq`.
fn sym_evd_seq(sym: &Mat<f64>) -> Option<(Vec<f64>, Mat<f64>)> {
    let k = sym.nrows();
    if k == 0 {
        return Some((Vec::new(), Mat::zeros(0, 0)));
    }
    if k == 1 {
        let v = sym[(0, 0)];
        if !v.is_finite() {
            return None;
        }
        let mut u = Mat::<f64>::zeros(1, 1);
        u[(0, 0)] = 1.0;
        return Some((vec![v], u));
    }
    let mut lower = Mat::<f64>::zeros(k, k);
    for j in 0..k {
        for i in j..k {
            let v = f64::midpoint(sym[(i, j)], sym[(j, i)]);
            if !v.is_finite() {
                return None;
            }
            lower[(i, j)] = v;
        }
    }
    let mut params = <SelfAdjointEvdParams as Auto<f64>>::auto();
    params.recursion_threshold = FAER_DC_THRESHOLD;
    let spec: Spec<SelfAdjointEvdParams, f64> = params.into();
    let mut s = Diag::<f64>::zeros(k);
    let mut u = Mat::<f64>::zeros(k, k);
    let mut mem = MemBuffer::new(self_adjoint_evd_scratch::<f64>(
        k,
        ComputeEigenvectors::Yes,
        Par::Seq,
        spec,
    ));
    self_adjoint_evd(
        lower.as_ref(),
        s.as_mut(),
        Some(u.as_mut()),
        Par::Seq,
        MemStack::new(&mut mem),
        spec,
    )
    .ok()?;
    let s_col = s.column_vector();
    let mut vals = Vec::with_capacity(k);
    for r in 0..k {
        let v = s_col[r];
        if !v.is_finite() {
            return None;
        }
        vals.push(v);
    }
    for j in 0..k {
        let col = u.col(j);
        for i in 0..k {
            if !col[i].is_finite() {
                return None;
            }
        }
    }
    Some((vals, u))
}

fn mbar_inner(
    log_q: &[Vec<f64>],
    counts: &[usize],
    log_z0: f64,
    gap_tol: f64,
) -> Result<MbarSolution, VNextError> {
    let k = log_q.len();
    if k == 0 || counts.len() != k {
        return Err(VNextError::InvalidInput(
            "mbar: empty or mismatched states".into(),
        ));
    }
    let n = log_q[0].len();
    if log_q.iter().any(|r| r.len() != n) || counts.iter().sum::<usize>() != n || n == 0 {
        return Err(VNextError::InvalidInput(
            "mbar: every state row must cover all pooled samples and counts must sum to N".into(),
        ));
    }
    let nk: Vec<f64> = counts.iter().map(|&c| c as f64).collect();
    let sampled: Vec<usize> = (0..k).filter(|&j| counts[j] > 0).collect();
    let n_sampled = sampled.len();
    if n_sampled == 0 {
        return Err(VNextError::InvalidInput(
            "mbar: at least one state must be sampled".into(),
        ));
    }
    let nk_s: Vec<f64> = sampled.iter().map(|&j| nk[j]).collect();
    let inv_nk_s: Vec<f64> = nk_s.iter().map(|&c| 1.0 / c).collect();
    let ln_nk_s: Vec<f64> = nk_s.iter().map(|&c| c.ln()).collect();

    // Per-state constant offset `c_j` (maximum of finite entries of `log_q[j]`):
    // shifting `log_q[j] -> log_q[j] - c_j` leaves MBAR weights, Hessian, and covariance
    // strictly invariant, eliminates exp() underflow under extreme constant offsets (+/- 500),
    // and anchors every state peak near 0 so Newton converges in ~3 iterations.
    let state_offset: Vec<f64> = (0..k)
        .map(|j| {
            let mut mx = f64::NEG_INFINITY;
            for &v in &log_q[j] {
                if v.is_finite() && v > mx {
                    mx = v;
                }
            }
            if mx.is_finite() { mx } else { 0.0 }
        })
        .collect();

    // Transpose shifted `log_q` (K x N) once into contiguous N x n_sampled buffer `lq_s` for
    // cache-local Newton & objective sweeps.
    let mut lq_s = vec![0.0_f64; n * n_sampled];
    for (sj, &j) in sampled.iter().enumerate() {
        let row = &log_q[j];
        let cj = state_offset[j];
        for s in 0..n {
            lq_s[s * n_sampled + sj] = row[s] - cj;
        }
    }

    // g_k = -ln Z_k (gauge g_{sampled[0]} fixed during Newton, shifted to g_0 at end).
    let mut g = vec![0.0_f64; k];
    // Reused N x n_sampled weight buffer (row-major N x n_sampled == col-major n_sampled x N).
    let mut w_s = vec![0.0_f64; n * n_sampled];
    let mut w_trial = vec![0.0_f64; n * n_sampled];
    let mut col_s = vec![0.0_f64; n_sampled];
    let mut col_trial = vec![0.0_f64; n_sampled];
    let mut shift_s = vec![0.0_f64; n_sampled];

    // Single-pass exp() fill of sampled weights + column sums + dual objective value.
    // Because counts[j] >= 1 for sampled states, t_j = exp(ln N_j + g_j + lq_js - mx) in (0, 1]
    // never overflows and W_{s,j} = t_j / (N_j * sum_r t_r) needs only ONE exp() per (s, j).
    let fill_sampled_and_obj =
        |g_vec: &[f64], shift_buf: &mut [f64], w_out: &mut [f64], col_out: &mut [f64]| -> f64 {
            for sj in 0..n_sampled {
                shift_buf[sj] = ln_nk_s[sj] + g_vec[sampled[sj]];
            }
            col_out.fill(0.0);
            let mut obj = 0.0_f64;
            for s in 0..n {
                let lq_row = &lq_s[s * n_sampled..(s + 1) * n_sampled];
                let w_row = &mut w_out[s * n_sampled..(s + 1) * n_sampled];
                let mut mx = f64::NEG_INFINITY;
                for sj in 0..n_sampled {
                    mx = mx.max(shift_buf[sj] + lq_row[sj]);
                }
                let mut sum = 0.0_f64;
                for sj in 0..n_sampled {
                    let e = (shift_buf[sj] + lq_row[sj] - mx).exp();
                    w_row[sj] = e;
                    sum += e;
                }
                obj += mx + sum.ln();
                let inv_sum = 1.0 / sum;
                for sj in 0..n_sampled {
                    let wval = w_row[sj] * inv_sum * inv_nk_s[sj];
                    w_row[sj] = wval;
                    col_out[sj] += wval;
                }
            }
            let lin: f64 = (0..n_sampled).map(|sj| nk_s[sj] * g_vec[sampled[sj]]).sum();
            obj - lin
        };

    // Lightweight objective-only evaluation for rejected backtracking steps (t < 1.0).
    let objective_only = |g_vec: &[f64], shift_buf: &mut [f64]| -> f64 {
        for sj in 0..n_sampled {
            shift_buf[sj] = ln_nk_s[sj] + g_vec[sampled[sj]];
        }
        let mut obj = 0.0_f64;
        for s in 0..n {
            let lq_row = &lq_s[s * n_sampled..(s + 1) * n_sampled];
            let mut mx = f64::NEG_INFINITY;
            for sj in 0..n_sampled {
                mx = mx.max(shift_buf[sj] + lq_row[sj]);
            }
            let mut sum = 0.0_f64;
            for sj in 0..n_sampled {
                sum += (shift_buf[sj] + lq_row[sj] - mx).exp();
            }
            obj += mx + sum.ln();
        }
        let lin: f64 = (0..n_sampled).map(|sj| nk_s[sj] * g_vec[sampled[sj]]).sum();
        obj - lin
    };

    // Self-consistent warm start (two sweeps on sampled states; unsampled states are
    // recovered analytically after convergence).
    for _ in 0..2 {
        let _ = fill_sampled_and_obj(&g, &mut shift_s, &mut w_s, &mut col_s);
        for sj in 0..n_sampled {
            if col_s[sj] > 0.0 {
                g[sampled[sj]] -= col_s[sj].ln();
            }
        }
        let g_anchor = g[sampled[0]];
        for &j in &sampled {
            g[j] -= g_anchor;
        }
    }

    // Gauge: the first sampled state (`sampled[0]`). Free coordinates are `sampled[1..]`.
    let m = n_sampled - 1;
    let step_tol = (2.0 * gap_tol).sqrt();
    let mut iterations = 0usize;
    let mut decrement_converged = false;

    // Pre-allocate Newton buffers once.
    let mut wtw_free = Mat::<f64>::zeros(m, m);
    let mut hess = Mat::<f64>::zeros(m, m);
    let mut rhs_mat = Mat::<f64>::zeros(m, 1);
    let chol_req = if m > 0 {
        cholesky_in_place_scratch::<f64>(m, Par::Seq, Spec::default())
    } else {
        faer::dyn_stack::StackReq::EMPTY
    };
    let mut chol_mem = MemBuffer::new(chol_req);
    let mut trial = vec![0.0_f64; k];

    // Evaluate initial weights, column sums, and objective once before entering Newton loop.
    let mut f0 = fill_sampled_and_obj(&g, &mut shift_s, &mut w_s, &mut col_s);

    for it in 0..200 {
        iterations = it + 1;
        if m == 0 {
            break;
        }

        // Zero-copy col-major view of W_sampled^T (n_sampled x n); free rows are 1..n_sampled.
        let w_sn = MatRef::from_column_major_slice(&w_s, n_sampled, n);
        let w_free = w_sn.subrows(1, m);
        // BLAS-3 GEMM: wtw_free = W_free^T W_free (m x m, explicit Par::Seq).
        matmul(
            wtw_free.as_mut(),
            Accum::Replace,
            w_free,
            w_free.transpose(),
            1.0,
            Par::Seq,
        );

        // Hessian H_ab = N_a delta_ab col_a - N_a N_b (W_free^T W_free)_ab on free coordinates.
        for b in 0..m {
            let nb = nk_s[b + 1];
            let src = wtw_free.col(b);
            let mut dst = hess.col_mut(b);
            for a in b..m {
                let na = nk_s[a + 1];
                let off = -na * nb * src[a];
                dst[a] = if a == b { na * col_s[a + 1] + off } else { off };
            }
        }
        {
            let mut r_col = rhs_mat.col_mut(0);
            for a in 0..m {
                let na = nk_s[a + 1];
                r_col[a] = -(na * col_s[a + 1] - na);
            }
        }

        // Full-rank Newton step only via a successful Cholesky factorisation.
        // Singular/rank-deficient Hessians fall back to the count-scaled gradient step
        // purely as a line-search direction, never as a convergence certificate.
        let cholesky_ok = cholesky_in_place(
            hess.as_mut(),
            LltRegularization::default(),
            Par::Seq,
            MemStack::new(&mut chol_mem),
            Spec::default(),
        )
        .is_ok()
            && (0..m).all(|a| {
                let d_a = hess[(a, a)];
                d_a.is_finite() && d_a > 0.0
            });

        let (step, full_rank): (Vec<f64>, bool) = if cholesky_ok {
            llt_solve_in_place(
                hess.as_ref(),
                rhs_mat.as_mut(),
                Par::Seq,
                MemStack::new(&mut chol_mem),
            );
            let s_col = rhs_mat.col(0);
            ((0..m).map(|a| s_col[a]).collect(), true)
        } else {
            (
                (0..m).map(|a| -(col_s[a + 1] - 1.0)).collect::<Vec<f64>>(),
                false,
            )
        };

        let step_inf: f64 = step.iter().fold(0.0_f64, |mx, &v| mx.max(v.abs()));
        let decrement2: f64 = (0..m)
            .map(|a| -(nk_s[a + 1] * col_s[a + 1] - nk_s[a + 1]) * step[a])
            .sum();
        if full_rank
            && step.iter().all(|v| v.is_finite())
            && decrement2.is_finite()
            && decrement2 >= 0.0
            && 0.5 * decrement2 <= gap_tol
            && step_inf <= step_tol
        {
            decrement_converged = true;
            break;
        }
        if step_inf == 0.0 || !step.iter().all(|v| v.is_finite()) {
            break;
        }

        // Backtracking line search: fuse the common t = 1.0 step directly with weight fill
        // so accepting the full Newton step requires ZERO extra exp() sweep next iteration!
        let mut accepted = false;
        let mut t = 1.0_f64;
        for ls in 0..60 {
            trial.copy_from_slice(&g);
            for a in 0..m {
                trial[sampled[a + 1]] += t * step[a];
            }
            if ls == 0 {
                let f1 = fill_sampled_and_obj(&trial, &mut shift_s, &mut w_trial, &mut col_trial);
                if f1.is_finite() && f1 <= f0 + 1e-12 * f0.abs().max(1.0) {
                    g.copy_from_slice(&trial);
                    std::mem::swap(&mut w_s, &mut w_trial);
                    std::mem::swap(&mut col_s, &mut col_trial);
                    f0 = f1;
                    accepted = true;
                    break;
                }
            } else {
                let f1 = objective_only(&trial, &mut shift_s);
                if f1.is_finite() && f1 <= f0 + 1e-12 * f0.abs().max(1.0) {
                    g.copy_from_slice(&trial);
                    f0 = fill_sampled_and_obj(&g, &mut shift_s, &mut w_s, &mut col_s);
                    accepted = true;
                    break;
                }
            }
            t *= 0.5;
        }
        if !accepted {
            break;
        }
    }

    // `w_s` and `col_s` are already synchronized with the final iterate `g`.
    let residual = (0..n_sampled)
        .map(|sj| ((nk_s[sj] * col_s[sj] - nk_s[sj]) / nk_s[sj].max(1.0)).abs())
        .fold(0.0_f64, f64::max);

    if (m > 0 && !decrement_converged) || (m == 0 && !(residual < 1e-6)) {
        return Err(VNextError::Numerical(format!(
            "mbar did not converge with full-rank certificate (residual {residual:.3e}); states may have no overlap"
        )));
    }

    // Build final W^T W (k x k) for asymptotic covariance.
    // Fast path (no unsampled states): `w_s` is ALREADY the exact final N x K weight matrix!
    let mut wtw = Mat::<f64>::zeros(k, k);
    if n_sampled == k {
        // Gauge-shift g onto state 0 (sampled[0] == 0 so g[0] == 0 already).
        let shift = g[0];
        for gi in &mut g {
            *gi -= shift;
        }
        let w_kn = MatRef::from_column_major_slice(&w_s, k, n);
        matmul(
            wtw.as_mut(),
            Accum::Replace,
            w_kn,
            w_kn.transpose(),
            1.0,
            Par::Seq,
        );
    } else {
        // Recover unsampled states in one fused pass using the converged denominators.
        let mut den = vec![0.0_f64; n];
        for sj in 0..n_sampled {
            shift_s[sj] = ln_nk_s[sj] + g[sampled[sj]];
        }
        for s in 0..n {
            let lq_row = &lq_s[s * n_sampled..(s + 1) * n_sampled];
            let mut mx = f64::NEG_INFINITY;
            for sj in 0..n_sampled {
                mx = mx.max(shift_s[sj] + lq_row[sj]);
            }
            let mut sum = 0.0_f64;
            for sj in 0..n_sampled {
                sum += (shift_s[sj] + lq_row[sj] - mx).exp();
            }
            den[s] = mx + sum.ln();
        }
        let mut w_full = vec![0.0_f64; n * k];
        for (sj, &j) in sampled.iter().enumerate() {
            for s in 0..n {
                w_full[s * k + j] = w_s[s * n_sampled + sj];
            }
        }
        for i in (0..k).filter(|&j| counts[j] == 0) {
            let row = &log_q[i];
            let ci = state_offset[i];
            let mut col_sum = 0.0_f64;
            let mut mx_i = f64::NEG_INFINITY;
            for s in 0..n {
                mx_i = mx_i.max((row[s] - ci) - den[s]);
            }
            for s in 0..n {
                col_sum += ((row[s] - ci) - den[s] - mx_i).exp();
            }
            if !(col_sum.is_finite() && col_sum > 0.0 && mx_i.is_finite()) {
                return Err(VNextError::Numerical(format!(
                    "mbar unsampled state {i} has non-positive overlap weight sum ({col_sum:.3e})"
                )));
            }
            let log_col = mx_i + col_sum.ln();
            g[i] = -log_col;
            let inv_col = 1.0 / col_sum;
            for s in 0..n {
                w_full[s * k + i] = ((row[s] - ci) - den[s] - mx_i).exp() * inv_col;
            }
        }
        let shift = g[0];
        for gi in &mut g {
            *gi -= shift;
        }
        let w_kn = MatRef::from_column_major_slice(&w_full, k, n);
        matmul(
            wtw.as_mut(),
            Accum::Replace,
            w_kn,
            w_kn.transpose(),
            1.0,
            Par::Seq,
        );
    }

    let c0 = state_offset[0];
    let log_z: Vec<f64> = g
        .iter()
        .enumerate()
        .map(|(j, &gi)| -gi + (state_offset[j] - c0) + log_z0)
        .collect();

    // Asymptotic covariance Theta = W^T (I - W N W^T)^+ W in O(K^3):
    //   1. W^T W = V diag(vals) V^T, Sigma = diag(sqrt(max(vals, 0))), VS = V Sigma.
    //   2. M = I - VS^T N VS = U diag(m_vals) U^T, M^+ = U diag(lam_p) U^T.
    //   3. A = VS U = V Sigma U, Theta = (A diag(lam_p)) A^T  (two O(K^3) GEMMs!).
    let (vals, v_mat) = sym_evd_seq(&wtw)
        .ok_or_else(|| VNextError::Numerical("mbar eigendecomposition of W^T W failed".into()))?;
    let mut vs = Mat::<f64>::zeros(k, k);
    let mut n_vs = Mat::<f64>::zeros(k, k);
    for a in 0..k {
        let sa = vals[a].max(0.0).sqrt();
        let v_col = v_mat.col(a);
        let mut vs_col = vs.col_mut(a);
        let mut nvs_col = n_vs.col_mut(a);
        for j in 0..k {
            let val = v_col[j] * sa;
            vs_col[j] = val;
            nvs_col[j] = nk[j] * val;
        }
    }
    let mut p_mat = Mat::<f64>::zeros(k, k);
    matmul(
        p_mat.as_mut(),
        Accum::Replace,
        vs.as_ref().transpose(),
        n_vs.as_ref(),
        1.0,
        Par::Seq,
    );
    let mut mm = Mat::<f64>::zeros(k, k);
    for b in 0..k {
        for a in 0..k {
            let sym_p = f64::midpoint(p_mat[(a, b)], p_mat[(b, a)]);
            mm[(a, b)] = if a == b { 1.0 - sym_p } else { -sym_p };
        }
    }
    let (m_vals, u_mat) = sym_evd_seq(&mm).ok_or_else(|| {
        VNextError::Numerical("mbar eigendecomposition of covariance kernel failed".into())
    })?;
    let mx = m_vals.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    // M = I - P with ||I|| = ||P|| = 1, where P = VS^T N VS comes from summing N terms
    // in W^T W and an EVD; roundoff in the exact-zero gauge eigenvalue is O(k * eps) (~1e-14).
    let pinv_tol = 64.0 * (k as f64) * f64::EPSILON * mx.max(1.0);
    let lam_p: Vec<f64> = m_vals
        .iter()
        .map(|&l| if l.abs() > pinv_tol { 1.0 / l } else { 0.0 })
        .collect();

    // A = V Sigma U (k x k) via one Par::Seq GEMM.
    let mut a_mat = Mat::<f64>::zeros(k, k);
    matmul(
        a_mat.as_mut(),
        Accum::Replace,
        vs.as_ref(),
        u_mat.as_ref(),
        1.0,
        Par::Seq,
    );
    // A_scaled = A diag(lam_p), Theta = A_scaled A^T via one Par::Seq GEMM.
    let mut a_scaled = Mat::<f64>::zeros(k, k);
    for r in 0..k {
        let lr = lam_p[r];
        if lr == 0.0 {
            continue;
        }
        let a_col = a_mat.col(r);
        let mut dst = a_scaled.col_mut(r);
        for i in 0..k {
            dst[i] = a_col[i] * lr;
        }
    }
    let mut theta = Mat::<f64>::zeros(k, k);
    matmul(
        theta.as_mut(),
        Accum::Replace,
        a_scaled.as_ref(),
        a_mat.as_ref().transpose(),
        1.0,
        Par::Seq,
    );

    let mut cov = vec![0.0_f64; k * k];
    for i in 0..k {
        for j in 0..=i {
            let v = f64::midpoint(theta[(i, j)], theta[(j, i)]);
            cov[i * k + j] = v;
            cov[j * k + i] = v;
        }
    }
    // Gauge-fix the covariance onto state 0: `Theta` from the pseudo-inverse
    // carries an arbitrary common-mode component `s * 11^T` (the gauge null
    // space), which cancels in every `var_diff` but makes individual entries
    // meaningless. `D_ij = Theta_ij - Theta_i0 - Theta_0j + Theta_00` is the
    // covariance of the gauge-fixed differences `ln Z_i - ln Z_0` (row/column
    // 0 exactly zero, diagonals the variances `var_diff(0, i)`), leaving all
    // difference variances unchanged.
    if cov.iter().any(|v| !v.is_finite()) {
        return Err(VNextError::Numerical(
            "mbar produced a non-finite covariance; states may be singular".into(),
        ));
    }
    {
        let gauge_row: Vec<f64> = (0..k).map(|j| cov[j]).collect();
        let gauge_col: Vec<f64> = (0..k).map(|i| cov[i * k]).collect();
        let c00 = cov[0];
        for i in 0..k {
            for j in 0..k {
                cov[i * k + j] = cov[i * k + j] - gauge_col[i] - gauge_row[j] + c00;
            }
        }
    }
    // A singular system must not surface as a bogus Ok: singular Hessians are
    // already rejected above (no full-rank step, no decrement acceptance, and
    // the final residual gate), and here the returned covariance must be
    // finite with non-negative diagonals. Tiny negative projected diagonals
    // from the pseudo-inverse gauge leakage are clamped to zero, exactly as
    // `var_diff` already clamped the corresponding difference variance.
    if log_z.iter().any(|v| !v.is_finite()) {
        return Err(VNextError::Numerical(
            "mbar produced non-finite log-normalizers; states may be singular".into(),
        ));
    }
    for i in 0..k {
        if cov[i * k + i] < 0.0 {
            cov[i * k + i] = 0.0;
        }
    }
    let lse = log_sum_exp(&log_z);
    let masses = log_z.iter().map(|&l| (l - lse).exp()).collect();
    Ok(MbarSolution {
        log_z,
        cov,
        masses,
        iterations,
        residual,
    })
}

/// Normalized MBAR weights of the pooled samples under state `i` (for expectations
/// `E_i[h] = sum_n w_n h(x_n)`).
pub fn mbar_state_weights(
    log_q: &[Vec<f64>],
    counts: &[usize],
    sol: &MbarSolution,
    i: usize,
) -> Vec<f64> {
    let k = log_q.len();
    let n = log_q[0].len();
    // Streaming log-sum-exp over sampled states (no per-sample allocation).
    let lw: Vec<f64> = (0..n)
        .map(|s| {
            let mut mx = f64::NEG_INFINITY;
            for j in 0..k {
                if counts[j] > 0 {
                    mx = mx.max((counts[j] as f64).ln() - sol.log_z[j] + log_q[j][s]);
                }
            }
            let mut sum = 0.0_f64;
            for j in 0..k {
                if counts[j] > 0 {
                    sum += ((counts[j] as f64).ln() - sol.log_z[j] + log_q[j][s] - mx).exp();
                }
            }
            log_q[i][s] - (mx + sum.ln())
        })
        .collect();
    crate::num::normalize_log_weights(&lw)
}

/// Pairwise Bennett acceptance ratio (two-state MBAR): returns `(ln Z_j - ln Z_i, variance)`.
///
/// `lq_i_at_i[n]`, `lq_j_at_i[n]` evaluate both states at samples from `i`;
/// `lq_i_at_j`, `lq_j_at_j` at samples from `j`.
///
/// # Errors
/// Propagates [`mbar`] errors.
pub fn bar_pair(
    lq_i_at_i: &[f64],
    lq_j_at_i: &[f64],
    lq_i_at_j: &[f64],
    lq_j_at_j: &[f64],
) -> Result<(f64, f64), VNextError> {
    let row_i: Vec<f64> = lq_i_at_i.iter().chain(lq_i_at_j).copied().collect();
    let row_j: Vec<f64> = lq_j_at_i.iter().chain(lq_j_at_j).copied().collect();
    let sol = mbar(&[row_i, row_j], &[lq_i_at_i.len(), lq_i_at_j.len()], 0.0)?;
    Ok((sol.log_z[1] - sol.log_z[0], sol.var_diff(0, 1)))
}

/// One measured edge `r ~ ln Z_to - ln Z_from` with variance `var`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Edge {
    /// Source state.
    pub from: usize,
    /// Destination state.
    pub to: usize,
    /// Measured log-ratio.
    pub log_ratio: f64,
    /// Variance of the measurement.
    pub var: f64,
}

/// GLS reconciliation result.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GlsSolution {
    /// Reconciled potentials `ln Z_k` (gauge: first state of each component at its anchor).
    pub log_z: Vec<f64>,
    /// Marginal standard errors of the potentials (relative to the gauge).
    pub se: Vec<f64>,
    /// Cycle-residual (holonomy) chi-square.
    pub holonomy_chi2: f64,
    /// Degrees of freedom `E - (V - C)`.
    pub dof: usize,
    /// `Pr(chi^2_dof >= holonomy_chi2)`.
    pub p_value: f64,
    /// Standardized residual of every edge.
    pub standardized_residuals: Vec<f64>,
    /// Number of connected components.
    pub components: usize,
}

/// A graph of states with measured pairwise log-ratio edges.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StateGraph {
    /// State labels.
    pub labels: Vec<String>,
    /// Known anchors `(state, ln Z)` fixing the gauge (default: state 0 at 0).
    pub anchors: Vec<(usize, f64)>,
    /// Edges.
    pub edges: Vec<Edge>,
}

impl StateGraph {
    /// Graph with `n` states labelled `s0..`.
    pub fn new(n: usize) -> Self {
        Self {
            labels: (0..n).map(|i| format!("s{i}")).collect(),
            anchors: Vec::new(),
            edges: Vec::new(),
        }
    }

    /// Number of states.
    pub fn n_states(&self) -> usize {
        self.labels.len()
    }

    /// Fix `ln Z_state = value`.
    pub fn anchor(&mut self, state: usize, value: f64) {
        self.anchors.push((state, value));
    }

    /// Add a measured edge.
    pub fn add_edge(&mut self, from: usize, to: usize, log_ratio: f64, var: f64) {
        self.edges.push(Edge {
            from,
            to,
            log_ratio,
            var,
        });
    }

    /// Weighted GLS reconciliation and holonomy chi-square.
    ///
    /// # Errors
    /// Returns [`VNextError::InvalidInput`] for out-of-range states or non-positive variances.
    pub fn solve(&self) -> Result<GlsSolution, VNextError> {
        let v = self.n_states();
        if v == 0 {
            return Err(VNextError::InvalidInput("empty state graph".into()));
        }
        for e in &self.edges {
            if e.from >= v || e.to >= v || e.from == e.to {
                return Err(VNextError::InvalidInput(format!("bad edge {e:?}")));
            }
            if !(e.var > 0.0) || !e.var.is_finite() || !e.log_ratio.is_finite() {
                return Err(VNextError::InvalidInput(format!(
                    "edge {}->{} needs finite ratio and positive variance",
                    e.from, e.to
                )));
            }
        }
        // Connected components (union-find).
        let mut parent: Vec<usize> = (0..v).collect();
        fn find(p: &mut [usize], mut x: usize) -> usize {
            while p[x] != x {
                p[x] = p[p[x]];
                x = p[x];
            }
            x
        }
        for e in &self.edges {
            let (a, b) = (find(&mut parent, e.from), find(&mut parent, e.to));
            if a != b {
                parent[a] = b;
            }
        }
        let roots: Vec<usize> = (0..v).map(|i| find(&mut parent, i)).collect();
        let mut comp_ids: Vec<usize> = roots.clone();
        comp_ids.sort_unstable();
        comp_ids.dedup();
        let components = comp_ids.len();
        // Gauge node per component: an anchored state if any, else the smallest index.
        let mut gauge: Vec<Option<(usize, f64)>> = vec![None; v];
        for &(s, val) in &self.anchors {
            let r = roots[s];
            if gauge[r].is_none() {
                gauge[r] = Some((s, val));
            }
        }
        for i in 0..v {
            let r = roots[i];
            if gauge[r].is_none() {
                gauge[r] = Some((i, 0.0));
            }
        }
        let is_gauge: Vec<bool> = (0..v)
            .map(|i| gauge[roots[i]].is_some_and(|(s, _)| s == i))
            .collect();
        let free: Vec<usize> = (0..v).filter(|&i| !is_gauge[i]).collect();
        let pos: Vec<Option<usize>> = {
            let mut p = vec![None; v];
            for (k, &i) in free.iter().enumerate() {
                p[i] = Some(k);
            }
            p
        };
        let m = free.len();
        let mut lap = vec![0.0; m * m];
        let mut rhs = vec![0.0; m];
        let fixed = |i: usize| gauge[roots[i]].map_or(0.0, |(_, val)| val);
        for e in &self.edges {
            let w = 1.0 / e.var;
            // residual r - (phi_to - phi_from)
            match (pos[e.from], pos[e.to]) {
                (Some(a), Some(b)) => {
                    lap[a * m + a] += w;
                    lap[b * m + b] += w;
                    lap[a * m + b] -= w;
                    lap[b * m + a] -= w;
                    rhs[b] += w * e.log_ratio;
                    rhs[a] -= w * e.log_ratio;
                }
                (None, Some(b)) => {
                    lap[b * m + b] += w;
                    rhs[b] += w * (e.log_ratio + fixed(e.from));
                }
                (Some(a), None) => {
                    lap[a * m + a] += w;
                    rhs[a] += w * (fixed(e.to) - e.log_ratio);
                }
                (None, None) => {}
            }
        }
        let mut l = lap.clone();
        let (phi_free, cov) = if m == 0 {
            (Vec::new(), Vec::new())
        } else if numenomics_ir::linalg::cholesky_f64(&mut l, m).is_ok() {
            (linalg::chol_solve(&l, m, &rhs), linalg::chol_inverse(&l, m))
        } else {
            let p = linalg::sym_pinv(&lap, m);
            (linalg::matvec(&p, m, m, &rhs), p)
        };
        let mut log_z = vec![0.0; v];
        let mut se = vec![0.0; v];
        for i in 0..v {
            if let Some(k) = pos[i] {
                log_z[i] = phi_free[k];
                se[i] = cov[k * m + k].max(0.0).sqrt();
            } else {
                log_z[i] = fixed(i);
            }
        }
        let mut chi2 = 0.0;
        let mut std_res = Vec::with_capacity(self.edges.len());
        for e in &self.edges {
            let r = e.log_ratio - (log_z[e.to] - log_z[e.from]);
            chi2 += r * r / e.var;
            std_res.push(r / e.var.sqrt());
        }
        let dof = self.edges.len().saturating_sub(v - components);
        Ok(GlsSolution {
            log_z,
            se,
            holonomy_chi2: chi2,
            dof,
            p_value: chi2_sf(chi2, dof),
            standardized_residuals: std_res,
            components,
        })
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp)]
mod tests {
    use super::{mbar, mbar_with_gap_tol};

    /// S4: fused MBAR recovers identical-state ratios exactly, and the
    /// Newton-decrement gap tolerance (`alpha * eps^2 / 2` contract form) stops at
    /// a solution agreeing with the tight-residual solve.
    #[test]
    fn mbar_fused_solve_and_gap_tolerance() {
        // Two states: ln q0 = -x^2/2, ln q1 = -(x-1)^2/2 - ln 2 (unnormalized
        // scales chosen so Z1/Z0 = 2 * sqrt(2 pi) / sqrt(2 pi) = 2 in the pooled
        // deterministic sample below only approximately; the exact check is the
        // tol-vs-tight agreement plus the identical-rows identity).
        let xs: Vec<f64> = (0..200)
            .map(|i| -3.0 + 6.0 * f64::from(i) / 199.0)
            .collect();
        let lq0: Vec<f64> = xs.iter().map(|x| -0.5 * x * x).collect();
        let lq1: Vec<f64> = xs
            .iter()
            .map(|x| -0.5 * (x - 1.0) * (x - 1.0) - 2.0_f64.ln())
            .collect();
        let counts = [100usize, 100];
        let tight = mbar(&[lq0.clone(), lq1.clone()], &counts, 0.0).unwrap();
        let tol = 0.05_f64.powi(2) * 0.05 / 2.0; // alpha * eps^2 / 2 with alpha = eps = 0.05
        let loose = mbar_with_gap_tol(&[lq0.clone(), lq1.clone()], &counts, 0.0, tol).unwrap();
        for j in 0..2 {
            assert!(
                (tight.log_z[j] - loose.log_z[j]).abs() < 0.05,
                "state {j}: tight {} vs gap-tol {}",
                tight.log_z[j],
                loose.log_z[j]
            );
        }
        assert!(loose.iterations <= tight.iterations + 1);
        // Identical rows: log-ratio exactly the gauge difference.
        let same = mbar(&[lq0.clone(), lq0.clone()], &counts, 0.0).unwrap();
        assert!((same.log_z[1] - same.log_z[0]).abs() < 1e-9);
        assert!(mbar_with_gap_tol(&[lq1], &counts[..1], 0.0, -1.0).is_err());
        assert!(mbar_with_gap_tol(&[lq0], &counts[..1], 0.0, f64::NAN).is_err());
    }

    /// S3: a saturated (rank-deficient) Hessian must not manufacture a zero
    /// Newton decrement and a false `Ok` with residual `1.0` and a negative
    /// covariance diagonal. The explicit singular/non-convergence error is
    /// returned instead (matching the pre-gap-tolerance solver).
    #[test]
    fn mbar_singular_hessian_does_not_return_bogus_ok() {
        let qs = vec![vec![0.0; 4], vec![1000.0, 1000.0, -1000.0, -1000.0]];
        match mbar(&qs, &[3, 1], 0.0) {
            Err(crate::error::VNextError::Numerical(_)) => {}
            Ok(sol) => {
                // Tolerated only if it is the true optimum with a valid
                // covariance — never the bogus residual-1.0 point.
                let exact = 1000.0 - 3.0_f64.ln();
                assert!(
                    (sol.log_z[1] - exact).abs() < 1e-6
                        && sol.residual < 1e-6
                        && sol
                            .cov
                            .iter()
                            .enumerate()
                            .all(|(i, &v)| { i % 3 != 0 || v >= 0.0 }),
                    "bogus Ok: {sol:?} (exact log_z[1] = {exact})"
                );
            }
            Err(e) => panic!("unexpected error kind: {e:?}"),
        }
    }

    /// S4: with weakly overlapping states the objective gap meets
    /// `alpha * eps^2 / 2` far from the optimum (flat curvature), so the
    /// stopping rule must also bound the Newton step. With
    /// `alpha = eps = 0.05` the loose solve lands within `eps` of the exact
    /// `log_z[1] = 2`.
    #[test]
    fn mbar_gap_tol_bounds_log_z_under_flat_curvature() {
        let qs = vec![vec![0.0; 4], vec![17.0, 17.0, -13.0, -13.0]];
        let tol = 0.05_f64.powi(2) * 0.05 / 2.0; // alpha * eps^2 / 2, alpha = eps = 0.05
        let loose = mbar_with_gap_tol(&qs, &[2, 2], 0.0, tol).unwrap();
        assert!(
            (loose.log_z[1] - 2.0).abs() <= 0.05,
            "log_z[1] {} vs exact 2 (residual {})",
            loose.log_z[1],
            loose.residual
        );
        let tight = mbar(&qs, &[2, 2], 0.0).unwrap();
        assert!(
            (tight.log_z[1] - 2.0).abs() <= 0.05,
            "tight log_z[1] {} vs exact 2",
            tight.log_z[1]
        );
    }

    #[test]
    fn mbar_rejects_singular_balanced_no_overlap_without_certificate() {
        let qs = vec![vec![0.0; 4], vec![1000.0, 1000.0, -1000.0, -1000.0]];
        assert!(
            matches!(
                mbar(&qs, &[2, 2], 0.0),
                Err(crate::VNextError::Numerical(_))
            ),
            "mbar must reject disconnected balanced states lacking a full-rank certificate"
        );
        let tol = 0.05_f64.powi(2) * 0.05 / 2.0;
        assert!(
            matches!(
                mbar_with_gap_tol(&qs, &[2, 2], 0.0, tol),
                Err(crate::VNextError::Numerical(_))
            ),
            "mbar_with_gap_tol must reject disconnected balanced states lacking a full-rank certificate"
        );
    }
}
