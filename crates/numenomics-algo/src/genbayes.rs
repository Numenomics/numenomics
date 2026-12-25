//! Paper 13: Single-Pass Calibrated Generalized Bayes (MBAR Path-Sandwich Bridge).
//!
//! Evaluates a single reference chain or multi-anchor pooled draws across a continuous grid of
//! tempering weights `w in [w_min, w_max]` via MBAR mixture reweighting (leaving prior + Jacobian
//! untempered!), computes the finite-sample Godambe / sandwich covariance
//! `H_tot(w)^{-1} (w^2 J) H_tot(w)^{-1}` supporting HC0, capped penalized HC2, continuous-window
//! Bartlett HAC (with explicit lag or automatic Andrews 1991 bandwidth), and CR1 cluster-robust
//! meats, solves for the calibrated learning rate `\hat{w}^*` via Brent's method, and explicitly
//! returns [`ResultPayload::AuditVerdict`] with structured refusal reasons whenever root finding,
//! MBAR convergence, PSIS tail diagnostics, or SPD curvature checks fail.
//!
//! Native Rust core (optional `default-features = false` for `wasm32` with zero OS threads, I/O, or `std::time`).

use std::collections::VecDeque;
use std::sync::Arc;

use faer::diag::Diag;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor::{
    LltRegularization, cholesky_in_place, cholesky_in_place_scratch,
};
use faer::linalg::evd::{ComputeEigenvectors, self_adjoint_evd, self_adjoint_evd_scratch};
use faer::linalg::matmul::matmul;
use faer::linalg::triangular_solve::{
    solve_lower_triangular_in_place, solve_upper_triangular_in_place,
};
use faer::{Accum, Mat, MatMut, MatRef, Par, Spec};
use numenomics_core::cert::GuaranteeLevel;
use numenomics_core::oracle::OracleError;
use numenomics_core::plan::{ExecutionDevice, ExecutionPrecision};
use numenomics_core::result::{
    AuditDiagnostics, AuditVerdictArchive, InferenceResult, ResultPayload, RunProvenance,
    TailIndexOutcome, WeightedParticlesArchive,
};
use numenomics_core::rng::RNG_SPEC_ID;
use numenomics_diag::psis::{TiedWeightsPolicy, compute_hz_psis};
use serde::{Deserialize, Serialize};

use crate::math::{log_sum_exp, solve_chol_vec, stabilized_cholesky};

/// Per-observation log-likelihood, score, and curvature evaluation at a parameter point `\theta`.
#[derive(Clone, Debug, PartialEq)]
pub struct PointwiseEval {
    /// Per-observation log-likelihoods `\ell_i(\theta)` of length `n_obs`.
    pub log_liks: Vec<f64>,
    /// Per-observation score gradients `\nabla_\theta \ell_i(\theta)` in row-major `[n_obs, dim]`.
    pub scores: Vec<f64>,
    /// Optional per-observation negative Hessians `-\nabla_\theta^2 \ell_i(\theta)` in row-major
    /// `[n_obs, dim * dim]` (used for HC2 leverage adjustment).
    pub obs_neg_hessians: Option<Vec<f64>>,
    /// Total negative log-likelihood Hessian `H_lik(\theta) = -\sum_i \nabla_\theta^2 \ell_i(\theta)`
    /// in row-major `[dim, dim]`.
    pub total_neg_hessian: Vec<f64>,
    /// Full untempered negative Hessian `P_0(\theta) = -\nabla_\theta^2 (\log \pi(\theta) + \log |\det J(\theta)|)`
    /// in row-major `[dim, dim]`.
    ///
    /// For models in transformed (unconstrained) coordinates, this MUST include both the negative
    /// log-prior Hessian AND the negative Hessian of the coordinate-transformation log-Jacobian
    /// so that `H_tot(w) = w * H_lik(\theta) + P_0(\theta)` is the exact negative Hessian of the
    /// tempered unconstrained target density.
    pub prior_precision: Vec<f64>,
}

/// Split prior / pointwise-likelihood oracle required by Paper 13 Generalized Bayes calibration.
pub trait PointwiseLogLikOracle {
    /// Parameter dimension `d`.
    fn dim(&self) -> usize;

    /// Number of observations `n`.
    fn n_obs(&self) -> usize;

    /// Evaluate per-observation log-likelihoods, scores, and curvatures at `theta`.
    ///
    /// # Errors
    /// Returns [`OracleError`] if evaluation fails or produces invalid dimensions.
    fn evaluate_at(&self, theta: &[f64]) -> Result<PointwiseEval, OracleError>;
}

/// Pooled reference draws from one (`M = 1`) or more (`M >= 2`) anchor tempering weights.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GenBayesReferenceData {
    /// Parameter dimension `d`.
    pub dim: usize,
    /// Anchor tempering weights `w_1 < ... < w_M` (`w_k > 0`).
    pub anchor_weights: Vec<f64>,
    /// Number of draws `S_k` collected at each anchor (`sum(S_k) == N`).
    pub anchor_counts: Vec<usize>,
    /// Pooled draws `\theta^{(m)}` in row-major `[N, dim]` layout.
    pub draws: Vec<f64>,
    /// Total untempered log-likelihood `\sum_{i=1}^n \ell_i(\theta^{(m)})` for each draw `m = 0..N`.
    pub total_log_liks: Vec<f64>,
}

/// Sandwich score covariance (meat `J`) estimator mode.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SandwichMeatMode {
    /// Standard White / Huber–White meat `J = sum_i g_i g_i^T`.
    Hc0,
    /// Capped penalized HC2 leverage-adjusted meat `J = sum_i (1 - h_{ii})^{-1} g_i g_i^T`.
    Hc2 {
        /// Upper cap on leverage `h_{ii}` (Paper 13 default: `0.75`).
        leverage_cap: f64,
    },
    /// Newey–West continuous-window Bartlett HAC long-run variance.
    BartlettHac {
        /// Optional fixed integer lag `L`; if `None`, uses Andrews (1991) automatic bandwidth.
        lag: Option<usize>,
    },
    /// Small-sample degrees-of-freedom adjusted CR1 cluster-robust sandwich.
    ClusterCr1 {
        /// Cluster membership index for each observation `i = 0..n_obs`.
        cluster_ids: Vec<usize>,
    },
}

/// Affine-invariant calibration functional matching posterior and sandwich covariances.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CalibrationCriterion {
    /// Paper 13 Mahalanobis trace ratio: `R(w) = (1 / d) tr(\Sigma(w)^{-1} \Sigma_sand(w))`.
    MahalanobisTrace,
    /// Determinant ratio: `R(w) = (det(\Sigma_sand(w)) / det(\Sigma(w)))^(1 / d)`.
    Determinant,
}

/// Explicit calibration / refusal status returned by Paper 13 MBAR Path-Sandwich calibration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GenBayesStatus {
    /// Calibrated interior root passed MBAR, PSIS, SPD covariance, and residual audits.
    CalibratedInterior,
    /// `R(w) - 1` stayed strictly positive across `[w_min, w_max]` (clamped at `w_min`).
    BoundaryLow,
    /// `R(w) - 1` stayed strictly negative across `[w_min, w_max]` (clamped at `w_max`).
    BoundaryHigh,
    /// MBAR self-consistency equations failed to converge or encountered non-finite inputs.
    MbarFailed,
    /// PSIS `\hat{k}(\hat{w}^*) >= threshold` at the selected learning rate.
    PsisFailed,
    /// Posterior covariance `\hat{\Sigma}(w)` or total curvature `H_tot(w)` is non-PD / singular.
    SingularCovariance,
    /// Root finding failed to converge within `equation_residual_tol`.
    UnconvergedRoot,
}

/// Configuration for Paper 13 MBAR Path-Sandwich Generalized Bayes calibration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GenBayesConfig {
    /// Lower bound of search interval `w_min > 0`.
    pub w_min: f64,
    /// Upper bound of search interval `w_max > w_min`.
    pub w_max: f64,
    /// Number of log-spaced grid points spanning `[w_min, w_max]` (default `50`).
    pub n_grid: usize,
    /// Sandwich meat `J` estimator mode (`Hc0`, `Hc2`, `BartlettHac`, `ClusterCr1`).
    pub meat_mode: SandwichMeatMode,
    /// Calibration ratio criterion (`MahalanobisTrace` or `Determinant`).
    pub criterion: CalibrationCriterion,
    /// Maximum allowed PSIS `\hat{k}` at the selected learning rate (default `0.7`).
    pub psis_k_threshold: f64,
    /// Brent root-finding tolerance on `w` (default `1e-9`).
    pub root_tol: f64,
    /// Maximum allowed equation residual `|R(\hat{w}^*) - 1|` (default `1e-4`).
    pub equation_residual_tol: f64,
    /// Minimum correlation-matrix condition ratio for strict SPD covariance check (default `1e-12`).
    pub min_corr_eig_ratio: f64,
    /// Execution device recorded in provenance.
    pub device: ExecutionDevice,
}

impl Default for GenBayesConfig {
    fn default() -> Self {
        Self {
            w_min: 0.05,
            w_max: 2.0,
            n_grid: 50,
            meat_mode: SandwichMeatMode::Hc0,
            criterion: CalibrationCriterion::MahalanobisTrace,
            psis_k_threshold: 0.7,
            root_tol: 1e-9,
            equation_residual_tol: 1e-4,
            min_corr_eig_ratio: 1e-12,
            device: ExecutionDevice::cpu(),
        }
    }
}

/// Per-grid-point evaluation along the MBAR Path-Sandwich temperature path.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GenBayesGridPoint {
    /// Candidate tempering weight `w`.
    pub w: f64,
    /// Calibration ratio `R(w)` (`None` if covariance / curvature was singular).
    pub ratio: Option<f64>,
    /// Paper 14 PSIS `\hat{k}(w)` (if finite).
    pub k_hat: Option<f64>,
    /// Kish effective sample size `ESS(w)`.
    pub ess: f64,
    /// Whether SPD posterior and curvature checks succeeded at this grid point.
    pub spd_ok: bool,
}

/// Complete output of Paper 13 single-pass Generalized Bayes calibration.
#[derive(Clone, Debug, PartialEq)]
pub struct GenBayesRunOutput {
    /// Canonical `InferenceResult` with `ResultPayload::AuditVerdict` (explicit pass or refusal).
    pub audit_result: InferenceResult,
    /// Calibrated importance-weighted particles at `\hat{w}^*` (`Some` ONLY when `CalibratedInterior`).
    pub calibrated_particles: Option<InferenceResult>,
    /// Explicit calibration / refusal status.
    pub status: GenBayesStatus,
    /// Calibrated tempering weight `\hat{w}^*` (if found).
    pub w_hat: Option<f64>,
    /// Calibration ratio `R(\hat{w}^*)` (if evaluated).
    pub calibration_ratio: Option<f64>,
    /// Calibration equation residual `|R(\hat{w}^*) - 1|` (if evaluated).
    pub equation_residual: Option<f64>,
    /// MBAR gauge-fixed self-consistency residual.
    pub mbar_residual: f64,
    /// Full evaluated temperature path across `[w_min, w_max]`.
    pub path: Vec<GenBayesGridPoint>,
}

/// Compute eigenvalues only of a self-adjoint matrix (lower triangle) with explicit `Par::Seq`.
fn self_adjoint_eigenvalues_seq(a: &Mat<f64>) -> Option<Vec<f64>> {
    let n = a.nrows();
    let mut s = Diag::<f64>::zeros(n);
    let mut mem = MemBuffer::new(self_adjoint_evd_scratch::<f64>(
        n,
        ComputeEigenvectors::No,
        Par::Seq,
        Spec::default(),
    ));
    self_adjoint_evd(
        a.as_ref(),
        s.as_mut(),
        None,
        Par::Seq,
        MemStack::new(&mut mem),
        Spec::default(),
    )
    .ok()?;
    Some(s.column_vector().iter().copied().collect())
}

/// Solve MBAR relative free energies `f_1 = 0, f_2, ..., f_M` for anchor weights `w_k`.
///
/// Target log-density at anchor `k` is `w_k * total_ll_m` (prior + Jacobian cancel across anchors).
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn solve_mbar_free_energies(
    anchor_weights: &[f64],
    anchor_counts: &[usize],
    total_log_liks: &[f64],
) -> Option<(Vec<f64>, f64)> {
    let m = anchor_weights.len();
    let n = total_log_liks.len();
    if m == 0 || n == 0 || anchor_counts.len() != m {
        return None;
    }
    if anchor_weights.iter().any(|&w| !w.is_finite() || w <= 0.0)
        || total_log_liks.iter().any(|&ll| !ll.is_finite())
    {
        return None;
    }
    if m == 1 {
        return Some((vec![0.0], 0.0));
    }

    let log_counts: Vec<f64> = anchor_counts.iter().map(|&c| (c as f64).ln()).collect();
    let mut f = vec![0.0; m];

    // Hoisted scratch buffers shared across fixed-point warmup, Newton steps, and line search.
    let mut terms = vec![0.0; m];
    let mut exp_buf = vec![0.0; m];
    let mut log_denom = vec![0.0; n];
    let mut col_sums = vec![0.0; m];
    let mut f_new = vec![0.0; m];
    let mut f_try = vec![0.0; m];
    let mut f_try_upd = vec![0.0; m];
    let mut fallback_buf = Vec::new();
    let mut w_mat_buf: Vec<f64> = Vec::new();

    // Single-pass responsibility accumulation + MBAR fixed-point identity:
    //   f_new[k] = f_cur[k] + ln(N_k) - ln(sum_n W_{n,k})
    // falling back to exact `-log_sum_exp(w_k * ll_n - log_denom[n])` only if `sum_n W_{n,k}`
    // underflows to 0.0.
    let mut single_pass_update = |f_cur: &[f64],
                                  f_out: &mut [f64],
                                  col_sums_out: &mut [f64],
                                  mut w_mat_opt: Option<&mut [f64]>|
     -> Option<()> {
        col_sums_out.fill(0.0);
        for (idx, &ll) in total_log_liks.iter().enumerate() {
            let mut max_t = f64::NEG_INFINITY;
            for k in 0..m {
                let tk = log_counts[k] + anchor_weights[k] * ll + f_cur[k];
                terms[k] = tk;
                if tk > max_t {
                    max_t = tk;
                }
            }
            if !max_t.is_finite() {
                return None;
            }
            let mut sum_exp = 0.0;
            for k in 0..m {
                let e = (terms[k] - max_t).exp();
                exp_buf[k] = e;
                sum_exp += e;
            }
            let ld = max_t + sum_exp.ln();
            if !ld.is_finite() || sum_exp <= 0.0 {
                return None;
            }
            log_denom[idx] = ld;
            let inv_sum = 1.0 / sum_exp;
            if let Some(ref mut w_mat) = w_mat_opt {
                let row = &mut w_mat[idx * m..(idx + 1) * m];
                for k in 0..m {
                    let w_nk = exp_buf[k] * inv_sum;
                    row[k] = w_nk;
                    col_sums_out[k] += w_nk;
                }
            } else {
                for k in 0..m {
                    col_sums_out[k] += exp_buf[k] * inv_sum;
                }
            }
        }
        for k in 0..m {
            let sk = col_sums_out[k];
            if sk > 0.0 && sk.is_finite() {
                f_out[k] = f_cur[k] + log_counts[k] - sk.ln();
            } else {
                fallback_buf.clear();
                fallback_buf.reserve(n.saturating_sub(fallback_buf.capacity()));
                for (idx, &ll) in total_log_liks.iter().enumerate() {
                    fallback_buf.push(anchor_weights[k] * ll - log_denom[idx]);
                }
                f_out[k] = -log_sum_exp(&fallback_buf);
            }
        }
        let gauge = f_out[0];
        if !gauge.is_finite() {
            return None;
        }
        for v in f_out.iter_mut() {
            *v -= gauge;
        }
        Some(())
    };

    // Fixed-point warmup (30 iterations).
    for _ in 0..30 {
        single_pass_update(&f, &mut f_new, &mut col_sums, None)?;
        let res = f
            .iter()
            .zip(f_new.iter())
            .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
        f.copy_from_slice(&f_new);
        if res < 1e-12 {
            return Some((f, res));
        }
    }

    // Damped Newton-Raphson on the strictly convex MBAR negative log-likelihood Phi(f), f_0 = 0.
    let n_f = n as f64;
    let dim_nr = m - 1;
    w_mat_buf.resize(n * m, 0.0);
    let mut wtw: Mat<f64> = Mat::zeros(m, m);
    let mut grad = vec![0.0; dim_nr];
    let mut neg_grad = vec![0.0; dim_nr];
    let mut hess: Mat<f64> = Mat::zeros(dim_nr, dim_nr);
    let mut try_col_sums = vec![0.0; m];

    for _ in 0..100 {
        single_pass_update(&f, &mut f_new, &mut col_sums, Some(&mut w_mat_buf))?;
        let res = f
            .iter()
            .zip(f_new.iter())
            .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
        if res < 1e-11 {
            return Some((f_new, res));
        }

        // BLAS-3 Gram matrix W^T W (`Par::Seq`) for exact Hessian H = (1/N)(diag(W^T 1) - W^T W).
        let w_ref = MatRef::from_row_major_slice(&w_mat_buf, n, m);
        matmul(
            wtw.as_mut(),
            Accum::Replace,
            w_ref.transpose(),
            w_ref,
            1.0,
            Par::Seq,
        );

        let inv_n = 1.0 / n_f;
        for i in 0..dim_nr {
            let si = col_sums[i + 1];
            grad[i] = si * inv_n - (anchor_counts[i + 1] as f64) * inv_n;
            neg_grad[i] = -grad[i];
            hess[(i, i)] = (si - wtw[(i + 1, i + 1)]) * inv_n;
            for j in (i + 1)..dim_nr {
                let off = -f64::midpoint(wtw[(i + 1, j + 1)], wtw[(j + 1, i + 1)]) * inv_n;
                hess[(i, j)] = off;
                hess[(j, i)] = off;
            }
        }

        if let Some((chol_h, _)) = stabilized_cholesky(&hess) {
            let step = solve_chol_vec(&chol_h, &neg_grad);
            let mut alpha = 1.0;
            let mut accepted = false;
            for _ in 0..12 {
                f_try.copy_from_slice(&f);
                for i in 0..dim_nr {
                    f_try[i + 1] += alpha * step[i];
                }
                if single_pass_update(&f_try, &mut f_try_upd, &mut try_col_sums, None).is_some() {
                    let try_res = f_try
                        .iter()
                        .zip(f_try_upd.iter())
                        .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
                    if try_res < res {
                        f.copy_from_slice(&f_try);
                        accepted = true;
                        break;
                    }
                }
                alpha *= 0.5;
            }
            if !accepted {
                f.copy_from_slice(&f_new);
            }
        } else {
            f.copy_from_slice(&f_new);
        }
    }

    single_pass_update(&f, &mut f_new, &mut col_sums, None)?;
    let res = f
        .iter()
        .zip(f_new.iter())
        .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
    Some((f_new, res))
}

/// Verify MBAR identifiability: check that the anchor responsibility overlap graph is connected
/// and that the reduced MBAR Fisher information matrix `H \in R^{(M-1) x (M-1)}` is strictly
/// positive definite and well-conditioned (rejects disjoint / non-overlapping anchor groups).
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn verify_mbar_identifiability(
    anchor_weights: &[f64],
    anchor_counts: &[usize],
    total_log_liks: &[f64],
    f_hat: &[f64],
) -> Result<(), String> {
    let m = anchor_weights.len();
    if m <= 1 {
        return Ok(());
    }
    let n = total_log_liks.len();
    if n == 0 {
        return Err("empty draws".to_owned());
    }
    let n_f = n as f64;
    let dim_nr = m - 1;
    let log_counts: Vec<f64> = anchor_counts.iter().map(|&c| (c as f64).ln()).collect();

    let mut w_mat_buf = vec![0.0_f64; n * m];
    let mut col_sums = vec![0.0_f64; m];
    let mut terms = vec![0.0_f64; m];
    let mut exp_buf = vec![0.0_f64; m];

    for (idx, &ll) in total_log_liks.iter().enumerate() {
        let mut max_t = f64::NEG_INFINITY;
        for k in 0..m {
            let tk = log_counts[k] + anchor_weights[k] * ll + f_hat[k];
            terms[k] = tk;
            if tk > max_t {
                max_t = tk;
            }
        }
        if !max_t.is_finite() {
            return Err("non-finite MBAR log-denominator".to_owned());
        }
        let mut sum_exp = 0.0;
        for k in 0..m {
            let e = (terms[k] - max_t).exp();
            exp_buf[k] = e;
            sum_exp += e;
        }
        let ld = max_t + sum_exp.ln();
        if !ld.is_finite() || sum_exp <= 0.0 {
            return Err("non-finite MBAR log-denominator".to_owned());
        }
        let inv_sum = 1.0 / sum_exp;
        let row = &mut w_mat_buf[idx * m..(idx + 1) * m];
        for k in 0..m {
            let w_nk = exp_buf[k] * inv_sum;
            row[k] = w_nk;
            col_sums[k] += w_nk;
        }
    }

    // Overlap matrix and reduced Fisher Hessian share a single BLAS-3 W^T W (`Par::Seq`).
    let mut wtw: Mat<f64> = Mat::zeros(m, m);
    let w_ref = MatRef::from_row_major_slice(&w_mat_buf, n, m);
    matmul(
        wtw.as_mut(),
        Accum::Replace,
        w_ref.transpose(),
        w_ref,
        1.0,
        Par::Seq,
    );

    // 1. Check connectedness of the MBAR anchor overlap graph.
    let mut visited = vec![false; m];
    let mut queue = VecDeque::with_capacity(m);
    visited[0] = true;
    queue.push_back(0);
    let mut reachable = 0_usize;
    while let Some(u) = queue.pop_front() {
        reachable += 1;
        for v in 0..m {
            if u != v && !visited[v] && wtw[(u, v)] > 1e-8 {
                visited[v] = true;
                queue.push_back(v);
            }
        }
    }
    if reachable != m {
        return Err(format!(
            "unidentified MBAR solution: anchor overlap graph is disconnected ({reachable}/{m} anchors connected)"
        ));
    }

    // 2. Check strict positive definiteness & conditioning of reduced Fisher information matrix.
    let inv_n = 1.0 / n_f;
    let mut hess: Mat<f64> = Mat::zeros(dim_nr, dim_nr);
    for i in 0..dim_nr {
        hess[(i, i)] = (col_sums[i + 1] - wtw[(i + 1, i + 1)]) * inv_n;
        for j in (i + 1)..dim_nr {
            let off = -f64::midpoint(wtw[(i + 1, j + 1)], wtw[(j + 1, i + 1)]) * inv_n;
            hess[(i, j)] = off;
            hess[(j, i)] = off;
        }
    }
    let eigvals = self_adjoint_eigenvalues_seq(&hess)
        .ok_or_else(|| "failed eigendecomposition of MBAR Fisher information matrix".to_owned())?;
    let mut min_eig = f64::INFINITY;
    let mut max_eig = f64::NEG_INFINITY;
    for &ev in &eigvals {
        min_eig = min_eig.min(ev);
        max_eig = max_eig.max(ev);
    }
    if !min_eig.is_finite()
        || !max_eig.is_finite()
        || min_eig <= 1e-10
        || min_eig <= 1e-12 * max_eig
    {
        return Err(format!(
            "unidentified MBAR solution: reduced Fisher information is singular/ill-conditioned (min_eig={min_eig:.3e}, max_eig={max_eig:.3e})"
        ));
    }

    Ok(())
}

/// Strict SPD Cholesky check WITHOUT silent jitter fallback: rejects non-PD, zero-diagonal,
/// or ill-conditioned correlation matrices. Uses explicit `Par::Seq` eigenvalues-only EVD and LLT.
fn strict_spd_cholesky(a: &Mat<f64>, min_corr_eig_ratio: f64) -> Option<(Mat<f64>, f64)> {
    let d = a.nrows();
    if d == 0 {
        return None;
    }
    let mut sym = Mat::zeros(d, d);
    let mut std_diag = vec![0.0; d];
    for i in 0..d {
        let diag = a[(i, i)];
        if !diag.is_finite() || diag <= 0.0 {
            return None;
        }
        std_diag[i] = diag.sqrt();
        sym[(i, i)] = diag;
        for j in (i + 1)..d {
            let avg = f64::midpoint(a[(i, j)], a[(j, i)]);
            if !avg.is_finite() {
                return None;
            }
            sym[(i, j)] = avg;
            sym[(j, i)] = avg;
        }
    }

    // Scale-invariant correlation matrix conditioning check (eigenvalues only, Par::Seq).
    if d > 1 {
        let mut corr = Mat::zeros(d, d);
        for j in 0..d {
            let inv_sj = 1.0 / std_diag[j];
            corr[(j, j)] = 1.0;
            for i in (j + 1)..d {
                let c = sym[(i, j)] * inv_sj / std_diag[i];
                corr[(i, j)] = c;
                corr[(j, i)] = c;
            }
        }
        let eigvals = self_adjoint_eigenvalues_seq(&corr)?;
        let mut min_eig = f64::INFINITY;
        let mut max_eig = f64::NEG_INFINITY;
        for &ev in &eigvals {
            min_eig = min_eig.min(ev);
            max_eig = max_eig.max(ev);
        }
        if !min_eig.is_finite()
            || !max_eig.is_finite()
            || max_eig <= 0.0
            || min_eig <= min_corr_eig_ratio * max_eig
        {
            return None;
        }
    }

    let mut mem = MemBuffer::new(cholesky_in_place_scratch::<f64>(
        d,
        Par::Seq,
        Spec::default(),
    ));
    cholesky_in_place(
        sym.as_mut(),
        LltRegularization::default(),
        Par::Seq,
        MemStack::new(&mut mem),
        Spec::default(),
    )
    .ok()?;
    let mut l_mat = Mat::zeros(d, d);
    let mut log_det = 0.0;
    for i in 0..d {
        let diag = sym[(i, i)];
        if !diag.is_finite() || diag <= 0.0 {
            return None;
        }
        log_det += 2.0 * diag.ln();
        for j in 0..=i {
            l_mat[(i, j)] = sym[(i, j)];
        }
    }
    Some((l_mat, log_det))
}

/// Invert an SPD matrix given its lower Cholesky factor `L` (`A = L L^T`) via BLAS-3 TRSM + GEMM.
fn invert_from_chol(l: &Mat<f64>) -> Mat<f64> {
    let d = l.nrows();
    let mut l_inv = Mat::zeros(d, d);
    for i in 0..d {
        l_inv[(i, i)] = 1.0;
    }
    solve_lower_triangular_in_place(l.as_ref(), l_inv.as_mut(), Par::Seq);
    let mut inv = Mat::zeros(d, d);
    matmul(
        inv.as_mut(),
        Accum::Replace,
        l_inv.transpose(),
        l_inv.as_ref(),
        1.0,
        Par::Seq,
    );
    for i in 0..d {
        for j in (i + 1)..d {
            let avg = f64::midpoint(inv[(i, j)], inv[(j, i)]);
            inv[(i, j)] = avg;
            inv[(j, i)] = avg;
        }
    }
    inv
}

/// Compute per-observation leverages `tr(H_tot^{-1} H_i)` for all `i = 0..n_obs` via a single
/// flattened BLAS-3 GEMV (`Par::Seq`).
fn compute_obs_traces(h_tot_inv: &Mat<f64>, obs_h: &[f64], n_obs: usize, dim: usize) -> Vec<f64> {
    let dd = dim * dim;
    let mut h_flat = vec![0.0_f64; dd];
    for b in 0..dim {
        for a in 0..dim {
            h_flat[b * dim + a] = h_tot_inv[(a, b)];
        }
    }
    let mut traces = vec![0.0_f64; n_obs];
    let obs_ref = MatRef::from_row_major_slice(obs_h, n_obs, dd);
    let h_ref = MatRef::from_column_major_slice(&h_flat, dd, 1);
    let tr_mut = MatMut::from_column_major_slice_mut(&mut traces, n_obs, 1);
    matmul(tr_mut, Accum::Replace, obs_ref, h_ref, 1.0, Par::Seq);
    traces
}

/// Compute sandwich meat matrix `J` under the configured [`SandwichMeatMode`].
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]
fn compute_meat_matrix(
    eval: &PointwiseEval,
    dim: usize,
    n_obs: usize,
    w: f64,
    h_tot_inv: Option<&Mat<f64>>,
    mode: &SandwichMeatMode,
) -> Result<Mat<f64>, String> {
    if eval.scores.len() != n_obs * dim {
        return Err("PointwiseEval::scores length mismatch".to_owned());
    }
    match mode {
        SandwichMeatMode::Hc0 => {
            let mut j_mat = Mat::zeros(dim, dim);
            if n_obs > 0 {
                let g_ref = MatRef::from_row_major_slice(&eval.scores, n_obs, dim);
                matmul(
                    j_mat.as_mut(),
                    Accum::Replace,
                    g_ref.transpose(),
                    g_ref,
                    1.0,
                    Par::Seq,
                );
            }
            Ok(j_mat)
        }
        SandwichMeatMode::Hc2 { leverage_cap } => {
            if !leverage_cap.is_finite() || !(0.0..1.0).contains(leverage_cap) {
                return Err(format!(
                    "HC2 leverage_cap must be finite and in [0, 1), got {leverage_cap}"
                ));
            }
            let Some(ref obs_h) = eval.obs_neg_hessians else {
                return Err(
                    "HC2 requires per-observation negative Hessians (obs_neg_hessians is None)"
                        .to_owned(),
                );
            };
            let expected_h_len = n_obs.saturating_mul(dim).saturating_mul(dim);
            if obs_h.len() != expected_h_len {
                return Err(format!(
                    "HC2 obs_neg_hessians length {} does not match n_obs * dim * dim = {expected_h_len}",
                    obs_h.len()
                ));
            }
            if obs_h.iter().any(|v| !v.is_finite()) {
                return Err("HC2 obs_neg_hessians contains non-finite values".to_owned());
            }
            let h_inv =
                h_tot_inv.ok_or_else(|| "internal error: Hc2 requires H_tot^{-1}".to_owned())?;
            let cap = *leverage_cap;
            let mut j_mat = Mat::zeros(dim, dim);
            if n_obs == 0 {
                return Ok(j_mat);
            }
            let traces = compute_obs_traces(h_inv, obs_h, n_obs, dim);
            let mut g_w = vec![0.0_f64; n_obs * dim];
            for (i, &tr) in traces.iter().enumerate() {
                let h_ii = (w * tr).clamp(0.0, cap);
                let inv_sqrt = 1.0 / (1.0 - h_ii).sqrt();
                let src = &eval.scores[i * dim..(i + 1) * dim];
                let dst = &mut g_w[i * dim..(i + 1) * dim];
                for a in 0..dim {
                    dst[a] = inv_sqrt * src[a];
                }
            }
            let gw_ref = MatRef::from_row_major_slice(&g_w, n_obs, dim);
            matmul(
                j_mat.as_mut(),
                Accum::Replace,
                gw_ref.transpose(),
                gw_ref,
                1.0,
                Par::Seq,
            );
            Ok(j_mat)
        }
        SandwichMeatMode::BartlettHac { lag } => {
            if n_obs < 2 {
                return Err("Bartlett HAC requires at least 2 observations".to_owned());
            }
            // Paper 13 (`mbar_bridge.py:805`): compute leverage-adjusted scores
            //   s_adj[i] = scores[i] / sqrt(1 - h_ii),  h_ii = clip(w * tr(H_tot^{-1} H_i), 0, 0.75)
            // and use `s_adj` for both lag-l autocovariances and Andrews bandwidth selection.
            let mut s_adj_owned: Option<Vec<f64>> = None;
            if let Some(ref obs_h) = eval.obs_neg_hessians {
                let expected_h_len = n_obs.saturating_mul(dim).saturating_mul(dim);
                if obs_h.len() != expected_h_len {
                    return Err(format!(
                        "BartlettHac obs_neg_hessians length {} does not match n_obs * dim * dim = {expected_h_len}",
                        obs_h.len()
                    ));
                }
                if obs_h.iter().any(|v| !v.is_finite()) {
                    return Err(
                        "BartlettHac obs_neg_hessians contains non-finite values".to_owned()
                    );
                }
                let h_inv = h_tot_inv.ok_or_else(|| {
                    "internal error: BartlettHac obs_h requires H_tot^{-1}".to_owned()
                })?;
                let traces = compute_obs_traces(h_inv, obs_h, n_obs, dim);
                let mut s_adj = eval.scores.clone();
                for (i, &tr) in traces.iter().enumerate() {
                    let h_ii = (w * tr).clamp(0.0, 0.75);
                    let inv_sqrt = 1.0 / (1.0 - h_ii).sqrt();
                    let row = &mut s_adj[i * dim..(i + 1) * dim];
                    for v in row.iter_mut() {
                        *v *= inv_sqrt;
                    }
                }
                s_adj_owned = Some(s_adj);
            }
            let s_adj: &[f64] = s_adj_owned.as_deref().unwrap_or(&eval.scores);

            let gamma_l_into = |l: usize, out: &mut Mat<f64>| {
                let rows = n_obs - l;
                let a_ref = MatRef::from_row_major_slice(&s_adj[l * dim..n_obs * dim], rows, dim);
                let b_ref = MatRef::from_row_major_slice(&s_adj[0..rows * dim], rows, dim);
                matmul(
                    out.as_mut(),
                    Accum::Replace,
                    a_ref.transpose(),
                    b_ref,
                    1.0,
                    Par::Seq,
                );
            };

            let mut j_mat = Mat::zeros(dim, dim);
            gamma_l_into(0, &mut j_mat);

            let mut gl = Mat::zeros(dim, dim);
            let bandwidth = if let Some(fixed_lag) = lag {
                *fixed_lag as f64
            } else {
                // Automatic Andrews (1991) precision-whitened continuous-window bandwidth.
                let h_inv = h_tot_inv.ok_or_else(|| {
                    "internal error: Andrews bandwidth requires H_tot^{-1}".to_owned()
                })?;
                gamma_l_into(1, &mut gl);
                let mut tr0 = 0.0;
                let mut tr1 = 0.0;
                for b in 0..dim {
                    for a in 0..dim {
                        let hab = h_inv[(a, b)];
                        tr0 += hab * j_mat[(b, a)];
                        tr1 += hab * gl[(b, a)];
                    }
                }
                let rho = if tr0 > 0.0 {
                    (tr1 / tr0).clamp(0.0, 0.90)
                } else {
                    0.0
                };
                let denom = 1.0 - rho * rho;
                let alpha1 = (4.0 * rho * rho) / (denom * denom);
                let n_f = n_obs as f64;
                let bw_ar = 1.1447 * (alpha1 * n_f).cbrt();
                let bw_floor = 4.0 * (n_f / 100.0).powf(2.0 / 9.0);
                let max_bw = (n_obs / 4).max(1) as f64;
                bw_ar.max(bw_floor).clamp(1.0, max_bw)
            };

            let max_l = (bandwidth.ceil() as usize).min(n_obs - 1);
            for l in 1..=max_l {
                let weight = (1.0 - (l as f64) / (bandwidth + 1.0)).max(0.0);
                if weight <= 0.0 {
                    continue;
                }
                gamma_l_into(l, &mut gl);
                for b in 0..dim {
                    for a in 0..dim {
                        j_mat[(a, b)] += weight * (gl[(a, b)] + gl[(b, a)]);
                    }
                }
            }
            for a in 0..dim {
                for b in (a + 1)..dim {
                    let avg = f64::midpoint(j_mat[(a, b)], j_mat[(b, a)]);
                    j_mat[(a, b)] = avg;
                    j_mat[(b, a)] = avg;
                }
            }
            Ok(j_mat)
        }
        SandwichMeatMode::ClusterCr1 { cluster_ids } => {
            if cluster_ids.len() != n_obs {
                return Err("ClusterCr1::cluster_ids length does not match n_obs".to_owned());
            }
            if n_obs <= dim {
                return Err(format!("ClusterCr1 requires n_obs ({n_obs}) > dim ({dim})"));
            }
            let mut unique_ids: Vec<usize> = cluster_ids.clone();
            unique_ids.sort_unstable();
            unique_ids.dedup();
            let n_clusters = unique_ids.len();
            if n_clusters < 2 {
                return Err("ClusterCr1 requires at least 2 distinct clusters".to_owned());
            }
            let mut cluster_sums = vec![0.0_f64; n_clusters * dim];
            for (i, &cid) in cluster_ids.iter().enumerate() {
                let c_idx = unique_ids.binary_search(&cid).unwrap_or(0);
                let g = &eval.scores[i * dim..(i + 1) * dim];
                let dst = &mut cluster_sums[c_idx * dim..(c_idx + 1) * dim];
                for a in 0..dim {
                    dst[a] += g[a];
                }
            }
            let scale = ((n_clusters as f64) / ((n_clusters - 1) as f64))
                * (((n_obs - 1) as f64) / ((n_obs - dim) as f64));
            let mut j_mat = Mat::zeros(dim, dim);
            let c_ref = MatRef::from_row_major_slice(&cluster_sums, n_clusters, dim);
            matmul(
                j_mat.as_mut(),
                Accum::Replace,
                c_ref.transpose(),
                c_ref,
                scale,
                Par::Seq,
            );
            Ok(j_mat)
        }
    }
}

struct PointEvalOutcome {
    ratio: Option<f64>,
    k_hat: Option<f64>,
    ess: f64,
    spd_ok: bool,
    smoothed_log_weights: Vec<f64>,
    hz_diag: numenomics_core::result::ImportanceDiagnostics,
    failure_detail: Option<String>,
}

/// Evaluate MBAR reweighting + sandwich calibration ratio `R(w)` at a single weight `w`.
#[allow(
    clippy::cast_precision_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]
fn evaluate_at_weight<O: PointwiseLogLikOracle>(
    w: f64,
    reference: &GenBayesReferenceData,
    log_mbar_denom: &[f64],
    oracle: &O,
    config: &GenBayesConfig,
) -> Result<PointEvalOutcome, OracleError> {
    let n = reference.total_log_liks.len();
    let d = reference.dim;
    let mut raw_lw = Vec::with_capacity(n);
    for (&ll, &ld) in reference
        .total_log_liks
        .iter()
        .zip(log_mbar_denom.iter())
        .take(n)
    {
        raw_lw.push(w * ll - ld);
    }
    let hz = compute_hz_psis(&raw_lw, TiedWeightsPolicy::Sentinel(-0.5));
    // Treat demonstrably constant/uniform weights (zero variance of finite log-weights)
    // as passing (k_hat = 0.0) rather than failing the PSIS gate.
    let k_hat = match hz.tail_index {
        TailIndexOutcome::Finite(k) => Some(k),
        TailIndexOutcome::TiedWeightsSentinel(_) => Some(0.0),
        TailIndexOutcome::TiedWeightsUndefined => None,
    };
    let ess = hz.ess_is;
    let hz_diag = hz.to_importance_diagnostics();

    let lse = log_sum_exp(&hz.smoothed_log_weights);
    if !lse.is_finite() {
        return Ok(PointEvalOutcome {
            ratio: None,
            k_hat,
            ess,
            spd_ok: false,
            smoothed_log_weights: hz.smoothed_log_weights,
            hz_diag,
            failure_detail: Some("non-finite normalized MBAR weights".to_owned()),
        });
    }

    let mut smoothed_log_weights = Vec::with_capacity(n);
    let mut norm_w = Vec::with_capacity(n);
    for &lw in &hz.smoothed_log_weights {
        let nlw = lw - lse;
        smoothed_log_weights.push(nlw);
        norm_w.push(nlw.exp());
    }

    // Weighted posterior mean and covariance via BLAS-3 weighted Gram X_w^T X_w (`Par::Seq`).
    let mut mu = vec![0.0; d];
    for (m, &wm) in norm_w.iter().enumerate().take(n) {
        let row = &reference.draws[m * d..(m + 1) * d];
        for j in 0..d {
            mu[j] += wm * row[j];
        }
    }
    let mut xw_buf = vec![0.0_f64; n * d];
    for (m, &wm) in norm_w.iter().enumerate().take(n) {
        let sw = wm.max(0.0).sqrt();
        let src = &reference.draws[m * d..(m + 1) * d];
        let dst = &mut xw_buf[m * d..(m + 1) * d];
        for j in 0..d {
            dst[j] = sw * (src[j] - mu[j]);
        }
    }
    let mut sigma_post = Mat::zeros(d, d);
    if n > 0 {
        let xw_ref = MatRef::from_row_major_slice(&xw_buf, n, d);
        matmul(
            sigma_post.as_mut(),
            Accum::Replace,
            xw_ref.transpose(),
            xw_ref,
            1.0,
            Par::Seq,
        );
    }

    let Some((chol_post, log_det_post)) =
        strict_spd_cholesky(&sigma_post, config.min_corr_eig_ratio)
    else {
        return Ok(PointEvalOutcome {
            ratio: None,
            k_hat,
            ess,
            spd_ok: false,
            smoothed_log_weights,
            hz_diag,
            failure_detail: Some("posterior covariance is non-PD or singular".to_owned()),
        });
    };

    let pw = oracle.evaluate_at(&mu)?;
    if pw.total_neg_hessian.len() != d * d || pw.prior_precision.len() != d * d {
        return Err(OracleError::DimensionMismatch {
            expected: d * d,
            actual: pw.total_neg_hessian.len(),
        });
    }

    let mut h_tot = Mat::zeros(d, d);
    for a in 0..d {
        for b in 0..d {
            h_tot[(a, b)] = w * pw.total_neg_hessian[a * d + b] + pw.prior_precision[a * d + b];
        }
    }
    let Some((chol_h, _)) = strict_spd_cholesky(&h_tot, config.min_corr_eig_ratio) else {
        return Ok(PointEvalOutcome {
            ratio: None,
            k_hat,
            ess,
            spd_ok: false,
            smoothed_log_weights,
            hz_diag,
            failure_detail: Some("total curvature H_tot(w) is non-PD or degenerate".to_owned()),
        });
    };

    let needs_h_tot_inv = matches!(config.criterion, CalibrationCriterion::Determinant)
        || matches!(config.meat_mode, SandwichMeatMode::Hc2 { .. })
        || matches!(
            config.meat_mode,
            SandwichMeatMode::BartlettHac { lag } if lag.is_none() || pw.obs_neg_hessians.is_some()
        );
    let h_tot_inv_opt = needs_h_tot_inv.then(|| invert_from_chol(&chol_h));

    let j_mat = match compute_meat_matrix(
        &pw,
        d,
        oracle.n_obs(),
        w,
        h_tot_inv_opt.as_ref(),
        &config.meat_mode,
    ) {
        Ok(m) => m,
        Err(msg) => {
            return Ok(PointEvalOutcome {
                ratio: None,
                k_hat,
                ess,
                spd_ok: false,
                smoothed_log_weights,
                hz_diag,
                failure_detail: Some(msg),
            });
        }
    };

    let w2 = w * w;
    let ratio = match config.criterion {
        CalibrationCriterion::MahalanobisTrace => {
            // Cyclic trace identity:
            //   tr(Sigma^{-1} H^{-1} (w^2 J) H^{-1}) = w^2 * <X, J X>_F
            // where B = L_post^{-1} and X = H^{-1} B^T.
            let mut b_mat = Mat::zeros(d, d);
            for i in 0..d {
                b_mat[(i, i)] = 1.0;
            }
            solve_lower_triangular_in_place(chol_post.as_ref(), b_mat.as_mut(), Par::Seq);

            let mut x_mat = Mat::zeros(d, d);
            if let Some(ref h_inv) = h_tot_inv_opt {
                matmul(
                    x_mat.as_mut(),
                    Accum::Replace,
                    h_inv.as_ref(),
                    b_mat.transpose(),
                    1.0,
                    Par::Seq,
                );
            } else {
                for j in 0..d {
                    for i in 0..d {
                        x_mat[(i, j)] = b_mat[(j, i)];
                    }
                }
                solve_lower_triangular_in_place(chol_h.as_ref(), x_mat.as_mut(), Par::Seq);
                solve_upper_triangular_in_place(chol_h.transpose(), x_mat.as_mut(), Par::Seq);
            }

            let mut jx = Mat::zeros(d, d);
            matmul(
                jx.as_mut(),
                Accum::Replace,
                j_mat.as_ref(),
                x_mat.as_ref(),
                1.0,
                Par::Seq,
            );
            let mut frob = 0.0;
            for col in 0..d {
                for row in 0..d {
                    frob += x_mat[(row, col)] * jx[(row, col)];
                }
            }
            (w2 * frob) / (d as f64)
        }
        CalibrationCriterion::Determinant => {
            let Some(ref h_tot_inv) = h_tot_inv_opt else {
                return Ok(PointEvalOutcome {
                    ratio: None,
                    k_hat,
                    ess,
                    spd_ok: false,
                    smoothed_log_weights,
                    hz_diag,
                    failure_detail: Some("missing H_tot^{-1} for Determinant criterion".to_owned()),
                });
            };
            // Sandwich covariance Sigma_sand(w) = H_tot^{-1} (w^2 J) H_tot^{-1} via BLAS-3 GEMM.
            let mut tmp = Mat::zeros(d, d);
            matmul(
                tmp.as_mut(),
                Accum::Replace,
                h_tot_inv.as_ref(),
                j_mat.as_ref(),
                w2,
                Par::Seq,
            );
            let mut sigma_sand = Mat::zeros(d, d);
            matmul(
                sigma_sand.as_mut(),
                Accum::Replace,
                tmp.as_ref(),
                h_tot_inv.as_ref(),
                1.0,
                Par::Seq,
            );
            let Some((_, log_det_sand)) =
                strict_spd_cholesky(&sigma_sand, config.min_corr_eig_ratio)
            else {
                return Ok(PointEvalOutcome {
                    ratio: None,
                    k_hat,
                    ess,
                    spd_ok: false,
                    smoothed_log_weights,
                    hz_diag,
                    failure_detail: Some(
                        "sandwich covariance is non-PD for Determinant criterion".to_owned(),
                    ),
                });
            };
            ((log_det_sand - log_det_post) / (d as f64)).exp()
        }
    };

    if !ratio.is_finite() || ratio <= 0.0 {
        return Ok(PointEvalOutcome {
            ratio: None,
            k_hat,
            ess,
            spd_ok: false,
            smoothed_log_weights,
            hz_diag,
            failure_detail: Some(format!(
                "non-positive or non-finite calibration ratio {ratio}"
            )),
        });
    }

    Ok(PointEvalOutcome {
        ratio: Some(ratio),
        k_hat,
        ess,
        spd_ok: true,
        smoothed_log_weights,
        hz_diag,
        failure_detail: None,
    })
}

/// Brent's root finder for `f(x) = 0` on bracket `[a, b]` with `f(a) * f(b) <= 0`.
#[allow(clippy::many_single_char_names)]
fn brent_root<F>(
    mut a: f64,
    mut b: f64,
    mut fa: f64,
    mut fb: f64,
    tol: f64,
    mut f: F,
) -> Option<f64>
where
    F: FnMut(f64) -> Option<f64>,
{
    if fa.abs() < tol {
        return Some(a);
    }
    if fb.abs() < tol {
        return Some(b);
    }
    if fa * fb > 0.0 {
        return None;
    }

    let mut c = a;
    let mut fc = fa;
    let mut d = b - a;
    let mut e = d;

    for _ in 0..100 {
        if fb * fc > 0.0 {
            c = a;
            fc = fa;
            d = b - a;
            e = d;
        }
        if fc.abs() < fb.abs() {
            a = b;
            b = c;
            c = a;
            fa = fb;
            fb = fc;
            fc = fa;
        }
        let tol1 = 2.0 * f64::EPSILON * b.abs() + 0.5 * tol;
        let xm = 0.5 * (c - b);
        if xm.abs() <= tol1 || fb.abs() < 1e-12 {
            return Some(b);
        }
        if e.abs() >= tol1 && fa.abs() > fb.abs() {
            let s = fb / fa;
            let (p, q) = if (a - c).abs() < f64::EPSILON {
                (2.0 * xm * s, 1.0 - s)
            } else {
                let q1 = fa / fc;
                let r = fb / fc;
                (
                    s * (2.0 * xm * q1 * (q1 - r) - (b - a) * (r - 1.0)),
                    (q1 - 1.0) * (r - 1.0) * (s - 1.0),
                )
            };
            let (p, q) = if p > 0.0 { (p, -q) } else { (-p, q) };
            let min1 = 3.0 * xm * q - (tol1 * q).abs();
            let min2 = (e * q).abs();
            if 2.0 * p < min1.min(min2) {
                e = d;
                d = p / q;
            } else {
                d = xm;
                e = d;
            }
        } else {
            d = xm;
            e = d;
        }
        a = b;
        fa = fb;
        b += if d.abs() > tol1 {
            d
        } else if xm >= 0.0 {
            tol1
        } else {
            -tol1
        };
        fb = f(b)?;
    }
    Some(b)
}

/// Execute Paper 13 single-pass MBAR Path-Sandwich Generalized Bayes calibration.
///
/// Always returns an explicit `ResultPayload::AuditVerdict` (`passed: true` on
/// `CalibratedInterior`, `passed: false` with refusal reasons on any failure/degeneracy).
///
/// # Errors
/// Returns [`OracleError`] only on structural input mismatches or fatal oracle failures.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub fn run_genbayes<O: PointwiseLogLikOracle>(
    reference: &GenBayesReferenceData,
    oracle: &O,
    config: &GenBayesConfig,
) -> Result<GenBayesRunOutput, OracleError> {
    let d = reference.dim;
    let n = reference.total_log_liks.len();
    if d == 0 || oracle.dim() != d {
        return Err(OracleError::DimensionMismatch {
            expected: oracle.dim(),
            actual: d,
        });
    }
    if reference.draws.len() != n * d {
        return Err(OracleError::DimensionMismatch {
            expected: n * d,
            actual: reference.draws.len(),
        });
    }
    let total_counts: usize = reference.anchor_counts.iter().sum();
    if total_counts != n {
        return Err(OracleError::DimensionMismatch {
            expected: n,
            actual: total_counts,
        });
    }
    if !config.w_min.is_finite()
        || !config.w_max.is_finite()
        || config.w_min <= 0.0
        || config.w_max <= config.w_min
        || config.n_grid < 2
    {
        return Err(OracleError::DomainError {
            message: format!(
                "invalid GenBayes grid [{}, {}] with n_grid={}",
                config.w_min, config.w_max, config.n_grid
            ),
        });
    }
    if !config.psis_k_threshold.is_finite()
        || config.psis_k_threshold <= 0.0
        || !config.root_tol.is_finite()
        || config.root_tol <= 0.0
        || !config.equation_residual_tol.is_finite()
        || config.equation_residual_tol < 0.0
        || !config.min_corr_eig_ratio.is_finite()
        || config.min_corr_eig_ratio < 0.0
    {
        return Err(OracleError::DomainError {
            message: "GenBayesConfig numeric thresholds must be finite and valid (no NaN)"
                .to_owned(),
        });
    }
    if let SandwichMeatMode::Hc2 { leverage_cap } = config.meat_mode
        && (!leverage_cap.is_finite() || !(0.0..1.0).contains(&leverage_cap))
    {
        return Err(OracleError::DomainError {
            message: format!(
                "GenBayesConfig HC2 leverage_cap must be finite and in [0, 1), got {leverage_cap}"
            ),
        });
    }

    let make_audit_output = |status: GenBayesStatus,
                             passed: bool,
                             summary: String,
                             refusal_reasons: Vec<String>,
                             checks_run: usize,
                             checks_failed: usize,
                             w_hat: Option<f64>,
                             calibration_ratio: Option<f64>,
                             equation_residual: Option<f64>,
                             mbar_residual: f64,
                             path: Vec<GenBayesGridPoint>,
                             calibrated_particles: Option<InferenceResult>|
     -> Result<GenBayesRunOutput, OracleError> {
        let provenance = RunProvenance {
            method_name: "GenBayes-MBAR-PathSandwich".to_owned(),
            oracle_name: format!("PointwiseOracle(dim={d},n_obs={})", oracle.n_obs()),
            device_profile: config.device.profile,
            execution_precision: ExecutionPrecision::Fp64,
            rng_spec: RNG_SPEC_ID.to_owned(),
            root_seed: 0,
            gil_bound: false,
            notes: vec![
                format!("status={status:?}"),
                format!("mbar_residual={mbar_residual:.3e}"),
            ],
        };
        let audit_result = InferenceResult::new(
            provenance,
            GuaranteeLevel::Empirical,
            ResultPayload::AuditVerdict {
                data: AuditVerdictArchive {
                    passed,
                    summary,
                    refusal_reasons,
                },
                diagnostics: AuditDiagnostics {
                    checks_run,
                    checks_failed,
                },
            },
        )
        .map_err(|e| OracleError::BackendFailure {
            message: e.to_string(),
        })?;
        Ok(GenBayesRunOutput {
            audit_result,
            calibrated_particles,
            status,
            w_hat,
            calibration_ratio,
            equation_residual,
            mbar_residual,
            path,
        })
    };

    // 1. Solve MBAR relative free energies across anchors.
    let Some((f_hat, mbar_residual)) = solve_mbar_free_energies(
        &reference.anchor_weights,
        &reference.anchor_counts,
        &reference.total_log_liks,
    ) else {
        return make_audit_output(
            GenBayesStatus::MbarFailed,
            false,
            "MBAR free-energy solve failed on non-finite or malformed anchor inputs".to_owned(),
            vec!["mbar_failed: non-finite or malformed anchor inputs".to_owned()],
            1,
            1,
            None,
            None,
            None,
            f64::INFINITY,
            Vec::new(),
            None,
        );
    };
    if mbar_residual >= 1e-10 {
        return make_audit_output(
            GenBayesStatus::MbarFailed,
            false,
            format!("MBAR self-consistency residual {mbar_residual:.3e} exceeded tolerance"),
            vec![format!("mbar_failed: residual={mbar_residual:.3e}")],
            1,
            1,
            None,
            None,
            None,
            mbar_residual,
            Vec::new(),
            None,
        );
    }
    if let Err(ident_err) = verify_mbar_identifiability(
        &reference.anchor_weights,
        &reference.anchor_counts,
        &reference.total_log_liks,
        &f_hat,
    ) {
        return make_audit_output(
            GenBayesStatus::MbarFailed,
            false,
            format!("MBAR identifiability check failed: {ident_err}"),
            vec![format!("mbar_failed: {ident_err}")],
            1,
            1,
            None,
            None,
            None,
            mbar_residual,
            Vec::new(),
            None,
        );
    }

    // Precompute MBAR log-denominator D_m = log sum_k S_k exp(w_k * total_ll_m + f_k).
    let m_anchors = reference.anchor_weights.len();
    let log_counts: Vec<f64> = reference
        .anchor_counts
        .iter()
        .map(|&c| (c as f64).ln())
        .collect();
    let mut log_mbar_denom = Vec::with_capacity(n);
    let mut terms = vec![0.0; m_anchors];
    for &ll in &reference.total_log_liks {
        for k in 0..m_anchors {
            terms[k] = log_counts[k] + reference.anchor_weights[k] * ll + f_hat[k];
        }
        log_mbar_denom.push(log_sum_exp(&terms));
    }

    // 2. Evaluate log-spaced interior temperature grid [w_min, w_max].
    let log_w_min = config.w_min.ln();
    let log_w_max = config.w_max.ln();
    let mut path = Vec::with_capacity(config.n_grid);
    let mut first_spd_error: Option<String> = None;

    for g in 0..config.n_grid {
        let frac = (g as f64) / ((config.n_grid - 1) as f64);
        let w = (log_w_min + frac * (log_w_max - log_w_min)).exp();
        let eval = evaluate_at_weight(w, reference, &log_mbar_denom, oracle, config)?;
        if !eval.spd_ok && first_spd_error.is_none() {
            first_spd_error = eval.failure_detail;
        }
        path.push(GenBayesGridPoint {
            w,
            ratio: eval.ratio,
            k_hat: eval.k_hat,
            ess: eval.ess,
            spd_ok: eval.spd_ok,
        });
    }

    // If every grid point had singular/non-PD covariance or curvature, refuse explicitly!
    let valid_points: Vec<&GenBayesGridPoint> = path
        .iter()
        .filter(|pt| pt.spd_ok && pt.ratio.is_some())
        .collect();
    if valid_points.is_empty() {
        let detail = first_spd_error.unwrap_or_else(|| {
            "non-PD or singular covariance/curvature on all grid points".to_owned()
        });
        return make_audit_output(
            GenBayesStatus::SingularCovariance,
            false,
            format!("Refused calibration: {detail}"),
            vec![format!("singular_covariance: {detail}")],
            2,
            1,
            None,
            None,
            None,
            mbar_residual,
            path,
            None,
        );
    }

    // 3. Scan adjacent grid intervals for sign change of R(w) - 1, preferring reliable PSIS brackets.
    let mut chosen_bracket: Option<(f64, f64, f64, f64, bool)> = None;
    for pair in path.windows(2) {
        let (p0, p1) = (pair[0], pair[1]);
        let (Some(r0), Some(r1)) = (p0.ratio, p1.ratio) else {
            continue;
        };
        let f0 = r0 - 1.0;
        let f1 = r1 - 1.0;
        if f0 * f1 <= 0.0 {
            let reliable = p0.k_hat.is_some_and(|k| k < config.psis_k_threshold)
                && p1.k_hat.is_some_and(|k| k < config.psis_k_threshold);
            let replace = match chosen_bracket {
                None => true,
                Some((_, _, _, _, prev_rel)) => reliable || !prev_rel,
            };
            if replace {
                chosen_bracket = Some((p0.w, p1.w, f0, f1, reliable));
            }
        }
    }

    let Some((wa, wb, fa, fb, _)) = chosen_bracket else {
        // Constant sign across [w_min, w_max] -> explicit boundary refusal.
        let first_r = valid_points[0].ratio.unwrap_or(1.0);
        let (status, boundary_w, boundary_r) = if first_r > 1.0 {
            (GenBayesStatus::BoundaryLow, valid_points[0].w, first_r)
        } else {
            let last = valid_points[valid_points.len() - 1];
            (
                GenBayesStatus::BoundaryHigh,
                last.w,
                last.ratio.unwrap_or(1.0),
            )
        };
        let residual = (boundary_r - 1.0).abs();
        return make_audit_output(
            status,
            false,
            format!(
                "Calibration root not bracketed in [{}, {}]; clamped at w={boundary_w:.4} with R={boundary_r:.4}",
                config.w_min, config.w_max
            ),
            vec![format!(
                "{status:?}: no sign change in R(w) - 1 on [{}, {}]",
                config.w_min, config.w_max
            )],
            3,
            1,
            Some(boundary_w),
            Some(boundary_r),
            Some(residual),
            mbar_residual,
            path,
            None,
        );
    };

    // 4. Refine interior root via Brent's method.
    let w_star = brent_root(wa, wb, fa, fb, config.root_tol, |w| {
        evaluate_at_weight(w, reference, &log_mbar_denom, oracle, config)
            .ok()
            .and_then(|ev| ev.ratio.map(|r| r - 1.0))
    });

    let Some(w_hat) = w_star else {
        return make_audit_output(
            GenBayesStatus::UnconvergedRoot,
            false,
            "Brent root finding failed inside bracket".to_owned(),
            vec!["unconverged_root: Brent solver failed".to_owned()],
            3,
            1,
            None,
            None,
            None,
            mbar_residual,
            path,
            None,
        );
    };

    // 5. Final audit at w_hat.
    let final_eval = evaluate_at_weight(w_hat, reference, &log_mbar_denom, oracle, config)?;
    if !final_eval.spd_ok || final_eval.ratio.is_none() {
        let detail = final_eval
            .failure_detail
            .unwrap_or_else(|| "singular covariance at root".to_owned());
        return make_audit_output(
            GenBayesStatus::SingularCovariance,
            false,
            format!("Refused at w_hat={w_hat:.6}: {detail}"),
            vec![format!("singular_covariance: {detail}")],
            4,
            1,
            Some(w_hat),
            final_eval.ratio,
            None,
            mbar_residual,
            path,
            None,
        );
    }

    let r_hat = final_eval.ratio.unwrap_or(f64::NAN);
    let eq_res = (r_hat - 1.0).abs();
    let mut refusal_reasons = Vec::new();
    let mut status = GenBayesStatus::CalibratedInterior;

    // Enforce strict interiority: roots at or within root_tol of either search endpoint
    // must NOT be labeled `CalibratedInterior`.
    if w_hat <= config.w_min + config.root_tol {
        status = GenBayesStatus::BoundaryLow;
        refusal_reasons.push(format!(
            "boundary_low: w_hat={w_hat:.6} is at lower search boundary w_min={}",
            config.w_min
        ));
    } else if w_hat >= config.w_max - config.root_tol {
        status = GenBayesStatus::BoundaryHigh;
        refusal_reasons.push(format!(
            "boundary_high: w_hat={w_hat:.6} is at upper search boundary w_max={}",
            config.w_max
        ));
    }

    if !eq_res.is_finite() || eq_res > config.equation_residual_tol {
        status = GenBayesStatus::UnconvergedRoot;
        refusal_reasons.push(format!(
            "unconverged_root: |R(w_hat) - 1| = {eq_res:.3e} > {:.3e}",
            config.equation_residual_tol
        ));
    }
    if final_eval
        .k_hat
        .is_none_or(|k| k >= config.psis_k_threshold)
    {
        status = GenBayesStatus::PsisFailed;
        refusal_reasons.push(format!(
            "psis_failed: k_hat = {:?} >= {:.2}",
            final_eval.k_hat, config.psis_k_threshold
        ));
    }

    if !refusal_reasons.is_empty() {
        let n_fail = refusal_reasons.len();
        return make_audit_output(
            status,
            false,
            format!("Calibration refused at w_hat={w_hat:.6} ({status:?})"),
            refusal_reasons,
            4,
            n_fail,
            Some(w_hat),
            Some(r_hat),
            Some(eq_res),
            mbar_residual,
            path,
            None,
        );
    }

    // All audits passed! Build calibrated WeightedParticles result.
    let part_prov = RunProvenance {
        method_name: "GenBayes-MBAR-PathSandwich".to_owned(),
        oracle_name: format!("PointwiseOracle(dim={d},n_obs={})", oracle.n_obs()),
        device_profile: config.device.profile,
        execution_precision: ExecutionPrecision::Fp64,
        rng_spec: RNG_SPEC_ID.to_owned(),
        root_seed: 0,
        gil_bound: false,
        notes: vec![
            format!("w_hat={w_hat:.6}"),
            format!("R_hat={r_hat:.6}"),
            format!("meat_mode={:?}", config.meat_mode),
        ],
    };
    let calibrated_particles = InferenceResult::new(
        part_prov,
        GuaranteeLevel::Empirical,
        ResultPayload::WeightedParticles {
            data: WeightedParticlesArchive {
                n_particles: n,
                n_params: d,
                particles: Arc::from(reference.draws.clone()),
                log_weights: Arc::from(final_eval.smoothed_log_weights),
                log_evidence_est: None,
            },
            diagnostics: final_eval.hz_diag,
        },
    )
    .map_err(|e| OracleError::BackendFailure {
        message: e.to_string(),
    })?;

    make_audit_output(
        GenBayesStatus::CalibratedInterior,
        true,
        format!(
            "Calibrated interior learning rate w_hat={w_hat:.6} (R={r_hat:.6}, |R-1|={eq_res:.2e})"
        ),
        Vec::new(),
        4,
        0,
        Some(w_hat),
        Some(r_hat),
        Some(eq_res),
        mbar_residual,
        path,
        Some(calibrated_particles),
    )
}

#[cfg(test)]
mod win20_unit_parity {
    use super::*;
    use numenomics_core::rng::{PhaseDomain, Substream};

    fn scalar_hc0(scores: &[f64], n_obs: usize, dim: usize) -> Mat<f64> {
        let mut j = Mat::zeros(dim, dim);
        for i in 0..n_obs {
            let g = &scores[i * dim..(i + 1) * dim];
            for a in 0..dim {
                for b in 0..dim {
                    j[(a, b)] += g[a] * g[b];
                }
            }
        }
        j
    }

    fn scalar_hc2(
        scores: &[f64],
        obs_h: &[f64],
        n_obs: usize,
        dim: usize,
        w: f64,
        h_inv: &Mat<f64>,
        cap: f64,
    ) -> Mat<f64> {
        let mut j = Mat::zeros(dim, dim);
        for i in 0..n_obs {
            let g = &scores[i * dim..(i + 1) * dim];
            let base = i * dim * dim;
            let mut tr = 0.0;
            for a in 0..dim {
                for b in 0..dim {
                    tr += h_inv[(a, b)] * obs_h[base + b * dim + a];
                }
            }
            let weight = 1.0 / (1.0 - (w * tr).clamp(0.0, cap));
            for a in 0..dim {
                for b in 0..dim {
                    j[(a, b)] += weight * g[a] * g[b];
                }
            }
        }
        j
    }

    fn max_mat_diff(a: &Mat<f64>, b: &Mat<f64>) -> f64 {
        assert_eq!(a.nrows(), b.nrows());
        assert_eq!(a.ncols(), b.ncols());
        let mut m = 0.0_f64;
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                m = m.max((a[(i, j)] - b[(i, j)]).abs());
            }
        }
        m
    }

    #[test]
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn genbayes_meat_cyclic_trace_and_mbar_scalar_parity() {
        faer::set_global_parallelism(faer::Par::Seq);
        let d = 12usize;
        let n_obs = 40usize;
        let mut rng = Substream::new(1301, PhaseDomain::Pilot, 1, 0);
        let mut scores = vec![0.0; n_obs * d];
        rng.fill_normal_f64(&mut scores);
        let mut obs_h = vec![0.0; n_obs * d * d];
        let mut total_h = vec![0.0; d * d];
        let mut prior_p = vec![0.0; d * d];
        for i in 0..n_obs {
            let base = i * d * d;
            for a in 0..d {
                let diag = 1.5 + 0.03 * ((i + a) % 5) as f64;
                obs_h[base + a * d + a] = diag;
                total_h[a * d + a] += diag;
                if a + 1 < d {
                    obs_h[base + a * d + a + 1] = 0.1;
                    obs_h[base + (a + 1) * d + a] = 0.1;
                    total_h[a * d + a + 1] += 0.1;
                    total_h[(a + 1) * d + a] += 0.1;
                }
            }
        }
        for a in 0..d {
            prior_p[a * d + a] = 2.0;
        }
        let pw = PointwiseEval {
            log_liks: vec![-1.0; n_obs],
            scores: scores.clone(),
            obs_neg_hessians: Some(obs_h.clone()),
            total_neg_hessian: total_h.clone(),
            prior_precision: prior_p.clone(),
        };
        let w = 0.75;
        let mut h_tot = Mat::zeros(d, d);
        for a in 0..d {
            for b in 0..d {
                h_tot[(a, b)] = w * total_h[a * d + b] + prior_p[a * d + b];
            }
        }
        let (chol_h, _) = strict_spd_cholesky(&h_tot, 1e-12).unwrap();
        let h_inv = invert_from_chol(&chol_h);

        // Verify H * H_inv == I.
        let mut prod = Mat::zeros(d, d);
        matmul(
            prod.as_mut(),
            Accum::Replace,
            h_tot.as_ref(),
            h_inv.as_ref(),
            1.0,
            Par::Seq,
        );
        for a in 0..d {
            for b in 0..d {
                let target = if a == b { 1.0 } else { 0.0 };
                assert!((prod[(a, b)] - target).abs() < 1e-12);
            }
        }

        // HC0 & HC2 parity against scalar reference.
        let j_hc0 = compute_meat_matrix(&pw, d, n_obs, w, None, &SandwichMeatMode::Hc0).unwrap();
        assert!(max_mat_diff(&j_hc0, &scalar_hc0(&scores, n_obs, d)) < 1e-12);

        let j_hc2 = compute_meat_matrix(
            &pw,
            d,
            n_obs,
            w,
            Some(&h_inv),
            &SandwichMeatMode::Hc2 { leverage_cap: 0.75 },
        )
        .unwrap();
        assert!(
            max_mat_diff(
                &j_hc2,
                &scalar_hc2(&scores, &obs_h, n_obs, d, w, &h_inv, 0.75)
            ) < 1e-12
        );

        // Cyclic trace parity against explicit Sigma_post^{-1} Sigma_sand.
        let mut sigma_post = Mat::zeros(d, d);
        for a in 0..d {
            sigma_post[(a, a)] = 0.5 + 0.05 * a as f64;
            if a + 1 < d {
                sigma_post[(a, a + 1)] = 0.05;
                sigma_post[(a + 1, a)] = 0.05;
            }
        }
        let (chol_p, _) = strict_spd_cholesky(&sigma_post, 1e-12).unwrap();
        let sigma_inv = invert_from_chol(&chol_p);
        let mut tmp = Mat::zeros(d, d);
        let mut sand = Mat::zeros(d, d);
        matmul(
            tmp.as_mut(),
            Accum::Replace,
            h_inv.as_ref(),
            j_hc0.as_ref(),
            w * w,
            Par::Seq,
        );
        matmul(
            sand.as_mut(),
            Accum::Replace,
            tmp.as_ref(),
            h_inv.as_ref(),
            1.0,
            Par::Seq,
        );
        let mut tr_ref = 0.0;
        for a in 0..d {
            for b in 0..d {
                tr_ref += sigma_inv[(a, b)] * sand[(b, a)];
            }
        }
        let mut b_mat = Mat::zeros(d, d);
        for i in 0..d {
            b_mat[(i, i)] = 1.0;
        }
        solve_lower_triangular_in_place(chol_p.as_ref(), b_mat.as_mut(), Par::Seq);
        let mut x_mat = Mat::zeros(d, d);
        for j in 0..d {
            for i in 0..d {
                x_mat[(i, j)] = b_mat[(j, i)];
            }
        }
        solve_lower_triangular_in_place(chol_h.as_ref(), x_mat.as_mut(), Par::Seq);
        solve_upper_triangular_in_place(chol_h.transpose(), x_mat.as_mut(), Par::Seq);
        let mut jx = Mat::zeros(d, d);
        matmul(
            jx.as_mut(),
            Accum::Replace,
            j_hc0.as_ref(),
            x_mat.as_ref(),
            1.0,
            Par::Seq,
        );
        let mut frob = 0.0;
        for c in 0..d {
            for r in 0..d {
                frob += x_mat[(r, c)] * jx[(r, c)];
            }
        }
        let tr_cyc = w * w * frob;
        assert!((tr_cyc - tr_ref).abs() <= 1e-12 * tr_ref.abs().max(1.0));

        // MBAR with extreme log-lik offsets (+1e4 shift invariance).
        let anchor_weights = vec![0.5, 1.0, 1.5];
        let anchor_counts = vec![40, 40, 40];
        let mut lls = Vec::with_capacity(120);
        for &wk in &anchor_weights {
            for _ in 0..40 {
                let z = rng.normal_f64();
                lls.push(-0.5 * z * z / wk);
            }
        }
        let (f1, r1) = solve_mbar_free_energies(&anchor_weights, &anchor_counts, &lls).unwrap();
        assert!(r1 < 1e-10);
        verify_mbar_identifiability(&anchor_weights, &anchor_counts, &lls, &f1).unwrap();

        let lls_shifted: Vec<f64> = lls.iter().map(|&v| v + 1e4).collect();
        let (f2, r2) =
            solve_mbar_free_energies(&anchor_weights, &anchor_counts, &lls_shifted).unwrap();
        assert!(r2 < 1e-10);
        for k in 0..anchor_weights.len() {
            let expected = f1[k] - (anchor_weights[k] - anchor_weights[0]) * 1e4;
            assert!((f2[k] - expected).abs() < 1e-8);
        }
    }
}
