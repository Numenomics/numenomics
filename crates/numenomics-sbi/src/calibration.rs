//! Dataset-local `LC2ST` calibration testing and finite-sample Split-Conformal credible set
//! calibration (`numenomics-sbi::calibration`).

#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop,
    clippy::cast_precision_loss
)]

use core::f64::consts::TAU;

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor::{
    LltRegularization, cholesky_in_place, cholesky_in_place_scratch,
};
use faer::linalg::cholesky::llt::solve::solve_in_place;
use faer::linalg::matmul::matmul;
use faer::linalg::matmul::triangular::{BlockStructure, matmul as triangular_matmul};
use faer::{Accum, Mat, MatRef, Par, Spec};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::special::sigmoid;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::SbiError;

/// Summary calibration report attached to every [`crate::adapter::SbiAmortizedResult`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CalibrationReport {
    /// Local `LC2ST` discrepancy statistic evaluated strictly at `y_obs`.
    pub lc2st_stat: f64,
    /// Exact permutation $p$-value of `LC2ST` at `y_obs`.
    pub lc2st_p_value: f64,
    /// Significance threshold used to decide `lc2st_passed`.
    pub lc2st_alpha: f64,
    /// `true` iff `lc2st_p_value >= lc2st_alpha`.
    pub lc2st_passed: bool,
    /// Split-conformal nonconformity threshold `q_{1 - alpha}`.
    pub conformal_threshold: f64,
    /// Nominal miscoverage level `alpha` in `(0, 1)`.
    pub conformal_alpha: f64,
    /// Number of exchangeable held-out calibration pairs `n`.
    pub n_calibration: usize,
    /// Mean proper log score `E[log q(theta | y)]` on the held-out calibration set (`None` if unavailable).
    pub proper_log_score: Option<f64>,
    /// Sharpness metric (e.g. empirical volume / acceptance fraction under reference measure; smaller is sharper).
    pub sharpness_volume: Option<f64>,
}

// ============================================================================
// Amortized Local Classifier Two-Sample Test (LC2ST)
// ============================================================================

/// Configuration for [`Lc2stTest`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Lc2stConfig {
    /// Number of nonlinear Random Fourier Features (RFF) in the classifier basis.
    pub n_rff: usize,
    /// RBF kernel bandwidth multiplier for RFF (in standardized `(y, theta)` coordinates).
    pub rff_bandwidth: f64,
    /// L2 ridge regularization penalty on classifier weights.
    pub l2_reg: f64,
    /// Maximum Newton-IRLS iterations per classifier fit.
    pub max_newton_iters: usize,
    /// Number of conditional pair-swap permutations for exact $p$-value calibration.
    pub n_permutations: usize,
    /// Significance level `alpha` (default `0.05`).
    pub alpha: f64,
    /// Deterministic Philox root seed.
    pub seed: u64,
}

impl Default for Lc2stConfig {
    fn default() -> Self {
        Self {
            n_rff: 32,
            rff_bandwidth: 1.0,
            l2_reg: 1e-2,
            max_newton_iters: 12,
            n_permutations: 100,
            alpha: 0.05,
            seed: 2026,
        }
    }
}

/// Output of evaluating [`Lc2stTest`] strictly locally at `y_obs`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Lc2stResult {
    /// Local discrepancy statistic `T(y_obs) = mean_m (p_hat(1 | y_obs, theta_m) - 0.5)^2`.
    pub statistic: f64,
    /// Exact permutation $p$-value `(1 + #{T_null >= T_obs}) / (1 + n_permutations)`.
    pub p_value: f64,
    /// Mean of null permutation statistics.
    pub null_mean: f64,
    /// 95th percentile of null permutation statistics.
    pub null_q95: f64,
    /// `true` iff `p_value >= alpha` (no statistically significant local miscalibration detected).
    pub passed: bool,
}

/// Amortized Local Classifier Two-Sample Test (`LC2ST`, Linhart et al. 2023).
///
/// Fits a nonlinear Random-Fourier-Feature + quadratic-basis L2-regularized logistic classifier
/// distinguishing joint pairs `(y_i, theta_true_i)` (class 1) from amortized posterior pairs
/// `(y_i, theta_post_i)` (class 0), then evaluates calibrated local discrepancy and exact
/// pair-swap permutation $p$-values strictly at `y_obs`.
#[derive(Clone, Debug)]
pub struct Lc2stTest {
    config: Lc2stConfig,
    d_y: usize,
    d_theta: usize,
    mean_x: Vec<f64>,
    sd_x: Vec<f64>,
    /// RFF projection matrix `[n_rff, d_y + d_theta]`.
    rff_w: Vec<f64>,
    /// RFF phase offsets `[n_rff]`.
    rff_b: Vec<f64>,
    /// Fitted classifier weight vector `[feature_dim]`.
    weights: Vec<f64>,
    /// Number of calibration pairs `n`.
    n_cal: usize,
    /// Contiguous `[2 * n_cal, feature_dim]` feature matrix (`0..n_cal` true, `n_cal..2*n_cal` post).
    phi_all: Mat<f64>,
}

impl Lc2stTest {
    /// Fit the amortized `LC2ST` classifier on `n` paired calibration triples
    /// `(y[i], theta_true[i], theta_post[i])`.
    ///
    /// # Errors
    /// Returns [`SbiError`] if slices have mismatched lengths, too few samples, or non-finite values.
    pub fn fit(
        ys: &[Vec<f64>],
        thetas_true: &[Vec<f64>],
        thetas_post: &[Vec<f64>],
        config: Lc2stConfig,
    ) -> Result<Self, SbiError> {
        let n = ys.len();
        if n < 16 || thetas_true.len() != n || thetas_post.len() != n {
            return Err(SbiError::InsufficientData {
                detail: format!(
                    "LC2ST requires >= 16 matched (y, theta_true, theta_post) triples, got ({n}, {}, {})",
                    thetas_true.len(),
                    thetas_post.len()
                ),
            });
        }
        let d_y = ys[0].len();
        let d_theta = thetas_true[0].len();
        if d_y == 0 || d_theta == 0 {
            return Err(SbiError::InvalidConfig {
                detail: "y and theta dimensions must be positive".to_owned(),
            });
        }
        for i in 0..n {
            if ys[i].len() != d_y
                || thetas_true[i].len() != d_theta
                || thetas_post[i].len() != d_theta
            {
                return Err(SbiError::DimensionMismatch {
                    expected: d_y + d_theta,
                    actual: ys[i].len() + thetas_true[i].len(),
                });
            }
        }
        if config.n_rff == 0 || !config.rff_bandwidth.is_finite() || config.rff_bandwidth <= 0.0 {
            return Err(SbiError::InvalidConfig {
                detail: "LC2ST n_rff must be > 0 and rff_bandwidth must be finite > 0".to_owned(),
            });
        }

        let d_in = d_y + d_theta;
        // Standardize across all 2n concatenated (y, theta) inputs.
        let mut mean_x = vec![0.0; d_in];
        let total = (2 * n) as f64;
        for i in 0..n {
            for j in 0..d_y {
                mean_x[j] += 2.0 * ys[i][j];
            }
            for j in 0..d_theta {
                mean_x[d_y + j] += thetas_true[i][j] + thetas_post[i][j];
            }
        }
        for m in &mut mean_x {
            *m /= total;
        }
        let mut sd_x = vec![0.0; d_in];
        for i in 0..n {
            for j in 0..d_y {
                let d = ys[i][j] - mean_x[j];
                sd_x[j] += 2.0 * d * d;
            }
            for j in 0..d_theta {
                let dt = thetas_true[i][j] - mean_x[d_y + j];
                let dp = thetas_post[i][j] - mean_x[d_y + j];
                sd_x[d_y + j] += dt * dt + dp * dp;
            }
        }
        for s in &mut sd_x {
            *s = (*s / total).sqrt().max(1e-6);
        }

        // Sample deterministic RFF weights.
        let mut rng = Substream::new(config.seed, PhaseDomain::Pilot, 0, 0);
        let inv_bw = 1.0 / (config.rff_bandwidth * (d_in as f64).sqrt());
        let mut rff_w = Vec::with_capacity(config.n_rff * d_in);
        for _ in 0..(config.n_rff * d_in) {
            rff_w.push(rng.normal_f64() * inv_bw);
        }
        let mut rff_b = Vec::with_capacity(config.n_rff);
        for _ in 0..config.n_rff {
            rff_b.push(rng.uniform_f64() * TAU);
        }

        let mut test = Self {
            config,
            d_y,
            d_theta,
            mean_x,
            sd_x,
            rff_w,
            rff_b,
            weights: Vec::new(),
            n_cal: n,
            phi_all: Mat::zeros(0, 0),
        };
        let p = test.feature_dim();
        let mut phi_all = Mat::<f64>::zeros(2 * n, p);
        for i in 0..n {
            let row_t = test.featurize(&ys[i], &thetas_true[i]);
            let row_p = test.featurize(&ys[i], &thetas_post[i]);
            for c in 0..p {
                phi_all[(i, c)] = row_t[c];
                phi_all[(n + i, c)] = row_p[c];
            }
        }
        test.phi_all = phi_all;

        // Fit observed classifier: phi_true -> 1, phi_post -> 0.
        let all_signs = vec![true; n];
        test.weights = test.fit_logistic_irls(&all_signs)?;
        Ok(test)
    }

    fn feature_dim(&self) -> usize {
        // Intercept + linear (d_in) + diagonal quadratic (d_theta) + RFF (n_rff)
        1 + (self.d_y + self.d_theta) + self.d_theta + self.config.n_rff
    }

    fn featurize(&self, y: &[f64], theta: &[f64]) -> Vec<f64> {
        let d_in = self.d_y + self.d_theta;
        let mut z = Vec::with_capacity(d_in);
        for j in 0..self.d_y {
            z.push((y[j] - self.mean_x[j]) / self.sd_x[j]);
        }
        for j in 0..self.d_theta {
            z.push((theta[j] - self.mean_x[self.d_y + j]) / self.sd_x[self.d_y + j]);
        }

        let mut phi = Vec::with_capacity(self.feature_dim());
        phi.push(1.0);
        phi.extend_from_slice(&z);
        for j in 0..self.d_theta {
            let zt = z[self.d_y + j];
            phi.push(zt * zt);
        }
        let rff_scale = (2.0 / (self.config.n_rff as f64)).sqrt();
        for r in 0..self.config.n_rff {
            let row = &self.rff_w[r * d_in..(r + 1) * d_in];
            let mut dot = self.rff_b[r];
            for j in 0..d_in {
                dot += row[j] * z[j];
            }
            phi.push(rff_scale * dot.cos());
        }
        phi
    }

    /// Build the shared iteration-0 IRLS Cholesky factor `L_0` of
    /// `H_0 = (0.25 / (2n)) Phi^T Phi + diag(reg)` and the paired difference matrix
    /// `Phi_diff = Phi[0..n] - Phi[n..2n]` ONCE for reuse across all permutations.
    fn prepare_irls_iter0(&self) -> Result<(Mat<f64>, Mat<f64>), SbiError> {
        let p = self.feature_dim();
        let n = self.n_cal;
        let inv_2n = 1.0 / ((2 * n) as f64);
        let reg = self.config.l2_reg.max(1e-6);

        let mut phi_diff = Mat::<f64>::zeros(n, p);
        for c in 0..p {
            let src = self.phi_all.col_as_slice(c);
            let dst = phi_diff.col_as_slice_mut(c);
            for i in 0..n {
                dst[i] = src[i] - src[n + i];
            }
        }

        let mut h0 = Mat::<f64>::zeros(p, p);
        triangular_matmul(
            h0.as_mut(),
            BlockStructure::TriangularLower,
            Accum::Replace,
            self.phi_all.transpose(),
            BlockStructure::Rectangular,
            self.phi_all.as_ref(),
            BlockStructure::Rectangular,
            0.25 * inv_2n,
            Par::Seq,
        );
        for j in 0..p {
            let pen = if j == 0 { 1e-6 } else { reg };
            h0[(j, j)] += pen;
        }
        let mut mem = MemBuffer::new(cholesky_in_place_scratch::<f64>(
            p,
            Par::Seq,
            Spec::default(),
        ));
        if cholesky_in_place(
            h0.as_mut(),
            LltRegularization::default(),
            Par::Seq,
            MemStack::new(&mut mem),
            Spec::default(),
        )
        .is_err()
        {
            // Rebuild lower triangle with extra diagonal jitter and retry.
            triangular_matmul(
                h0.as_mut(),
                BlockStructure::TriangularLower,
                Accum::Replace,
                self.phi_all.transpose(),
                BlockStructure::Rectangular,
                self.phi_all.as_ref(),
                BlockStructure::Rectangular,
                0.25 * inv_2n,
                Par::Seq,
            );
            for j in 0..p {
                let pen = if j == 0 { 1e-6 } else { reg };
                h0[(j, j)] += pen + 1e-3;
            }
            cholesky_in_place(
                h0.as_mut(),
                LltRegularization::default(),
                Par::Seq,
                MemStack::new(&mut mem),
                Spec::default(),
            )
            .map_err(|_| SbiError::NumericalFailure {
                detail: "LC2ST Newton-IRLS Hessian is not positive definite".to_owned(),
            })?;
        }
        Ok((phi_diff, h0))
    }

    /// Fit L2-regularized logistic regression via vectorized `faer` (`Par::Seq`) Newton-IRLS
    /// reusing prefactored iteration-0 Cholesky `l0` and per-worker `scratch`.
    #[allow(clippy::too_many_lines)]
    fn fit_logistic_irls_with_l0(
        &self,
        pair_true_is_pos: &[bool],
        phi_diff: &Mat<f64>,
        l0: &Mat<f64>,
        scratch: &mut IrlsScratch,
    ) -> Result<(), SbiError> {
        let p = self.feature_dim();
        let n = self.n_cal;
        let rows = 2 * n;
        let inv_2n = 1.0 / (rows as f64);
        let reg = self.config.l2_reg.max(1e-6);

        scratch.w.fill(0.0);
        if self.config.max_newton_iters == 0 {
            return Ok(());
        }

        // Iteration 0: w = 0 => p_t = p_p = 0.5, Hessian H_0 is permutation-invariant and
        // already factored into `l0`. Only grad_0 = (-0.5 / 2n) * Phi_diff^T * s changes.
        let half_inv_2n = 0.5 * inv_2n;
        for i in 0..n {
            scratch.s0[(i, 0)] = if pair_true_is_pos[i] {
                -half_inv_2n
            } else {
                half_inv_2n
            };
        }
        matmul(
            scratch.grad.as_mut(),
            Accum::Replace,
            phi_diff.transpose(),
            scratch.s0.as_ref(),
            1.0,
            Par::Seq,
        );
        let mut grad_sq = 0.0;
        for j in 0..p {
            let gj = scratch.grad[(j, 0)];
            grad_sq += gj * gj;
        }
        if grad_sq.sqrt() < 1e-7 {
            return Ok(());
        }
        solve_in_place(
            l0.as_ref(),
            scratch.grad.as_mut(),
            Par::Seq,
            MemStack::new(&mut []),
        );
        let mut step_norm_sq = 0.0;
        for j in 0..p {
            let dj = scratch.grad[(j, 0)];
            if !dj.is_finite() {
                return Err(SbiError::NumericalFailure {
                    detail: "non-finite LC2ST Newton step".to_owned(),
                });
            }
            scratch.w[(j, 0)] = -dj;
            step_norm_sq += dj * dj;
        }
        if step_norm_sq.sqrt() < 1e-7 {
            return Ok(());
        }

        // Iterations 1..max_newton_iters with SYRK lower-triangular Hessian + explicit Par::Seq.
        for _ in 1..self.config.max_newton_iters {
            // eta = Phi * w  ([2n, p] * [p, 1])
            matmul(
                scratch.eta.as_mut(),
                Accum::Replace,
                self.phi_all.as_ref(),
                scratch.w.as_ref(),
                1.0,
                Par::Seq,
            );

            for i in 0..n {
                let (y_true, y_post) = if pair_true_is_pos[i] {
                    (1.0_f64, 0.0_f64)
                } else {
                    (0.0_f64, 1.0_f64)
                };
                let p_t = sigmoid(scratch.eta[(i, 0)]);
                scratch.diff[(i, 0)] = (p_t - y_true) * inv_2n;
                scratch.sqrt_wt[i] = ((p_t * (1.0 - p_t)).max(1e-8) * inv_2n).sqrt();

                let p_p = sigmoid(scratch.eta[(n + i, 0)]);
                scratch.diff[(n + i, 0)] = (p_p - y_post) * inv_2n;
                scratch.sqrt_wt[n + i] = ((p_p * (1.0 - p_p)).max(1e-8) * inv_2n).sqrt();
            }

            // Column-major weighted design matrix using contiguous column slices.
            for c in 0..p {
                let src = self.phi_all.col_as_slice(c);
                let dst = scratch.phi_w.col_as_slice_mut(c);
                for r in 0..rows {
                    dst[r] = scratch.sqrt_wt[r] * src[r];
                }
            }

            // grad = Phi^T * diff  ([p, 2n] * [2n, 1])
            matmul(
                scratch.grad.as_mut(),
                Accum::Replace,
                self.phi_all.transpose(),
                scratch.diff.as_ref(),
                1.0,
                Par::Seq,
            );
            // Lower triangle of hess = Phi_w^T * Phi_w via SYRK (`Par::Seq`).
            triangular_matmul(
                scratch.hess.as_mut(),
                BlockStructure::TriangularLower,
                Accum::Replace,
                scratch.phi_w.transpose(),
                BlockStructure::Rectangular,
                scratch.phi_w.as_ref(),
                BlockStructure::Rectangular,
                1.0,
                Par::Seq,
            );

            // Add L2 ridge penalty (unpenalized intercept at index 0 has tiny stabilizer).
            let mut grad_sq = 0.0;
            for j in 0..p {
                let pen = if j == 0 { 1e-6 } else { reg };
                scratch.grad[(j, 0)] += pen * scratch.w[(j, 0)];
                scratch.hess[(j, j)] += pen;
                let gj = scratch.grad[(j, 0)];
                grad_sq += gj * gj;
            }
            if grad_sq.sqrt() < 1e-7 {
                break;
            }

            if cholesky_in_place(
                scratch.hess.as_mut(),
                LltRegularization::default(),
                Par::Seq,
                MemStack::new(&mut scratch.chol_mem),
                Spec::default(),
            )
            .is_err()
            {
                // Cold fallback: rebuild lower triangle with extra diagonal jitter and retry.
                triangular_matmul(
                    scratch.hess.as_mut(),
                    BlockStructure::TriangularLower,
                    Accum::Replace,
                    scratch.phi_w.transpose(),
                    BlockStructure::Rectangular,
                    scratch.phi_w.as_ref(),
                    BlockStructure::Rectangular,
                    1.0,
                    Par::Seq,
                );
                for j in 0..p {
                    let pen = if j == 0 { 1e-6 } else { reg };
                    scratch.hess[(j, j)] += pen + 1e-3;
                }
                cholesky_in_place(
                    scratch.hess.as_mut(),
                    LltRegularization::default(),
                    Par::Seq,
                    MemStack::new(&mut scratch.chol_mem),
                    Spec::default(),
                )
                .map_err(|_| SbiError::NumericalFailure {
                    detail: "LC2ST Newton-IRLS Hessian is not positive definite".to_owned(),
                })?;
            }

            solve_in_place(
                scratch.hess.as_ref(),
                scratch.grad.as_mut(),
                Par::Seq,
                MemStack::new(&mut []),
            );

            let mut step_norm_sq = 0.0;
            for j in 0..p {
                let dj = scratch.grad[(j, 0)];
                if !dj.is_finite() {
                    return Err(SbiError::NumericalFailure {
                        detail: "non-finite LC2ST Newton step".to_owned(),
                    });
                }
                scratch.w[(j, 0)] -= dj;
                step_norm_sq += dj * dj;
            }
            if step_norm_sq.sqrt() < 1e-7 {
                break;
            }
        }
        Ok(())
    }

    /// Fit L2-regularized logistic regression via vectorized `faer` Newton-IRLS + Cholesky.
    /// When `pair_true_is_pos[i] == true`, `phi_true[i]` has label 1 and `phi_post[i]` has label 0;
    /// when `false`, their labels are swapped (exact conditional null permutation).
    fn fit_logistic_irls(&self, pair_true_is_pos: &[bool]) -> Result<Vec<f64>, SbiError> {
        let p = self.feature_dim();
        let (phi_diff, l0) = self.prepare_irls_iter0()?;
        let mut scratch = IrlsScratch::new(self.n_cal, p, 1);
        self.fit_logistic_irls_with_l0(pair_true_is_pos, &phi_diff, &l0, &mut scratch)?;
        Ok((0..p).map(|j| scratch.w[(j, 0)]).collect())
    }

    fn eval_stat_with_w_mat(
        w_col: MatRef<'_, f64>,
        obs_mat: &Mat<f64>,
        eta_out: &mut Mat<f64>,
    ) -> f64 {
        matmul(
            eta_out.as_mut(),
            Accum::Replace,
            obs_mat.as_ref(),
            w_col,
            1.0,
            Par::Seq,
        );
        let m = obs_mat.nrows();
        let mut sum_sq = 0.0;
        for r in 0..m {
            let d = sigmoid(eta_out[(r, 0)]) - 0.5;
            sum_sq += d * d;
        }
        sum_sq / (m as f64)
    }

    fn eval_stat_with_weights(weights: &[f64], obs_mat: &Mat<f64>, eta_out: &mut Mat<f64>) -> f64 {
        let w_col = MatRef::from_column_major_slice(weights, weights.len(), 1);
        Self::eval_stat_with_w_mat(w_col, obs_mat, eta_out)
    }

    /// Evaluate the dataset-local `LC2ST` discrepancy and exact permutation $p$-value strictly
    /// at `y_obs` using posterior draws `theta_draws ~ q(. | y_obs)`.
    ///
    /// # Errors
    /// Returns [`SbiError`] on dimension mismatch or empty `theta_draws`.
    pub fn evaluate_local(
        &self,
        y_obs: &[f64],
        theta_draws: &[Vec<f64>],
    ) -> Result<Lc2stResult, SbiError> {
        if y_obs.len() != self.d_y {
            return Err(SbiError::DimensionMismatch {
                expected: self.d_y,
                actual: y_obs.len(),
            });
        }
        if theta_draws.is_empty() {
            return Err(SbiError::InsufficientData {
                detail: "LC2ST evaluation requires at least one posterior draw at y_obs".to_owned(),
            });
        }
        for th in theta_draws {
            if th.len() != self.d_theta {
                return Err(SbiError::DimensionMismatch {
                    expected: self.d_theta,
                    actual: th.len(),
                });
            }
        }

        let m = theta_draws.len();
        let p = self.feature_dim();
        let mut obs_mat = Mat::<f64>::zeros(m, p);
        for (r, th) in theta_draws.iter().enumerate() {
            let phi = self.featurize(y_obs, th);
            for c in 0..p {
                obs_mat[(r, c)] = phi[c];
            }
        }
        let mut eta_obs = Mat::<f64>::zeros(m, 1);
        let stat_obs = Self::eval_stat_with_weights(&self.weights, &obs_mat, &mut eta_obs);

        let n = self.n_cal;
        let n_perm = self.config.n_permutations.max(1);
        // Pre-generate all permutation sign vectors sequentially to preserve a bit-identical
        // RNG stream between serial and parallel builds.
        let mut rng = Substream::new(self.config.seed, PhaseDomain::Resampling, 0, 1);
        let mut all_signs = Vec::with_capacity(n_perm);
        for _ in 0..n_perm {
            let mut signs = Vec::with_capacity(n);
            for _ in 0..n {
                signs.push((rng.next_u32() & 1) == 0);
            }
            all_signs.push(signs);
        }

        // Precompute shared iteration-0 Hessian Cholesky factor L_0 ONCE across all permutations.
        let (phi_diff, l0) = self.prepare_irls_iter0()?;

        #[cfg(feature = "parallel")]
        let mut null_stats: Vec<f64> = all_signs
            .par_iter()
            .map_init(
                || IrlsScratch::new(n, p, m),
                |scratch, signs| {
                    self.fit_logistic_irls_with_l0(signs, &phi_diff, &l0, scratch)?;
                    Ok(Self::eval_stat_with_w_mat(
                        scratch.w.as_ref(),
                        &obs_mat,
                        &mut scratch.eta_obs,
                    ))
                },
            )
            .collect::<Result<Vec<f64>, SbiError>>()?;

        #[cfg(not(feature = "parallel"))]
        let mut null_stats: Vec<f64> = {
            let mut scratch = IrlsScratch::new(n, p, m);
            let mut stats = Vec::with_capacity(n_perm);
            for signs in &all_signs {
                self.fit_logistic_irls_with_l0(signs, &phi_diff, &l0, &mut scratch)?;
                stats.push(Self::eval_stat_with_w_mat(
                    scratch.w.as_ref(),
                    &obs_mat,
                    &mut scratch.eta_obs,
                ));
            }
            stats
        };

        let n_ge = null_stats.iter().filter(|&&t| t >= stat_obs).count();
        let p_value = ((1 + n_ge) as f64) / ((1 + n_perm) as f64);
        let null_mean = null_stats.iter().sum::<f64>() / (n_perm as f64);
        null_stats.sort_by(f64::total_cmp);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let q95_idx = ((0.95 * (n_perm as f64)).floor() as usize).min(n_perm - 1);
        let null_q95 = null_stats[q95_idx];

        Ok(Lc2stResult {
            statistic: stat_obs,
            p_value,
            null_mean,
            null_q95,
            passed: p_value >= self.config.alpha,
        })
    }
}

/// Reusable per-worker Newton-IRLS buffers for [`Lc2stTest`].
struct IrlsScratch {
    w: Mat<f64>,
    s0: Mat<f64>,
    eta: Mat<f64>,
    diff: Mat<f64>,
    sqrt_wt: Vec<f64>,
    phi_w: Mat<f64>,
    grad: Mat<f64>,
    hess: Mat<f64>,
    chol_mem: MemBuffer,
    eta_obs: Mat<f64>,
}

impl IrlsScratch {
    fn new(n: usize, p: usize, m: usize) -> Self {
        let rows = 2 * n;
        Self {
            w: Mat::zeros(p, 1),
            s0: Mat::zeros(n, 1),
            eta: Mat::zeros(rows, 1),
            diff: Mat::zeros(rows, 1),
            sqrt_wt: vec![0.0; rows],
            phi_w: Mat::zeros(rows, p),
            grad: Mat::zeros(p, 1),
            hess: Mat::zeros(p, p),
            chol_mem: MemBuffer::new(cholesky_in_place_scratch::<f64>(
                p,
                Par::Seq,
                Spec::default(),
            )),
            eta_obs: Mat::zeros(m, 1),
        }
    }
}

// ============================================================================
// Split-Conformal Credible Set Calibration
// ============================================================================

/// Frozen nonconformity score family for [`SplitConformalCalibrator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NonconformityScore {
    /// Negative log posterior density `-log q(theta | y)`.
    NegativeLogDensity,
    /// Mahalanobis distance `sqrt((theta - mu)^T Sigma^{-1} (theta - mu))`.
    Mahalanobis,
}

/// Summary of a fitted [`SplitConformalCalibrator`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SplitConformalSummary {
    /// Number of exchangeable held-out calibration scores `n`.
    pub n_calibration: usize,
    /// Nominal miscoverage level `alpha`.
    pub alpha: f64,
    /// Exact order-statistic rank `ceil((n + 1) * (1 - alpha))` (1-indexed).
    pub order_rank: usize,
    /// Conformal threshold `q_{1 - alpha}` (`+inf` when `order_rank > n`).
    pub threshold: f64,
    /// Mean proper log score on calibration pairs (when constructed from log densities).
    pub proper_log_score: Option<f64>,
}

/// Exact finite-sample Split-Conformal credible set calibrator.
///
/// Given `n` exchangeable held-out calibration pairs `(y_i, theta_i)` and a frozen
/// nonconformity score `s_i = s(y_i, theta_i)`, computes the exact order-statistic threshold
/// at rank `k = ceil((n + 1) * (1 - alpha))` (returning `+inf` if `k > n`), guaranteeing
/// finite-sample marginal coverage `P(s(y_new, theta_new) <= threshold) >= 1 - alpha`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SplitConformalCalibrator {
    sorted_scores: Vec<f64>,
    alpha: f64,
    order_rank: usize,
    threshold: f64,
    proper_log_score: Option<f64>,
}

/// Compute the exact unweighted finite-sample split-conformal quantile at level `1 - alpha`
/// (`scores[(ceil((n + 1) * (1 - alpha))) - 1]`, or `+inf` when rank exceeds `n`).
///
/// # Errors
/// Returns [`SbiError`] if `scores` is empty, contains `NaN`, or `alpha` is outside `(0, 1)`.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn split_conformal_quantile(scores: &[f64], alpha: f64) -> Result<f64, SbiError> {
    let cal = SplitConformalCalibrator::from_scores(scores, alpha)?;
    Ok(cal.threshold())
}

/// Compute the importance-weighted split-conformal quantile (Tibshirani et al., 2019) using an
/// explicit test-point likelihood-ratio weight `test_weight`:
///
/// Finds the smallest `t = s_{(k)}` such that `sum_{i <= k} p_i >= 1 - alpha`, where
/// `p_i = w_i / (sum_j w_j + test_weight)` and `p_{n+1} = test_weight / (sum_j w_j + test_weight)`,
/// returning `+inf` if `p_{n+1} > alpha`.
///
/// When `weights` are uniform (`w_i = c > 0`) and `test_weight = c`, this reduces identically to
/// [`split_conformal_quantile`].
///
/// # Errors
/// Returns [`SbiError`] if lengths mismatch, inputs are empty, weights are negative/zero-sum/non-finite,
/// scores contain `NaN`, or `alpha` is outside `(0, 1)`.
pub fn weighted_conformal_quantile_with_test_weight(
    scores: &[f64],
    weights: &[f64],
    test_weight: f64,
    alpha: f64,
) -> Result<f64, SbiError> {
    let (_, threshold, _) =
        weighted_conformal_threshold(scores, weights, Some(test_weight), alpha)?;
    Ok(threshold)
}

/// Compute the importance-weighted split-conformal quantile (Tibshirani et al., 2019) for prior-shift
/// calibration using `test_weight = mean(weights)`.
///
/// Preserves [`split_conformal_quantile`] identically when all `weights` are uniform.
///
/// # Errors
/// Returns [`SbiError`] if lengths mismatch, inputs are empty, weights are negative/zero-sum/non-finite,
/// scores contain `NaN`, or `alpha` is outside `(0, 1)`.
pub fn weighted_conformal_quantile(
    scores: &[f64],
    weights: &[f64],
    alpha: f64,
) -> Result<f64, SbiError> {
    let (_, threshold, _) = weighted_conformal_threshold(scores, weights, None, alpha)?;
    Ok(threshold)
}

fn weighted_conformal_threshold(
    scores: &[f64],
    weights: &[f64],
    explicit_test_weight: Option<f64>,
    alpha: f64,
) -> Result<(Vec<f64>, f64, usize), SbiError> {
    if scores.is_empty() {
        return Err(SbiError::InsufficientData {
            detail: "weighted split-conformal calibration requires at least 1 score".to_owned(),
        });
    }
    if scores.len() != weights.len() {
        return Err(SbiError::DimensionMismatch {
            expected: scores.len(),
            actual: weights.len(),
        });
    }
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(SbiError::InvalidConfig {
            detail: format!("conformal alpha must lie in (0, 1), got {alpha}"),
        });
    }
    if scores.iter().any(|s| s.is_nan()) {
        return Err(SbiError::NumericalFailure {
            detail: "nonconformity scores contain NaN".to_owned(),
        });
    }
    let mut total_w = 0.0;
    for &w in weights {
        if !w.is_finite() || w < 0.0 {
            return Err(SbiError::InvalidConfig {
                detail: format!("conformal importance weights must be finite and >= 0, got {w}"),
            });
        }
        total_w += w;
    }
    if total_w <= 0.0 {
        return Err(SbiError::InvalidConfig {
            detail: "conformal importance weights must have positive sum".to_owned(),
        });
    }

    let n = scores.len();
    let test_weight = match explicit_test_weight {
        Some(tw) => {
            if !tw.is_finite() || tw < 0.0 {
                return Err(SbiError::InvalidConfig {
                    detail: format!("test_weight must be finite and >= 0, got {tw}"),
                });
            }
            tw
        }
        None => total_w / (n as f64),
    };

    let mut pairs: Vec<(f64, f64)> = scores
        .iter()
        .copied()
        .zip(weights.iter().copied())
        .collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let denom = total_w + test_weight;
    let target = (1.0 - alpha) * denom;
    let tol = 64.0 * f64::EPSILON * target;

    let mut cum_w = 0.0;
    let mut threshold = f64::INFINITY;
    let mut order_rank = n + 1;
    for (idx, &(_, w)) in pairs.iter().enumerate() {
        cum_w += w;
        if cum_w + tol >= target {
            threshold = pairs[idx].0;
            order_rank = idx + 1;
            break;
        }
    }
    let sorted_scores: Vec<f64> = pairs.into_iter().map(|(s, _)| s).collect();
    Ok((sorted_scores, threshold, order_rank))
}

impl SplitConformalCalibrator {
    /// Fit a split-conformal calibrator from `n` exchangeable nonconformity scores.
    ///
    /// # Errors
    /// Returns [`SbiError`] if `scores` is empty, contains `NaN`, or `alpha` is outside `(0, 1)`.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn from_scores(scores: &[f64], alpha: f64) -> Result<Self, SbiError> {
        if scores.is_empty() {
            return Err(SbiError::InsufficientData {
                detail: "split-conformal calibration requires at least 1 held-out score".to_owned(),
            });
        }
        if !alpha.is_finite() || !(0.0..1.0).contains(&alpha) || alpha == 0.0 {
            return Err(SbiError::InvalidConfig {
                detail: format!("conformal alpha must lie in (0, 1), got {alpha}"),
            });
        }
        if scores.iter().any(|s| s.is_nan()) {
            return Err(SbiError::NumericalFailure {
                detail: "nonconformity scores contain NaN".to_owned(),
            });
        }

        let mut sorted = scores.to_vec();
        sorted.sort_by(f64::total_cmp);
        let n = sorted.len();
        let rank_f = ((n + 1) as f64) * (1.0 - alpha);
        let order_rank = rank_f.ceil() as usize;
        let threshold = if order_rank == 0 {
            f64::NEG_INFINITY
        } else if order_rank > n {
            f64::INFINITY
        } else {
            sorted[order_rank - 1]
        };

        Ok(Self {
            sorted_scores: sorted,
            alpha,
            order_rank,
            threshold,
            proper_log_score: None,
        })
    }

    /// Fit an importance-weighted split-conformal calibrator (Tibshirani et al., 2019) from
    /// held-out `scores` and non-negative likelihood-ratio `weights` for prior-shift robustness.
    ///
    /// Reduces identically to [`Self::from_scores`] when all `weights` are uniform.
    ///
    /// # Errors
    /// Returns [`SbiError`] if inputs are empty, mismatched, invalid, or contain `NaN`.
    pub fn from_weighted_scores(
        scores: &[f64],
        weights: &[f64],
        alpha: f64,
    ) -> Result<Self, SbiError> {
        let (sorted_scores, threshold, order_rank) =
            weighted_conformal_threshold(scores, weights, None, alpha)?;
        Ok(Self {
            sorted_scores,
            alpha,
            order_rank,
            threshold,
            proper_log_score: None,
        })
    }

    /// Fit an importance-weighted split-conformal calibrator from held-out log-densities
    /// `log q(theta_i | y_i)` and likelihood-ratio `weights`.
    ///
    /// # Errors
    /// Returns [`SbiError`] if inputs are empty, mismatched, invalid, or contain `NaN`.
    pub fn from_weighted_log_densities(
        log_densities: &[f64],
        weights: &[f64],
        alpha: f64,
    ) -> Result<Self, SbiError> {
        if log_densities.iter().any(|lp| lp.is_nan()) {
            return Err(SbiError::NumericalFailure {
                detail: "calibration log_densities contain NaN".to_owned(),
            });
        }
        let scores: Vec<f64> = log_densities.iter().map(|&lp| -lp).collect();
        let mut cal = Self::from_weighted_scores(&scores, weights, alpha)?;
        let total_w: f64 = weights.iter().sum();
        let weighted_lp: f64 = log_densities
            .iter()
            .zip(weights.iter())
            .map(|(&lp, &w)| w * lp)
            .sum::<f64>()
            / total_w;
        cal.proper_log_score = Some(weighted_lp);
        Ok(cal)
    }

    /// Fit a split-conformal calibrator directly from held-out log-densities `log q(theta_i | y_i)`,
    /// using nonconformity score `s_i = -log q(theta_i | y_i)` and recording the proper log score.
    ///
    /// # Errors
    /// Returns [`SbiError`] if `log_densities` is empty, contains `NaN`, or `alpha` is invalid.
    pub fn from_log_densities(log_densities: &[f64], alpha: f64) -> Result<Self, SbiError> {
        if log_densities.iter().any(|lp| lp.is_nan()) {
            return Err(SbiError::NumericalFailure {
                detail: "calibration log_densities contain NaN".to_owned(),
            });
        }
        let scores: Vec<f64> = log_densities.iter().map(|&lp| -lp).collect();
        let mut cal = Self::from_scores(&scores, alpha)?;
        let mean_lp = log_densities.iter().sum::<f64>() / (log_densities.len() as f64);
        cal.proper_log_score = Some(mean_lp);
        Ok(cal)
    }

    /// Compute the Mahalanobis nonconformity score `sqrt((theta - mu)^T Sigma^{-1} (theta - mu))`
    /// given a row-major `dim x dim` covariance matrix `cov_flat`.
    ///
    /// # Errors
    /// Returns [`SbiError`] on dimension mismatch or non-PD covariance matrix.
    pub fn mahalanobis_score(
        theta: &[f64],
        mean: &[f64],
        cov_flat: &[f64],
    ) -> Result<f64, SbiError> {
        let d = theta.len();
        if d == 0 || mean.len() != d || cov_flat.len() != d * d {
            return Err(SbiError::DimensionMismatch {
                expected: d * d,
                actual: cov_flat.len(),
            });
        }
        let mut cov = Mat::<f64>::from_fn(d, d, |r, c| cov_flat[r * d + c]);
        let diff = Mat::<f64>::from_fn(d, 1, |r, _| theta[r] - mean[r]);
        let mut mem = MemBuffer::new(cholesky_in_place_scratch::<f64>(
            d,
            Par::Seq,
            Spec::default(),
        ));
        if cholesky_in_place(
            cov.as_mut(),
            LltRegularization::default(),
            Par::Seq,
            MemStack::new(&mut mem),
            Spec::default(),
        )
        .is_err()
        {
            for r in 0..d {
                for c in 0..=r {
                    cov[(r, c)] = cov_flat[r * d + c];
                }
                cov[(r, r)] += 1e-6;
            }
            cholesky_in_place(
                cov.as_mut(),
                LltRegularization::default(),
                Par::Seq,
                MemStack::new(&mut mem),
                Spec::default(),
            )
            .map_err(|_| SbiError::NumericalFailure {
                detail: "covariance matrix is not positive definite".to_owned(),
            })?;
        }
        let mut sol = diff.clone();
        solve_in_place(cov.as_ref(), sol.as_mut(), Par::Seq, MemStack::new(&mut []));
        let mut sq = 0.0;
        for j in 0..d {
            sq += diff[(j, 0)] * sol[(j, 0)];
        }
        Ok(sq.max(0.0).sqrt())
    }

    /// Exact conformal threshold `q_{1 - alpha}`.
    #[must_use]
    pub const fn threshold(&self) -> f64 {
        self.threshold
    }

    /// Nominal miscoverage level `alpha`.
    #[must_use]
    pub const fn alpha(&self) -> f64 {
        self.alpha
    }

    /// 1-indexed order-statistic rank `ceil((n + 1) * (1 - alpha))`.
    #[must_use]
    pub const fn order_rank(&self) -> usize {
        self.order_rank
    }

    /// Number of held-out calibration points `n`.
    #[must_use]
    pub fn n_calibration(&self) -> usize {
        self.sorted_scores.len()
    }

    /// Mean proper log score on calibration pairs, if available.
    #[must_use]
    pub const fn proper_log_score(&self) -> Option<f64> {
        self.proper_log_score
    }

    /// Returns `true` iff `score <= threshold` (i.e. `theta` lies inside the conformal credible set).
    #[must_use]
    pub fn contains(&self, score: f64) -> bool {
        score <= self.threshold
    }

    /// Empirical coverage fraction on a held-out test set of scores.
    #[must_use]
    pub fn empirical_coverage(&self, test_scores: &[f64]) -> f64 {
        if test_scores.is_empty() {
            return 0.0;
        }
        let covered = test_scores.iter().filter(|&&s| self.contains(s)).count();
        (covered as f64) / (test_scores.len() as f64)
    }

    /// Sharpness metric: fraction of reference/prior draws falling inside the conformal credible set
    /// (smaller means tighter/sharper credible sets at the same guaranteed coverage level).
    #[must_use]
    pub fn sharpness_acceptance_fraction(&self, reference_scores: &[f64]) -> f64 {
        self.empirical_coverage(reference_scores)
    }

    /// Structured summary of this calibrator.
    #[must_use]
    pub fn summary(&self) -> SplitConformalSummary {
        SplitConformalSummary {
            n_calibration: self.sorted_scores.len(),
            alpha: self.alpha,
            order_rank: self.order_rank,
            threshold: self.threshold,
            proper_log_score: self.proper_log_score,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fit_logistic_irls_reference(
        test: &Lc2stTest,
        pair_true_is_pos: &[bool],
    ) -> Result<Vec<f64>, SbiError> {
        let p = test.feature_dim();
        let n = test.n_cal;
        let rows = 2 * n;
        let inv_2n = 1.0 / (rows as f64);
        let reg = test.config.l2_reg.max(1e-6);

        let mut w = Mat::<f64>::zeros(p, 1);
        let mut eta = Mat::<f64>::zeros(rows, 1);
        let mut diff = Mat::<f64>::zeros(rows, 1);
        let mut sqrt_wt = vec![0.0; rows];
        let mut phi_w = Mat::<f64>::zeros(rows, p);
        let mut grad = Mat::<f64>::zeros(p, 1);
        let mut hess = Mat::<f64>::zeros(p, p);
        let mut mem = MemBuffer::new(cholesky_in_place_scratch::<f64>(
            p,
            Par::Seq,
            Spec::default(),
        ));

        for _ in 0..test.config.max_newton_iters {
            matmul(
                eta.as_mut(),
                Accum::Replace,
                test.phi_all.as_ref(),
                w.as_ref(),
                1.0,
                Par::Seq,
            );
            for i in 0..n {
                let (y_t, y_p) = if pair_true_is_pos[i] {
                    (1.0, 0.0)
                } else {
                    (0.0, 1.0)
                };
                let pt = sigmoid(eta[(i, 0)]);
                diff[(i, 0)] = (pt - y_t) * inv_2n;
                sqrt_wt[i] = ((pt * (1.0 - pt)).max(1e-8) * inv_2n).sqrt();
                let pp = sigmoid(eta[(n + i, 0)]);
                diff[(n + i, 0)] = (pp - y_p) * inv_2n;
                sqrt_wt[n + i] = ((pp * (1.0 - pp)).max(1e-8) * inv_2n).sqrt();
            }
            for c in 0..p {
                for r in 0..rows {
                    phi_w[(r, c)] = sqrt_wt[r] * test.phi_all[(r, c)];
                }
            }
            matmul(
                grad.as_mut(),
                Accum::Replace,
                test.phi_all.transpose(),
                diff.as_ref(),
                1.0,
                Par::Seq,
            );
            matmul(
                hess.as_mut(),
                Accum::Replace,
                phi_w.transpose(),
                phi_w.as_ref(),
                1.0,
                Par::Seq,
            );
            let mut gsq = 0.0;
            for j in 0..p {
                let pen = if j == 0 { 1e-6 } else { reg };
                grad[(j, 0)] += pen * w[(j, 0)];
                hess[(j, j)] += pen;
                gsq += grad[(j, 0)] * grad[(j, 0)];
            }
            if gsq.sqrt() < 1e-7 {
                break;
            }
            cholesky_in_place(
                hess.as_mut(),
                LltRegularization::default(),
                Par::Seq,
                MemStack::new(&mut mem),
                Spec::default(),
            )
            .map_err(|_| SbiError::NumericalFailure {
                detail: "ref hess not PD".to_owned(),
            })?;
            solve_in_place(
                hess.as_ref(),
                grad.as_mut(),
                Par::Seq,
                MemStack::new(&mut []),
            );
            let mut ssq = 0.0;
            for j in 0..p {
                let dj = grad[(j, 0)];
                w[(j, 0)] -= dj;
                ssq += dj * dj;
            }
            if ssq.sqrt() < 1e-7 {
                break;
            }
        }
        Ok((0..p).map(|j| w[(j, 0)]).collect())
    }

    #[test]
    fn irls_iter0_reuse_matches_full_newton_reference() {
        let mut rng = Substream::new(202_612, PhaseDomain::Pilot, 0, 0);
        let n = 48;
        let d_y = 3;
        let d_theta = 3;
        let ys: Vec<Vec<f64>> = (0..n)
            .map(|_| (0..d_y).map(|_| rng.normal_f64()).collect())
            .collect();
        let th_true: Vec<Vec<f64>> = (0..n)
            .map(|_| (0..d_theta).map(|_| rng.normal_f64()).collect())
            .collect();
        let th_post: Vec<Vec<f64>> = (0..n)
            .map(|_| (0..d_theta).map(|_| rng.normal_f64() + 0.15).collect())
            .collect();
        let cfg = Lc2stConfig {
            n_rff: 24,
            n_permutations: 20,
            seed: 4242,
            ..Lc2stConfig::default()
        };
        let test = Lc2stTest::fit(&ys, &th_true, &th_post, cfg).unwrap();
        let (phi_diff, l0) = test.prepare_irls_iter0().unwrap();
        let p = test.feature_dim();
        let mut scratch = IrlsScratch::new(n, p, 1);

        let mut perm_rng = Substream::new(4242, PhaseDomain::Resampling, 0, 1);
        for perm in 0..10 {
            let signs: Vec<bool> = (0..n).map(|_| (perm_rng.next_u32() & 1) == 0).collect();
            let w_ref = fit_logistic_irls_reference(&test, &signs).unwrap();
            test.fit_logistic_irls_with_l0(&signs, &phi_diff, &l0, &mut scratch)
                .unwrap();
            for j in 0..p {
                let err = (scratch.w[(j, 0)] - w_ref[j]).abs();
                assert!(
                    err < 1e-11,
                    "IRLS weight mismatch perm={perm} j={j}: fast={} ref={} err={err:.3e}",
                    scratch.w[(j, 0)],
                    w_ref[j]
                );
            }
        }
    }
}
