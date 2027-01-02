//! Train-only Ridge-Cholesky Stage-0 Transport `T_0` and Schur-Complement Arbitrary-Mask
//! Transport `T_0(u_C)` (`ArtifactCapability::NormalizedPosterior`).
//!
//! Mirrors the exact algebraic invariants in `NumenomicsPlan.SbiHighDRef` and
//! `NumenomicsPlan.SbiMaskCondRef`:
//! - Joint mean and ridge-shrunk SPD covariance `(mu, Sigma)` are fitted strictly in `f64` on
//!   the `Train` split.
//! - For any disjoint `(cond_indices, target_indices)` (`target_indices` non-empty, indices in
//!   `0..joint_dim`), [`Stage0SchurTransport::condition_on_mask`] reads ONLY `z_obs[i]` for
//!   `i in cond_indices`, guaranteeing bit-exact invariance under arbitrary corruption (`NaN`,
//!   `±inf`, extreme finite values) of unobserved coordinates.
//! - Exact constant Jacobian `log |det J_{T_0}| = -sum_i log L_{ii}` preserves exact normalized
//!   posterior densities (`NormalizedPosterior`) and solves linear-Gaussian posteriors and HMMs
//!   in zero gradient steps.

use burn::prelude::*;
use numenomics_core::simd::cholesky_in_place;
use numenomics_sbi::SbiError;
use serde::{Deserialize, Serialize};

/// Configuration for fitting a [`Stage0SchurTransport`] strictly on `Train` joint samples.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Stage0TransportConfig {
    /// Shrinkage weight `alpha in [0, 1]` toward isotropic diagonal variance.
    pub shrinkage_alpha: f64,
    /// Strictly positive ridge floor `lambda > 0` added to covariance diagonal for guaranteed SPD.
    pub ridge_lambda: f64,
}

impl Default for Stage0TransportConfig {
    fn default() -> Self {
        Self {
            shrinkage_alpha: 0.05,
            ridge_lambda: 1e-4,
        }
    }
}

/// Lower-triangular Cholesky decomposition `A = L L^T` backed by [`cholesky_in_place`].
fn factor_spd_lower(a: &[f64], n: usize) -> Result<Vec<f64>, SbiError> {
    if n == 0 || a.len() != n * n {
        return Err(SbiError::DimensionMismatch {
            expected: n * n,
            actual: a.len(),
        });
    }
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            l[i * n + j] = 0.5 * (a[i * n + j] + a[j * n + i]);
        }
    }
    let trace_scale = (0..n).map(|i| l[i * n + i].abs()).sum::<f64>() / (n as f64);
    let pivot_floor = (trace_scale.sqrt() * 1e-12).max(1e-150);
    cholesky_in_place(&mut l, n).map_err(|(idx, pivot)| SbiError::NumericalFailure {
        detail: format!("Stage0SchurTransport Cholesky pivot non-positive at index {idx}: {pivot}"),
    })?;
    for i in 0..n {
        if !l[i * n + i].is_finite() || l[i * n + i] <= pivot_floor {
            return Err(SbiError::NumericalFailure {
                detail: format!(
                    "Stage0SchurTransport Cholesky diagonal non-finite/tiny at index {i}: {}",
                    l[i * n + i]
                ),
            });
        }
        for j in (i + 1)..n {
            l[i * n + j] = 0.0;
        }
    }
    Ok(l)
}

/// Solve `L x = b` where `L` is lower-triangular `n x n`.
fn solve_lower(l: &[f64], n: usize, b: &[f64]) -> Vec<f64> {
    let mut x = vec![0.0_f64; n];
    for i in 0..n {
        let mut s = b[i];
        for j in 0..i {
            s -= l[i * n + j] * x[j];
        }
        x[i] = s / l[i * n + i];
    }
    x
}

/// Solve `L^T x = b` where `L` is lower-triangular `n x n`.
fn solve_lower_t(l: &[f64], n: usize, b: &[f64]) -> Vec<f64> {
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for j in (i + 1)..n {
            s -= l[j * n + i] * x[j];
        }
        x[i] = s / l[i * n + i];
    }
    x
}

/// Frozen conditional affine Gaussian transport `T_0(z_T | z_C)` for a specific conditioning mask.
///
/// Forward whitening: `eps = L^{-1} (z_T - mean)` with `log |det J| = -sum_i log L_{ii}`.
/// Inverse mapping:   `z_T = mean + L eps` with `log |det J^{-1}| = +sum_i log L_{ii}`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SchurConditionalTransform {
    /// Target dimension `|T| >= 1`.
    pub target_dim: usize,
    /// Conditional mean `mu_{T|C}` (`[target_dim]`).
    pub mean: Vec<f64>,
    /// Lower-triangular Cholesky factor `L_{T|C}` (`[target_dim * target_dim]`, row-major).
    pub chol_lower: Vec<f64>,
    /// Exact log-determinant of the whitening transform `-sum_i log L_{ii}`.
    pub log_det_whiten: f64,
}

impl SchurConditionalTransform {
    /// Exact `f64` forward whitening `eps = L^{-1} (z_t - mean)` and exact `log |det J|`.
    ///
    /// # Errors
    /// Returns [`SbiError`] if `z_t.len() != self.target_dim` or contains non-finite values.
    pub fn whiten_f64(&self, z_t: &[f64]) -> Result<(Vec<f64>, f64), SbiError> {
        if z_t.len() != self.target_dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.target_dim,
                actual: z_t.len(),
            });
        }
        if !z_t.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: "non-finite target vector in SchurConditionalTransform::whiten_f64"
                    .to_owned(),
            });
        }
        let diff: Vec<f64> = z_t
            .iter()
            .zip(self.mean.iter())
            .map(|(a, b)| a - b)
            .collect();
        let eps = solve_lower(&self.chol_lower, self.target_dim, &diff);
        Ok((eps, self.log_det_whiten))
    }

    /// Exact `f64` inverse unwhitening `z_t = mean + L eps` and exact `log |det J^{-1}|`.
    ///
    /// # Errors
    /// Returns [`SbiError`] if `eps.len() != self.target_dim` or contains non-finite values.
    pub fn unwhiten_f64(&self, eps: &[f64]) -> Result<(Vec<f64>, f64), SbiError> {
        if eps.len() != self.target_dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.target_dim,
                actual: eps.len(),
            });
        }
        if !eps.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: "non-finite latent vector in SchurConditionalTransform::unwhiten_f64"
                    .to_owned(),
            });
        }
        let d = self.target_dim;
        let mut z_t = self.mean.clone();
        for i in 0..d {
            let mut acc = 0.0_f64;
            for j in 0..=i {
                acc += self.chol_lower[i * d + j] * eps[j];
            }
            z_t[i] += acc;
        }
        Ok((z_t, -self.log_det_whiten))
    }

    /// Exact `f64` conditional Gaussian `log p_0(z_t | z_C)` in zero gradient steps.
    ///
    /// # Errors
    /// Returns [`SbiError`] if `z_t` has wrong length or non-finite values.
    pub fn log_density_f64(&self, z_t: &[f64]) -> Result<f64, SbiError> {
        let (eps, ld) = self.whiten_f64(z_t)?;
        let quad: f64 = eps.iter().map(|v| v * v).sum();
        let d = self.target_dim as f64;
        Ok(-0.5 * (d * (2.0 * std::f64::consts::PI).ln() + quad) + ld)
    }

    /// Batched Burn `f32` unwhitening `Z_T = mean + Eps @ L^T` (`[B, D] -> [B, D]`).
    #[must_use]
    pub fn unwhiten_burn(&self, eps: Tensor<2>) -> Tensor<2> {
        let [batch, d] = eps.dims();
        assert_eq!(d, self.target_dim, "SchurConditionalTransform dim mismatch");
        let dev = eps.device();
        let l_f32: Vec<f32> = self.chol_lower.iter().map(|&v| v as f32).collect();
        let mu_f32: Vec<f32> = self.mean.iter().map(|&v| v as f32).collect();
        let l_mat = Tensor::<1>::from_floats(l_f32.as_slice(), &dev).reshape([d, d]);
        let mu = Tensor::<1>::from_floats(mu_f32.as_slice(), &dev)
            .unsqueeze_dim::<2>(0)
            .expand([batch, d]);
        eps.matmul(l_mat.transpose()) + mu
    }
}

/// Train-only Ridge-Cholesky joint Gaussian summary supporting both standard SBI Stage-0
/// transport and arbitrary conditioning masks `p_0(z_T | z_C)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Stage0SchurTransport {
    /// Total joint dimension `D_joint = d_theta + d_y`.
    pub joint_dim: usize,
    /// Leading parameter dimension `d_theta` (for standard SBI convenience).
    pub theta_dim: usize,
    /// Joint empirical mean `[joint_dim]` fitted strictly on `Train`.
    pub mean: Vec<f64>,
    /// Ridge-shrunk SPD joint covariance `[joint_dim * joint_dim]` fitted strictly on `Train`.
    pub cov: Vec<f64>,
}

impl Stage0SchurTransport {
    /// Fit `(mean, cov)` strictly in `f64` from `n_train` row-major joint samples `[n_train, joint_dim]`.
    ///
    /// # Errors
    /// Returns [`SbiError`] on invalid config, insufficient data (`n_train < 2`), dimension mismatch,
    /// or non-finite inputs.
    pub fn fit_train_joint(
        z_train: &[f64],
        n_train: usize,
        joint_dim: usize,
        theta_dim: usize,
        cfg: &Stage0TransportConfig,
    ) -> Result<Self, SbiError> {
        if joint_dim == 0 || theta_dim == 0 || theta_dim > joint_dim {
            return Err(SbiError::InvalidConfig {
                detail: format!("invalid joint_dim={joint_dim}, theta_dim={theta_dim}"),
            });
        }
        if n_train < 2 {
            return Err(SbiError::InsufficientData {
                detail: format!("Stage0SchurTransport requires n_train >= 2, got {n_train}"),
            });
        }
        if z_train.len() != n_train * joint_dim {
            return Err(SbiError::DimensionMismatch {
                expected: n_train * joint_dim,
                actual: z_train.len(),
            });
        }
        if !cfg.shrinkage_alpha.is_finite()
            || !(0.0..=1.0).contains(&cfg.shrinkage_alpha)
            || !cfg.ridge_lambda.is_finite()
            || cfg.ridge_lambda <= 0.0
        {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "invalid Stage0TransportConfig (alpha={}, ridge={})",
                    cfg.shrinkage_alpha, cfg.ridge_lambda
                ),
            });
        }
        if !z_train.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: "non-finite entry in z_train for Stage0SchurTransport".to_owned(),
            });
        }

        let inv_n = 1.0 / (n_train as f64);
        let mut mean = vec![0.0_f64; joint_dim];
        for i in 0..n_train {
            let row = &z_train[i * joint_dim..(i + 1) * joint_dim];
            for j in 0..joint_dim {
                mean[j] += row[j] * inv_n;
            }
        }

        let inv_df = 1.0 / ((n_train - 1) as f64);
        let mut cov = vec![0.0_f64; joint_dim * joint_dim];
        for i in 0..n_train {
            let row = &z_train[i * joint_dim..(i + 1) * joint_dim];
            for a in 0..joint_dim {
                let da = row[a] - mean[a];
                for b in 0..=a {
                    cov[a * joint_dim + b] += da * (row[b] - mean[b]) * inv_df;
                }
            }
        }
        let mut avg_var = 0.0_f64;
        for a in 0..joint_dim {
            avg_var += cov[a * joint_dim + a];
            for b in 0..a {
                cov[b * joint_dim + a] = cov[a * joint_dim + b];
            }
        }
        let raw_avg_var = (avg_var / (joint_dim as f64)).max(0.0);
        // Scale ridge relative to empirical variance so tiny-scale datasets (e.g. var ~ 1e-8)
        // are not overwhelmed by an absolute ridge, while zero-variance inputs still receive
        // a strictly positive floor.
        let scale_ref = if raw_avg_var > 0.0 { raw_avg_var } else { 1.0 };
        let eff_ridge = (cfg.ridge_lambda * scale_ref).max(1e-30);
        let iso = cfg.shrinkage_alpha * raw_avg_var + eff_ridge;
        let keep = 1.0 - cfg.shrinkage_alpha;
        for a in 0..joint_dim {
            for b in 0..joint_dim {
                cov[a * joint_dim + b] *= keep;
            }
            cov[a * joint_dim + a] += iso;
        }
        // Verify joint covariance is strictly SPD fail-closed
        let _ = factor_spd_lower(&cov, joint_dim)?;

        Ok(Self {
            joint_dim,
            theta_dim,
            mean,
            cov,
        })
    }

    /// Convenience wrapper over [`Self::condition_on_mask`] accepting a boolean observation mask
    /// (`obs_mask[i] == true` for observed conditioning coordinates, `false` for targets).
    ///
    /// Strictly reads ONLY `z_obs[i]` where `obs_mask[i] == true`.
    ///
    /// # Errors
    /// Returns [`SbiError`] if `obs_mask.len() != self.joint_dim`, if all entries are observed
    /// (empty target set), or if any observed entry is non-finite.
    pub fn condition_on_bool_mask(
        &self,
        z_obs: &[f64],
        obs_mask: &[bool],
    ) -> Result<SchurConditionalTransform, SbiError> {
        if obs_mask.len() != self.joint_dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.joint_dim,
                actual: obs_mask.len(),
            });
        }
        let mut cond_indices = Vec::new();
        let mut target_indices = Vec::new();
        for (i, &is_obs) in obs_mask.iter().enumerate() {
            if is_obs {
                cond_indices.push(i);
            } else {
                target_indices.push(i);
            }
        }
        self.condition_on_mask(z_obs, &cond_indices, &target_indices)
    }

    /// Compute the exact Schur-complement conditional transport `T_0(z_T | z_C)` for any disjoint
    /// `(cond_indices, target_indices)`.
    ///
    /// Strictly reads ONLY `z_obs[i]` for `i in cond_indices`; arbitrary `NaN`/`±inf` entries at
    /// unobserved coordinates are never read.
    ///
    /// # Errors
    /// Returns [`SbiError`] if indices are empty, duplicated, overlapping, out of bounds, or if
    /// any observed conditioning coordinate `z_obs[i]` (`i in cond_indices`) is non-finite.
    pub fn condition_on_mask(
        &self,
        z_obs: &[f64],
        cond_indices: &[usize],
        target_indices: &[usize],
    ) -> Result<SchurConditionalTransform, SbiError> {
        let d = self.joint_dim;
        if z_obs.len() != d {
            return Err(SbiError::DimensionMismatch {
                expected: d,
                actual: z_obs.len(),
            });
        }
        if target_indices.is_empty() {
            return Err(SbiError::InvalidConfig {
                detail: "target_indices must be non-empty".to_owned(),
            });
        }
        let mut seen = vec![0_u8; d];
        for &c in cond_indices {
            if c >= d {
                return Err(SbiError::InvalidConfig {
                    detail: format!("cond index {c} out of bounds 0..{d}"),
                });
            }
            if seen[c] != 0 {
                return Err(SbiError::InvalidConfig {
                    detail: format!("duplicate cond index {c}"),
                });
            }
            seen[c] = 1;
            if !z_obs[c].is_finite() {
                return Err(SbiError::NumericalFailure {
                    detail: format!("observed conditioning value z_obs[{c}] is non-finite"),
                });
            }
        }
        for &t in target_indices {
            if t >= d {
                return Err(SbiError::InvalidConfig {
                    detail: format!("target index {t} out of bounds 0..{d}"),
                });
            }
            if seen[t] == 1 {
                return Err(SbiError::InvalidConfig {
                    detail: format!("index {t} appears in both cond_indices and target_indices"),
                });
            }
            if seen[t] == 2 {
                return Err(SbiError::InvalidConfig {
                    detail: format!("duplicate target index {t}"),
                });
            }
            seen[t] = 2;
        }

        let nt = target_indices.len();
        let nc = cond_indices.len();
        let mut mu_t: Vec<f64> = target_indices.iter().map(|&i| self.mean[i]).collect();
        let mut sig_tt = vec![0.0_f64; nt * nt];
        for (a, &ta) in target_indices.iter().enumerate() {
            for (b, &tb) in target_indices.iter().enumerate() {
                sig_tt[a * nt + b] = self.cov[ta * d + tb];
            }
        }

        if nc == 0 {
            let chol_lower = factor_spd_lower(&sig_tt, nt)?;
            let log_det_whiten: f64 = -(0..nt).map(|i| chol_lower[i * nt + i].ln()).sum::<f64>();
            return Ok(SchurConditionalTransform {
                target_dim: nt,
                mean: mu_t,
                chol_lower,
                log_det_whiten,
            });
        }

        let mut sig_cc = vec![0.0_f64; nc * nc];
        for (a, &ca) in cond_indices.iter().enumerate() {
            for (b, &cb) in cond_indices.iter().enumerate() {
                sig_cc[a * nc + b] = self.cov[ca * d + cb];
            }
        }
        let l_cc = factor_spd_lower(&sig_cc, nc)?;
        let diff_c: Vec<f64> = cond_indices
            .iter()
            .map(|&c| z_obs[c] - self.mean[c])
            .collect();
        let sol_c = solve_lower_t(&l_cc, nc, &solve_lower(&l_cc, nc, &diff_c));

        // Update mu_{T|C} = mu_T + Sigma_{TC} Sigma_{CC}^{-1} (z_C - mu_C)
        for (a, &ta) in target_indices.iter().enumerate() {
            let mut shift = 0.0_f64;
            for (b, &cb) in cond_indices.iter().enumerate() {
                shift += self.cov[ta * d + cb] * sol_c[b];
            }
            mu_t[a] += shift;
        }

        // Compute V = L_{CC}^{-1} Sigma_{CT} (nc x nt) so Sigma_{T|C} = Sigma_{TT} - V^T V
        let mut v_cols = vec![0.0_f64; nt * nc];
        for (a, &ta) in target_indices.iter().enumerate() {
            let col_ct: Vec<f64> = cond_indices
                .iter()
                .map(|&cb| self.cov[cb * d + ta])
                .collect();
            let v_a = solve_lower(&l_cc, nc, &col_ct);
            v_cols[a * nc..(a + 1) * nc].copy_from_slice(&v_a);
        }
        for a in 0..nt {
            for b in 0..=a {
                let mut dot = 0.0_f64;
                for k in 0..nc {
                    dot += v_cols[a * nc + k] * v_cols[b * nc + k];
                }
                let val = sig_tt[a * nt + b] - dot;
                sig_tt[a * nt + b] = val;
                sig_tt[b * nt + a] = val;
            }
        }

        let chol_lower = factor_spd_lower(&sig_tt, nt)?;
        let log_det_whiten: f64 = -(0..nt).map(|i| chol_lower[i * nt + i].ln()).sum::<f64>();
        Ok(SchurConditionalTransform {
            target_dim: nt,
            mean: mu_t,
            chol_lower,
            log_det_whiten,
        })
    }

    /// Standard SBI convenience conditional `T_0(w_theta | y_obs)` where `cond = theta_dim..joint_dim`
    /// and `target = 0..theta_dim`.
    ///
    /// # Errors
    /// Returns [`SbiError`] if `y_obs.len() != joint_dim - theta_dim` or contains non-finite values.
    pub fn condition_standard_sbi(
        &self,
        y_obs: &[f64],
    ) -> Result<SchurConditionalTransform, SbiError> {
        let obs_dim = self.joint_dim - self.theta_dim;
        if y_obs.len() != obs_dim {
            return Err(SbiError::DimensionMismatch {
                expected: obs_dim,
                actual: y_obs.len(),
            });
        }
        let mut z_full = vec![0.0_f64; self.joint_dim];
        z_full[self.theta_dim..].copy_from_slice(y_obs);
        let cond: Vec<usize> = (self.theta_dim..self.joint_dim).collect();
        let target: Vec<usize> = (0..self.theta_dim).collect();
        self.condition_on_mask(&z_full, &cond, &target)
    }
}

/// Train-only exact analytical LOO-GCV Ridge-Cholesky Stage-0 residual transport `T_0(u | x)`
/// (`ArtifactCapability::NormalizedPosterior`).
///
/// Fits `W* = (X_c^T X_c + lambda* I)^{-1} X_c^T U_c` strictly on `Train` in pure `f64` using
/// cyclic Jacobi eigendecomposition of `G = (1/N) X_c^T X_c` and closed-form Generalized
/// Cross-Validation (`GCV(lambda)`) over a scale-invariant log grid plus `lambda = +inf`
/// (`W = 0`). Automatically solves linear-Gaussian / PDE inverse problems in zero gradient steps
/// while shrinking `W -> 0` on purely nonlinear tasks (e.g. XOR / SLCP).
///
/// Forward whitening: `z = L_res^{-1} (u - mu_u - (x - mu_x) W*)` with exact constant
/// `log |det J| = -sum_i log L_res[i, i]`.
/// Inverse mapping:   `u = mu_u + (x - mu_x) W* + L_res z` with exact `log |det J^{-1}| = -log |det J|`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Stage0RidgeTransport {
    /// Parameter dimension `d_theta >= 1`.
    pub param_dim: usize,
    /// Observation dimension `d_obs >= 1`.
    pub obs_dim: usize,
    /// Train mean of `u` (`[param_dim]`).
    pub mean_u: Vec<f64>,
    /// Train mean of `x` (`[obs_dim]`).
    pub mean_x: Vec<f64>,
    /// LOO-GCV Ridge regression weights `W*` (`[obs_dim * param_dim]`, row-major `[obs_dim, param_dim]`).
    pub weight: Vec<f64>,
    /// Lower-triangular Cholesky factor `L_res` of residual covariance (`[param_dim * param_dim]`).
    pub chol_lower: Vec<f64>,
    /// Exact constant whitening log-determinant `-sum_i log L_res[i, i]`.
    pub log_det_whiten: f64,
    /// Selected LOO-GCV ridge penalty (`None` when `lambda = +inf`, i.e., `W* = 0`).
    pub selected_ridge: Option<f64>,
}

/// Pure-`f64` cyclic Jacobi eigendecomposition of an `n x n` symmetric matrix `A = V diag(e) V^T`.
/// Returns `(eigenvalues: [n], eigenvectors_row_major: [n * n])` where column `k` of `V` is the
/// unit eigenvector for `eigenvalues[k]`.
fn jacobi_sym_eigen(sym: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let v = 0.5 * (sym[i * n + j] + sym[j * n + i]);
            a[i * n + j] = v;
            a[j * n + i] = v;
        }
    }
    let mut v = vec![0.0_f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    let diag_scale = (0..n).map(|i| a[i * n + i].abs()).fold(0.0_f64, f64::max);
    let tol = (diag_scale * 1e-13).max(1e-30);
    for _sweep in 0..64 {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq <= tol {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for k in 0..n {
                    if k == p || k == q {
                        continue;
                    }
                    let akp = a[k * n + p];
                    let akq = a[k * n + q];
                    let np = c * akp - s * akq;
                    let nq = s * akp + c * akq;
                    a[k * n + p] = np;
                    a[p * n + k] = np;
                    a[k * n + q] = nq;
                    a[q * n + k] = nq;
                }
                for k in 0..n {
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
        if max_off <= tol {
            break;
        }
    }
    let eigs = (0..n).map(|i| a[i * n + i].max(0.0)).collect();
    (eigs, v)
}

impl Stage0RidgeTransport {
    /// Fit LOO-GCV Ridge-Cholesky `T_0(u | x)` strictly on `Train` pairs `(u_rows, x_rows)`.
    ///
    /// # Errors
    /// Returns [`SbiError`] on invalid dimensions, `< 2` rows, non-finite values, or Cholesky failure.
    pub fn fit_train_only(
        u_rows: &[Vec<f64>],
        x_rows: &[Vec<f64>],
        ridge_floor: f64,
    ) -> Result<Self, SbiError> {
        let n = u_rows.len();
        if n < 2 || x_rows.len() != n {
            return Err(SbiError::InsufficientData {
                detail: format!(
                    "Stage0RidgeTransport requires >= 2 matched rows, got u={n}, x={}",
                    x_rows.len()
                ),
            });
        }
        let param_dim = u_rows[0].len();
        let obs_dim = x_rows[0].len();
        if param_dim == 0 || obs_dim == 0 {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "Stage0RidgeTransport requires param_dim >= 1 and obs_dim >= 1 (got {param_dim}, {obs_dim})"
                ),
            });
        }
        if !ridge_floor.is_finite() || ridge_floor <= 0.0 {
            return Err(SbiError::InvalidConfig {
                detail: format!("invalid ridge_floor={ridge_floor}"),
            });
        }
        for (i, (u, x)) in u_rows.iter().zip(x_rows.iter()).enumerate() {
            if u.len() != param_dim || x.len() != obs_dim {
                return Err(SbiError::DimensionMismatch {
                    expected: param_dim + obs_dim,
                    actual: u.len() + x.len(),
                });
            }
            if !u.iter().all(|v| v.is_finite()) || !x.iter().all(|v| v.is_finite()) {
                return Err(SbiError::NumericalFailure {
                    detail: format!("non-finite entry at row {i} in Stage0RidgeTransport"),
                });
            }
        }

        let inv_n = 1.0 / (n as f64);
        let mut mean_u = vec![0.0_f64; param_dim];
        let mut mean_x = vec![0.0_f64; obs_dim];
        for (u, x) in u_rows.iter().zip(x_rows.iter()) {
            for j in 0..param_dim {
                mean_u[j] += u[j] * inv_n;
            }
            for i in 0..obs_dim {
                mean_x[i] += x[i] * inv_n;
            }
        }

        // Gram G = (1/N) X_c^T X_c, cross-cov C = (1/N) X_c^T U_c, and tr_uu = (1/N) ||U_c||_F^2
        let mut gram = vec![0.0_f64; obs_dim * obs_dim];
        let mut cross = vec![0.0_f64; obs_dim * param_dim];
        let mut tr_uu = 0.0_f64;
        let mut dx = vec![0.0_f64; obs_dim];
        let mut du = vec![0.0_f64; param_dim];
        for (u, x) in u_rows.iter().zip(x_rows.iter()) {
            for i in 0..obs_dim {
                dx[i] = x[i] - mean_x[i];
            }
            for j in 0..param_dim {
                du[j] = u[j] - mean_u[j];
                tr_uu += du[j] * du[j] * inv_n;
            }
            for a in 0..obs_dim {
                let dxa = dx[a] * inv_n;
                for b in 0..=a {
                    gram[a * obs_dim + b] += dxa * dx[b];
                }
                for j in 0..param_dim {
                    cross[a * param_dim + j] += dxa * du[j];
                }
            }
        }
        for a in 0..obs_dim {
            for b in 0..a {
                gram[b * obs_dim + a] = gram[a * obs_dim + b];
            }
        }

        let (eigs, vecs) = jacobi_sym_eigen(&gram, obs_dim);
        let avg_eig = (eigs.iter().sum::<f64>() / (obs_dim as f64)).max(0.0);

        // Project P = V^T C ([obs_dim, param_dim]) and compute row squared norms ||P_k||^2
        let mut proj = vec![0.0_f64; obs_dim * param_dim];
        let mut p_norm2 = vec![0.0_f64; obs_dim];
        for k in 0..obs_dim {
            let mut n2 = 0.0_f64;
            for j in 0..param_dim {
                let mut acc = 0.0_f64;
                for i in 0..obs_dim {
                    acc += vecs[i * obs_dim + k] * cross[i * param_dim + j];
                }
                proj[k * param_dim + j] = acc;
                n2 += acc * acc;
            }
            p_norm2[k] = n2;
        }

        // Exact closed-form analytical LOO-GCV over 25-point scale-invariant log grid + W = 0
        let gcv_zero = tr_uu.max(1e-30);
        let mut best_gcv = gcv_zero * 0.999; // require >= 0.1% GCV improvement to accept nonzero W
        let mut selected_ridge: Option<f64> = None;
        if avg_eig > 1e-24 {
            for g_idx in 0..25 {
                let exp10 = -5.0 + 11.0 * (g_idx as f64) / 24.0;
                let lam = avg_eig * 10.0_f64.powf(exp10);
                let mut df = 0.0_f64;
                let mut explained = 0.0_f64;
                for k in 0..obs_dim {
                    let ek = eigs[k];
                    let denom_k = ek + lam;
                    df += ek / denom_k;
                    explained += p_norm2[k] * (ek + 2.0 * lam) / (denom_k * denom_k);
                }
                let mse = (tr_uu - explained).max(1e-30);
                let gcv_denom = (1.0 - df / (n as f64)).max(0.05);
                let gcv = mse / (gcv_denom * gcv_denom);
                if gcv.is_finite() && gcv < best_gcv {
                    best_gcv = gcv;
                    selected_ridge = Some(lam);
                }
            }
        }

        let mut weight = vec![0.0_f64; obs_dim * param_dim];
        if let Some(lam) = selected_ridge {
            for i in 0..obs_dim {
                for j in 0..param_dim {
                    let mut acc = 0.0_f64;
                    for k in 0..obs_dim {
                        acc += vecs[i * obs_dim + k] * (proj[k * param_dim + j] / (eigs[k] + lam));
                    }
                    weight[i * param_dim + j] = acc;
                }
            }
        }

        // Empirical residual covariance Sigma_res = cov(U_c - X_c W*) + scale-relative ridge floor
        let inv_df = 1.0 / ((n - 1) as f64);
        let mut cov_res = vec![0.0_f64; param_dim * param_dim];
        let mut res = vec![0.0_f64; param_dim];
        for (u, x) in u_rows.iter().zip(x_rows.iter()) {
            for i in 0..obs_dim {
                dx[i] = x[i] - mean_x[i];
            }
            for j in 0..param_dim {
                let mut pred = mean_u[j];
                if selected_ridge.is_some() {
                    for i in 0..obs_dim {
                        pred += dx[i] * weight[i * param_dim + j];
                    }
                }
                res[j] = u[j] - pred;
            }
            for a in 0..param_dim {
                for b in 0..=a {
                    cov_res[a * param_dim + b] += res[a] * res[b] * inv_df;
                }
            }
        }
        let mut avg_var = 0.0_f64;
        for a in 0..param_dim {
            avg_var += cov_res[a * param_dim + a];
            for b in 0..a {
                cov_res[b * param_dim + a] = cov_res[a * param_dim + b];
            }
        }
        let raw_avg_var = (avg_var / (param_dim as f64)).max(0.0);
        let scale_ref = if raw_avg_var > 0.0 { raw_avg_var } else { 1.0 };
        let eff_ridge = (ridge_floor * scale_ref).max(1e-30);
        for a in 0..param_dim {
            cov_res[a * param_dim + a] += eff_ridge;
        }

        let chol_lower = factor_spd_lower(&cov_res, param_dim)?;
        let log_det_whiten: f64 = -(0..param_dim)
            .map(|i| chol_lower[i * param_dim + i].ln())
            .sum::<f64>();

        Ok(Self {
            param_dim,
            obs_dim,
            mean_u,
            mean_x,
            weight,
            chol_lower,
            log_det_whiten,
            selected_ridge,
        })
    }

    fn conditional_mean(&self, x: &[f64]) -> Result<Vec<f64>, SbiError> {
        if x.len() != self.obs_dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.obs_dim,
                actual: x.len(),
            });
        }
        if !x.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: "non-finite observation x in Stage0RidgeTransport".to_owned(),
            });
        }
        let mut mu = self.mean_u.clone();
        if self.selected_ridge.is_some() {
            for (i, (&xi, &mxi)) in x.iter().zip(self.mean_x.iter()).enumerate() {
                let dxi = xi - mxi;
                let row = &self.weight[i * self.param_dim..(i + 1) * self.param_dim];
                for j in 0..self.param_dim {
                    mu[j] += dxi * row[j];
                }
            }
        }
        Ok(mu)
    }

    /// Exact `f64` forward whitening `z = L_res^{-1} (u - mu_u - (x - mu_x) W*)` and `log |det J|`.
    ///
    /// # Errors
    /// Returns [`SbiError`] on dimension mismatch or non-finite inputs.
    pub fn whiten_f64(&self, u: &[f64], x: &[f64]) -> Result<(Vec<f64>, f64), SbiError> {
        if u.len() != self.param_dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.param_dim,
                actual: u.len(),
            });
        }
        if !u.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: "non-finite u in Stage0RidgeTransport::whiten_f64".to_owned(),
            });
        }
        let mu = self.conditional_mean(x)?;
        let diff: Vec<f64> = u.iter().zip(mu.iter()).map(|(a, b)| a - b).collect();
        let z = solve_lower(&self.chol_lower, self.param_dim, &diff);
        Ok((z, self.log_det_whiten))
    }

    /// Exact `f64` inverse unwhitening `u = mu_u + (x - mu_x) W* + L_res z` and `log |det J^{-1}|`.
    ///
    /// # Errors
    /// Returns [`SbiError`] on dimension mismatch or non-finite inputs.
    pub fn unwhiten_f64(&self, z: &[f64], x: &[f64]) -> Result<(Vec<f64>, f64), SbiError> {
        if z.len() != self.param_dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.param_dim,
                actual: z.len(),
            });
        }
        if !z.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: "non-finite z in Stage0RidgeTransport::unwhiten_f64".to_owned(),
            });
        }
        let mut u = self.conditional_mean(x)?;
        let d = self.param_dim;
        for i in 0..d {
            let mut acc = 0.0_f64;
            for j in 0..=i {
                acc += self.chol_lower[i * d + j] * z[j];
            }
            u[i] += acc;
        }
        Ok((u, -self.log_det_whiten))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage0_schur_transport_exact_roundtrip_and_missing_corruption_invariance() {
        // Generate correlated 6D joint samples (3 theta + 3 obs)
        let n = 400;
        let d = 6;
        let mut z = Vec::with_capacity(n * d);
        for i in 0..n {
            let t = ((i as f64) / (n as f64) - 0.5) * 3.0;
            let s = ((i * 7 % 97) as f64 / 97.0 - 0.5) * 2.0;
            let r = ((i * 13 % 89) as f64 / 89.0 - 0.5) * 2.0;
            let th0 = t;
            let th1 = 0.6 * t + 0.5 * s;
            let th2 = -0.3 * s + 0.7 * r;
            let y0 = th0 + 0.2 * r;
            let y1 = th1 - 0.2 * t + 0.15 * s;
            let y2 = th2 + 0.25 * (i % 5) as f64 - 0.5;
            z.extend_from_slice(&[th0, th1, th2, y0, y1, y2]);
        }
        let tr =
            Stage0SchurTransport::fit_train_joint(&z, n, d, 3, &Stage0TransportConfig::default())
                .unwrap();

        // Arbitrary mask: observe [1, 3, 5], target [0, 2, 4]
        let clean_obs = [0.1, 0.4, -0.2, 0.5, 0.3, -0.1];
        let corrupt_obs = [f64::NAN, 0.4, f64::INFINITY, 0.5, -1e30, -0.1];
        let c1 = tr
            .condition_on_mask(&clean_obs, &[1, 3, 5], &[0, 2, 4])
            .unwrap();
        let c2 = tr
            .condition_on_mask(&corrupt_obs, &[1, 3, 5], &[0, 2, 4])
            .unwrap();
        // Exact bit-identical invariance under arbitrary NaN/Inf/extreme corruption of unobserved coords
        assert_eq!(c1.mean, c2.mean);
        assert_eq!(c1.chol_lower, c2.chol_lower);
        assert_eq!(c1.log_det_whiten, c2.log_det_whiten);

        // Exact round-trip and Jacobian cancellation
        let query = [0.25, -0.4, 0.15];
        let (eps, ld_fwd) = c1.whiten_f64(&query).unwrap();
        let (rec, ld_inv) = c1.unwhiten_f64(&eps).unwrap();
        assert!((ld_fwd + ld_inv).abs() < 1e-12);
        for (a, b) in query.iter().zip(rec.iter()) {
            assert!((a - b).abs() < 1e-11);
        }
        assert!(c1.log_density_f64(&query).unwrap().is_finite());

        // Overlapping / non-finite observed coordinates fail closed
        assert!(tr.condition_on_mask(&clean_obs, &[1, 3], &[3, 4]).is_err());
        assert!(
            tr.condition_on_mask(&corrupt_obs, &[0, 3], &[2, 4])
                .is_err()
        );

        // Burn tensor unwhitening parity with CPU f64
        let dev = Device::default();
        let eps_f32: Vec<f32> = eps.iter().map(|&v| v as f32).collect();
        let eps_t = Tensor::<1>::from_floats(eps_f32.as_slice(), &dev).reshape([1, 3]);
        let rec_t = c1.unwhiten_burn(eps_t);
        let rec_burn: Vec<f32> = rec_t.into_data().try_to_vec().unwrap();
        for (a, b) in rec.iter().zip(rec_burn.iter()) {
            assert!((*a as f32 - *b).abs() < 1e-4);
        }

        // Boolean mask wrapper parity with explicit index lists
        let c_bool = tr
            .condition_on_bool_mask(&corrupt_obs, &[false, true, false, true, false, true])
            .unwrap();
        assert_eq!(c1.mean, c_bool.mean);
        assert_eq!(c1.chol_lower, c_bool.chol_lower);

        // Scale-relative ridge & pivot floor work cleanly on tiny-scale data (std ~ 1e-4, var ~ 1e-8)
        let z_tiny: Vec<f64> = z.iter().map(|&v| v * 1e-4).collect();
        let tr_tiny = Stage0SchurTransport::fit_train_joint(
            &z_tiny,
            n,
            d,
            3,
            &Stage0TransportConfig::default(),
        )
        .unwrap();
        let c_tiny = tr_tiny
            .condition_on_bool_mask(
                &[f64::NAN, 0.4e-4, f64::INFINITY, 0.5e-4, -1e30, -0.1e-4],
                &[false, true, false, true, false, true],
            )
            .unwrap();
        // Relative scaling: tiny conditional Cholesky diagonal should be ~1e-4 * original
        for (a, b) in c1.chol_lower.iter().zip(c_tiny.chol_lower.iter()) {
            assert!(
                (a * 1e-4 - b).abs() < 1e-10,
                "scale-relative ridge mismatch: {} vs {}",
                a * 1e-4,
                b
            );
        }
    }

    #[test]
    fn stage0_ridge_loo_gcv_recovers_linear_signal_shrinks_nonlinear_and_inverts_exactly() {
        use numenomics_core::rng::{PhaseDomain, Substream};

        let mut rng = Substream::new(2027_0102, PhaseDomain::Pilot, 0x5249_4447, 0);
        let n = 400;
        let d_u = 4;
        let d_x = 6;

        // 1) Strongly linear inverse problem: u = A x + tiny noise
        let mut u_lin = Vec::with_capacity(n);
        let mut x_lin = Vec::with_capacity(n);
        for _ in 0..n {
            let x: Vec<f64> = (0..d_x).map(|_| rng.normal_f64()).collect();
            let u = vec![
                1.2 * x[0] - 0.5 * x[1] + 0.1 * rng.normal_f64(),
                -0.8 * x[2] + 0.4 * x[3] + 0.1 * rng.normal_f64(),
                0.7 * x[4] + 0.3 * x[0] + 0.1 * rng.normal_f64(),
                -0.6 * x[5] + 0.5 * x[1] + 0.1 * rng.normal_f64(),
            ];
            u_lin.push(u);
            x_lin.push(x);
        }
        let t0_lin = Stage0RidgeTransport::fit_train_only(&u_lin, &x_lin, 1e-4).unwrap();
        assert!(
            t0_lin.selected_ridge.is_some(),
            "LOO-GCV should select nonzero ridge weights on linear signal"
        );
        // Residual std should be ~0.1 (dramatically shrunk from marginal std ~1.3)
        for i in 0..d_u {
            assert!(
                t0_lin.chol_lower[i * d_u + i] < 0.25,
                "residual scale should shrink on linear task: {}",
                t0_lin.chol_lower[i * d_u + i]
            );
        }
        let (z, ld_f) = t0_lin.whiten_f64(&u_lin[0], &x_lin[0]).unwrap();
        let (u_rec, ld_i) = t0_lin.unwhiten_f64(&z, &x_lin[0]).unwrap();
        assert!((ld_f + ld_i).abs() < 1e-12);
        for (a, b) in u_lin[0].iter().zip(u_rec.iter()) {
            assert!((a - b).abs() < 1e-12);
        }

        // 2) Purely nonlinear symmetric XOR-like task (zero linear correlation): W should shrink ~0
        let mut u_xor = Vec::with_capacity(n);
        let mut x_xor = Vec::with_capacity(n);
        for _ in 0..n {
            let x: Vec<f64> = (0..d_x).map(|_| rng.normal_f64()).collect();
            let u = vec![
                x[0] * x[1] + 0.2 * rng.normal_f64(),
                x[2] * x[3] + 0.2 * rng.normal_f64(),
                x[4] * x[5] + 0.2 * rng.normal_f64(),
                x[0] * x[5] + 0.2 * rng.normal_f64(),
            ];
            u_xor.push(u);
            x_xor.push(x);
        }
        let t0_xor = Stage0RidgeTransport::fit_train_only(&u_xor, &x_xor, 1e-4).unwrap();
        let max_w = t0_xor
            .weight
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_w < 0.15,
            "LOO-GCV should shrink W toward 0 on purely nonlinear XOR signal, max_w={max_w}"
        );
    }
}
