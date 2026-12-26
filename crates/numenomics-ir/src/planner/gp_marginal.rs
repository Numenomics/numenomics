//! Exact hyperparameter-dependent latent-Gaussian GP marginalization and `O(N)` 1-D
//! Matérn state-space Kalman/RTS filtering and back-sampling.
//!
//! For a latent GP `f ~ N(m(theta), K(theta))` with Gaussian observations
//! `y | f, sigma ~ N(f, sigma^2 I)`:
//! - [`GpMarginalModel`] computes the exact dense `O(N^3)` marginal log-likelihood
//!   `ln N(y; m, K + sigma^2 I)`, exact reverse-mode adjoint gradients with respect to
//!   `(alpha, ell, sigma, m)`, and exact conditional [`GpMarginalModel::back_sample`] for
//!   `f | y, theta`.
//! - [`StateSpaceMatern`] implements the exact `O(N)` Markov state-space Kalman filter
//!   and exact Carter–Kohn / Rauch–Tung–Striebel (RTS) conditional back-sampler for 1-D
//!   Matérn-1/2 (state dim 1) and Matérn-3/2 (state dim 2) kernels.

use core::f64::consts::TAU;

use serde::{Deserialize, Serialize};

use crate::error::{IrError, IrResult};
use crate::linalg;
use crate::scalar::{Dual, Real};
use numenomics_core::rng::Substream;

use numenomics_core::special::HALF_LN_2PI;
const SQRT_3: f64 = 1.732_050_807_568_877_2;

/// Stationary isotropic covariance kernel family.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GpKernel {
    /// Squared-exponential (RBF): `alpha^2 * exp(-r^2 / (2 * ell^2))`.
    SquaredExponential,
    /// Matérn-1/2 (exponential / OU): `alpha^2 * exp(-r / ell)`.
    Matern12,
    /// Matérn-3/2: `alpha^2 * (1 + sqrt(3) * r / ell) * exp(-sqrt(3) * r / ell)`.
    Matern32,
}

impl GpKernel {
    /// Evaluate `k(r; alpha, ell)` for Euclidean distance `r >= 0`.
    #[must_use]
    pub fn eval_f64(self, r: f64, alpha: f64, ell: f64) -> f64 {
        let a2 = alpha * alpha;
        match self {
            Self::SquaredExponential => {
                let u = r / ell;
                a2 * (-0.5 * u * u).exp()
            }
            Self::Matern12 => a2 * (-r / ell).exp(),
            Self::Matern32 => {
                let u = SQRT_3 * r / ell;
                a2 * (1.0 + u) * (-u).exp()
            }
        }
    }

    /// Evaluate `k(sqrt(r2); alpha, ell)` from squared Euclidean distance `r2 >= 0`
    /// (avoids `sqrt` for [`Self::SquaredExponential`]).
    #[must_use]
    pub fn eval_sq_f64(self, r2: f64, alpha: f64, ell: f64) -> f64 {
        let a2 = alpha * alpha;
        match self {
            Self::SquaredExponential => a2 * (-0.5 * r2 / (ell * ell)).exp(),
            Self::Matern12 => a2 * (-r2.sqrt() / ell).exp(),
            Self::Matern32 => {
                let u = SQRT_3 * r2.sqrt() / ell;
                a2 * (1.0 + u) * (-u).exp()
            }
        }
    }

    /// Evaluate `(k, dk/dalpha, dk/dell)` for Euclidean distance `r >= 0`.
    #[must_use]
    pub fn eval_grad_f64(self, r: f64, alpha: f64, ell: f64) -> (f64, f64, f64) {
        let a2 = alpha * alpha;
        match self {
            Self::SquaredExponential => {
                let u = r / ell;
                let k = a2 * (-0.5 * u * u).exp();
                let dk_da = (2.0 / alpha) * k;
                let dk_dl = k * (r * r) / (ell * ell * ell);
                (k, dk_da, dk_dl)
            }
            Self::Matern12 => {
                let u = r / ell;
                let k = a2 * (-u).exp();
                let dk_da = (2.0 / alpha) * k;
                let dk_dl = k * r / (ell * ell);
                (k, dk_da, dk_dl)
            }
            Self::Matern32 => {
                let u = SQRT_3 * r / ell;
                let e = (-u).exp();
                let k = a2 * (1.0 + u) * e;
                let dk_da = (2.0 / alpha) * k;
                let dk_dl = a2 * (3.0 * r * r / (ell * ell * ell)) * e;
                (k, dk_da, dk_dl)
            }
        }
    }
}

/// Exact marginal log-likelihood and reverse-mode adjoint gradients.
#[derive(Clone, Debug, PartialEq)]
pub struct GpMarginalGrad {
    /// Exact `ln N(y; m, K(alpha, ell) + sigma^2 I)`.
    pub log_z: f64,
    /// `d ln Z / d alpha`.
    pub d_alpha: f64,
    /// `d ln Z / d ell`.
    pub d_ell: f64,
    /// `d ln Z / d sigma`.
    pub d_sigma: f64,
    /// `d ln Z / d m = (K + sigma^2 I)^{-1} (y - m)`.
    pub d_mean: Vec<f64>,
}

fn validate_hyperparams(alpha: f64, ell: f64, sigma: f64) -> IrResult<()> {
    if !(alpha.is_finite() && alpha > 0.0) {
        return Err(IrError::InvalidGraph(format!(
            "GP alpha must be finite and positive, got {alpha}"
        )));
    }
    if !(ell.is_finite() && ell > 0.0) {
        return Err(IrError::InvalidGraph(format!(
            "GP lengthscale ell must be finite and positive, got {ell}"
        )));
    }
    if !(sigma.is_finite() && sigma > 0.0) {
        return Err(IrError::InvalidGraph(format!(
            "GP noise sigma must be finite and positive, got {sigma}"
        )));
    }
    Ok(())
}

/// Dense `O(N^3)` exact latent-Gaussian GP marginalization model.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GpMarginalModel {
    /// Row-major inputs of shape `n * input_dim`.
    pub xs: Vec<f64>,
    /// Number of observations `N`.
    pub n: usize,
    /// Input feature dimension `D`.
    pub input_dim: usize,
    /// Observed targets `y` of length `N`.
    pub y: Vec<f64>,
    /// Kernel family.
    pub kernel: GpKernel,
    /// Cached row-major `n * n` pairwise squared Euclidean distances (recomputed lazily
    /// if deserialized without it).
    #[serde(skip)]
    dist_sq: Vec<f64>,
}

impl GpMarginalModel {
    /// Construct a GP marginal model from row-major inputs `xs` (`n * input_dim`) and `y` (`n`).
    ///
    /// # Errors
    /// Returns [`IrError::DimensionMismatch`] or [`IrError::InvalidGraph`] on invalid shapes.
    pub fn new(xs: Vec<f64>, input_dim: usize, y: Vec<f64>, kernel: GpKernel) -> IrResult<Self> {
        let n = y.len();
        if n == 0 || input_dim == 0 {
            return Err(IrError::InvalidGraph(
                "GP model requires n > 0 and input_dim > 0".into(),
            ));
        }
        if xs.len() != n * input_dim {
            return Err(IrError::DimensionMismatch {
                expected: n * input_dim,
                actual: xs.len(),
            });
        }
        let mut dist_sq = vec![0.0; n * n];
        for i in 0..n {
            let a = &xs[i * input_dim..(i + 1) * input_dim];
            for j in 0..i {
                let b = &xs[j * input_dim..(j + 1) * input_dim];
                let mut s2 = 0.0;
                for (&ai, &bi) in a.iter().zip(b) {
                    let d = ai - bi;
                    s2 += d * d;
                }
                dist_sq[i * n + j] = s2;
                dist_sq[j * n + i] = s2;
            }
        }
        Ok(Self {
            xs,
            n,
            input_dim,
            y,
            kernel,
            dist_sq,
        })
    }

    #[inline]
    fn pair_dist_sq(&self, i: usize, j: usize) -> f64 {
        if self.dist_sq.len() == self.n * self.n {
            return self.dist_sq[i * self.n + j];
        }
        let a = &self.xs[i * self.input_dim..(i + 1) * self.input_dim];
        let b = &self.xs[j * self.input_dim..(j + 1) * self.input_dim];
        let mut s2 = 0.0;
        for (&ai, &bi) in a.iter().zip(b) {
            let d = ai - bi;
            s2 += d * d;
        }
        s2
    }

    fn residual(&self, mean: Option<&[f64]>) -> IrResult<Vec<f64>> {
        match mean {
            Some(m) => {
                if m.len() != self.n {
                    return Err(IrError::DimensionMismatch {
                        expected: self.n,
                        actual: m.len(),
                    });
                }
                Ok(self.y.iter().zip(m).map(|(&yi, &mi)| yi - mi).collect())
            }
            None => Ok(self.y.clone()),
        }
    }

    fn build_kernel_mat(&self, alpha: f64, ell: f64) -> Vec<f64> {
        let n = self.n;
        let mut k_mat = vec![0.0; n * n];
        let a2 = alpha * alpha;
        let has_cache = self.dist_sq.len() == n * n;
        match self.kernel {
            GpKernel::SquaredExponential => {
                let neg_inv_2ell2 = -0.5 / (ell * ell);
                for i in 0..n {
                    k_mat[i * n + i] = a2;
                    for j in 0..i {
                        let r2 = if has_cache {
                            self.dist_sq[i * n + j]
                        } else {
                            self.pair_dist_sq(i, j)
                        };
                        let k = a2 * (r2 * neg_inv_2ell2).exp();
                        k_mat[i * n + j] = k;
                        k_mat[j * n + i] = k;
                    }
                }
            }
            GpKernel::Matern12 | GpKernel::Matern32 => {
                for i in 0..n {
                    k_mat[i * n + i] = a2;
                    for j in 0..i {
                        let r2 = if has_cache {
                            self.dist_sq[i * n + j]
                        } else {
                            self.pair_dist_sq(i, j)
                        };
                        let k = self.kernel.eval_sq_f64(r2, alpha, ell);
                        k_mat[i * n + j] = k;
                        k_mat[j * n + i] = k;
                    }
                }
            }
        }
        k_mat
    }

    fn build_cov(&self, alpha: f64, ell: f64, sigma: f64) -> Vec<f64> {
        let n = self.n;
        let mut c = self.build_kernel_mat(alpha, ell);
        let s2 = sigma * sigma;
        for i in 0..n {
            c[i * n + i] += s2;
        }
        c
    }

    /// Exact marginal log-density `ln N(y; m, K(alpha, ell) + sigma^2 I)`.
    ///
    /// # Errors
    /// Returns [`IrError`] if hyperparameters are non-positive or Cholesky fails.
    pub fn marginal_log_density(
        &self,
        mean: Option<&[f64]>,
        alpha: f64,
        ell: f64,
        sigma: f64,
    ) -> IrResult<f64> {
        validate_hyperparams(alpha, ell, sigma)?;
        let mut v = self.residual(mean)?;
        let mut l = self.build_cov(alpha, ell, sigma);
        linalg::cholesky_f64(&mut l, self.n)?;
        linalg::solve_lower(&l, self.n, &mut v);
        let quad: f64 = v.iter().map(|&x| x * x).sum();
        let mut half_log_det = 0.0;
        for i in 0..self.n {
            half_log_det += l[i * self.n + i].ln();
        }
        Ok(-0.5 * quad - half_log_det - (self.n as f64) * HALF_LN_2PI)
    }

    /// Exact marginal log-density and reverse-mode adjoint gradients `d ln Z / d(alpha, ell, sigma, m)`.
    ///
    /// # Errors
    /// Returns [`IrError`] if hyperparameters are non-positive or Cholesky fails.
    pub fn marginal_log_density_grad(
        &self,
        mean: Option<&[f64]>,
        alpha: f64,
        ell: f64,
        sigma: f64,
    ) -> IrResult<GpMarginalGrad> {
        validate_hyperparams(alpha, ell, sigma)?;
        let n = self.n;
        let mut v = self.residual(mean)?;
        let k_mat = self.build_kernel_mat(alpha, ell);
        let mut l = k_mat.clone();
        let s2 = sigma * sigma;
        for i in 0..n {
            l[i * n + i] += s2;
        }
        linalg::cholesky_f64(&mut l, n)?;
        linalg::solve_lower(&l, n, &mut v);
        let quad: f64 = v.iter().map(|&x| x * x).sum();
        let mut half_log_det = 0.0;
        for i in 0..n {
            half_log_det += l[i * n + i].ln();
        }
        let log_z = -0.5 * quad - half_log_det - (n as f64) * HALF_LN_2PI;

        let mut beta = v;
        linalg::solve_upper_t(&l, n, &mut beta);
        let mut c_inv = vec![0.0; n * n];
        linalg::chol_inverse_sym(&l, n, &mut c_inv);

        // Reuse `K` and cached `dist_sq` to avoid recomputing kernel exponentials.
        let mut d_alpha_sum = 0.0;
        let mut d_ell_sum = 0.0;
        let mut tr_c_inv = 0.0;
        let mut beta_sq = 0.0;
        let a2 = alpha * alpha;
        let has_cache = self.dist_sq.len() == n * n;
        for i in 0..n {
            let bi = beta[i];
            let cii = c_inv[i * n + i];
            tr_c_inv += cii;
            beta_sq += bi * bi;
            d_alpha_sum += 0.5 * (bi * bi - cii) * a2;
            let k_row = &k_mat[i * n..(i + 1) * n];
            let cinv_row = &c_inv[i * n..(i + 1) * n];
            for j in 0..i {
                let adj_ij = bi * beta[j] - cinv_row[j];
                let k_ij = k_row[j];
                d_alpha_sum += adj_ij * k_ij;
                let r2 = if has_cache {
                    self.dist_sq[i * n + j]
                } else {
                    self.pair_dist_sq(i, j)
                };
                match self.kernel {
                    GpKernel::SquaredExponential => {
                        d_ell_sum += adj_ij * k_ij * r2;
                    }
                    GpKernel::Matern12 => {
                        d_ell_sum += adj_ij * k_ij * r2.sqrt();
                    }
                    GpKernel::Matern32 => {
                        let r = r2.sqrt();
                        let u = SQRT_3 * r / ell;
                        d_ell_sum += adj_ij * k_ij * (r2 / (1.0 + u));
                    }
                }
            }
        }
        let d_alpha = (2.0 / alpha) * d_alpha_sum;
        let d_ell = match self.kernel {
            GpKernel::SquaredExponential => d_ell_sum / (ell * ell * ell),
            GpKernel::Matern12 => d_ell_sum / (ell * ell),
            GpKernel::Matern32 => 3.0 * d_ell_sum / (ell * ell * ell),
        };
        let d_sigma = sigma * (beta_sq - tr_c_inv);

        Ok(GpMarginalGrad {
            log_z,
            d_alpha,
            d_ell,
            d_sigma,
            d_mean: beta,
        })
    }

    /// Exact conditional mean and covariance `(mu_{f|y}, Sigma_{f|y})` of `f | y, theta`.
    ///
    /// Uses the exact identities `mu_{f|y} = y - sigma^2 beta` and
    /// `Sigma_{f|y} = sigma^2 I - sigma^4 C^{-1}` when `sigma <= 4 * alpha` (losing at most
    /// ~4 bits relative to `alpha^2`), and falls back to the unconditionally PSD Cholesky
    /// TRSM/SYRK factorization `V = L^{-1} K`, `Sigma_{f|y} = K - V^T V` in high-noise
    /// regimes (`sigma > 4 * alpha`) to prevent catastrophic cancellation.
    ///
    /// # Errors
    /// Returns [`IrError`] if hyperparameters are non-positive or Cholesky fails.
    pub fn conditional(
        &self,
        mean: Option<&[f64]>,
        alpha: f64,
        ell: f64,
        sigma: f64,
    ) -> IrResult<(Vec<f64>, Vec<f64>)> {
        validate_hyperparams(alpha, ell, sigma)?;
        let n = self.n;
        let r = self.residual(mean)?;
        let s2 = sigma * sigma;

        if sigma <= 4.0 * alpha {
            let mut l = self.build_cov(alpha, ell, sigma);
            linalg::cholesky_f64(&mut l, n)?;

            let mut beta = r.clone();
            linalg::solve_lower(&l, n, &mut beta);
            linalg::solve_upper_t(&l, n, &mut beta);

            let cond_mean: Vec<f64> = match mean {
                Some(m) => (0..n).map(|i| m[i] + (r[i] - s2 * beta[i])).collect(),
                None => (0..n).map(|i| self.y[i] - s2 * beta[i]).collect(),
            };

            let mut c_inv = vec![0.0; n * n];
            linalg::chol_inverse_sym(&l, n, &mut c_inv);

            let s4 = s2 * s2;
            let mut cond_cov = vec![0.0; n * n];
            for i in 0..n {
                cond_cov[i * n + i] = s2 - s4 * c_inv[i * n + i];
                for j in 0..i {
                    let v = -s4 * c_inv[i * n + j];
                    cond_cov[i * n + j] = v;
                    cond_cov[j * n + i] = v;
                }
            }
            return Ok((cond_mean, cond_cov));
        }

        // High-noise regime (`sigma > 4 * alpha`): avoid cancellation in `sigma^2 I - sigma^4 C^{-1}`
        // via exact `mu = m + K beta` and `Sigma = K - V^T V` where `L V = K`.
        let k_mat = self.build_kernel_mat(alpha, ell);
        let mut l = k_mat.clone();
        for i in 0..n {
            l[i * n + i] += s2;
        }
        linalg::cholesky_f64(&mut l, n)?;

        let mut beta = r;
        linalg::solve_lower(&l, n, &mut beta);
        linalg::solve_upper_t(&l, n, &mut beta);

        let mut cond_mean = vec![0.0; n];
        for i in 0..n {
            let k_row = &k_mat[i * n..(i + 1) * n];
            let mut s = mean.map_or(0.0, |m| m[i]);
            for (&kij, &bj) in k_row.iter().zip(&beta) {
                s += kij * bj;
            }
            cond_mean[i] = s;
        }

        let mut cond_cov = k_mat;
        #[cfg(feature = "faer")]
        {
            use faer::linalg::matmul::triangular::{BlockStructure, matmul as tri_matmul};
            use faer::linalg::triangular_solve::solve_lower_triangular_in_place;
            use faer::{Accum, MatMut, MatRef, Par};

            let mut v_mat = cond_cov.clone();
            solve_lower_triangular_in_place(
                MatRef::from_row_major_slice(&l, n, n),
                MatMut::from_row_major_slice_mut(&mut v_mat, n, n),
                Par::Seq,
            );
            let v_ref = MatRef::from_row_major_slice(&v_mat, n, n);
            tri_matmul(
                MatMut::from_row_major_slice_mut(&mut cond_cov, n, n),
                BlockStructure::TriangularLower,
                Accum::Add,
                v_ref.transpose(),
                BlockStructure::Rectangular,
                v_ref,
                BlockStructure::Rectangular,
                -1.0,
                Par::Seq,
            );
            for i in 0..n {
                for j in 0..i {
                    cond_cov[j * n + i] = cond_cov[i * n + j];
                }
            }
        }
        #[cfg(not(feature = "faer"))]
        {
            // Store V^T row-major: row `j` holds `L^{-1} K_{:, j}` (equal to `L^{-1} K_{j, :}`).
            let mut vt = cond_cov.clone();
            for j in 0..n {
                linalg::solve_lower(&l, n, &mut vt[j * n..(j + 1) * n]);
            }
            for i in 0..n {
                let vi = &vt[i * n..(i + 1) * n];
                for j in 0..=i {
                    let vj = &vt[j * n..(j + 1) * n];
                    let mut dot = 0.0;
                    for (&a, &b) in vi.iter().zip(vj) {
                        dot += a * b;
                    }
                    let val = cond_cov[i * n + j] - dot;
                    cond_cov[i * n + j] = val;
                    cond_cov[j * n + i] = val;
                }
            }
        }
        Ok((cond_mean, cond_cov))
    }

    /// Exact conditional back-sampler drawing `f | y, alpha, ell, sigma` via Matheron's rule
    /// and pivoted Cholesky without artificial jitter.
    ///
    /// # Errors
    /// Returns [`IrError`] if hyperparameters are invalid or Cholesky fails.
    pub fn back_sample(
        &self,
        mean: Option<&[f64]>,
        alpha: f64,
        ell: f64,
        sigma: f64,
        rng: &mut Substream,
    ) -> IrResult<Vec<f64>> {
        validate_hyperparams(alpha, ell, sigma)?;
        let _ = self.residual(mean)?;
        let n = self.n;

        let k_mat = self.build_kernel_mat(alpha, ell);
        let mut l_c = k_mat.clone();
        let s2 = sigma * sigma;
        for i in 0..n {
            l_c[i * n + i] += s2;
        }
        linalg::cholesky_f64(&mut l_c, n)?;

        // Deduplicate exact coincident inputs (dist_sq == 0) before pivoted Cholesky so duplicate
        // rows never enter factorization and remain bitwise identical throughout sampling.
        let mut unique_idx: Vec<usize> = Vec::with_capacity(n);
        let mut rep: Vec<usize> = Vec::with_capacity(n);
        for i in 0..n {
            if let Some(u) = unique_idx
                .iter()
                .position(|&j| self.pair_dist_sq(i, j) == 0.0)
            {
                rep.push(u);
            } else {
                rep.push(unique_idx.len());
                unique_idx.push(i);
            }
        }
        let m = unique_idx.len();
        let mut l_u = vec![0.0; m * m];
        let mut diag: Vec<f64> = (0..m)
            .map(|u| k_mat[unique_idx[u] * n + unique_idx[u]])
            .collect();
        let mut perm: Vec<usize> = (0..m).collect();
        let mut rank = 0;
        for r in 0..m {
            let mut best_k = r;
            let mut best_d = diag[perm[r]];
            for k in (r + 1)..m {
                let d = diag[perm[k]];
                if d > best_d {
                    best_d = d;
                    best_k = k;
                }
            }
            if !(best_d.is_finite() && best_d > 0.0) {
                break;
            }
            perm.swap(r, best_k);
            let piv = perm[r];
            let l_rr = best_d.sqrt();
            l_u[piv * m + r] = l_rr;
            let piv_orig = unique_idx[piv];
            for k in (r + 1)..m {
                let u = perm[k];
                let mut dot = 0.0;
                for s in 0..r {
                    dot += l_u[piv * m + s] * l_u[u * m + s];
                }
                let l_ur = (k_mat[unique_idx[u] * n + piv_orig] - dot) / l_rr;
                l_u[u * m + r] = l_ur;
                diag[u] -= l_ur * l_ur;
            }
            rank = r + 1;
        }

        let z_prior: Vec<f64> = (0..rank).map(|_| rng.normal_f64()).collect();
        let mut f_prior_u = vec![0.0; m];
        for u in 0..m {
            let mut s = 0.0;
            for r in 0..rank {
                s += l_u[u * m + r] * z_prior[r];
            }
            f_prior_u[u] = s;
        }
        let f_prior: Vec<f64> = (0..n)
            .map(|i| mean.map_or(0.0, |mu| mu[i]) + f_prior_u[rep[i]])
            .collect();

        // Matheron's rule: f_cond = f_prior + K (K + sigma^2 I)^{-1} (y - f_prior - eps).
        let mut w: Vec<f64> = (0..n)
            .map(|i| self.y[i] - f_prior[i] - sigma * rng.normal_f64())
            .collect();
        linalg::solve_lower(&l_c, n, &mut w);
        linalg::solve_upper_t(&l_c, n, &mut w);

        let mut out = f_prior;
        for i in 0..n {
            let mut s = 0.0;
            for j in 0..n {
                s += k_mat[i * n + j] * w[j];
            }
            out[i] += s;
        }
        Ok(out)
    }
}

/// Exact `O(N)` Markov state-space Kalman filter and RTS conditional back-sampler for
/// 1-D Matérn-1/2 and Matérn-3/2 kernels.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StateSpaceMatern {
    t_sorted: Vec<f64>,
    y_sorted: Vec<f64>,
    perm: Vec<usize>,
    kernel: GpKernel,
}

impl StateSpaceMatern {
    /// Construct a 1-D Matérn state-space model from `(t, y)` and `kernel` (`Matern12` or `Matern32`).
    ///
    /// Inputs `t` need not be sorted; sorting is handled internally and inverted in `back_sample`.
    ///
    /// # Errors
    /// Returns [`IrError`] on length mismatch, empty inputs, or unsupported kernel.
    pub fn new(t: &[f64], y: &[f64], kernel: GpKernel) -> IrResult<Self> {
        if t.is_empty() || t.len() != y.len() {
            return Err(IrError::DimensionMismatch {
                expected: t.len(),
                actual: y.len(),
            });
        }
        if !matches!(kernel, GpKernel::Matern12 | GpKernel::Matern32) {
            return Err(IrError::InvalidGraph(
                "StateSpaceMatern supports Matern12 and Matern32 only".into(),
            ));
        }
        let mut perm: Vec<usize> = (0..t.len()).collect();
        perm.sort_by(|&a, &b| t[a].total_cmp(&t[b]));
        let t_sorted: Vec<f64> = perm.iter().map(|&i| t[i]).collect();
        let y_sorted: Vec<f64> = perm.iter().map(|&i| y[i]).collect();
        Ok(Self {
            t_sorted,
            y_sorted,
            perm,
            kernel,
        })
    }

    /// Exact `O(N)` Kalman marginal log-density generic over [`Real`] (`f64` or `Dual<f64>`).
    ///
    /// # Errors
    /// Returns [`IrError`] if hyperparameters are non-positive or `mean` length mismatches.
    pub fn kalman_log_density<T: Real>(
        &self,
        mean: Option<&[T]>,
        alpha: &T,
        ell: &T,
        sigma: &T,
    ) -> IrResult<T> {
        validate_hyperparams(alpha.value(), ell.value(), sigma.value())?;
        if let Some(m) = mean
            && m.len() != self.t_sorted.len()
        {
            return Err(IrError::DimensionMismatch {
                expected: self.t_sorted.len(),
                actual: m.len(),
            });
        }
        match self.kernel {
            GpKernel::Matern12 => self.kalman_m12(mean, alpha, ell, sigma),
            GpKernel::Matern32 => self.kalman_m32(mean, alpha, ell, sigma),
            GpKernel::SquaredExponential => unreachable!(),
        }
    }

    fn kalman_m12<T: Real>(
        &self,
        mean: Option<&[T]>,
        alpha: &T,
        ell: &T,
        sigma: &T,
    ) -> IrResult<T> {
        let p_inf = alpha.sq();
        let s2 = sigma.sq();
        let inv_ell = ell.recip();
        let mut m = T::cst(0.0);
        let mut p = p_inf.clone();
        let mut log_z = T::cst(0.0);
        let half = T::cst(0.5);
        let ln_2pi = T::cst(TAU.ln());

        for (k, &orig_idx) in self.perm.iter().enumerate() {
            if k > 0 {
                let dt = T::cst(self.t_sorted[k] - self.t_sorted[k - 1]);
                let u = dt * inv_ell.clone();
                let a = (T::cst(0.0) - u.clone()).exp();
                let a2 = a.sq();
                let q = p_inf.clone() * (T::cst(0.0) - (T::cst(-2.0) * u).exp_m1());
                m = a * m;
                p = a2 * p + q;
            }
            let yk = T::cst(self.y_sorted[k]);
            let obs = match mean {
                Some(mu) => yk - mu[orig_idx].clone(),
                None => yk,
            };
            let v = obs - m.clone();
            let s = p.clone() + s2.clone();
            let sv = s.value();
            if !(sv.is_finite() && sv > 0.0) {
                return Err(IrError::NotPositiveDefinite(format!(
                    "Kalman innovation variance must be finite and positive, got {sv}"
                )));
            }
            log_z = log_z - half.clone() * (ln_2pi.clone() + s.ln() + v.sq() / s.clone());
            let gain = p.clone() / s.clone();
            m = m + gain.clone() * v;
            // Joseph-stabilized update: (1 - K)^2 * P + K^2 * sigma^2.
            let one_minus_k = T::cst(1.0) - gain.clone();
            p = one_minus_k.sq() * p + gain.sq() * s2.clone();
        }
        Ok(log_z)
    }

    fn kalman_m32<T: Real>(
        &self,
        mean: Option<&[T]>,
        alpha: &T,
        ell: &T,
        sigma: &T,
    ) -> IrResult<T> {
        let lambda = T::cst(SQRT_3) / ell.clone();
        let lam2 = lambda.sq();
        let p00_inf = alpha.sq();
        let p11_inf = lam2 * p00_inf.clone();
        let s2 = sigma.sq();
        let half = T::cst(0.5);
        let ln_2pi = T::cst(TAU.ln());

        let mut m0 = T::cst(0.0);
        let mut m1 = T::cst(0.0);
        let mut p00 = p00_inf.clone();
        let mut p01 = T::cst(0.0);
        let mut p11 = p11_inf.clone();
        let mut log_z = T::cst(0.0);

        for (k, &orig_idx) in self.perm.iter().enumerate() {
            if k > 0 {
                let dt = self.t_sorted[k] - self.t_sorted[k - 1];
                let ([a00, a01, a10, a11], [q00, q01, q11]) =
                    matern32_step(dt, &lambda, &p00_inf, &p11_inf);

                let nm0 = a00.clone() * m0.clone() + a01.clone() * m1.clone();
                let nm1 = a10.clone() * m0 + a11.clone() * m1;
                m0 = nm0;
                m1 = nm1;

                // A * P * A^T (symmetric 2x2):
                let ap00 = a00.clone() * p00.clone() + a01.clone() * p01.clone();
                let ap01 = a00.clone() * p01.clone() + a01.clone() * p11.clone();
                let ap10 = a10.clone() * p00 + a11.clone() * p01.clone();
                let ap11 = a10.clone() * p01 + a11.clone() * p11;

                let apa00 = ap00.clone() * a00.clone() + ap01.clone() * a01.clone();
                let apa01 = ap00 * a10.clone() + ap01 * a11.clone();
                let apa11 = ap10 * a10 + ap11 * a11;

                p00 = apa00 + q00;
                p01 = apa01 + q01;
                p11 = apa11 + q11;
            }

            let yk = T::cst(self.y_sorted[k]);
            let obs = match mean {
                Some(mu) => yk - mu[orig_idx].clone(),
                None => yk,
            };
            let v = obs - m0.clone();
            let s = p00.clone() + s2.clone();
            let sv = s.value();
            if !(sv.is_finite() && sv > 0.0) {
                return Err(IrError::NotPositiveDefinite(format!(
                    "Kalman innovation variance must be finite and positive, got {sv}"
                )));
            }
            log_z = log_z - half.clone() * (ln_2pi.clone() + s.ln() + v.sq() / s.clone());

            let k0 = p00.clone() / s.clone();
            let k1 = p01.clone() / s;
            m0 = m0 + k0.clone() * v.clone();
            m1 = m1 + k1.clone() * v;

            // Joseph form for (I - K H) P (I - K H)^T + s2 * K K^T where H = [1, 0]:
            let c0 = T::cst(1.0) - k0.clone();
            let np00 = c0.sq() * p00.clone() + k0.sq() * s2.clone();
            let np01 = c0 * (p01.clone() - k1.clone() * p00.clone())
                + k0.clone() * k1.clone() * s2.clone();
            let np11 = (p11 - k1.clone() * p01.clone()) - k1.clone() * (p01 - k1.clone() * p00)
                + k1.sq() * s2.clone();
            p00 = np00;
            p01 = np01;
            p11 = np11;
        }
        Ok(log_z)
    }

    /// Exact `O(N)` Kalman marginal log-density and forward-mode `Dual<f64>` gradients wrt
    /// `(alpha, ell, sigma)`.
    ///
    /// # Errors
    /// Returns [`IrError`] if hyperparameters are non-positive.
    pub fn kalman_log_density_grad(
        &self,
        mean: Option<&[f64]>,
        alpha: f64,
        ell: f64,
        sigma: f64,
    ) -> IrResult<(f64, f64, f64, f64)> {
        let mean_dual: Option<Vec<Dual<f64>>> =
            mean.map(|m| m.iter().map(|&v| Dual::cst(v)).collect());
        let md = mean_dual.as_deref();
        let r_a = self.kalman_log_density(
            md,
            &Dual { v: alpha, d: 1.0 },
            &Dual::cst(ell),
            &Dual::cst(sigma),
        )?;
        let r_l = self.kalman_log_density(
            md,
            &Dual::cst(alpha),
            &Dual { v: ell, d: 1.0 },
            &Dual::cst(sigma),
        )?;
        let r_s = self.kalman_log_density(
            md,
            &Dual::cst(alpha),
            &Dual::cst(ell),
            &Dual { v: sigma, d: 1.0 },
        )?;
        Ok((r_a.v, r_a.d, r_l.d, r_s.d))
    }

    /// Exact `O(N)` RTS / Carter–Kohn conditional back-sampler drawing `f | y, alpha, ell, sigma`.
    ///
    /// # Errors
    /// Returns [`IrError`] if hyperparameters are non-positive or `mean` length mismatches.
    pub fn rts_back_sample(
        &self,
        mean: Option<&[f64]>,
        alpha: f64,
        ell: f64,
        sigma: f64,
        rng: &mut Substream,
    ) -> IrResult<Vec<f64>> {
        validate_hyperparams(alpha, ell, sigma)?;
        let n = self.t_sorted.len();
        if let Some(m) = mean
            && m.len() != n
        {
            return Err(IrError::DimensionMismatch {
                expected: n,
                actual: m.len(),
            });
        }
        let f_sorted = match self.kernel {
            GpKernel::Matern12 => self.ffbs_m12(mean, alpha, ell, sigma, rng)?,
            GpKernel::Matern32 => self.ffbs_m32(mean, alpha, ell, sigma, rng)?,
            GpKernel::SquaredExponential => unreachable!(),
        };
        let mut out = vec![0.0; n];
        for (k, &orig_idx) in self.perm.iter().enumerate() {
            let prior_m = mean.map_or(0.0, |mu| mu[orig_idx]);
            out[orig_idx] = prior_m + f_sorted[k];
        }
        Ok(out)
    }

    fn ffbs_m12(
        &self,
        mean: Option<&[f64]>,
        alpha: f64,
        ell: f64,
        sigma: f64,
        rng: &mut Substream,
    ) -> IrResult<Vec<f64>> {
        let n = self.t_sorted.len();
        let p_inf = alpha * alpha;
        let s2 = sigma * sigma;
        let inv_ell = 1.0 / ell;

        let mut m_filt = vec![0.0; n];
        let mut p_filt = vec![0.0; n];
        let mut m_pred = vec![0.0; n];
        let mut p_pred = vec![0.0; n];
        let mut a_step = vec![0.0; n];

        let mut m = 0.0;
        let mut p = p_inf;
        for (k, &orig_idx) in self.perm.iter().enumerate() {
            if k > 0 {
                let dt = self.t_sorted[k] - self.t_sorted[k - 1];
                let u = dt * inv_ell;
                let a = (-u).exp();
                let q = -p_inf * (-2.0 * u).exp_m1();
                a_step[k] = a;
                m *= a;
                p = a * a * p + q;
            }
            m_pred[k] = m;
            p_pred[k] = p;
            let obs = self.y_sorted[k] - mean.map_or(0.0, |mu| mu[orig_idx]);
            let v = obs - m;
            let s = p + s2;
            if !(s.is_finite() && s > 0.0) {
                return Err(IrError::NotPositiveDefinite(format!(
                    "Kalman innovation variance must be finite and positive, got {s}"
                )));
            }
            let gain = p / s;
            m += gain * v;
            let c = 1.0 - gain;
            p = c * c * p + gain * gain * s2;
            m_filt[k] = m;
            p_filt[k] = p;
        }

        let mut f_draw = vec![0.0; n];
        f_draw[n - 1] = m_filt[n - 1] + p_filt[n - 1].max(0.0).sqrt() * rng.normal_f64();
        for k in (0..n - 1).rev() {
            if self.t_sorted[k + 1] - self.t_sorted[k] <= 0.0 {
                f_draw[k] = f_draw[k + 1];
                continue;
            }
            let pp = p_pred[k + 1];
            if !(pp.is_finite() && pp > 0.0) {
                return Err(IrError::NotPositiveDefinite(format!(
                    "RTS predictive variance must be finite and positive for dt > 0, got {pp}"
                )));
            }
            let g = p_filt[k] * a_step[k + 1] / pp;
            let mu_b = m_filt[k] + g * (f_draw[k + 1] - m_pred[k + 1]);
            let var_b = p_filt[k] - g * a_step[k + 1] * p_filt[k];
            f_draw[k] = mu_b + var_b.max(0.0).sqrt() * rng.normal_f64();
        }
        Ok(f_draw)
    }

    fn ffbs_m32(
        &self,
        mean: Option<&[f64]>,
        alpha: f64,
        ell: f64,
        sigma: f64,
        rng: &mut Substream,
    ) -> IrResult<Vec<f64>> {
        let n = self.t_sorted.len();
        let lambda = SQRT_3 / ell;
        let lam2 = lambda * lambda;
        let p00_inf = alpha * alpha;
        let p11_inf = lam2 * p00_inf;
        let s2 = sigma * sigma;

        let mut m_filt = vec![[0.0; 2]; n];
        let mut p_filt = vec![[0.0; 3]; n]; // [p00, p01, p11]
        let mut m_pred = vec![[0.0; 2]; n];
        let mut p_pred = vec![[0.0; 3]; n];
        let mut a_step = vec![[0.0; 4]; n]; // [a00, a01, a10, a11]

        let mut m0 = 0.0;
        let mut m1 = 0.0;
        let mut p00 = p00_inf;
        let mut p01 = 0.0;
        let mut p11 = p11_inf;

        for (k, &orig_idx) in self.perm.iter().enumerate() {
            if k > 0 {
                let dt = self.t_sorted[k] - self.t_sorted[k - 1];
                let ([a00, a01, a10, a11], [q00, q01, q11]) =
                    matern32_step(dt, &lambda, &p00_inf, &p11_inf);
                a_step[k] = [a00, a01, a10, a11];

                let nm0 = a00 * m0 + a01 * m1;
                let nm1 = a10 * m0 + a11 * m1;
                m0 = nm0;
                m1 = nm1;

                let ap00 = a00 * p00 + a01 * p01;
                let ap01 = a00 * p01 + a01 * p11;
                let ap10 = a10 * p00 + a11 * p01;
                let ap11 = a10 * p01 + a11 * p11;

                p00 = ap00 * a00 + ap01 * a01 + q00;
                p01 = ap00 * a10 + ap01 * a11 + q01;
                p11 = ap10 * a10 + ap11 * a11 + q11;
            }
            m_pred[k] = [m0, m1];
            p_pred[k] = [p00, p01, p11];

            let obs = self.y_sorted[k] - mean.map_or(0.0, |mu| mu[orig_idx]);
            let v = obs - m0;
            let s = p00 + s2;
            if !(s.is_finite() && s > 0.0) {
                return Err(IrError::NotPositiveDefinite(format!(
                    "Kalman innovation variance must be finite and positive, got {s}"
                )));
            }
            let k0 = p00 / s;
            let k1 = p01 / s;
            m0 += k0 * v;
            m1 += k1 * v;
            let c0 = 1.0 - k0;
            let np00 = c0 * c0 * p00 + k0 * k0 * s2;
            let np01 = c0 * (p01 - k1 * p00) + k0 * k1 * s2;
            let np11 = (p11 - k1 * p01) - k1 * (p01 - k1 * p00) + k1 * k1 * s2;
            p00 = np00;
            p01 = np01;
            p11 = np11;
            m_filt[k] = [m0, m1];
            p_filt[k] = [p00, p01, p11];
        }

        let mut s_draw = vec![[0.0; 2]; n];
        s_draw[n - 1] = sample_2d(&m_filt[n - 1], &p_filt[n - 1], rng);

        for k in (0..n - 1).rev() {
            if self.t_sorted[k + 1] - self.t_sorted[k] <= 0.0 {
                // Coincident time points (dt == 0): state is identical to k+1.
                s_draw[k] = s_draw[k + 1];
                continue;
            }
            let [pp00, pp01, pp11] = p_pred[k + 1];
            if !(pp00.is_finite() && pp11.is_finite() && pp00 > 0.0 && pp11 > 0.0) {
                return Err(IrError::NotPositiveDefinite(format!(
                    "RTS predictive covariance diagonal must be finite and positive for dt > 0, got [{pp00}, {pp11}]"
                )));
            }
            // Scale-invariant 2x2 inverse via correlation R = D^{-1} P_pred D^{-1}.
            let d0 = pp00.sqrt();
            let d1 = pp11.sqrt();
            let rho = pp01 / (d0 * d1);
            let one_minus_rho2 = 1.0 - rho * rho;
            if !(one_minus_rho2.is_finite() && one_minus_rho2 > 0.0) {
                return Err(IrError::NotPositiveDefinite(format!(
                    "RTS predictive covariance is singular for dt > 0 (1 - rho^2 = {one_minus_rho2})"
                )));
            }
            let [pf00, pf01, pf11] = p_filt[k];
            let [a00, a01, a10, a11] = a_step[k + 1];

            // C = P_filt[k] * A^T
            let c00 = pf00 * a00 + pf01 * a01;
            let c01 = pf00 * a10 + pf01 * a11;
            let c10 = pf01 * a00 + pf11 * a01;
            let c11 = pf01 * a10 + pf11 * a11;

            // Scale-invariant solve G = (C D^{-1}) R^{-1} D^{-1} without forming P_pred^{-1}.
            let cs00 = c00 / d0;
            let cs01 = c01 / d1;
            let cs10 = c10 / d0;
            let cs11 = c11 / d1;
            let g00 = ((cs00 - rho * cs01) / d0) / one_minus_rho2;
            let g01 = ((cs01 - rho * cs00) / d1) / one_minus_rho2;
            let g10 = ((cs10 - rho * cs11) / d0) / one_minus_rho2;
            let g11 = ((cs11 - rho * cs10) / d1) / one_minus_rho2;

            let dx0 = s_draw[k + 1][0] - m_pred[k + 1][0];
            let dx1 = s_draw[k + 1][1] - m_pred[k + 1][1];
            let mu = [
                m_filt[k][0] + g00 * dx0 + g01 * dx1,
                m_filt[k][1] + g10 * dx0 + g11 * dx1,
            ];

            // P_back = P_filt[k] - G * C^T
            let pb00 = pf00 - (g00 * c00 + g01 * c01);
            let pb01 = pf01 - (g00 * c10 + g01 * c11);
            let pb11 = pf11 - (g10 * c10 + g11 * c11);
            if !(g00.is_finite()
                && g01.is_finite()
                && g10.is_finite()
                && g11.is_finite()
                && mu[0].is_finite()
                && mu[1].is_finite()
                && pb00.is_finite()
                && pb01.is_finite()
                && pb11.is_finite())
            {
                return Err(IrError::NotPositiveDefinite(
                    "RTS backward gain or conditional covariance became non-finite".into(),
                ));
            }

            s_draw[k] = sample_2d(&mu, &[pb00, pb01, pb11], rng);
        }

        Ok(s_draw.iter().map(|s| s[0]).collect())
    }
}

/// Cancellation-resistant Matérn-3/2 transition matrix `A(dt)` and PSD process noise `Q(dt)`.
fn matern32_step<T: Real>(dt: f64, lambda: &T, p00_inf: &T, p11_inf: &T) -> ([T; 4], [T; 3]) {
    if dt == 0.0 {
        let zero = T::cst(0.0);
        let one = T::cst(1.0);
        return (
            [one.clone(), zero.clone(), zero.clone(), one],
            [zero.clone(), zero.clone(), zero],
        );
    }
    let dt_t = T::cst(dt);
    let z = lambda.clone() * dt_t.clone();
    let e = (T::cst(0.0) - z.clone()).exp();
    let a00 = e.clone() * (T::cst(1.0) + z.clone());
    let a01 = e.clone() * dt_t;
    let a10 = (T::cst(0.0) - e.clone()) * lambda.clone() * z.clone();
    let a11 = e.clone() * (T::cst(1.0) - z.clone());

    let e2 = e.sq();
    let z2 = z.sq();
    let q01 = T::cst(2.0) * p00_inf.clone() * lambda.clone() * z2.clone() * e2.clone();
    let (q00, q11) = if z.value() < 0.05 {
        // Factor e^{-2z} * (e^{2z} - (1 +- 2z + 2z^2)) so all series coefficients are positive
        // and Q remains manifestly PSD for arbitrarily small dt.
        let w = T::cst(2.0) * z.clone();
        let tail = w.powi(3)
            * (T::cst(1.0 / 6.0)
                + w.clone()
                    * (T::cst(1.0 / 24.0)
                        + w.clone()
                            * (T::cst(1.0 / 120.0)
                                + w.clone()
                                    * (T::cst(1.0 / 720.0)
                                        + w.clone()
                                            * (T::cst(1.0 / 5040.0)
                                                + w.clone()
                                                    * (T::cst(1.0 / 40320.0)
                                                        + w.clone()
                                                            * (T::cst(1.0 / 362_880.0)
                                                                + w / T::cst(3_628_800.0))))))));
        (
            p00_inf.clone() * e2.clone() * tail.clone(),
            p11_inf.clone() * e2 * (T::cst(4.0) * z + tail),
        )
    } else {
        let two_z = T::cst(2.0) * z;
        let two_z2 = T::cst(2.0) * z2;
        (
            p00_inf.clone()
                * (T::cst(1.0) - e2.clone() * (T::cst(1.0) + two_z.clone() + two_z2.clone())),
            p11_inf.clone() * (T::cst(1.0) - e2 * (T::cst(1.0) - two_z + two_z2)),
        )
    };
    ([a00, a01, a10, a11], [q00, q01, q11])
}

fn sample_2d(mu: &[f64; 2], cov: &[f64; 3], rng: &mut Substream) -> [f64; 2] {
    let l00 = cov[0].max(0.0).sqrt();
    let (l10, l11) = if l00 > 0.0 {
        let l10 = cov[1] / l00;
        let l11 = (cov[2] - l10 * l10).max(0.0).sqrt();
        (l10, l11)
    } else {
        (0.0, cov[2].max(0.0).sqrt())
    };
    let z0 = rng.normal_f64();
    let z1 = rng.normal_f64();
    [mu[0] + l00 * z0, mu[1] + l10 * z0 + l11 * z1]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_1d(n: usize) -> (Vec<f64>, Vec<f64>) {
        let xs: Vec<f64> = (0..n).map(|i| (i as f64) / (n as f64) * 3.0).collect();
        let ys: Vec<f64> = xs
            .iter()
            .enumerate()
            .map(|(i, &x)| (2.1 * x).sin() + 0.15 * ((i as f64) * 1.7).cos())
            .collect();
        (xs, ys)
    }

    #[test]
    fn kalman_matern12_and_32_match_dense_cholesky_to_1e11_on_n40() {
        let (ts, ys) = synthetic_1d(40);
        let alpha = 1.25;
        let ell = 0.45;
        let sigma = 0.22;
        let mean: Vec<f64> = ts.iter().map(|&t| 0.3 * t - 0.1).collect();

        for kernel in [GpKernel::Matern12, GpKernel::Matern32] {
            let dense = GpMarginalModel::new(ts.clone(), 1, ys.clone(), kernel).unwrap();
            let ss = StateSpaceMatern::new(&ts, &ys, kernel).unwrap();

            let lz_dense = dense
                .marginal_log_density(Some(&mean), alpha, ell, sigma)
                .unwrap();
            let lz_kalman = ss
                .kalman_log_density(Some(&mean), &alpha, &ell, &sigma)
                .unwrap();
            assert!(
                (lz_dense - lz_kalman).abs() < 1e-11,
                "{kernel:?}: dense={lz_dense}, kalman={lz_kalman}"
            );

            let g_dense = dense
                .marginal_log_density_grad(Some(&mean), alpha, ell, sigma)
                .unwrap();
            let (lz_k, da_k, dl_k, ds_k) = ss
                .kalman_log_density_grad(Some(&mean), alpha, ell, sigma)
                .unwrap();
            assert!((lz_k - g_dense.log_z).abs() < 1e-11);
            assert!(
                (da_k - g_dense.d_alpha).abs() < 1e-10,
                "{kernel:?} d_alpha: {da_k} vs {}",
                g_dense.d_alpha
            );
            assert!(
                (dl_k - g_dense.d_ell).abs() < 1e-10,
                "{kernel:?} d_ell: {dl_k} vs {}",
                g_dense.d_ell
            );
            assert!(
                (ds_k - g_dense.d_sigma).abs() < 1e-10,
                "{kernel:?} d_sigma: {ds_k} vs {}",
                g_dense.d_sigma
            );
        }
    }

    #[test]
    fn dense_se_gp_adjoint_gradients_match_finite_differences_n60() {
        let (xs, ys) = synthetic_1d(60);
        let model = GpMarginalModel::new(xs.clone(), 1, ys, GpKernel::SquaredExponential).unwrap();
        let mean: Vec<f64> = xs.iter().map(|&x| 0.2 * x).collect();
        let (alpha, ell, sigma) = (0.9873, 0.13177, 0.17625);

        let g = model
            .marginal_log_density_grad(Some(&mean), alpha, ell, sigma)
            .unwrap();
        let eps = 1e-6;
        let fd_a = (model
            .marginal_log_density(Some(&mean), alpha + eps, ell, sigma)
            .unwrap()
            - model
                .marginal_log_density(Some(&mean), alpha - eps, ell, sigma)
                .unwrap())
            / (2.0 * eps);
        let fd_l = (model
            .marginal_log_density(Some(&mean), alpha, ell + eps, sigma)
            .unwrap()
            - model
                .marginal_log_density(Some(&mean), alpha, ell - eps, sigma)
                .unwrap())
            / (2.0 * eps);
        let fd_s = (model
            .marginal_log_density(Some(&mean), alpha, ell, sigma + eps)
            .unwrap()
            - model
                .marginal_log_density(Some(&mean), alpha, ell, sigma - eps)
                .unwrap())
            / (2.0 * eps);

        assert!((g.d_alpha - fd_a).abs() < 1e-6, "{} vs {fd_a}", g.d_alpha);
        assert!((g.d_ell - fd_l).abs() < 1e-5, "{} vs {fd_l}", g.d_ell);
        assert!((g.d_sigma - fd_s).abs() < 1e-6, "{} vs {fd_s}", g.d_sigma);

        let mut m_plus = mean.clone();
        let mut m_minus = mean.clone();
        m_plus[7] += eps;
        m_minus[7] -= eps;
        let fd_m7 = (model
            .marginal_log_density(Some(&m_plus), alpha, ell, sigma)
            .unwrap()
            - model
                .marginal_log_density(Some(&m_minus), alpha, ell, sigma)
                .unwrap())
            / (2.0 * eps);
        assert!(
            (g.d_mean[7] - fd_m7).abs() < 1e-7,
            "{} vs {fd_m7}",
            g.d_mean[7]
        );
    }

    #[test]
    fn rts_and_dense_back_samplers_recover_exact_conditional_moments() {
        let ts = vec![0.4, 0.0, 1.3, 0.8, 2.0];
        let ys = vec![0.5, -0.2, 0.9, 0.1, -0.4];
        let (alpha, ell, sigma) = (1.1, 0.6, 0.35);

        for kernel in [GpKernel::Matern12, GpKernel::Matern32] {
            let dense = GpMarginalModel::new(ts.clone(), 1, ys.clone(), kernel).unwrap();
            let ss = StateSpaceMatern::new(&ts, &ys, kernel).unwrap();
            let (cond_mean, cond_cov) = dense.conditional(None, alpha, ell, sigma).unwrap();
            let n = ts.len();

            let mut rng = Substream::new(
                0x4B_u64,
                numenomics_core::rng::PhaseDomain::Production,
                1,
                0,
            );
            let draws = 4000;
            let mut sum = vec![0.0; n];
            let mut sum_sq = vec![0.0; n];
            for _ in 0..draws {
                let f = ss
                    .rts_back_sample(None, alpha, ell, sigma, &mut rng)
                    .unwrap();
                for i in 0..n {
                    sum[i] += f[i];
                    sum_sq[i] += f[i] * f[i];
                }
            }
            for i in 0..n {
                let emp_mean = sum[i] / f64::from(draws);
                let emp_var = sum_sq[i] / f64::from(draws) - emp_mean * emp_mean;
                let exact_var = cond_cov[i * n + i];
                assert!(
                    (emp_mean - cond_mean[i]).abs() < 0.05,
                    "{kernel:?} mean[{i}]: {emp_mean} vs {}",
                    cond_mean[i]
                );
                assert!(
                    (emp_var - exact_var).abs() < 0.03,
                    "{kernel:?} var[{i}]: {emp_var} vs {exact_var}"
                );
            }

            // Also verify dense BackSampler matches conditional mean.
            let mut sum_d = vec![0.0; n];
            for _ in 0..draws {
                let f = dense
                    .back_sample(None, alpha, ell, sigma, &mut rng)
                    .unwrap();
                for i in 0..n {
                    sum_d[i] += f[i];
                }
            }
            for i in 0..n {
                let emp_mean = sum_d[i] / f64::from(draws);
                assert!(
                    (emp_mean - cond_mean[i]).abs() < 0.05,
                    "{kernel:?} dense mean[{i}]: {emp_mean} vs {}",
                    cond_mean[i]
                );
            }
        }
    }

    #[test]
    fn rts_back_sample_small_scale_distinct_times_has_positive_diff_variance() {
        // S2 regression: alpha = sigma = 1e-8 on distinct times t = [0, 1] must not be
        // misclassified as coincident due to small determinant.
        let ts = vec![0.0, 1.0];
        let ys = vec![0.0, 0.0];
        let (alpha, ell, sigma) = (1e-8, 1.0, 1e-8);
        for kernel in [GpKernel::Matern12, GpKernel::Matern32] {
            let ss = StateSpaceMatern::new(&ts, &ys, kernel).unwrap();
            let mut rng = Substream::new(
                0x52_u64,
                numenomics_core::rng::PhaseDomain::Production,
                1,
                0,
            );
            let draws = 1000;
            let mut sum_diff = 0.0;
            let mut sum_diff_sq = 0.0;
            for _ in 0..draws {
                let f = ss
                    .rts_back_sample(None, alpha, ell, sigma, &mut rng)
                    .unwrap();
                let d = f[1] - f[0];
                sum_diff += d;
                sum_diff_sq += d * d;
            }
            let mean_d = sum_diff / f64::from(draws);
            let var_d = sum_diff_sq / f64::from(draws) - mean_d * mean_d;
            assert!(
                var_d > 1e-17,
                "{kernel:?}: diff variance {var_d} should be positive (~2e-16)"
            );
        }
    }

    #[test]
    fn dense_back_sample_matheron_avoids_jitter_and_preserves_duplicates() {
        // S3 regression (a): 1 observation with alpha = ell = 1, sigma = 1e-8 has exact
        // conditional variance sigma^2 / (1 + sigma^2) ~ 1e-16 (not 1e-12 jitter).
        let model =
            GpMarginalModel::new(vec![0.0], 1, vec![0.0], GpKernel::SquaredExponential).unwrap();
        let mut rng = Substream::new(
            0x53_u64,
            numenomics_core::rng::PhaseDomain::Production,
            1,
            0,
        );
        let draws = 2000;
        let mut sum = 0.0;
        let mut sum_sq = 0.0;
        for _ in 0..draws {
            let f = model.back_sample(None, 1.0, 1.0, 1e-8, &mut rng).unwrap();
            sum += f[0];
            sum_sq += f[0] * f[0];
        }
        let mean = sum / f64::from(draws);
        let var = sum_sq / f64::from(draws) - mean * mean;
        assert!(
            var > 0.5e-16 && var < 2.0e-16,
            "conditional variance {var} must be ~1e-16, not overwhelmed by jitter"
        );

        // S3 regression (b): duplicate inputs x[0] == x[1] must yield identical latent f[0] == f[1].
        let dup = GpMarginalModel::new(
            vec![0.0, 0.0, 1.0],
            1,
            vec![0.3, -0.1, 0.7],
            GpKernel::SquaredExponential,
        )
        .unwrap();
        for _ in 0..50 {
            let f = dup.back_sample(None, 1.2, 0.8, 0.25, &mut rng).unwrap();
            assert_eq!(
                f[0], f[1],
                "duplicate inputs must have exact equal latent values"
            );
        }
    }

    #[test]
    fn kalman_matern32_small_dt_and_underflow_innovation_checks() {
        // S4 regression: t[i] = i * 1e-6, alpha = ell = 1, sigma = 1e-8 must not produce NaN.
        let n = 10;
        let ts: Vec<f64> = (0..n).map(|i| f64::from(i) * 1e-6).collect();
        let ys: Vec<f64> = (0..n).map(|i| f64::from(i) * 1e-3).collect();
        let (alpha, ell, sigma) = (1.0, 1.0, 1e-8);

        let ss = StateSpaceMatern::new(&ts, &ys, GpKernel::Matern32).unwrap();
        let lz_k = ss.kalman_log_density(None, &alpha, &ell, &sigma).unwrap();
        assert!(lz_k.is_finite(), "kalman_log_density returned {lz_k}");

        // Compare against dense Cholesky at well-conditioned sigma = 1e-2.
        let dense = GpMarginalModel::new(ts, 1, ys, GpKernel::Matern32).unwrap();
        let lz_k_cmp = ss.kalman_log_density(None, &alpha, &ell, &1e-2).unwrap();
        let lz_d_cmp = dense.marginal_log_density(None, alpha, ell, 1e-2).unwrap();
        assert!(
            (lz_k_cmp - lz_d_cmp).abs() < 1e-9,
            "kalman={lz_k_cmp} vs dense={lz_d_cmp}"
        );

        let (lz_g, da, dl, ds) = ss.kalman_log_density_grad(None, alpha, ell, sigma).unwrap();
        assert!(lz_g.is_finite() && da.is_finite() && dl.is_finite() && ds.is_finite());

        let mut rng = Substream::new(
            0x54_u64,
            numenomics_core::rng::PhaseDomain::Production,
            1,
            0,
        );
        let draw = ss
            .rts_back_sample(None, alpha, ell, sigma, &mut rng)
            .unwrap();
        assert!(draw.iter().all(|v| v.is_finite()));

        // Underflowed innovation variance (alpha = sigma = 1e-200 -> s = 0.0) must return Err.
        let err = ss.kalman_log_density(None, &1e-200, &1.0, &1e-200);
        assert!(
            err.is_err(),
            "expected Err on zero innovation variance, got {err:?}"
        );
    }

    #[test]
    fn dense_back_sample_preserves_tiny_positive_pivot() {
        let model = GpMarginalModel::new(
            vec![0.0, 2e-8],
            1,
            vec![0.0, 0.0],
            GpKernel::SquaredExponential,
        )
        .unwrap();
        let mut rng = Substream::new(
            0x55_u64,
            numenomics_core::rng::PhaseDomain::Production,
            1,
            0,
        );
        let n_draws = 4000;
        let mut s2 = 0.0;
        for _ in 0..n_draws {
            let f = model.back_sample(None, 1.0, 1.0, 1e-5, &mut rng).unwrap();
            let d = f[0] - f[1];
            s2 += d * d;
        }
        let var_diff = s2 / f64::from(n_draws);
        assert!(
            var_diff > 1e-16 && var_diff < 2e-15,
            "expected Var(f[0]-f[1]) ~ 4.44e-16, got {var_diff:e}"
        );

        // Sol R3 regression: duplicate rows with nearby tiny-pivot points must stay identical.
        let dup_model = GpMarginalModel::new(
            vec![
                0.0,
                0.0,
                5.796_274_453_978_118e-8,
                1.550_182_126_842_834_2e-8,
                1.785_098_495_197_078e-8,
            ],
            1,
            vec![0.0; 5],
            GpKernel::SquaredExponential,
        )
        .unwrap();
        let mut rng_dup = Substream::new(
            0x55_u64,
            numenomics_core::rng::PhaseDomain::Production,
            1,
            0,
        );
        for _ in 0..16 {
            let f = dup_model
                .back_sample(None, 1.360_326_912_427_732_8, 1.0, 1e-5, &mut rng_dup)
                .unwrap();
            assert_eq!(
                f[0], f[1],
                "duplicate inputs diverged: f[0]={}, f[1]={}",
                f[0], f[1]
            );
        }
    }

    #[test]
    fn rts_back_sample_extreme_small_scale_never_returns_inf() {
        let ss = StateSpaceMatern::new(&[0.0, 1.0], &[0.0, 0.0], GpKernel::Matern32).unwrap();
        let mut rng = Substream::new(
            0x56_u64,
            numenomics_core::rng::PhaseDomain::Production,
            1,
            0,
        );
        if let Ok(draw) = ss.rts_back_sample(None, 1e-155, 1.0, 1e-155, &mut rng) {
            assert!(
                draw.iter().all(|v| v.is_finite()),
                "returned non-finite draw: {draw:?}"
            );
        }
    }
}
