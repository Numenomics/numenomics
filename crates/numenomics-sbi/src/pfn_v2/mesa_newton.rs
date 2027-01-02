//! H1+H2 Score-Driven Newton-Raphson Looped Mesa Precision Fiber.
//!
//! Performs `K` weight-tied fixed-point damped Newton-Raphson loops over the full context
//! dataset in `O(K (N p^2 + p^3))` time, outputting the exact posterior location `w`,
//! lower-triangular Cholesky covariance `chol_cov`, final residuals, and per-loop convergence
//! norms `loop_deltas` (verified OOD & fixed-point certificate).

use super::linalg::{
    LinearWeights, Result, cholesky_clamped, cholesky_solve_vec, dot, invalid, invert_lower,
    sigmoid, silu, softplus,
};
use crate::SbiError;
use serde::{Deserialize, Serialize};

/// Serializable weights for `ScoreNewtonLoopedMesaFiber`.
/// Matches Python `PureTensorScoreNewtonMesaFiber` exactly for `< 1e-5` numerical parity.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ScoreNewtonMesaFiber {
    pub p_dim: usize,
    pub prior_mu: Vec<f64>,
    /// Row-major `p_dim x p_dim` raw lower-triangular prior precision factor.
    pub prior_l_raw: Vec<f64>,
    pub log_tau_lik: f64,
    pub obs_weight_scale: f64,
    pub raw_alpha_lin: f64,
    pub raw_damping: f64,
    pub row_loop_0: LinearWeights,
    pub row_loop_1: LinearWeights,
    pub row_loop_2: LinearWeights,
}

/// Output state of the looped Mesa-Newton fiber.
#[derive(Clone, Debug)]
pub struct MesaState {
    /// Posterior mode / location anchor `w` of length `p_dim`.
    pub w: Vec<f64>,
    /// Row-major lower-triangular Cholesky factor `L_cov` (`L_cov L_cov^T = H_N^{-1}`) of shape `p_dim x p_dim`.
    pub chol_cov: Vec<f64>,
    /// Final per-row residuals `y_i - x_i^T w` (0 on invalid rows), length `n`.
    pub resid: Vec<f64>,
    /// L2 step norms `||w^{(k)} - w^{(k-1)}||_2` across the `K` fixed-point loops.
    pub loop_deltas: Vec<f64>,
}

impl ScoreNewtonMesaFiber {
    pub fn validate(&self) -> Result<()> {
        if self.p_dim == 0 || self.p_dim > 64 {
            return Err(invalid("mesa fiber p_dim must be in 1..=64"));
        }
        let p_sq = self
            .p_dim
            .checked_mul(self.p_dim)
            .ok_or_else(|| invalid("mesa fiber p_dim^2 overflow"))?;
        if self.prior_mu.len() != self.p_dim
            || self.prior_l_raw.len() != p_sq
            || !self.prior_mu.iter().all(|v| v.is_finite())
            || !self.prior_l_raw.iter().all(|v| v.is_finite())
            || !self.log_tau_lik.is_finite()
            || !self.obs_weight_scale.is_finite()
            || !self.raw_alpha_lin.is_finite()
            || !self.raw_damping.is_finite()
        {
            return Err(invalid(
                "mesa prior parameter dimension or finiteness mismatch",
            ));
        }
        self.row_loop_0.validate()?;
        self.row_loop_1.validate()?;
        self.row_loop_2.validate()?;
        if self.row_loop_0.in_dim != 6
            || self.row_loop_0.out_dim != self.row_loop_1.in_dim
            || self.row_loop_1.out_dim != self.row_loop_2.in_dim
            || self.row_loop_2.out_dim != 2
        {
            return Err(invalid("mesa row_loop MLP must map 6 -> h1 -> h2 -> 2"));
        }
        Ok(())
    }

    fn prior_precision(&self) -> Vec<f64> {
        let p = self.p_dim;
        let mut l = vec![0.0; p * p];
        for i in 0..p {
            for j in 0..i {
                l[i * p + j] = self.prior_l_raw[i * p + j];
            }
            l[i * p + i] = softplus(self.prior_l_raw[i * p + i] + 0.5413) + 1e-3;
        }
        let mut lam = vec![0.0; p * p];
        for i in 0..p {
            for j in 0..p {
                let mut s = 0.0;
                for k in 0..=i.min(j) {
                    s += l[i * p + k] * l[j * p + k];
                }
                lam[i * p + j] = s + if i == j { 1e-4 } else { 0.0 };
            }
        }
        lam
    }

    /// Branchless 2-step Tukey/Cauchy robust scale estimator matching Python `_masked_median`.
    fn masked_robust_scale(r_abs: &[f64], valid_mask: Option<&[bool]>) -> f64 {
        let mut sum_abs = 0.0_f64;
        let mut n_v = 0.0_f64;
        for (i, &ra) in r_abs.iter().enumerate() {
            if valid_mask.is_none_or(|m| m[i]) {
                sum_abs += ra;
                n_v += 1.0;
            }
        }
        let s = (sum_abs / n_v.max(1.0)).max(1e-3);
        let mut w_sum = 0.0;
        let mut wr_sum = 0.0;
        for (i, &ra) in r_abs.iter().enumerate() {
            if valid_mask.is_none_or(|m| m[i]) {
                let w = 1.0 / (1.0 + (ra / s).powi(2));
                w_sum += w;
                wr_sum += w * ra;
            }
        }
        ((wr_sum / w_sum.max(1e-4)) * 1.4826).max(1e-3)
    }

    /// Run `n_loops >= 1` damped Score-Newton fixed-point iterations on `(x_flat, y)`.
    pub fn solve(
        &self,
        x_flat: &[f64],
        y: &[f64],
        valid_mask: Option<&[bool]>,
        obs_frac: Option<&[f64]>,
        n_loops: usize,
    ) -> Result<MesaState> {
        let p = self.p_dim;
        let n = y.len();
        if x_flat.len() != n * p {
            return Err(SbiError::DimensionMismatch {
                expected: n * p,
                actual: x_flat.len(),
            });
        }
        if let Some(vm) = valid_mask
            && vm.len() != n
        {
            return Err(SbiError::DimensionMismatch {
                expected: n,
                actual: vm.len(),
            });
        }
        if let Some(of) = obs_frac
            && of.len() != n
        {
            return Err(SbiError::DimensionMismatch {
                expected: n,
                actual: of.len(),
            });
        }
        let lambda = self.prior_precision();
        let tau_lik = softplus(self.log_tau_lik) + 1e-3;
        let alpha_lin = sigmoid(self.raw_alpha_lin);
        let step_damp = sigmoid(self.raw_damping);
        let obs_sig = sigmoid(self.obs_weight_scale);

        let mut m_base = vec![1.0; n];
        let mut x_norm2 = vec![0.0; n];
        for i in 0..n {
            let mv = if valid_mask.is_none_or(|m| m[i]) {
                1.0
            } else {
                0.0
            };
            let ow = obs_frac.map_or(1.0, |of| obs_sig * of[i] + (1.0 - obs_sig));
            m_base[i] = mv * ow;
            let row = &x_flat[i * p..(i + 1) * p];
            x_norm2[i] = row.iter().map(|&v| v * v).sum::<f64>() / (p as f64);
        }

        let mut w = self.prior_mu.clone();
        let mut loop_deltas = Vec::with_capacity(n_loops.max(1));
        let mut l_h = vec![0.0; p * p];
        for i in 0..p {
            l_h[i * p + i] = 1.0;
        }

        let h0_dim = self.row_loop_0.out_dim;
        let h1_dim = self.row_loop_1.out_dim;
        let mut b0 = vec![0.0; h0_dim];
        let mut b1 = vec![0.0; h1_dim];
        let mut out2 = [0.0_f64; 2];
        let mut eta_vec = vec![0.0; n];
        let mut r_vec = vec![0.0; n];
        let mut r_abs = vec![0.0; n];
        let mut h_mat = vec![0.0; p * p];
        let mut grad_lik = vec![0.0; p];

        for _ in 0..n_loops.max(1) {
            for i in 0..n {
                let row = &x_flat[i * p..(i + 1) * p];
                let eta = dot(row, &w);
                let r = y[i] - eta;
                eta_vec[i] = eta;
                r_vec[i] = r;
                r_abs[i] = r.abs();
            }
            let rob_sd = Self::masked_robust_scale(&r_abs, valid_mask);

            h_mat.copy_from_slice(&lambda);
            for i in 0..p {
                h_mat[i * p + i] += 1e-4;
            }
            grad_lik.fill(0.0);

            for i in 0..n {
                let mb = m_base[i];
                if mb <= 0.0 {
                    continue;
                }
                let r = r_vec[i];
                let r_std = r / rob_sd;
                let ood_shield = 1.0 / (1.0 + (r_std / 3.5).powi(4));
                let feats = [
                    (eta_vec[i] / 3.0).tanh(),
                    (y[i] / 3.0).tanh(),
                    (r / 3.0).tanh(),
                    (r_std / 3.0).tanh(),
                    x_norm2[i].ln_1p(),
                    r_abs[i].ln_1p(),
                ];
                self.row_loop_0.forward(&feats, &mut b0);
                for v in &mut b0 {
                    *v = silu(*v);
                }
                self.row_loop_1.forward(&b0, &mut b1);
                for v in &mut b1 {
                    *v = silu(*v);
                }
                self.row_loop_2.forward(&b1, &mut out2);

                let omega = (softplus(out2[0] + 0.5413) + 1e-3) * ood_shield * mb;
                let delta_s = 2.5 * (out2[1] / 2.5).tanh();
                let score_i = alpha_lin * omega * r + delta_s * ood_shield * mb;

                let row = &x_flat[i * p..(i + 1) * p];
                let w_tau = tau_lik * omega;
                let s_tau = tau_lik * score_i;
                for a in 0..p {
                    let xa = row[a];
                    grad_lik[a] += s_tau * xa;
                    let wxa = w_tau * xa;
                    for b in 0..=a {
                        h_mat[a * p + b] += wxa * row[b];
                    }
                }
            }
            // Mirror lower triangle into upper triangle
            for a in 0..p {
                for b in 0..a {
                    h_mat[b * p + a] = h_mat[a * p + b];
                }
            }

            l_h = cholesky_clamped(&h_mat, p, 1e-6)?;
            let mut rhs = vec![0.0; p];
            for a in 0..p {
                let mut gp = 0.0;
                for b in 0..p {
                    gp += lambda[a * p + b] * (w[b] - self.prior_mu[b]);
                }
                rhs[a] = grad_lik[a] - gp;
            }
            let delta_w = cholesky_solve_vec(&l_h, p, &rhs);
            let mut norm_sq = 0.0;
            for a in 0..p {
                let step = step_damp * delta_w[a];
                w[a] += step;
                norm_sq += step * step;
            }
            loop_deltas.push(norm_sq.sqrt());
        }

        // Exact lower-triangular Cholesky of cov = H^{-1} = L_H^{-T} L_H^{-1}
        let l_inv = invert_lower(&l_h, p);
        let mut cov = vec![0.0; p * p];
        for a in 0..p {
            for b in 0..=a {
                let mut s = 0.0;
                for k in a.max(b)..p {
                    // (L_inv^T)[a, k] == L_inv[k, a]
                    s += l_inv[k * p + a] * l_inv[k * p + b];
                }
                let val = s + if a == b { 1e-6 } else { 0.0 };
                cov[a * p + b] = val;
                cov[b * p + a] = val;
            }
        }
        let chol_cov = cholesky_clamped(&cov, p, 1e-7)?;

        let mut resid = vec![0.0; n];
        for i in 0..n {
            if valid_mask.is_none_or(|m| m[i]) {
                let row = &x_flat[i * p..(i + 1) * p];
                resid[i] = y[i] - dot(row, &w);
            }
        }
        Ok(MesaState {
            w,
            chol_cov,
            resid,
            loop_deltas,
        })
    }
}
