//! Low-Rank + Diagonal Precision Gaussian Base (`LowRankDiagGaussianBase`, strictly
//! `ArtifactCapability::NormalizedPosterior`).
//!
//! Mirrors `NumenomicsPlan.SbiHighDRef`: parameterizes precision
//! `Lambda(c) = diag(d(c)) + U(c) U(c)^T` with `d_i > 0` (`>= 1e-4`) and `U in R^{D x r}`
//! (`1 <= r <= D`).
//! - Exact log-determinant via Matrix Determinant Lemma:
//!   `log det(Lambda) = sum_i log d_i + log det(I_r + U^T D^{-1} U)` (tiny `r x r` SPD factor).
//! - Exact quadratic form: `||D^{1/2}(z - mu)||^2 + ||U^T(z - mu)||^2`.
//! - Exact `O(D r^2)` Woodbury sampling: solve `Lambda delta = D^{1/2} xi + U eta` via
//!   `Lambda^{-1} v = D^{-1} v - D^{-1} U (I_r + U^T D^{-1} U)^{-1} (U^T D^{-1} v)`,
//!   giving exact covariance `Cov(delta) = Lambda^{-1}` with zero `D x D` factorization!

use burn::nn::{Initializer, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation::silu;
use numenomics_sbi::prism::artifact_v1::ArtifactCapability;
pub use numenomics_sbi::prism::graph_ir_dense::{
    MAX_DIAG_PREC, MIN_DIAG_PREC, low_rank_diag_log_prob_f64, low_rank_diag_sample_f64,
};
use serde::{Deserialize, Serialize};

/// Configuration for [`LowRankDiagGaussianBase`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LowRankBaseConfig {
    /// Target latent dimension `D >= 2`.
    pub dim: usize,
    /// Conditioning context dimension `d_ctx >= 1`.
    pub cond_dim: usize,
    /// Precision low-rank factor `r` (`1 <= rank <= dim`).
    pub rank: usize,
    /// Hidden width of the conditioning head.
    pub hidden_dim: usize,
}

impl Default for LowRankBaseConfig {
    fn default() -> Self {
        Self {
            dim: 32,
            cond_dim: 32,
            rank: 4,
            hidden_dim: 64,
        }
    }
}

/// Conditional Burn module predicting `(mu, diag_prec, U)` for `Lambda(c) = diag(d) + U U^T`.
#[derive(Module, Debug)]
pub struct LowRankDiagGaussianBase {
    fc1: Linear,
    out_mu_head: Linear,
    out_log_d_head: Linear,
    out_u_head: Linear,
    dim: usize,
    rank: usize,
}

impl LowRankDiagGaussianBase {
    /// Construct a conditional Low-Rank + Diagonal precision Gaussian base initialized near `N(0, I)`.
    ///
    /// # Panics
    /// Panics if `cfg.dim < 2`, `cfg.cond_dim == 0`, `cfg.rank == 0`, or `cfg.rank > cfg.dim`.
    #[must_use]
    pub fn new(cfg: &LowRankBaseConfig, device: &Device) -> Self {
        assert!(cfg.dim >= 2, "LowRankDiagGaussianBase requires dim >= 2");
        assert!(cfg.cond_dim >= 1, "cond_dim must be >= 1");
        assert!(
            cfg.rank >= 1 && cfg.rank <= cfg.dim,
            "rank must be in 1..=dim"
        );
        let h = cfg.hidden_dim.max(8);
        let fc1 = LinearConfig::new(cfg.cond_dim, h).init(device);
        let zero_init = Initializer::Zeros;
        let out_mu_head = LinearConfig::new(h, cfg.dim)
            .with_initializer(zero_init.clone())
            .init(device);
        let out_log_d_head = LinearConfig::new(h, cfg.dim)
            .with_initializer(zero_init.clone())
            .init(device);
        let out_u_head = LinearConfig::new(h, cfg.dim * cfg.rank)
            .with_initializer(zero_init)
            .init(device);
        Self {
            fc1,
            out_mu_head,
            out_log_d_head,
            out_u_head,
            dim: cfg.dim,
            rank: cfg.rank,
        }
    }

    /// Declared capability (`NormalizedPosterior`).
    #[must_use]
    pub const fn capability(&self) -> ArtifactCapability {
        ArtifactCapability::NormalizedPosterior
    }

    /// Predict `(mu: [B, D], diag_prec: [B, D], u_mat: [B, D, r])` strictly satisfying `diag_prec > 0`.
    #[must_use]
    pub fn predict_params(&self, cond: Tensor<2>) -> (Tensor<2>, Tensor<2>, Tensor<3>) {
        let [batch, _] = cond.dims();
        let h = silu(self.fc1.forward(cond));
        let mu = self.out_mu_head.forward(h.clone());
        let log_d = self
            .out_log_d_head
            .forward(h.clone())
            .clamp(MIN_DIAG_PREC.ln() as f32, MAX_DIAG_PREC.ln() as f32);
        let diag_prec = log_d.exp();
        let u_mat = self
            .out_u_head
            .forward(h)
            .reshape([batch, self.dim, self.rank]);
        (mu, diag_prec, u_mat)
    }

    /// Evaluate exact normalized `log q(z | cond)` (`[B, D] -> [B]`) via unrolled differentiable
    /// Cholesky on the tiny `[B, r, r]` capacitance matrix `M = I_r + U^T D^{-1} U`.
    #[must_use]
    pub fn log_prob(&self, z: Tensor<2>, cond: Tensor<2>) -> Tensor<1> {
        let [batch, d] = z.dims();
        assert_eq!(d, self.dim, "LowRankDiagGaussianBase dim mismatch");
        let dev = z.device();
        let (mu, diag_prec, u_mat) = self.predict_params(cond);

        let diff = z - mu; // [B, D]
        let quad_d = (diff.clone() * diff.clone() * diag_prec.clone())
            .sum_dim(1)
            .squeeze_dim::<1>(1);
        // u_t_diff = U^T (z - mu): [B, r, D] @ [B, D, 1] -> [B, r, 1]
        let ut = u_mat.clone().swap_dims(1, 2);
        let ut_diff = ut
            .clone()
            .matmul(diff.unsqueeze_dim::<3>(2))
            .squeeze_dim::<2>(2);
        let quad_u = (ut_diff.clone() * ut_diff).sum_dim(1).squeeze_dim::<1>(1);

        // Capacitance M = I_r + U^T (D^{-1} U): [B, r, r]
        let inv_d = diag_prec.clone().recip().unsqueeze_dim::<3>(2); // [B, D, 1]
        let d_inv_u = u_mat * inv_d;
        let eye = Tensor::<2>::eye(self.rank, &dev)
            .unsqueeze_dim::<3>(0)
            .expand([batch, self.rank, self.rank]);
        let m_cap = eye + ut.matmul(d_inv_u);

        let log_det_cap = batched_small_spd_logdet(m_cap, self.rank);
        let log_det_d = diag_prec.log().sum_dim(1).squeeze_dim::<1>(1);
        let log_det_lambda = log_det_d + log_det_cap;
        let const_term = (self.dim as f32) * (2.0 * std::f32::consts::PI).ln();
        (quad_d + quad_u - log_det_lambda + const_term) * (-0.5)
    }
}

/// Differentiable batched Cholesky `log det(M)` for the capacitance matrix `M = I + U^T D^{-1} U`
/// (`[B, r, r]`, strictly `M >= I` SPD by construction, `r <= 16`).
///
/// The `clamp_min(1e-7)` guard is strictly a floating-point safety net for `M >= I`; callers must
/// not reuse this helper on general indefinite matrices.
pub(crate) fn batched_small_spd_logdet(m_cap: Tensor<3>, r: usize) -> Tensor<1> {
    let [batch, _, _] = m_cap.dims();
    let dev = m_cap.device();
    // Store Cholesky columns/entries in a small Rust table of `[B]` tensors (exact autograd!)
    let mut l_entries: Vec<Vec<Option<Tensor<1>>>> = vec![vec![None; r]; r];
    let mut log_det = Tensor::<1>::zeros([batch], &dev);

    for i in 0..r {
        for j in 0..=i {
            let mut sum = m_cap
                .clone()
                .slice([0..batch, i..i + 1, j..j + 1])
                .reshape([batch]);
            for k in 0..j {
                let lik = l_entries[i][k].as_ref().expect("lower entry computed");
                let ljk = l_entries[j][k].as_ref().expect("lower entry computed");
                sum = sum - lik.clone() * ljk.clone();
            }
            if i == j {
                let diag = sum.clamp_min(1e-7).sqrt();
                log_det = log_det + diag.clone().log() * 2.0;
                l_entries[i][i] = Some(diag);
            } else {
                let ljj = l_entries[j][j].as_ref().expect("diag computed");
                l_entries[i][j] = Some(sum / ljj.clone());
            }
        }
    }
    log_det
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn low_rank_diag_burn_log_prob_matches_f64_and_woodbury_covariance() {
        let dev = Device::default();
        let cfg = LowRankBaseConfig {
            dim: 8,
            cond_dim: 4,
            rank: 3,
            hidden_dim: 16,
        };
        let model = LowRankDiagGaussianBase::new(&cfg, &dev);
        assert_eq!(model.capability(), ArtifactCapability::NormalizedPosterior);

        // Non-zero conditioning + z
        let z_vec = [0.2_f32, -0.5, 1.1, -0.3, 0.7, -0.8, 0.4, 0.1];
        let c_vec = [0.5_f32, -0.2, 0.8, -0.4];
        let z_t = Tensor::<1>::from_floats(z_vec.as_slice(), &dev).reshape([1, 8]);
        let c_t = Tensor::<1>::from_floats(c_vec.as_slice(), &dev).reshape([1, 4]);

        let (mu_t, d_t, u_t) = model.predict_params(c_t.clone());
        let lp_burn: Vec<f32> = model.log_prob(z_t, c_t).into_data().try_to_vec().unwrap();

        let mu_f64: Vec<f64> = mu_t
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f64::from)
            .collect();
        let d_f64: Vec<f64> = d_t
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f64::from)
            .collect();
        let u_f64: Vec<f64> = u_t
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f64::from)
            .collect();
        let z_f64: Vec<f64> = z_vec.iter().map(|&v| f64::from(v)).collect();
        let lp_ref = low_rank_diag_log_prob_f64(&z_f64, &mu_f64, &d_f64, &u_f64, 3).unwrap();
        assert!(
            (f64::from(lp_burn[0]) - lp_ref).abs() < 1e-4,
            "Burn vs f64 mismatch: {} vs {}",
            lp_burn[0],
            lp_ref
        );

        // Verify Woodbury sampler reconstructs exact Lambda^{-1} covariance deterministically:
        // x(xi, eta) - mu = Lambda^{-1} (D^{1/2} xi + U eta) is linear in (xi, eta) in R^{d+r},
        // so summing outer products over all d + r standard basis vectors equals exact Cov(x) = Lambda^{-1}.
        let mu = [0.5, -0.2, 0.1, 0.3];
        let diag = [2.0, 1.5, 3.0, 2.5];
        let u = [0.8, -0.3, 0.5, 0.9, -0.4, 0.7, 0.6, 0.2]; // 4x2
        let d = 4;
        let r = 2;
        let mut cov = vec![0.0_f64; d * d];
        for k in 0..(d + r) {
            let mut xi = vec![0.0_f64; d];
            let mut eta = vec![0.0_f64; r];
            if k < d {
                xi[k] = 1.0;
            } else {
                eta[k - d] = 1.0;
            }
            let x = low_rank_diag_sample_f64(&mu, &diag, &u, r, &xi, &eta).unwrap();
            let lp_s = low_rank_diag_log_prob_f64(&x, &mu, &diag, &u, r).unwrap();
            assert!(lp_s.is_finite());
            for i in 0..d {
                let di = x[i] - mu[i];
                for j in 0..d {
                    cov[i * d + j] += di * (x[j] - mu[j]);
                }
            }
        }
        // Build explicit Lambda = diag(d) + U U^T and assert Cov * Lambda == I_4
        let mut lambda = vec![0.0_f64; d * d];
        for i in 0..d {
            lambda[i * d + i] = diag[i];
            for j in 0..d {
                for a in 0..r {
                    lambda[i * d + j] += u[i * r + a] * u[j * r + a];
                }
            }
        }
        for i in 0..d {
            for j in 0..d {
                let mut prod = 0.0_f64;
                for k in 0..d {
                    prod += cov[i * d + k] * lambda[k * d + j];
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (prod - expected).abs() < 1e-12,
                    "Cov * Lambda[{i},{j}] = {prod}, expected {expected}"
                );
            }
        }
        // Verify distinct dimension mismatch payloads
        let err_mu = low_rank_diag_log_prob_f64(&[0.0; 4], &[0.0; 3], &diag, &u, r).unwrap_err();
        assert!(err_mu.to_string().contains("expected 4") || err_mu.to_string().contains('3'));
    }

    #[cfg(feature = "wgpu")]
    #[test]
    fn low_rank_diag_log_prob_runs_on_wgpu() {
        let dev = Device::default();
        let cfg = LowRankBaseConfig {
            dim: 12,
            cond_dim: 6,
            rank: 4,
            hidden_dim: 16,
        };
        let model = LowRankDiagGaussianBase::new(&cfg, &dev);
        let z = Tensor::<2>::zeros([4, 12], &dev);
        let c = Tensor::<2>::ones([4, 6], &dev);
        let lp: Vec<f32> = model.log_prob(z, c).into_data().try_to_vec().unwrap();
        assert_eq!(lp.len(), 4);
        assert!(lp.iter().all(|v| v.is_finite()));
    }
}
