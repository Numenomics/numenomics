//! Hoffman & Gelman (2014, JMLR) NUTS/HMC benchmark targets.

use numenomics_vnext::target::Target;

use crate::math::{
    SplitMix64, log_half_cauchy_lpdf_grad, log_half_normal_lpdf_grad, normal_lpdf_grad,
    normal_obs_grad, seeded_orthogonal, sigmoid, softplus,
};
use crate::{EvalTarget, Suite};

// ---------------------------------------------------------------------------
// 1. hg14_mvn_250d: 250D Correlated MVN with power-law spectrum
// ---------------------------------------------------------------------------

pub struct Hg14Mvn250d {
    dim: usize,
    q: Vec<f64>,       // d x d orthogonal
    inv_eig: Vec<f64>, // 1 / lambda_j
    ref_sd: Vec<f64>,
}

impl Hg14Mvn250d {
    pub fn new() -> Self {
        let d = 250;
        let q = seeded_orthogonal(0x4847_3134_0001, d);
        let mut eig = vec![0.0; d];
        let mut inv_eig = vec![0.0; d];
        for j in 0..d {
            // Condition number ~ 1000 across 250 dims.
            let lam = 10.0 * (1.0 + (j as f64) / 8.0).powi(-2);
            eig[j] = lam;
            inv_eig[j] = 1.0 / lam;
        }
        // Sigma_ii = sum_k Q_ik^2 * eig_k
        let mut ref_sd = vec![0.0; d];
        for i in 0..d {
            let var_i: f64 = (0..d).map(|k| q[i * d + k].powi(2) * eig[k]).sum();
            ref_sd[i] = var_i.sqrt();
        }
        Self {
            dim: d,
            q,
            inv_eig,
            ref_sd,
        }
    }
}

impl Default for Hg14Mvn250d {
    fn default() -> Self {
        Self::new()
    }
}

impl Target for Hg14Mvn250d {
    fn dim(&self) -> usize {
        self.dim
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        let d = self.dim;
        let mut lp = 0.0;
        for k in 0..d {
            let mut z = 0.0;
            for i in 0..d {
                z += self.q[i * d + k] * x[i];
            }
            lp -= 0.5 * z * z * self.inv_eig[k];
        }
        lp
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let d = self.dim;
        let mut z = vec![0.0; d];
        for i in 0..d {
            let xi = x[i];
            let row = &self.q[i * d..(i + 1) * d];
            for k in 0..d {
                z[k] += row[k] * xi;
            }
        }
        let mut lp = 0.0;
        for k in 0..d {
            lp -= 0.5 * z[k] * z[k] * self.inv_eig[k];
            z[k] *= -self.inv_eig[k];
        }
        for i in 0..d {
            let row = &self.q[i * d..(i + 1) * d];
            let mut g = 0.0;
            for k in 0..d {
                g += row[k] * z[k];
            }
            grad[i] = g;
        }
        lp
    }
}

impl EvalTarget for Hg14Mvn250d {
    fn name(&self) -> &'static str {
        "hg14_mvn_250d"
    }

    fn suite(&self) -> Suite {
        Suite::NutsHmc
    }

    fn ref_moments(&self) -> Option<(Vec<f64>, Vec<f64>)> {
        Some((vec![0.0; self.dim], self.ref_sd.clone()))
    }

    fn has_gaussian_marginals(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// 2. hg14_logistic_german: 25D Bayesian Logistic Regression
// ---------------------------------------------------------------------------

pub struct Hg14LogisticGerman {
    dim: usize,
    n_obs: usize,
    x_mat: Vec<f64>, // n_obs x dim (col 0 = 1.0 intercept)
    y: Vec<f64>,
}

impl Hg14LogisticGerman {
    pub fn new() -> Self {
        let n_obs = 600;
        let dim = 25;
        let mut rng = SplitMix64::new(0x4847_3134_0002);
        let mut x_mat = vec![0.0; n_obs * dim];
        for i in 0..n_obs {
            x_mat[i * dim] = 1.0;
            let z_shared = rng.next_normal();
            for j in 1..dim {
                x_mat[i * dim + j] = 0.4 * z_shared + 0.9165 * rng.next_normal();
            }
        }
        let mut beta_true = vec![0.0; dim];
        for j in 0..dim {
            beta_true[j] = if j % 3 == 0 { 0.35 } else { -0.15 };
        }
        let mut y = vec![0.0; n_obs];
        for i in 0..n_obs {
            let eta: f64 = (0..dim).map(|j| x_mat[i * dim + j] * beta_true[j]).sum();
            y[i] = if rng.next_f64() < sigmoid(eta) {
                1.0
            } else {
                0.0
            };
        }
        Self {
            dim,
            n_obs,
            x_mat,
            y,
        }
    }
}

impl Default for Hg14LogisticGerman {
    fn default() -> Self {
        Self::new()
    }
}

impl Target for Hg14LogisticGerman {
    fn dim(&self) -> usize {
        self.dim
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        let mut g = vec![0.0; self.dim];
        self.log_density_grad(x, &mut g)
    }

    fn log_density_grad(&self, beta: &[f64], grad: &mut [f64]) -> f64 {
        let mut lp = 0.0;
        let prior_sd = 10.0;
        for j in 0..self.dim {
            let (p_lp, p_g) = normal_lpdf_grad(beta[j], 0.0, prior_sd);
            lp += p_lp;
            grad[j] = p_g;
        }
        for i in 0..self.n_obs {
            let row = &self.x_mat[i * self.dim..(i + 1) * self.dim];
            let mut eta = 0.0;
            for j in 0..self.dim {
                eta += row[j] * beta[j];
            }
            let yi = self.y[i];
            lp += yi * eta - softplus(eta);
            let resid = yi - sigmoid(eta);
            for j in 0..self.dim {
                grad[j] += resid * row[j];
            }
        }
        lp
    }
}

impl EvalTarget for Hg14LogisticGerman {
    fn name(&self) -> &'static str {
        "hg14_logistic_german"
    }

    fn suite(&self) -> Suite {
        Suite::NutsHmc
    }
}

// ---------------------------------------------------------------------------
// 3. hg14_hier_logistic: Hierarchical Logistic Regression (19D)
// ---------------------------------------------------------------------------
// Layout: [mu_alpha, log_sigma_alpha, beta_0, beta_1, alpha_0 .. alpha_{G-1}]

pub struct Hg14HierLogistic {
    n_groups: usize,
    group_idx: Vec<usize>,
    x1: Vec<f64>,
    x2: Vec<f64>,
    y: Vec<f64>,
}

impl Hg14HierLogistic {
    pub fn new() -> Self {
        let n_groups = 15;
        let per_group = 20;
        let n_obs = n_groups * per_group;
        let mut rng = SplitMix64::new(0x4847_3134_0003);
        let mut alphas = Vec::with_capacity(n_groups);
        for _ in 0..n_groups {
            alphas.push(-0.3 + 0.8 * rng.next_normal());
        }
        let mut group_idx = Vec::with_capacity(n_obs);
        let mut x1 = Vec::with_capacity(n_obs);
        let mut x2 = Vec::with_capacity(n_obs);
        let mut y = Vec::with_capacity(n_obs);
        for g in 0..n_groups {
            for _ in 0..per_group {
                let v1 = rng.next_normal();
                let v2 = rng.next_normal();
                let eta = alphas[g] + 0.7 * v1 - 0.5 * v2;
                group_idx.push(g);
                x1.push(v1);
                x2.push(v2);
                y.push(if rng.next_f64() < sigmoid(eta) {
                    1.0
                } else {
                    0.0
                });
            }
        }
        Self {
            n_groups,
            group_idx,
            x1,
            x2,
            y,
        }
    }
}

impl Default for Hg14HierLogistic {
    fn default() -> Self {
        Self::new()
    }
}

impl Target for Hg14HierLogistic {
    fn dim(&self) -> usize {
        4 + self.n_groups
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        let mut g = vec![0.0; self.dim()];
        self.log_density_grad(x, &mut g)
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        grad.fill(0.0);
        let mu_a = x[0];
        let log_sig_a = x[1];
        let b1 = x[2];
        let b2 = x[3];

        let (lp_mu, g_mu) = normal_lpdf_grad(mu_a, 0.0, 5.0);
        let (lp_sig, g_sig) = log_half_normal_lpdf_grad(log_sig_a, 2.0);
        let (lp_b1, g_b1) = normal_lpdf_grad(b1, 0.0, 5.0);
        let (lp_b2, g_b2) = normal_lpdf_grad(b2, 0.0, 5.0);

        let mut lp = lp_mu + lp_sig + lp_b1 + lp_b2;
        grad[0] += g_mu;
        grad[1] += g_sig;
        grad[2] += g_b1;
        grad[3] += g_b2;

        for g in 0..self.n_groups {
            let a_g = x[4 + g];
            let (lpa, ga, gmu, gls) = normal_obs_grad(a_g, mu_a, log_sig_a);
            lp += lpa;
            grad[4 + g] += ga;
            grad[0] += gmu;
            grad[1] += gls;
        }

        for i in 0..self.y.len() {
            let g = self.group_idx[i];
            let eta = x[4 + g] + b1 * self.x1[i] + b2 * self.x2[i];
            let yi = self.y[i];
            lp += yi * eta - softplus(eta);
            let r = yi - sigmoid(eta);
            grad[4 + g] += r;
            grad[2] += r * self.x1[i];
            grad[3] += r * self.x2[i];
        }
        lp
    }
}

impl EvalTarget for Hg14HierLogistic {
    fn name(&self) -> &'static str {
        "hg14_hier_logistic"
    }

    fn suite(&self) -> Suite {
        Suite::NutsHmc
    }
}

// ---------------------------------------------------------------------------
// 4. hg14_stochastic_vol: Stochastic Volatility Latent-AR1 (103D)
// ---------------------------------------------------------------------------
// Layout: [mu, u_phi (phi = tanh(u_phi)), log_sigma, h_0 .. h_{T-1}]

pub struct Hg14StochasticVol {
    t_len: usize,
    y: Vec<f64>,
}

impl Hg14StochasticVol {
    pub fn new() -> Self {
        let t_len = 100;
        let mut rng = SplitMix64::new(0x4847_3134_0004);
        let mu = -1.0;
        let phi = 0.92_f64;
        let sigma = 0.25;
        let mut h = mu + (sigma / (1.0 - phi * phi).sqrt()) * rng.next_normal();
        let mut y = Vec::with_capacity(t_len);
        for t in 0..t_len {
            if t > 0 {
                h = mu + phi * (h - mu) + sigma * rng.next_normal();
            }
            y.push((0.5 * h).exp() * rng.next_normal());
        }
        Self { t_len, y }
    }
}

impl Default for Hg14StochasticVol {
    fn default() -> Self {
        Self::new()
    }
}

impl Target for Hg14StochasticVol {
    fn dim(&self) -> usize {
        3 + self.t_len
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        let mut g = vec![0.0; self.dim()];
        self.log_density_grad(x, &mut g)
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        grad.fill(0.0);
        let mu = x[0];
        let u_phi = x[1];
        let log_sigma = x[2];

        let phi = u_phi.tanh();
        let abs_u = u_phi.abs();
        let exp_neg2u = (-2.0 * abs_u).exp();
        let sech_u = 2.0 * (-abs_u).exp() / (1.0 + exp_neg2u);
        let one_minus_phi2 = sech_u * sech_u; // exact sech^2(u_phi) without cancellation
        let log_sech_u = 2.0_f64.ln() - abs_u - (1.0 + exp_neg2u).ln();
        let sigma = log_sigma.exp();
        let inv_s2 = 1.0 / (sigma * sigma);

        // Priors: mu ~ N(0, 10), u_phi ~ N(1.5, 0.8), sigma ~ HalfCauchy(0, 1)
        let (lp_mu, g_mu) = normal_lpdf_grad(mu, 0.0, 10.0);
        let (lp_uphi, g_uphi) = normal_lpdf_grad(u_phi, 1.5, 0.8);
        let (lp_sig, g_sig) = log_half_cauchy_lpdf_grad(log_sigma, 1.0);

        let mut lp = lp_mu + lp_uphi + lp_sig;
        grad[0] += g_mu;
        grad[1] += g_uphi;
        grad[2] += g_sig;

        // Initial state h_0 ~ N(mu, sigma^2 / (1 - phi^2))
        let h0 = x[3];
        let diff0 = h0 - mu;
        lp += log_sech_u - log_sigma - 0.5 * one_minus_phi2 * diff0 * diff0 * inv_s2;
        grad[3] += -one_minus_phi2 * diff0 * inv_s2;
        grad[0] += one_minus_phi2 * diff0 * inv_s2;
        grad[2] += -1.0 + one_minus_phi2 * diff0 * diff0 * inv_s2;
        grad[1] += -phi + phi * one_minus_phi2 * diff0 * diff0 * inv_s2;

        // AR(1) transitions h_t | h_{t-1} ~ N(mu + phi * (h_{t-1} - mu), sigma^2)
        for t in 1..self.t_len {
            let ht = x[3 + t];
            let hprev = x[2 + t];
            let mean_t = mu + phi * (hprev - mu);
            let resid = ht - mean_t;
            lp += -log_sigma - 0.5 * resid * resid * inv_s2;
            let d_resid = -resid * inv_s2;
            grad[3 + t] += d_resid;
            grad[2 + t] -= d_resid * phi;
            grad[0] -= d_resid * (1.0 - phi);
            grad[1] -= d_resid * (hprev - mu) * one_minus_phi2;
            grad[2] += -1.0 + resid * resid * inv_s2;
        }

        // Likelihood y_t | h_t ~ N(0, exp(h_t))
        for t in 0..self.t_len {
            let ht = x[3 + t];
            let y2_exp = self.y[t] * self.y[t] * (-ht).exp();
            lp += -0.5 * ht - 0.5 * y2_exp;
            grad[3 + t] += -0.5 + 0.5 * y2_exp;
        }
        lp
    }
}

impl EvalTarget for Hg14StochasticVol {
    fn name(&self) -> &'static str {
        "hg14_stochastic_vol"
    }

    fn suite(&self) -> Suite {
        Suite::NutsHmc
    }
}
