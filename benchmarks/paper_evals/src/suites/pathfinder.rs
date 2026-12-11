//! Zhang et al. (2022, JMLR) Pathfinder benchmark targets.

use std::f64::consts::PI;

use numenomics_vnext::target::Target;

use crate::math::{
    SplitMix64, log_half_cauchy_lpdf_grad, log_half_normal_lpdf_grad, normal_lpdf_grad,
    normal_obs_grad, sigmoid, softplus,
};
use crate::{EvalTarget, Suite};

// ---------------------------------------------------------------------------
// 1. pf_eight_schools_cp: Centered Eight Schools (10D)
// ---------------------------------------------------------------------------

pub struct PfEightSchoolsCp {
    y: [f64; 8],
    sigma: [f64; 8],
}

impl PfEightSchoolsCp {
    pub const fn new() -> Self {
        Self {
            y: [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0],
            sigma: [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0],
        }
    }
}

impl Default for PfEightSchoolsCp {
    fn default() -> Self {
        Self::new()
    }
}

impl Target for PfEightSchoolsCp {
    fn dim(&self) -> usize {
        10
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        let mut g = vec![0.0; 10];
        self.log_density_grad(x, &mut g)
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        grad.fill(0.0);
        let mu = x[0];
        let log_tau = x[1];
        let (lp_mu, g_mu) = normal_lpdf_grad(mu, 0.0, 5.0);
        let (lp_tau, g_tau) = log_half_cauchy_lpdf_grad(log_tau, 5.0);
        let mut lp = lp_mu + lp_tau;
        grad[0] += g_mu;
        grad[1] += g_tau;

        for j in 0..8 {
            let th = x[2 + j];
            let (lpt, gt, gmu, glt) = normal_obs_grad(th, mu, log_tau);
            lp += lpt;
            grad[2 + j] += gt;
            grad[0] += gmu;
            grad[1] += glt;

            let (lpy, gy) = normal_lpdf_grad(th, self.y[j], self.sigma[j]);
            lp += lpy;
            grad[2 + j] += gy;
        }
        lp
    }
}

impl EvalTarget for PfEightSchoolsCp {
    fn name(&self) -> &'static str {
        "pf_eight_schools_cp"
    }

    fn suite(&self) -> Suite {
        Suite::Pathfinder
    }
}

// ---------------------------------------------------------------------------
// 2. pf_neals_funnel_10d: 10D Neal's Funnel
// ---------------------------------------------------------------------------

pub struct PfNealsFunnel10d;

impl Target for PfNealsFunnel10d {
    fn dim(&self) -> usize {
        10
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        let mut g = vec![0.0; 10];
        self.log_density_grad(x, &mut g)
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let v = x[0];
        let (mut lp, gv) = normal_lpdf_grad(v, 0.0, 3.0);
        grad[0] = gv;
        let inv_var = (-v).exp();
        let half_v = 0.5 * v;
        let c = 0.5 * (2.0 * PI).ln();
        let mut sum_z2 = 0.0;
        for j in 1..10 {
            let xj = x[j];
            let z2 = xj * xj * inv_var;
            sum_z2 += z2;
            lp += -half_v - c - 0.5 * z2;
            grad[j] = -xj * inv_var;
        }
        grad[0] += -4.5 + 0.5 * sum_z2;
        lp
    }
}

impl EvalTarget for PfNealsFunnel10d {
    fn name(&self) -> &'static str {
        "pf_neals_funnel_10d"
    }

    fn suite(&self) -> Suite {
        Suite::Pathfinder
    }

    fn ref_moments(&self) -> Option<(Vec<f64>, Vec<f64>)> {
        let mut sd = vec![(9.0 / 4.0_f64).exp(); 10];
        sd[0] = 3.0;
        Some((vec![0.0; 10], sd))
    }
}

// ---------------------------------------------------------------------------
// 3. pf_earnings_reg: Log-Earnings Linear Regression (5D)
// ---------------------------------------------------------------------------
// Layout: [beta_0, beta_1, beta_2, beta_3, log_sigma]

pub struct PfEarningsReg {
    n_obs: usize,
    x1: Vec<f64>,
    x2: Vec<f64>,
    x3: Vec<f64>,
    y: Vec<f64>,
}

impl PfEarningsReg {
    pub fn new() -> Self {
        let n_obs = 250;
        let mut rng = SplitMix64::new(0x5046_3232_0003);
        let mut x1 = Vec::with_capacity(n_obs);
        let mut x2 = Vec::with_capacity(n_obs);
        let mut x3 = Vec::with_capacity(n_obs);
        let mut y = Vec::with_capacity(n_obs);
        for _ in 0..n_obs {
            let v1 = rng.next_normal();
            let v2 = 0.5 * v1 + 0.866 * rng.next_normal();
            let v3 = if rng.next_f64() < 0.5 { 1.0 } else { 0.0 };
            let yi = 9.5 + 0.35 * v1 + 0.15 * v2 - 0.25 * v3 + 0.65 * rng.next_normal();
            x1.push(v1);
            x2.push(v2);
            x3.push(v3);
            y.push(yi);
        }
        Self {
            n_obs,
            x1,
            x2,
            x3,
            y,
        }
    }
}

impl Default for PfEarningsReg {
    fn default() -> Self {
        Self::new()
    }
}

impl Target for PfEarningsReg {
    fn dim(&self) -> usize {
        5
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        let mut g = vec![0.0; 5];
        self.log_density_grad(x, &mut g)
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        grad.fill(0.0);
        let b0 = x[0];
        let b1 = x[1];
        let b2 = x[2];
        let b3 = x[3];
        let lsy = x[4];

        let mut lp = 0.0;
        for j in 0..4 {
            let (lpb, gb) = normal_lpdf_grad(x[j], 0.0, 10.0);
            lp += lpb;
            grad[j] += gb;
        }
        let (lps, gs) = log_half_normal_lpdf_grad(lsy, 5.0);
        lp += lps;
        grad[4] += gs;

        for i in 0..self.n_obs {
            let pred = b0 + b1 * self.x1[i] + b2 * self.x2[i] + b3 * self.x3[i];
            let (lpy, _gx, gmu, gls) = normal_obs_grad(self.y[i], pred, lsy);
            lp += lpy;
            grad[0] += gmu;
            grad[1] += gmu * self.x1[i];
            grad[2] += gmu * self.x2[i];
            grad[3] += gmu * self.x3[i];
            grad[4] += gls;
        }
        lp
    }
}

impl EvalTarget for PfEarningsReg {
    fn name(&self) -> &'static str {
        "pf_earnings_reg"
    }

    fn suite(&self) -> Suite {
        Suite::Pathfinder
    }
}

// ---------------------------------------------------------------------------
// 4. pf_glm_binomial: 12D Binomial GLM
// ---------------------------------------------------------------------------

pub struct PfGlmBinomial {
    dim: usize,
    n_obs: usize,
    trials: f64,
    x_mat: Vec<f64>,
    y: Vec<f64>,
}

impl PfGlmBinomial {
    pub fn new() -> Self {
        let dim = 12;
        let n_obs = 150;
        let trials = 20.0;
        let mut rng = SplitMix64::new(0x5046_3232_0004);
        let mut x_mat = vec![0.0; n_obs * dim];
        for i in 0..n_obs {
            x_mat[i * dim] = 1.0;
            for j in 1..dim {
                x_mat[i * dim + j] = rng.next_normal();
            }
        }
        let beta_true: Vec<f64> = (0..dim)
            .map(|j| {
                if j == 0 {
                    -0.4
                } else {
                    0.25 * if j % 2 == 0 { 1.0 } else { -1.0 }
                }
            })
            .collect();
        let mut y = Vec::with_capacity(n_obs);
        for i in 0..n_obs {
            let eta: f64 = (0..dim).map(|j| x_mat[i * dim + j] * beta_true[j]).sum();
            let p = sigmoid(eta);
            let mut succ = 0.0;
            for _ in 0..20 {
                if rng.next_f64() < p {
                    succ += 1.0;
                }
            }
            y.push(succ);
        }
        Self {
            dim,
            n_obs,
            trials,
            x_mat,
            y,
        }
    }
}

impl Default for PfGlmBinomial {
    fn default() -> Self {
        Self::new()
    }
}

impl Target for PfGlmBinomial {
    fn dim(&self) -> usize {
        self.dim
    }

    fn log_density(&self, beta: &[f64]) -> f64 {
        let mut g = vec![0.0; self.dim];
        self.log_density_grad(beta, &mut g)
    }

    fn log_density_grad(&self, beta: &[f64], grad: &mut [f64]) -> f64 {
        let mut lp = 0.0;
        for j in 0..self.dim {
            let (p_lp, p_g) = normal_lpdf_grad(beta[j], 0.0, 5.0);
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
            lp += yi * eta - self.trials * softplus(eta);
            let resid = yi - self.trials * sigmoid(eta);
            for j in 0..self.dim {
                grad[j] += resid * row[j];
            }
        }
        lp
    }
}

impl EvalTarget for PfGlmBinomial {
    fn name(&self) -> &'static str {
        "pf_glm_binomial"
    }

    fn suite(&self) -> Suite {
        Suite::Pathfinder
    }
}
