//! `sbibm` (Lueckmann et al. 2021) & BayesFlow (Radev et al. 2023) benchmark targets.

use std::f64::consts::PI;
use std::sync::Arc;

use numenomics_core::rng::Substream;
use numenomics_vnext::target::Target;
use numenomics_vnext::tce::proposal::{GaussianProposal, Proposal};
use numenomics_vnext::types::SimulatorModel;

use crate::math::{
    SplitMix64, log_add_exp, logistic_transform_grad, normal_lpdf_grad, sigmoid, softplus,
};
use crate::{EvalTarget, Suite};

/// Exact `Logistic(0, 1)^d` prior in unconstrained `u`-space, matching
/// `theta = lo + (hi - lo) * sigmoid(u)` with `theta ~ Uniform(lo, hi)^d`.
struct LogisticBoxPrior {
    dim: usize,
}

impl LogisticBoxPrior {
    const fn new(dim: usize) -> Self {
        Self { dim }
    }
}

impl Proposal for LogisticBoxPrior {
    fn dim(&self) -> usize {
        self.dim
    }

    fn sample(&self, rng: &mut Substream) -> Vec<f64> {
        (0..self.dim)
            .map(|_| {
                let w = substream_uniform(rng).clamp(1e-15, 1.0 - 1e-15);
                (w / (1.0 - w)).ln()
            })
            .collect()
    }

    fn log_prob(&self, x: &[f64]) -> f64 {
        x.iter().map(|&z| -softplus(-z) - softplus(z)).sum()
    }

    fn log_prob_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let mut lp = 0.0;
        for (j, &z) in x.iter().enumerate() {
            lp += -softplus(-z) - softplus(z);
            grad[j] = 1.0 - 2.0 * sigmoid(z);
        }
        lp
    }
}

/// Exact AR(1) Gaussian prior for `sbibm_bernoulli_glm`:
/// `th[0] ~ N(0, sd0^2)`, `th[j] | th[j-1] ~ N(rho * th[j-1], 1 - rho^2)`.
struct Ar1GaussianPrior {
    dim: usize,
    sd0: f64,
    rho: f64,
    sig_ar: f64,
}

impl Ar1GaussianPrior {
    fn new(dim: usize, sd0: f64, rho: f64) -> Self {
        Self {
            dim,
            sd0,
            rho,
            sig_ar: (1.0 - rho * rho).sqrt(),
        }
    }
}

impl Proposal for Ar1GaussianPrior {
    fn dim(&self) -> usize {
        self.dim
    }

    fn sample(&self, rng: &mut Substream) -> Vec<f64> {
        let mut th = vec![0.0; self.dim];
        if self.dim == 0 {
            return th;
        }
        th[0] = self.sd0 * substream_normal(rng);
        for j in 1..self.dim {
            th[j] = self.rho * th[j - 1] + self.sig_ar * substream_normal(rng);
        }
        th
    }

    fn log_prob(&self, x: &[f64]) -> f64 {
        let mut g = vec![0.0; self.dim];
        self.log_prob_grad(x, &mut g)
    }

    fn log_prob_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        grad.fill(0.0);
        if self.dim == 0 {
            return 0.0;
        }
        let (lp0, g0) = normal_lpdf_grad(x[0], 0.0, self.sd0);
        let mut lp = lp0;
        grad[0] += g0;
        for j in 1..self.dim {
            let (lpk, gk) = normal_lpdf_grad(x[j], self.rho * x[j - 1], self.sig_ar);
            lp += lpk;
            grad[j] += gk;
            grad[j - 1] -= self.rho * gk;
        }
        lp
    }
}

fn substream_normal(rng: &mut Substream) -> f64 {
    let u1 = (((rng.next_u64() >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)).max(1e-15);
    let u2 = ((rng.next_u64() >> 11) as f64 + 0.5) / ((1u64 << 53) as f64);
    (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
}

fn substream_uniform(rng: &mut Substream) -> f64 {
    ((rng.next_u64() >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
}

// ---------------------------------------------------------------------------
// 1. sbibm_two_moons: 2D Multimodal Crescent
// ---------------------------------------------------------------------------

pub struct SbibmTwoMoons {
    x_obs: [f64; 2],
}

impl SbibmTwoMoons {
    pub const fn new() -> Self {
        Self { x_obs: [0.0, 0.0] }
    }
}

impl Default for SbibmTwoMoons {
    fn default() -> Self {
        Self::new()
    }
}

impl Target for SbibmTwoMoons {
    fn dim(&self) -> usize {
        2
    }

    fn log_density(&self, u: &[f64]) -> f64 {
        let mut g = [0.0; 2];
        self.log_density_grad(u, &mut g)
    }

    fn log_density_grad(&self, u: &[f64], grad: &mut [f64]) -> f64 {
        let (t0, dt0, lj0, dlj0) = logistic_transform_grad(u[0], -1.0, 1.0);
        let (t1, dt1, lj1, dlj1) = logistic_transform_grad(u[1], -1.0, 1.0);

        let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
        let s = t0 + t1;
        let abs_s = s.abs();
        let dabs_ds = if s >= 0.0 { 1.0 } else { -1.0 };

        let y0 = self.x_obs[0] + abs_s * inv_sqrt2 - 0.25;
        let y1 = self.x_obs[1] - (-t0 + t1) * inv_sqrt2;
        if y0 == 0.0 && y1 == 0.0 {
            grad[0] = 0.0;
            grad[1] = 0.0;
            return f64::NEG_INFINITY;
        }
        let r_abs = y0.hypot(y1);
        let sign_y0 = if y0 >= 0.0 { 1.0 } else { -1.0 };
        let r_signed = sign_y0 * r_abs;

        // Exact simulator likelihood: a ~ Uniform(-pi/2, pi/2), r ~ Normal(0.1, 0.01^2)
        let sigma_r = 0.01;
        let diff_r = (r_signed - 0.1) / sigma_r;
        let lp_r =
            -PI.ln() - sigma_r.ln() - 0.5 * (2.0 * PI).ln() - 0.5 * diff_r * diff_r - r_abs.ln();

        let dlp_dr_abs = (-diff_r / sigma_r) * sign_y0 - 1.0 / r_abs;
        let dlp_dy0 = dlp_dr_abs * (y0 / r_abs);
        let dlp_dy1 = dlp_dr_abs * (y1 / r_abs);

        let dy0_dt0 = dabs_ds * inv_sqrt2;
        let dy0_dt1 = dabs_ds * inv_sqrt2;
        let dy1_dt0 = inv_sqrt2;
        let dy1_dt1 = -inv_sqrt2;

        let g_t0 = dlp_dy0 * dy0_dt0 + dlp_dy1 * dy1_dt0;
        let g_t1 = dlp_dy0 * dy0_dt1 + dlp_dy1 * dy1_dt1;

        grad[0] = g_t0 * dt0 + dlj0;
        grad[1] = g_t1 * dt1 + dlj1;

        lp_r + lj0 + lj1
    }
}

impl EvalTarget for SbibmTwoMoons {
    fn name(&self) -> &'static str {
        "sbibm_two_moons"
    }

    fn suite(&self) -> Suite {
        Suite::BayesflowSbi
    }

    fn test_point(&self) -> Vec<f64> {
        let u = 2.0 * 0.25_f64.atanh();
        vec![u, u]
    }

    fn simulator(&self) -> Option<SimulatorModel> {
        let x_obs = self.x_obs.to_vec();
        Some(SimulatorModel {
            simulate: Arc::new(move |u, rng| {
                let t0 = -1.0 + 2.0 * sigmoid(u[0]);
                let t1 = -1.0 + 2.0 * sigmoid(u[1]);
                let a = (substream_uniform(rng) - 0.5) * PI;
                let r = 0.1 + 0.01 * substream_normal(rng);
                let p0 = r * a.cos() + 0.25;
                let p1 = r * a.sin();
                let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
                let s0 = -(t0 + t1).abs() * inv_sqrt2;
                let s1 = (-t0 + t1) * inv_sqrt2;
                vec![p0 + s0, p1 + s1]
            }),
            prior: Arc::new(LogisticBoxPrior::new(2)),
            y_obs: x_obs,
            n_simulations: 2000,
        })
    }
}

// ---------------------------------------------------------------------------
// 2. sbibm_slcp: 5D -> 8D Simple Likelihood Complex Posterior (4 symmetric modes)
// ---------------------------------------------------------------------------

pub struct SbibmSlcp {
    y_obs: [[f64; 2]; 4],
}

impl SbibmSlcp {
    pub fn new() -> Self {
        let mut rng = SplitMix64::new(0x5342_4930_0002);
        let theta_true: [f64; 5] = [0.7, -1.2, -0.8, 0.9, 0.3];
        let s1 = theta_true[2] * theta_true[2];
        let s2 = theta_true[3] * theta_true[3];
        let rho = theta_true[4].tanh();
        let c = (1.0 - rho * rho).sqrt();
        let mut y_obs = [[0.0; 2]; 4];
        for k in 0..4 {
            let z0 = rng.next_normal();
            let z1 = rng.next_normal();
            y_obs[k][0] = theta_true[0] + s1 * z0;
            y_obs[k][1] = theta_true[1] + s2 * (rho * z0 + c * z1);
        }
        Self { y_obs }
    }
}

impl Default for SbibmSlcp {
    fn default() -> Self {
        Self::new()
    }
}

impl Target for SbibmSlcp {
    fn dim(&self) -> usize {
        5
    }

    fn log_density(&self, u: &[f64]) -> f64 {
        let mut g = [0.0; 5];
        self.log_density_grad(u, &mut g)
    }

    fn log_density_grad(&self, u: &[f64], grad: &mut [f64]) -> f64 {
        let mut th = [0.0; 5];
        let mut dth = [0.0; 5];
        let mut lp = 0.0;
        let mut g_th = [0.0; 5];
        for j in 0..5 {
            let (v, dv, lj, dlj) = logistic_transform_grad(u[j], -3.0, 3.0);
            th[j] = v;
            dth[j] = dv;
            lp += lj;
            grad[j] = dlj;
        }

        let mu0 = th[0];
        let mu1 = th[1];
        let eps = 1e-4;
        let s1 = th[2] * th[2] + eps;
        let s2 = th[3] * th[3] + eps;
        let ds1_dt2 = 2.0 * th[2];
        let ds2_dt3 = 2.0 * th[3];
        let rho = th[4].tanh();
        let drho_dt4 = 1.0 - rho * rho;
        let one_m_r2 = (1.0 - rho * rho).max(1e-8);

        let inv_s1 = 1.0 / s1;
        let inv_s2 = 1.0 / s2;

        // -0.5 * 4 * ln(s1^2 s2^2 (1 - rho^2))
        lp += -4.0 * (s1.ln() + s2.ln() + 0.5 * one_m_r2.ln());
        g_th[2] += (-4.0 * inv_s1) * ds1_dt2;
        g_th[3] += (-4.0 * inv_s2) * ds2_dt3;
        g_th[4] += (4.0 * rho / one_m_r2) * drho_dt4;

        for k in 0..4 {
            let d0 = self.y_obs[k][0] - mu0;
            let d1 = self.y_obs[k][1] - mu1;
            let a = d0 * inv_s1;
            let b = d1 * inv_s2;
            let quad = (a * a - 2.0 * rho * a * b + b * b) / one_m_r2;
            lp -= 0.5 * quad;

            let dq_da = (2.0 * a - 2.0 * rho * b) / one_m_r2;
            let dq_db = (2.0 * b - 2.0 * rho * a) / one_m_r2;
            let dq_drho = (-2.0 * a * b * one_m_r2
                + 2.0 * rho * (a * a - 2.0 * rho * a * b + b * b))
                / (one_m_r2 * one_m_r2);

            g_th[0] += 0.5 * dq_da * inv_s1;
            g_th[1] += 0.5 * dq_db * inv_s2;
            g_th[2] += 0.5 * dq_da * a * inv_s1 * ds1_dt2;
            g_th[3] += 0.5 * dq_db * b * inv_s2 * ds2_dt3;
            g_th[4] -= 0.5 * dq_drho * drho_dt4;
        }

        for j in 0..5 {
            grad[j] += g_th[j] * dth[j];
        }
        lp
    }
}

impl EvalTarget for SbibmSlcp {
    fn name(&self) -> &'static str {
        "sbibm_slcp"
    }

    fn suite(&self) -> Suite {
        Suite::BayesflowSbi
    }

    fn simulator(&self) -> Option<SimulatorModel> {
        let mut y_flat = Vec::with_capacity(8);
        for k in 0..4 {
            y_flat.push(self.y_obs[k][0]);
            y_flat.push(self.y_obs[k][1]);
        }
        Some(SimulatorModel {
            simulate: Arc::new(|u, rng| {
                let th: Vec<f64> = u.iter().map(|&z| -3.0 + 6.0 * sigmoid(z)).collect();
                let s1 = th[2] * th[2] + 1e-4;
                let s2 = th[3] * th[3] + 1e-4;
                let rho = th[4].tanh();
                let c = (1.0 - rho * rho).max(1e-8).sqrt();
                let mut out = Vec::with_capacity(8);
                for _ in 0..4 {
                    let z0 = substream_normal(rng);
                    let z1 = substream_normal(rng);
                    out.push(th[0] + s1 * z0);
                    out.push(th[1] + s2 * (rho * z0 + c * z1));
                }
                out
            }),
            prior: Arc::new(LogisticBoxPrior::new(5)),
            y_obs: y_flat,
            n_simulations: 2500,
        })
    }
}

// ---------------------------------------------------------------------------
// 3. sbibm_gaussian_mixture: 2D Scale-Mismatched Mixture
// ---------------------------------------------------------------------------

pub struct SbibmGaussianMixture {
    y_obs: [f64; 2],
}

impl SbibmGaussianMixture {
    pub const fn new() -> Self {
        Self { y_obs: [0.0, 0.0] }
    }
}

impl Default for SbibmGaussianMixture {
    fn default() -> Self {
        Self::new()
    }
}

impl Target for SbibmGaussianMixture {
    fn dim(&self) -> usize {
        2
    }

    fn log_density(&self, u: &[f64]) -> f64 {
        let mut g = [0.0; 2];
        self.log_density_grad(u, &mut g)
    }

    fn log_density_grad(&self, u: &[f64], grad: &mut [f64]) -> f64 {
        let (t0, dt0, lj0, dlj0) = logistic_transform_grad(u[0], -10.0, 10.0);
        let (t1, dt1, lj1, dlj1) = logistic_transform_grad(u[1], -10.0, 10.0);

        let d0 = self.y_obs[0] - t0;
        let d1 = self.y_obs[1] - t1;
        let r2 = d0 * d0 + d1 * d1;

        let s1 = 1.0_f64;
        let s2 = 0.1_f64;
        let lp1 = (0.5_f64).ln() - 2.0 * s1.ln() - 0.5 * r2 / (s1 * s1);
        let lp2 = (0.5_f64).ln() - 2.0 * s2.ln() - 0.5 * r2 / (s2 * s2);
        let lp_mix = log_add_exp(lp1, lp2);

        let w1 = (lp1 - lp_mix).exp();
        let w2 = 1.0 - w1;
        let inv_var = w1 / (s1 * s1) + w2 / (s2 * s2);

        let g_t0 = d0 * inv_var;
        let g_t1 = d1 * inv_var;
        grad[0] = g_t0 * dt0 + dlj0;
        grad[1] = g_t1 * dt1 + dlj1;

        lp_mix + lj0 + lj1
    }
}

impl EvalTarget for SbibmGaussianMixture {
    fn name(&self) -> &'static str {
        "sbibm_gaussian_mixture"
    }

    fn suite(&self) -> Suite {
        Suite::BayesflowSbi
    }

    fn ref_moments(&self) -> Option<(Vec<f64>, Vec<f64>)> {
        Some((
            vec![0.0, 0.0],
            vec![0.14358387198231726, 0.14358387198231726],
        ))
    }

    fn simulator(&self) -> Option<SimulatorModel> {
        Some(SimulatorModel {
            simulate: Arc::new(|u, rng| {
                let t0 = -10.0 + 20.0 * sigmoid(u[0]);
                let t1 = -10.0 + 20.0 * sigmoid(u[1]);
                let s = if substream_uniform(rng) < 0.5 {
                    1.0
                } else {
                    0.1
                };
                vec![
                    t0 + s * substream_normal(rng),
                    t1 + s * substream_normal(rng),
                ]
            }),
            prior: Arc::new(LogisticBoxPrior::new(2)),
            y_obs: self.y_obs.to_vec(),
            n_simulations: 2000,
        })
    }
}

// ---------------------------------------------------------------------------
// 4. sbibm_bernoulli_glm: 10D GLM with AR1 Prior
// ---------------------------------------------------------------------------

pub struct SbibmBernoulliGlm {
    dim: usize,
    n_obs: usize,
    x_mat: Vec<f64>,
    y: Vec<f64>,
}

impl SbibmBernoulliGlm {
    pub fn new() -> Self {
        let dim = 10;
        let n_obs = 100;
        let mut rng = SplitMix64::new(0x5342_4930_0004);
        let mut x_mat = vec![0.0; n_obs * dim];
        for i in 0..n_obs {
            x_mat[i * dim] = 1.0;
            for j in 1..dim {
                x_mat[i * dim + j] = rng.next_normal();
            }
        }
        let mut th = vec![0.0; dim];
        th[0] = 0.3;
        for j in 1..dim {
            th[j] = 0.85 * th[j - 1] + 0.35 * rng.next_normal();
        }
        let mut y = Vec::with_capacity(n_obs);
        for i in 0..n_obs {
            let eta: f64 = (0..dim).map(|j| x_mat[i * dim + j] * th[j]).sum();
            y.push(if rng.next_f64() < sigmoid(eta) {
                1.0
            } else {
                0.0
            });
        }
        Self {
            dim,
            n_obs,
            x_mat,
            y,
        }
    }
}

impl Default for SbibmBernoulliGlm {
    fn default() -> Self {
        Self::new()
    }
}

impl Target for SbibmBernoulliGlm {
    fn dim(&self) -> usize {
        self.dim
    }

    fn log_density(&self, th: &[f64]) -> f64 {
        let mut g = vec![0.0; self.dim];
        self.log_density_grad(th, &mut g)
    }

    fn log_density_grad(&self, th: &[f64], grad: &mut [f64]) -> f64 {
        grad.fill(0.0);
        let (lp0, g0) = normal_lpdf_grad(th[0], 0.0, 2.0);
        let mut lp = lp0;
        grad[0] += g0;

        let rho = 0.9_f64;
        let sig_ar = (1.0 - rho * rho).sqrt();
        for j in 1..self.dim {
            let (lpk, gk) = normal_lpdf_grad(th[j], rho * th[j - 1], sig_ar);
            lp += lpk;
            grad[j] += gk;
            grad[j - 1] -= rho * gk;
        }

        for i in 0..self.n_obs {
            let row = &self.x_mat[i * self.dim..(i + 1) * self.dim];
            let mut eta = 0.0;
            for j in 0..self.dim {
                eta += row[j] * th[j];
            }
            let yi = self.y[i];
            lp += yi * eta - softplus(eta);
            let r = yi - sigmoid(eta);
            for j in 0..self.dim {
                grad[j] += r * row[j];
            }
        }
        lp
    }
}

impl EvalTarget for SbibmBernoulliGlm {
    fn name(&self) -> &'static str {
        "sbibm_bernoulli_glm"
    }

    fn suite(&self) -> Suite {
        Suite::BayesflowSbi
    }

    fn simulator(&self) -> Option<SimulatorModel> {
        let x_mat = self.x_mat.clone();
        let dim = self.dim;
        let n_obs = self.n_obs;
        Some(SimulatorModel {
            simulate: Arc::new(move |th, rng| {
                let mut out = Vec::with_capacity(n_obs);
                for i in 0..n_obs {
                    let row = &x_mat[i * dim..(i + 1) * dim];
                    let eta: f64 = row.iter().zip(th).map(|(x, t)| x * t).sum();
                    out.push(if substream_uniform(rng) < sigmoid(eta) {
                        1.0
                    } else {
                        0.0
                    });
                }
                out
            }),
            prior: Arc::new(Ar1GaussianPrior::new(self.dim, 2.0, 0.9)),
            y_obs: self.y.clone(),
            n_simulations: 2000,
        })
    }
}

// ---------------------------------------------------------------------------
// 5. sbibm_sir_epidemic: 2D Epidemiological ODE + Forward Sensitivity Gradients
// ---------------------------------------------------------------------------

pub struct SbibmSirEpidemic {
    y_obs: [f64; 10],
    obs_sigma: f64,
}

impl SbibmSirEpidemic {
    pub fn new() -> Self {
        let mut rng = SplitMix64::new(0x5342_4930_0005);
        let beta = 0.4;
        let gamma = 0.125;
        let (traj, _) = integrate_sir_with_sens(beta, gamma);
        let obs_sigma = 25.0;
        let mut y_obs = [0.0; 10];
        for k in 0..10 {
            y_obs[k] = traj[k] + obs_sigma * substream_normal_sm(&mut rng);
        }
        Self { y_obs, obs_sigma }
    }
}

fn substream_normal_sm(rng: &mut SplitMix64) -> f64 {
    rng.next_normal()
}

impl Default for SbibmSirEpidemic {
    fn default() -> Self {
        Self::new()
    }
}

/// Integrate SIR ODE on `[0, 20]` with 80 RK4 steps (`dt = 0.25`), recording `I(t)` and
/// forward sensitivities `(dI/d(log_beta), dI/d(log_gamma))` at `t = 2, 4, ..., 20`.
fn integrate_sir_with_sens(beta: f64, gamma: f64) -> ([f64; 10], [[f64; 2]; 10]) {
    let n_pop = 1000.0;
    let inv_n = 1.0 / n_pop;
    let dt = 0.25;
    let steps_per_obs = 8; // 8 * 0.25 = 2.0

    // State: [S, I, dS/dlb, dI/dlb, dS/dlg, dI/dlg]
    let mut y = [999.0, 1.0, 0.0, 0.0, 0.0, 0.0];

    let rhs = |st: &[f64; 6]| -> [f64; 6] {
        let s = st[0];
        let i = st[1];
        let inf = beta * s * i * inv_n;
        let rec = gamma * i;

        let ds_dlb = st[2];
        let di_dlb = st[3];
        let dinf_dlb = inf + beta * (ds_dlb * i + s * di_dlb) * inv_n;
        let drec_dlb = gamma * di_dlb;

        let ds_dlg = st[4];
        let di_dlg = st[5];
        let dinf_dlg = beta * (ds_dlg * i + s * di_dlg) * inv_n;
        let drec_dlg = rec + gamma * di_dlg;

        [
            -inf,
            inf - rec,
            -dinf_dlb,
            dinf_dlb - drec_dlb,
            -dinf_dlg,
            dinf_dlg - drec_dlg,
        ]
    };

    let mut traj = [0.0; 10];
    let mut sens = [[0.0; 2]; 10];

    for obs_idx in 0..10 {
        for _ in 0..steps_per_obs {
            let k1 = rhs(&y);
            let mut y2 = [0.0; 6];
            for j in 0..6 {
                y2[j] = y[j] + 0.5 * dt * k1[j];
            }
            let k2 = rhs(&y2);
            let mut y3 = [0.0; 6];
            for j in 0..6 {
                y3[j] = y[j] + 0.5 * dt * k2[j];
            }
            let k3 = rhs(&y3);
            let mut y4 = [0.0; 6];
            for j in 0..6 {
                y4[j] = y[j] + dt * k3[j];
            }
            let k4 = rhs(&y4);
            for j in 0..6 {
                y[j] += (dt / 6.0) * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j]);
            }
        }
        traj[obs_idx] = y[1];
        sens[obs_idx][0] = y[3];
        sens[obs_idx][1] = y[5];
    }

    (traj, sens)
}

impl Target for SbibmSirEpidemic {
    fn dim(&self) -> usize {
        2
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        let mut g = [0.0; 2];
        self.log_density_grad(x, &mut g)
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        // Clamp exponent softly for numerical safety far in tails
        let lb = x[0].clamp(-12.0, 6.0);
        let lg = x[1].clamp(-12.0, 6.0);
        let (lp0, g0) = normal_lpdf_grad(x[0], 0.4_f64.ln(), 0.5);
        let (lp1, g1) = normal_lpdf_grad(x[1], 0.125_f64.ln(), 0.2);

        let beta = lb.exp();
        let gamma = lg.exp();
        let (traj, sens) = integrate_sir_with_sens(beta, gamma);

        let mut lp = lp0 + lp1;
        grad[0] = g0;
        grad[1] = g1;
        let inv_var = 1.0 / (self.obs_sigma * self.obs_sigma);
        for k in 0..10 {
            let resid = self.y_obs[k] - traj[k];
            lp -= 0.5 * resid * resid * inv_var;
            let d_traj = resid * inv_var;
            if x[0] > -12.0 && x[0] < 6.0 {
                grad[0] += d_traj * sens[k][0];
            }
            if x[1] > -12.0 && x[1] < 6.0 {
                grad[1] += d_traj * sens[k][1];
            }
        }
        lp
    }
}

impl EvalTarget for SbibmSirEpidemic {
    fn name(&self) -> &'static str {
        "sbibm_sir_epidemic"
    }

    fn suite(&self) -> Suite {
        Suite::BayesflowSbi
    }

    fn test_point(&self) -> Vec<f64> {
        vec![0.4_f64.ln(), 0.125_f64.ln()]
    }

    fn simulator(&self) -> Option<SimulatorModel> {
        let obs_sigma = self.obs_sigma;
        Some(SimulatorModel {
            simulate: Arc::new(move |x, rng| {
                let beta = x[0].clamp(-12.0, 6.0).exp();
                let gamma = x[1].clamp(-12.0, 6.0).exp();
                let (traj, _) = integrate_sir_with_sens(beta, gamma);
                traj.iter()
                    .map(|&v| v + obs_sigma * substream_normal(rng))
                    .collect()
            }),
            prior: Arc::new(GaussianProposal::from_chol(
                vec![0.4_f64.ln(), 0.125_f64.ln()],
                vec![0.5, 0.0, 0.0, 0.2],
            )),
            y_obs: self.y_obs.to_vec(),
            n_simulations: 2000,
        })
    }
}
