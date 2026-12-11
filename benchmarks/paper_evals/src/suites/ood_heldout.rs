//! Locked Held-Out OOD Generalization Posteriors (`locked_ood: true`).
//!
//! These 8 targets are NEVER tuned on during development and are evaluated only at
//! release / paper-freeze gates to verify anti-overfitting generalization.

use std::f64::consts::PI;

use numenomics_vnext::target::Target;

use crate::math::{
    SplitMix64, cholesky, cholesky_solve, ln_gamma, log_half_normal_lpdf_grad, log_sum_exp,
    normal_lpdf_grad, normal_obs_grad, seeded_orthogonal, student_t_lpdf_grad,
};
use crate::{EvalTarget, Suite};

// ---------------------------------------------------------------------------
// 1. ood_rotated_asymmetric_multimodal (12D)
// ---------------------------------------------------------------------------

pub struct OodRotatedAsymmetricMultimodal {
    dim: usize,
    q: Vec<f64>,
    weights: [f64; 3],
    means_rot: [[f64; 12]; 3],
    inv_vars: [[f64; 12]; 3],
    log_norms: [f64; 3],
}

impl OodRotatedAsymmetricMultimodal {
    pub fn new() -> Self {
        let dim = 12;
        let q = seeded_orthogonal(0x4F4F_4400_0001, dim);
        let weights: [f64; 3] = [0.50, 0.30, 0.20];
        let mut means_rot = [[0.0; 12]; 3];
        let mut inv_vars = [[0.0; 12]; 3];
        let mut log_norms = [0.0; 3];
        let shifts = [0.0, 3.8, -4.5];
        let scales = [1.0, 0.65, 1.4];
        for c in 0..3 {
            let mut sum_log_sd = 0.0;
            for j in 0..dim {
                means_rot[c][j] = shifts[c]
                    * if j < 3 {
                        1.0
                    } else {
                        0.2 * ((j % 3) as f64 - 1.0)
                    };
                let var = scales[c] * scales[c] * (0.3 + 0.2 * (j as f64));
                inv_vars[c][j] = 1.0 / var;
                sum_log_sd += 0.5 * var.ln();
            }
            log_norms[c] = weights[c].ln() - sum_log_sd - 0.5 * (dim as f64) * (2.0 * PI).ln();
        }
        Self {
            dim,
            q,
            weights,
            means_rot,
            inv_vars,
            log_norms,
        }
    }
}

impl Default for OodRotatedAsymmetricMultimodal {
    fn default() -> Self {
        Self::new()
    }
}

impl Target for OodRotatedAsymmetricMultimodal {
    fn dim(&self) -> usize {
        self.dim
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        let mut g = vec![0.0; self.dim];
        self.log_density_grad(x, &mut g)
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let d = self.dim;
        let mut u = [0.0; 12];
        for i in 0..d {
            let xi = x[i];
            for k in 0..d {
                u[k] += self.q[i * d + k] * xi;
            }
        }
        let mut lps = [0.0; 3];
        for c in 0..3 {
            let mut quad = 0.0;
            for k in 0..d {
                let diff = u[k] - self.means_rot[c][k];
                quad += diff * diff * self.inv_vars[c][k];
            }
            lps[c] = self.log_norms[c] - 0.5 * quad;
        }
        let total_lp = log_sum_exp(&lps);
        let mut gu = [0.0; 12];
        for c in 0..3 {
            let w = (lps[c] - total_lp).exp();
            for k in 0..d {
                let diff = u[k] - self.means_rot[c][k];
                gu[k] -= w * diff * self.inv_vars[c][k];
            }
        }
        for i in 0..d {
            let mut g = 0.0;
            for k in 0..d {
                g += self.q[i * d + k] * gu[k];
            }
            grad[i] = g;
        }
        let _ = self.weights;
        total_lp
    }
}

impl EvalTarget for OodRotatedAsymmetricMultimodal {
    fn name(&self) -> &'static str {
        "ood_rotated_asymmetric_multimodal"
    }

    fn suite(&self) -> Suite {
        Suite::OodHeldout
    }
}

// ---------------------------------------------------------------------------
// 2. ood_skewed_t_funnel (10D)
// ---------------------------------------------------------------------------
// v ~ StudentT(nu=5, 0, 2.5); z_j = (x_j - 0.25 * v) * exp(-0.5 * v), y_j = sinh(asinh(z_j) - 0.4) ~ StudentT(nu=4)

pub struct OodSkewedTFunnel;

impl Target for OodSkewedTFunnel {
    fn dim(&self) -> usize {
        10
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        let mut g = [0.0; 10];
        self.log_density_grad(x, &mut g)
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let v = x[0];
        let (mut lp, gv) = student_t_lpdf_grad(v, 5.0, 0.0, 2.5);
        grad[0] = gv;
        let inv_s = (-0.5 * v).exp();
        let skew = 0.4;
        for j in 1..10 {
            let z = (x[j] - 0.25 * v) * inv_s;
            let a = z.asinh();
            let y = (a - skew).sinh();
            let dy_dz = (a - skew).cosh() / (1.0 + z * z).sqrt();
            let dlogjac_dz = (a - skew).tanh() / (1.0 + z * z).sqrt() - z / (1.0 + z * z);

            let (lpt, gy) = student_t_lpdf_grad(y, 4.0, 0.0, 1.0);
            lp += lpt - 0.5 * v + dy_dz.ln();

            let dlp_dz = gy * dy_dz + dlogjac_dz;
            grad[j] = dlp_dz * inv_s;
            grad[0] += dlp_dz * (-0.25 * inv_s - 0.5 * z) - 0.5;
        }
        lp
    }
}

impl EvalTarget for OodSkewedTFunnel {
    fn name(&self) -> &'static str {
        "ood_skewed_t_funnel"
    }

    fn suite(&self) -> Suite {
        Suite::OodHeldout
    }
}

// ---------------------------------------------------------------------------
// 3. ood_coupled_rosenbrock_banana (16D)
// ---------------------------------------------------------------------------

pub struct OodCoupledRosenbrockBanana {
    dim: usize,
}

impl OodCoupledRosenbrockBanana {
    pub const fn new() -> Self {
        Self { dim: 16 }
    }
}

impl Default for OodCoupledRosenbrockBanana {
    fn default() -> Self {
        Self::new()
    }
}

impl Target for OodCoupledRosenbrockBanana {
    fn dim(&self) -> usize {
        self.dim
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        let mut g = vec![0.0; self.dim];
        self.log_density_grad(x, &mut g)
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        grad.fill(0.0);
        let mut lp = 0.0;
        let a = 1.0;
        let b = 20.0;
        for i in 0..(self.dim - 1) {
            let xi = x[i];
            let xnext = x[i + 1];
            let t1 = xnext - xi * xi;
            let t2 = a - xi;
            lp -= b * t1 * t1 + 0.5 * t2 * t2;
            grad[i] += 4.0 * b * xi * t1 + t2;
            grad[i + 1] -= 2.0 * b * t1;
        }
        // Weak global anchor
        for j in 0..self.dim {
            let (lpp, gp) = normal_lpdf_grad(x[j], 0.0, 5.0);
            lp += lpp;
            grad[j] += gp;
        }
        lp
    }
}

impl EvalTarget for OodCoupledRosenbrockBanana {
    fn name(&self) -> &'static str {
        "ood_coupled_rosenbrock_banana"
    }

    fn suite(&self) -> Suite {
        Suite::OodHeldout
    }
}

// ---------------------------------------------------------------------------
// 4. ood_student_t_curved_ridge (20D, nu = 3)
// ---------------------------------------------------------------------------

pub struct OodStudentTCurvedRidge {
    dim: usize,
    q: Vec<f64>,
}

impl OodStudentTCurvedRidge {
    pub fn new() -> Self {
        let dim = 20;
        Self {
            dim,
            q: seeded_orthogonal(0x4F4F_4400_0004, dim),
        }
    }
}

impl Default for OodStudentTCurvedRidge {
    fn default() -> Self {
        Self::new()
    }
}

impl Target for OodStudentTCurvedRidge {
    fn dim(&self) -> usize {
        self.dim
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        let mut g = vec![0.0; self.dim];
        self.log_density_grad(x, &mut g)
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let d = self.dim;
        let mut u = [0.0; 20];
        for i in 0..d {
            let xi = x[i];
            for k in 0..d {
                u[k] += self.q[i * d + k] * xi;
            }
        }
        // Quadratic warp in pairs (u_{2m}, u_{2m+1})
        let mut z = [0.0; 20];
        for m in 0..(d / 2) {
            let u0 = u[2 * m];
            let u1 = u[2 * m + 1];
            z[2 * m] = u0 / 2.0;
            z[2 * m + 1] = (u1 - 0.5 * u0 * u0) / 0.35;
        }
        let nu = 3.0;
        let r2: f64 = z.iter().map(|&v| v * v).sum();
        let q = 1.0 + r2 / nu;
        let lp = -(0.5 * (nu + (d as f64))) * q.ln();
        let coeff = -(nu + (d as f64)) / (nu * q);

        let mut gu = [0.0; 20];
        for m in 0..(d / 2) {
            let gz0 = coeff * z[2 * m];
            let gz1 = coeff * z[2 * m + 1];
            gu[2 * m] = gz0 / 2.0 - gz1 * (u[2 * m] / 0.35);
            gu[2 * m + 1] = gz1 / 0.35;
        }
        for i in 0..d {
            let mut g = 0.0;
            for k in 0..d {
                g += self.q[i * d + k] * gu[k];
            }
            grad[i] = g;
        }
        lp
    }
}

impl EvalTarget for OodStudentTCurvedRidge {
    fn name(&self) -> &'static str {
        "ood_student_t_curved_ridge"
    }

    fn suite(&self) -> Suite {
        Suite::OodHeldout
    }
}

// ---------------------------------------------------------------------------
// 5. ood_crossed_re_poisson (24D: Crossed Random-Effects Poisson Log-Linear)
// ---------------------------------------------------------------------------
// Layout: [mu, beta, log_sig_u, log_sig_v, u_0..u_9, v_0..v_9]

pub struct OodCrossedRePoisson {
    n_u: usize,
    n_v: usize,
    u_idx: Vec<usize>,
    v_idx: Vec<usize>,
    x_cov: Vec<f64>,
    y: Vec<f64>,
    log_y_fact: Vec<f64>,
}

impl OodCrossedRePoisson {
    pub fn new() -> Self {
        let n_u = 10;
        let n_v = 10;
        let mut rng = SplitMix64::new(0x4F4F_4400_0005);
        let u_true: Vec<f64> = (0..n_u).map(|_| 0.4 * rng.next_normal()).collect();
        let v_true: Vec<f64> = (0..n_v).map(|_| 0.35 * rng.next_normal()).collect();
        let mut u_idx = Vec::with_capacity(n_u * n_v);
        let mut v_idx = Vec::with_capacity(n_u * n_v);
        let mut x_cov = Vec::with_capacity(n_u * n_v);
        let mut y = Vec::with_capacity(n_u * n_v);
        let mut log_y_fact = Vec::with_capacity(n_u * n_v);

        for i in 0..n_u {
            for j in 0..n_v {
                let xc = rng.next_normal();
                let eta = 0.8 + 0.5 * xc + u_true[i] + v_true[j];
                let lam = eta.exp();
                // Knuth Poisson draw
                let l_exp = (-lam).exp();
                let mut k = 0usize;
                let mut p = 1.0;
                loop {
                    k += 1;
                    p *= rng.next_f64();
                    if p <= l_exp || k > 200 {
                        break;
                    }
                }
                let cnt = (k - 1) as f64;
                u_idx.push(i);
                v_idx.push(j);
                x_cov.push(xc);
                y.push(cnt);
                log_y_fact.push(ln_gamma(cnt + 1.0));
            }
        }
        Self {
            n_u,
            n_v,
            u_idx,
            v_idx,
            x_cov,
            y,
            log_y_fact,
        }
    }
}

impl Default for OodCrossedRePoisson {
    fn default() -> Self {
        Self::new()
    }
}

impl Target for OodCrossedRePoisson {
    fn dim(&self) -> usize {
        4 + self.n_u + self.n_v
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        let mut g = vec![0.0; self.dim()];
        self.log_density_grad(x, &mut g)
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        grad.fill(0.0);
        let mu = x[0];
        let beta = x[1];
        let lsu = x[2];
        let lsv = x[3];

        let (lp0, g0) = normal_lpdf_grad(mu, 0.0, 5.0);
        let (lp1, g1) = normal_lpdf_grad(beta, 0.0, 2.5);
        let (lp2, g2) = log_half_normal_lpdf_grad(lsu, 1.5);
        let (lp3, g3) = log_half_normal_lpdf_grad(lsv, 1.5);
        let mut lp = lp0 + lp1 + lp2 + lp3;
        grad[0] += g0;
        grad[1] += g1;
        grad[2] += g2;
        grad[3] += g3;

        for i in 0..self.n_u {
            let (lpu, gu, _, glsu) = normal_obs_grad(x[4 + i], 0.0, lsu);
            lp += lpu;
            grad[4 + i] += gu;
            grad[2] += glsu;
        }
        for j in 0..self.n_v {
            let (lpv, gv, _, glsv) = normal_obs_grad(x[4 + self.n_u + j], 0.0, lsv);
            lp += lpv;
            grad[4 + self.n_u + j] += gv;
            grad[3] += glsv;
        }

        for k in 0..self.y.len() {
            let ui = self.u_idx[k];
            let vj = self.v_idx[k];
            let eta =
                (mu + beta * self.x_cov[k] + x[4 + ui] + x[4 + self.n_u + vj]).clamp(-20.0, 20.0);
            let lam = eta.exp();
            lp += self.y[k] * eta - lam - self.log_y_fact[k];
            let r = self.y[k] - lam;
            grad[0] += r;
            grad[1] += r * self.x_cov[k];
            grad[4 + ui] += r;
            grad[4 + self.n_u + vj] += r;
        }
        lp
    }
}

impl EvalTarget for OodCrossedRePoisson {
    fn name(&self) -> &'static str {
        "ood_crossed_re_poisson"
    }

    fn suite(&self) -> Suite {
        Suite::OodHeldout
    }
}

// ---------------------------------------------------------------------------
// 6. ood_heteroskedastic_heavy_tail_hier (28D)
// ---------------------------------------------------------------------------
// Layout: [mu_a, log_tau_a, mu_s, log_tau_s, a_0..a_11, log_s_0..log_s_11]

pub struct OodHeteroskedasticHeavyTailHier {
    n_groups: usize,
    group_idx: Vec<usize>,
    y: Vec<f64>,
}

impl OodHeteroskedasticHeavyTailHier {
    pub fn new() -> Self {
        let n_groups = 12;
        let per_group = 15;
        let mut rng = SplitMix64::new(0x4F4F_4400_0006);
        let mut group_idx = Vec::with_capacity(n_groups * per_group);
        let mut y = Vec::with_capacity(n_groups * per_group);
        for g in 0..n_groups {
            let ag = 1.0 + 0.8 * rng.next_normal();
            let sg = (-0.5 + 0.5 * rng.next_normal()).exp();
            for _ in 0..per_group {
                // Student-t(4) noise = Normal / sqrt(chi2(4)/4)
                let z = rng.next_normal();
                let mut chi2 = 0.0;
                for _ in 0..4 {
                    let n = rng.next_normal();
                    chi2 += n * n;
                }
                let t4 = z / (chi2 / 4.0).sqrt();
                group_idx.push(g);
                y.push(ag + sg * t4);
            }
        }
        Self {
            n_groups,
            group_idx,
            y,
        }
    }
}

impl Default for OodHeteroskedasticHeavyTailHier {
    fn default() -> Self {
        Self::new()
    }
}

impl Target for OodHeteroskedasticHeavyTailHier {
    fn dim(&self) -> usize {
        4 + 2 * self.n_groups
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        let mut g = vec![0.0; self.dim()];
        self.log_density_grad(x, &mut g)
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        grad.fill(0.0);
        let mu_a = x[0];
        let lta = x[1];
        let mu_s = x[2];
        let lts = x[3];

        let (lp0, g0) = normal_lpdf_grad(mu_a, 0.0, 5.0);
        let (lp1, g1) = log_half_normal_lpdf_grad(lta, 2.0);
        let (lp2, g2) = normal_lpdf_grad(mu_s, 0.0, 2.0);
        let (lp3, g3) = log_half_normal_lpdf_grad(lts, 1.5);
        let mut lp = lp0 + lp1 + lp2 + lp3;
        grad[0] += g0;
        grad[1] += g1;
        grad[2] += g2;
        grad[3] += g3;

        let off_a = 4;
        let off_s = 4 + self.n_groups;
        for g in 0..self.n_groups {
            let (lpa, ga, gmu, glt) = normal_obs_grad(x[off_a + g], mu_a, lta);
            lp += lpa;
            grad[off_a + g] += ga;
            grad[0] += gmu;
            grad[1] += glt;

            let (lps, gs, gmus, glts) = normal_obs_grad(x[off_s + g], mu_s, lts);
            lp += lps;
            grad[off_s + g] += gs;
            grad[2] += gmus;
            grad[3] += glts;
        }

        let nu = 4.0;
        for i in 0..self.y.len() {
            let g = self.group_idx[i];
            let ag = x[off_a + g];
            let lsg = x[off_s + g];
            let sg = lsg.exp();
            let z = (self.y[i] - ag) / sg;
            let q = 1.0 + z * z / nu;
            let (lpt, _) = student_t_lpdf_grad(self.y[i], nu, ag, sg);
            lp += lpt;
            let coeff = (nu + 1.0) / (nu * q);
            grad[off_a + g] += coeff * z / sg;
            grad[off_s + g] += coeff * (z * z) - 1.0;
        }
        lp
    }
}

impl EvalTarget for OodHeteroskedasticHeavyTailHier {
    fn name(&self) -> &'static str {
        "ood_heteroskedastic_heavy_tail_hier"
    }

    fn suite(&self) -> Suite {
        Suite::OodHeldout
    }
}

// ---------------------------------------------------------------------------
// 7. ood_periodic_gp_timeseries (24D: Latent Periodic GP + Hyperparameters)
// ---------------------------------------------------------------------------
// Layout: [mu, log_sigma_f, log_ell, log_sigma_y, f_0..f_{N-1}]

pub struct OodPeriodicGpTimeseries {
    n: usize,
    t: Vec<f64>,
    y: Vec<f64>,
}

impl OodPeriodicGpTimeseries {
    pub fn new() -> Self {
        let n = 20;
        let mut rng = SplitMix64::new(0x4F4F_4400_0007);
        let mut t = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let ti = (i as f64) * 0.25;
            t.push(ti);
            y.push(
                1.5 * (2.0 * PI * ti / 2.0).sin()
                    + 0.4 * (4.0 * PI * ti / 2.0).cos()
                    + 0.25 * rng.next_normal(),
            );
        }
        Self { n, t, y }
    }
}

impl Default for OodPeriodicGpTimeseries {
    fn default() -> Self {
        Self::new()
    }
}

impl Target for OodPeriodicGpTimeseries {
    fn dim(&self) -> usize {
        4 + self.n
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        let mut g = vec![0.0; self.dim()];
        self.log_density_grad(x, &mut g)
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        grad.fill(0.0);
        let mu = x[0];
        let lsf = x[1].clamp(-6.0, 4.0);
        let lell = x[2].clamp(-4.0, 4.0);
        let lsy = x[3];

        let (lp0, g0) = normal_lpdf_grad(mu, 0.0, 3.0);
        let (lp1, g1) = normal_lpdf_grad(x[1], 0.0, 1.5);
        let (lp2, g2) = normal_lpdf_grad(x[2], 0.0, 1.5);
        let (lp3, g3) = log_half_normal_lpdf_grad(lsy, 1.0);
        let mut lp = lp0 + lp1 + lp2 + lp3;
        grad[0] += g0;
        grad[1] += g1;
        grad[2] += g2;
        grad[3] += g3;

        let n = self.n;
        let sf2 = (2.0 * lsf).exp();
        let inv_ell2 = (-2.0 * lell).exp();
        let period = 2.7;

        let mut k_mat = vec![0.0; n * n];
        let mut dk_dlell = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                let s = (PI * (self.t[i] - self.t[j]) / period).sin();
                let s2 = s * s;
                let base = (-2.0 * s2 * inv_ell2).exp();
                let val = sf2 * base + if i == j { 1e-3 } else { 0.0 };
                let d_ell = 4.0 * s2 * inv_ell2 * sf2 * base;
                k_mat[i * n + j] = val;
                k_mat[j * n + i] = val;
                dk_dlell[i * n + j] = d_ell;
                dk_dlell[j * n + i] = d_ell;
            }
        }

        let chol = cholesky(&k_mat, n);
        let log_det: f64 = 2.0 * (0..n).map(|i| chol[i * n + i].ln()).sum::<f64>();
        let f_vec = &x[4..4 + n];
        let alpha = cholesky_solve(&chol, f_vec, n);
        let quad: f64 = f_vec.iter().zip(&alpha).map(|(a, b)| a * b).sum();
        lp += -0.5 * log_det - 0.5 * quad;

        // d/df (-0.5 f^T K^{-1} f) = -alpha
        for i in 0..n {
            grad[4 + i] -= alpha[i];
        }

        // Compute K^{-1} for hyperparameter gradients: 0.5 * tr((alpha alpha^T - K^{-1}) dK/dtheta)
        let mut k_inv = vec![0.0; n * n];
        for col in 0..n {
            let mut e = vec![0.0; n];
            e[col] = 1.0;
            let inv_col = cholesky_solve(&chol, &e, n);
            for row in 0..n {
                k_inv[row * n + col] = inv_col[row];
            }
        }

        let mut g_lsf = 0.0;
        let mut g_lell = 0.0;
        for i in 0..n {
            for j in 0..n {
                let w = alpha[i] * alpha[j] - k_inv[i * n + j];
                let k_no_jitter = k_mat[i * n + j] - if i == j { 1e-3 } else { 0.0 };
                g_lsf += 0.5 * w * (2.0 * k_no_jitter);
                g_lell += 0.5 * w * dk_dlell[i * n + j];
            }
        }
        if x[1] > -6.0 && x[1] < 4.0 {
            grad[1] += g_lsf;
        }
        if x[2] > -4.0 && x[2] < 4.0 {
            grad[2] += g_lell;
        }

        // Likelihood y_i ~ N(mu + f_i, sigma_y^2)
        for i in 0..n {
            let pred = mu + f_vec[i];
            let (lpy, _gx, gmu, gls) = normal_obs_grad(self.y[i], pred, lsy);
            lp += lpy;
            grad[0] += gmu;
            grad[4 + i] += gmu;
            grad[3] += gls;
        }
        lp
    }
}

impl EvalTarget for OodPeriodicGpTimeseries {
    fn name(&self) -> &'static str {
        "ood_periodic_gp_timeseries"
    }

    fn suite(&self) -> Suite {
        Suite::OodHeldout
    }
}

// ---------------------------------------------------------------------------
// 8. ood_overfitted_gmm (15D: K=4 2D Overfitted Gaussian Mixture)
// ---------------------------------------------------------------------------
// Layout: [w_logits (3), mu_0..mu_3 (8), log_s_0..log_s_3 (4)] = 15D

pub struct OodOverfittedGmm {
    k: usize,
    y: Vec<[f64; 2]>,
}

impl OodOverfittedGmm {
    pub fn new() -> Self {
        let mut rng = SplitMix64::new(0x4F4F_4400_0008);
        let n = 60;
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let (mx, my, s) = if i % 2 == 0 {
                (-1.5, -1.0, 0.5)
            } else {
                (1.5, 1.2, 0.6)
            };
            y.push([mx + s * rng.next_normal(), my + s * rng.next_normal()]);
        }
        Self { k: 4, y }
    }
}

impl Default for OodOverfittedGmm {
    fn default() -> Self {
        Self::new()
    }
}

impl Target for OodOverfittedGmm {
    fn dim(&self) -> usize {
        3 + 2 * self.k + self.k
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        let mut g = vec![0.0; self.dim()];
        self.log_density_grad(x, &mut g)
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        grad.fill(0.0);
        let mut lp = 0.0;

        // Softmax weights with reference logit_3 = 0
        let logits = [x[0], x[1], x[2], 0.0];
        let lse_w = log_sum_exp(&logits);
        let mut log_pi = [0.0; 4];
        let mut pi_w = [0.0; 4];
        for c in 0..4 {
            log_pi[c] = logits[c] - lse_w;
            pi_w[c] = log_pi[c].exp();
        }
        for j in 0..3 {
            let (lpp, gp) = normal_lpdf_grad(x[j], 0.0, 2.0);
            lp += lpp;
            grad[j] += gp;
        }
        for c in 0..4 {
            let (lpm0, gm0) = normal_lpdf_grad(x[3 + 2 * c], 0.0, 3.0);
            let (lpm1, gm1) = normal_lpdf_grad(x[4 + 2 * c], 0.0, 3.0);
            let (lps, gs) = normal_lpdf_grad(x[11 + c], 0.0, 1.0);
            lp += lpm0 + lpm1 + lps;
            grad[3 + 2 * c] += gm0;
            grad[4 + 2 * c] += gm1;
            grad[11 + c] += gs;
        }

        let mut comp_lp = [0.0; 4];
        for obs in &self.y {
            for c in 0..4 {
                let ls = x[11 + c];
                let s = ls.exp();
                let d0 = (obs[0] - x[3 + 2 * c]) / s;
                let d1 = (obs[1] - x[4 + 2 * c]) / s;
                comp_lp[c] = log_pi[c] - 2.0 * ls - 0.5 * (d0 * d0 + d1 * d1) - (2.0 * PI).ln();
            }
            let obs_lp = log_sum_exp(&comp_lp);
            lp += obs_lp;

            for c in 0..4 {
                let r = (comp_lp[c] - obs_lp).exp();
                let ls = x[11 + c];
                let s = ls.exp();
                let d0 = (obs[0] - x[3 + 2 * c]) / s;
                let d1 = (obs[1] - x[4 + 2 * c]) / s;
                grad[3 + 2 * c] += r * d0 / s;
                grad[4 + 2 * c] += r * d1 / s;
                grad[11 + c] += r * (d0 * d0 + d1 * d1 - 2.0);
                for j in 0..3 {
                    let delta = if j == c { 1.0 } else { 0.0 };
                    grad[j] += r * (delta - pi_w[j]);
                }
            }
        }
        lp
    }
}

impl EvalTarget for OodOverfittedGmm {
    fn name(&self) -> &'static str {
        "ood_overfitted_gmm"
    }

    fn suite(&self) -> Suite {
        Suite::OodHeldout
    }
}
