#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::needless_range_loop,
    clippy::many_single_char_names,
    clippy::inconsistent_digit_grouping,
    clippy::approx_constant
)]
//! Five real-world practitioner posteriors for the "Friends Benchmark" suite.
//!
//! Each model provides an exact unconstrained `log_density_grad(x, grad)` and
//! model-specific ground-truth / diagnostic evaluators.

use std::f64::consts::{FRAC_1_SQRT_2, PI};

// ---------------------------------------------------------------------------
// Shared numerical helpers
// ---------------------------------------------------------------------------

#[inline]
pub fn log_half_normal(x: f64, sigma: f64) -> (f64, f64) {
    // x > 0: log p(x) = -0.5 * (x/sigma)^2 + const, d/dx = -x / sigma^2
    let inv_s2 = 1.0 / (sigma * sigma);
    (-0.5 * x * x * inv_s2, -x * inv_s2)
}

#[inline]
pub fn log_normal(x: f64, mu: f64, sigma: f64) -> (f64, f64) {
    let inv_s2 = 1.0 / (sigma * sigma);
    let r = x - mu;
    (-0.5 * r * r * inv_s2, -r * inv_s2)
}

#[inline]
pub fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
pub fn log1p_exp(x: f64) -> f64 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

/// Standard normal PDF phi(x)
#[inline]
pub fn norm_pdf(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (2.0 * PI).sqrt()
}

/// Standard normal CDF Phi(x) using Abramowitz & Stegun / rational approximation
/// or erfc via libm-style accurate formula.
#[inline]
pub fn norm_cdf(x: f64) -> f64 {
    0.5 * erfc_approx(-x * FRAC_1_SQRT_2)
}

/// Complementary error function erfc(x) accurate to ~1e-15 (Cody 1969).
#[inline]
pub fn erfc_approx(x: f64) -> f64 {
    if x < 0.0 {
        return 2.0 - erfc_approx(-x);
    }
    if x > 26.0 {
        return 0.0;
    }
    // High-accuracy Chebyshev/rational approximation (Abramowitz & Stegun 7.1.26 is 1.5e-7;
    // for 1e-15 we use Winitzki / Sun / Cody style or 12-point Gauss-Legendre / continued fraction).
    // Here we use a simple 1e-15 accurate Taylor + continued fraction split at x = 2.0.
    if x < 2.0 {
        // erf(x) = (2/sqrt(pi)) * sum_{n=0}^inf (-1)^n x^{2n+1} / (n! (2n+1))
        let x2 = x * x;
        let mut term = x;
        let mut sum = term;
        for n in 1..40 {
            term *= -x2 / (n as f64);
            let add = term / (2 * n + 1) as f64;
            sum += add;
            if add.abs() < 1e-16 * sum.abs() {
                break;
            }
        }
        1.0 - (2.0 / PI.sqrt()) * sum
    } else {
        // Continued fraction for erfc(x) = exp(-x^2)/sqrt(pi) * 1/(x + 0.5/(x + 1/(x + 1.5/...)))
        let mut a = 0.0_f64;
        for k in (1..=60).rev() {
            let kf = 0.5 * (k as f64);
            a = kf / (x + a);
        }
        (-x * x).exp() / (PI.sqrt() * (x + a))
    }
}

/// Deterministic LCG + Box-Muller normal generator for reproducible synthetic datasets.
struct DetRng(u64);

impl DetRng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1_u64 << 53) as f64)
    }
    fn normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-15);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
}

// ---------------------------------------------------------------------------
// 1. Few-group Multilevel Normal (J = 4, heterogeneous n_j = {2, 5, 15, 40})
// ---------------------------------------------------------------------------

pub struct FewGroupMultilevel {
    pub n_j: [usize; 4],
    pub y_bar: [f64; 4],
    pub sigma_y: f64,
    pub sigma_mu: f64,
    pub sigma_tau: f64,
}

impl Default for FewGroupMultilevel {
    fn default() -> Self {
        Self::new()
    }
}

impl FewGroupMultilevel {
    pub fn new() -> Self {
        // Heterogeneous group sizes {2, 5, 15, 40} with moderate true tau = 0.35
        // so tau -> 0 funnel has substantial posterior mass.
        Self {
            n_j: [2, 5, 15, 40],
            y_bar: [1.10, 0.25, 0.72, 0.41],
            sigma_y: 1.0,
            sigma_mu: 2.0,
            sigma_tau: 1.0,
        }
    }

    pub fn dim(&self) -> usize {
        6 // [mu, log_tau, theta_0..theta_3]
    }

    pub fn param_names(&self) -> Vec<String> {
        vec![
            "mu".into(),
            "log_tau".into(),
            "theta_1".into(),
            "theta_2".into(),
            "theta_3".into(),
            "theta_4".into(),
        ]
    }

    /// Centered parameterization: x = [mu, log_tau, theta_0..3]
    pub fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        grad.fill(0.0);
        if x.len() != 6 || x.iter().any(|v| !v.is_finite()) {
            return f64::NEG_INFINITY;
        }
        let mu = x[0];
        let log_tau = x[1];
        if !(-30.0..=20.0).contains(&log_tau) {
            return f64::NEG_INFINITY;
        }
        let tau = log_tau.exp();
        let inv_tau2 = 1.0 / (tau * tau);
        let inv_sy2 = 1.0 / (self.sigma_y * self.sigma_y);

        // Prior on mu ~ N(0, sigma_mu^2)
        let (lp_mu, g_mu_prior) = log_normal(mu, 0.0, self.sigma_mu);
        // Prior on tau ~ HalfNormal(0, sigma_tau) + Jacobian log_tau
        let (lp_tau, g_tau) = log_half_normal(tau, self.sigma_tau);
        let mut lp = lp_mu + lp_tau + log_tau;
        grad[0] += g_mu_prior;
        grad[1] += g_tau * tau + 1.0;

        for j in 0..4 {
            let theta = x[2 + j];
            let diff = theta - mu;
            // theta_j ~ N(mu, tau^2): -0.5*(theta - mu)^2/tau^2 - log_tau
            lp += -0.5 * diff * diff * inv_tau2 - log_tau;
            let g_theta_hier = -diff * inv_tau2;
            grad[2 + j] += g_theta_hier;
            grad[0] -= g_theta_hier;
            grad[1] += diff * diff * inv_tau2 - 1.0;

            // Sufficient statistic likelihood: n_j * (-0.5 * (y_bar_j - theta)^2 / sigma_y^2)
            let nj = self.n_j[j] as f64;
            let r = theta - self.y_bar[j];
            lp += -0.5 * nj * r * r * inv_sy2;
            grad[2 + j] += -nj * r * inv_sy2;
        }
        lp
    }

    /// Exact 1D quadrature ground truth over log_tau in [-14, 4] (2000 Simpson/midpoint points).
    /// Returns (exact_mean[6], exact_sd[6]).
    pub fn exact_moments(&self) -> ([f64; 6], [f64; 6]) {
        let n_grid = 2000;
        let lo = -14.0_f64;
        let hi = 4.0_f64;
        let h = (hi - lo) / (n_grid as f64);

        let inv_smu2 = 1.0 / (self.sigma_mu * self.sigma_mu);
        let sy2 = self.sigma_y * self.sigma_y;

        let mut log_w = vec![0.0_f64; n_grid];
        let mut cond_mu_m = vec![0.0_f64; n_grid];
        let mut cond_mu_v = vec![0.0_f64; n_grid];
        let mut cond_th_a = vec![[0.0_f64; 4]; n_grid];
        let mut cond_th_b = vec![[0.0_f64; 4]; n_grid];
        let mut cond_th_v = vec![[0.0_f64; 4]; n_grid];
        let mut lt_grid = vec![0.0_f64; n_grid];

        let mut max_lw = f64::NEG_INFINITY;
        for i in 0..n_grid {
            let lt = lo + (i as f64 + 0.5) * h;
            lt_grid[i] = lt;
            let tau = lt.exp();
            let tau2 = tau * tau;

            let mut prec_mu = inv_smu2;
            let mut sum_lam_y = 0.0;
            let mut sum_lam_y2 = 0.0;
            let mut sum_log_v = 0.0;

            for j in 0..4 {
                let nj = self.n_j[j] as f64;
                let vj = tau2 + sy2 / nj;
                let lam = 1.0 / vj;
                prec_mu += lam;
                sum_lam_y += lam * self.y_bar[j];
                sum_lam_y2 += lam * self.y_bar[j] * self.y_bar[j];
                sum_log_v += vj.ln();

                // theta_j | mu, tau, y ~ N(a_j * mu + b_j, v_th_j)
                let p_tau = 1.0 / tau2;
                let p_y = nj / sy2;
                let p_tot = p_tau + p_y;
                cond_th_a[i][j] = p_tau / p_tot;
                cond_th_b[i][j] = (p_y * self.y_bar[j]) / p_tot;
                cond_th_v[i][j] = 1.0 / p_tot;
            }
            let var_mu = 1.0 / prec_mu;
            let mean_mu = var_mu * sum_lam_y;
            cond_mu_m[i] = mean_mu;
            cond_mu_v[i] = var_mu;

            let (lp_tau, _) = log_half_normal(tau, self.sigma_tau);
            let lw = lp_tau + lt + 0.5 * var_mu.ln()
                - 0.5 * sum_log_v
                - 0.5 * (sum_lam_y2 - mean_mu * mean_mu * prec_mu);
            log_w[i] = lw;
            if lw > max_lw {
                max_lw = lw;
            }
        }

        let mut w = vec![0.0_f64; n_grid];
        let mut w_sum = 0.0;
        for i in 0..n_grid {
            w[i] = (log_w[i] - max_lw).exp();
            w_sum += w[i];
        }
        for wi in &mut w {
            *wi /= w_sum;
        }

        let mut mean = [0.0_f64; 6];
        let mut m2 = [0.0_f64; 6];
        for i in 0..n_grid {
            let wi = w[i];
            let lt = lt_grid[i];
            let mu_m = cond_mu_m[i];
            let mu_v = cond_mu_v[i];

            mean[0] += wi * mu_m;
            m2[0] += wi * (mu_m * mu_m + mu_v);

            mean[1] += wi * lt;
            m2[1] += wi * (lt * lt);

            for j in 0..4 {
                let a = cond_th_a[i][j];
                let b = cond_th_b[i][j];
                let v = cond_th_v[i][j];
                let th_m = a * mu_m + b;
                let th_v = a * a * mu_v + v;
                mean[2 + j] += wi * th_m;
                m2[2 + j] += wi * (th_m * th_m + th_v);
            }
        }

        let mut sd = [0.0_f64; 6];
        for k in 0..6 {
            sd[k] = (m2[k] - mean[k] * mean[k]).max(0.0).sqrt();
        }
        (mean, sd)
    }
}

// ---------------------------------------------------------------------------
// 2. Multilevel Ordinal Cumulative Logit (J = 5, M = 6 crossed, K = 4)
// ---------------------------------------------------------------------------

pub struct MultilevelOrdinal {
    pub n_subj: usize,
    pub n_item: usize,
    pub n_cat: usize,
    pub subj_idx: Vec<usize>,
    pub item_idx: Vec<usize>,
    pub x_cov: Vec<f64>,
    pub y: Vec<usize>,
}

impl Default for MultilevelOrdinal {
    fn default() -> Self {
        Self::new()
    }
}

impl MultilevelOrdinal {
    pub fn new() -> Self {
        let n_subj = 5;
        let n_item = 6;
        let n_cat = 4;
        let mut rng = DetRng::new(2026_02);
        let true_k = [-1.2, 0.1, 1.4];
        let true_u = [-0.8, -0.3, 0.1, 0.4, 0.9];
        let true_v = [-0.5, -0.2, 0.0, 0.2, 0.3, 0.6];
        let true_beta = 0.7;

        let mut subj_idx = Vec::new();
        let mut item_idx = Vec::new();
        let mut x_cov = Vec::new();
        let mut y = Vec::new();

        for s in 0..n_subj {
            for m in 0..n_item {
                for _rep in 0..3 {
                    let x = rng.normal();
                    let eta = true_u[s] + true_v[m] + true_beta * x;
                    let u = rng.next_f64();
                    let mut cat = 3;
                    for k in 0..3 {
                        if u < sigmoid(true_k[k] - eta) {
                            cat = k;
                            break;
                        }
                    }
                    subj_idx.push(s);
                    item_idx.push(m);
                    x_cov.push(x);
                    y.push(cat);
                }
            }
        }
        Self {
            n_subj,
            n_item,
            n_cat,
            subj_idx,
            item_idx,
            x_cov,
            y,
        }
    }

    /// Coordinates:
    /// [kappa_1, delta_2, delta_3, beta, log_tau_u, u_0..4, log_tau_v, v_0..5]
    /// dim = 3 + 1 + 1 + 5 + 1 + 6 = 17
    pub fn dim(&self) -> usize {
        3 + 1 + 1 + self.n_subj + 1 + self.n_item
    }

    pub fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        grad.fill(0.0);
        if x.len() != self.dim() || x.iter().any(|v| !v.is_finite()) {
            return f64::NEG_INFINITY;
        }
        let d2 = x[1];
        let d3 = x[2];
        let log_tu = x[4];
        let log_tv = x[5 + self.n_subj];
        if !(-20.0..=15.0).contains(&d2)
            || !(-20.0..=15.0).contains(&d3)
            || !(-25.0..=15.0).contains(&log_tu)
            || !(-25.0..=15.0).contains(&log_tv)
        {
            return f64::NEG_INFINITY;
        }

        let e2 = d2.exp();
        let e3 = d3.exp();
        let k1 = x[0];
        let k2 = k1 + e2;
        let k3 = k2 + e3;
        let kappas = [k1, k2, k3];

        let mut lp = d2 + d3; // Jacobian of ordered transform
        grad[1] += 1.0;
        grad[2] += 1.0;

        // Priors on cutpoints kappa_k ~ N(0, 2.5^2)
        let mut g_k = [0.0_f64; 3];
        for c in 0..3 {
            let (l, g) = log_normal(kappas[c], 0.0, 2.5);
            lp += l;
            g_k[c] += g;
        }

        // Beta ~ N(0, 2^2)
        let beta = x[3];
        let (lp_b, g_b) = log_normal(beta, 0.0, 2.0);
        lp += lp_b;
        grad[3] += g_b;

        // Subject random effects
        let tu = log_tu.exp();
        let inv_tu2 = 1.0 / (tu * tu);
        let (lp_tu, g_tu) = log_half_normal(tu, 1.0);
        lp += lp_tu + log_tu;
        grad[4] += g_tu * tu + 1.0;
        for s in 0..self.n_subj {
            let u = x[5 + s];
            lp += -0.5 * u * u * inv_tu2 - log_tu;
            grad[5 + s] += -u * inv_tu2;
            grad[4] += u * u * inv_tu2 - 1.0;
        }

        // Item random effects
        let tv_idx = 5 + self.n_subj;
        let tv = log_tv.exp();
        let inv_tv2 = 1.0 / (tv * tv);
        let (lp_tv, g_tv) = log_half_normal(tv, 1.0);
        lp += lp_tv + log_tv;
        grad[tv_idx] += g_tv * tv + 1.0;
        for m in 0..self.n_item {
            let v = x[tv_idx + 1 + m];
            lp += -0.5 * v * v * inv_tv2 - log_tv;
            grad[tv_idx + 1 + m] += -v * inv_tv2;
            grad[tv_idx] += v * v * inv_tv2 - 1.0;
        }

        // Cumulative logit likelihood
        for i in 0..self.y.len() {
            let s = self.subj_idx[i];
            let m = self.item_idx[i];
            let xi = self.x_cov[i];
            let eta = x[5 + s] + x[tv_idx + 1 + m] + beta * xi;
            let cat = self.y[i];

            let mut g_eta = 0.0;
            if cat == 0 {
                // P = sigma(k1 - eta)
                let z = k1 - eta;
                let p = sigmoid(z);
                lp += -log1p_exp(-z);
                let dp_dz = 1.0 - p; // d/dz log sigma(z) = 1 - sigma(z)
                g_k[0] += dp_dz;
                g_eta -= dp_dz;
            } else if cat == self.n_cat - 1 {
                // P = 1 - sigma(k3 - eta) = sigma(eta - k3)
                let z = k3 - eta;
                let p = sigmoid(z);
                lp += -log1p_exp(z);
                let d_dz = -p; // d/dz log(1 - sigma(z)) = -sigma(z)
                g_k[2] += d_dz;
                g_eta -= d_dz;
            } else {
                // cat in {1, 2}: P = sigma(k_{cat} - eta) - sigma(k_{cat-1} - eta)
                let zu = kappas[cat] - eta;
                let zl = kappas[cat - 1] - eta;
                let pu = sigmoid(zu);
                let pl = sigmoid(zl);
                let diff = (pu - pl).max(1e-300);
                lp += diff.ln();
                let dpu = pu * (1.0 - pu);
                let dpl = pl * (1.0 - pl);
                g_k[cat] += dpu / diff;
                g_k[cat - 1] -= dpl / diff;
                g_eta -= (dpu - dpl) / diff;
            }

            grad[5 + s] += g_eta;
            grad[tv_idx + 1 + m] += g_eta;
            grad[3] += g_eta * xi;
        }

        // Chain rule from [k1, k2, k3] back to [k1, d2, d3]
        // k1 = x0, k2 = x0 + e2, k3 = x0 + e2 + e3
        grad[0] += g_k[0] + g_k[1] + g_k[2];
        grad[1] += (g_k[1] + g_k[2]) * e2;
        grad[2] += g_k[2] * e3;

        lp
    }
}

// ---------------------------------------------------------------------------
// 3. hmetad Multinomial / Categorical Confidence Ratings (crossed SDT)
// ---------------------------------------------------------------------------

pub struct HmetadCrossedSdt {
    pub n_subj: usize,
    /// Multinomial counts per subject: counts[s][stim (0/1)][resp (0/1)][conf (0/1/2)]
    pub counts: Vec<[[[f64; 3]; 2]; 2]>,
}

impl Default for HmetadCrossedSdt {
    fn default() -> Self {
        Self::new()
    }
}

impl HmetadCrossedSdt {
    pub fn new() -> Self {
        // 4 subjects; subject 0 has low d' = 0.25 (severe e^{log M} * d' ridge!),
        // subjects 1..3 have d' = 1.1, 1.5, 1.9.
        let true_d = [0.25, 1.1, 1.5, 1.9];
        let true_c = [-0.1, 0.2, -0.15, 0.05];
        let true_log_m: [f64; 4] = [-0.2, 0.1, 0.0, 0.25];
        let mut rng = DetRng::new(2026_03);

        let mut counts = Vec::with_capacity(4);
        for s in 0..4 {
            let mut tbl = [[[0.0_f64; 3]; 2]; 2];
            let dp = true_d[s];
            let c = true_c[s];
            let md = dp * true_log_m[s].exp();
            // Confidence thresholds: c_{2,0} = [c - 1.1, c - 0.5], c_{2,1} = [c + 0.5, c + 1.1]
            let c20 = [c - 1.1, c - 0.5];
            let c21 = [c + 0.5, c + 1.1];
            for stim in 0..2 {
                let sign = if stim == 1 { 0.5 } else { -0.5 };
                let p_r1 = 1.0 - norm_cdf(c - sign * dp);
                let p_r0 = 1.0 - p_r1;
                let mu2 = sign * md;
                let den0 = norm_cdf(c - mu2).max(1e-12);
                let den1 = (1.0 - norm_cdf(c - mu2)).max(1e-12);
                let p0 = [
                    norm_cdf(c20[0] - mu2) / den0,
                    (norm_cdf(c20[1] - mu2) - norm_cdf(c20[0] - mu2)) / den0,
                    (norm_cdf(c - mu2) - norm_cdf(c20[1] - mu2)) / den0,
                ];
                let p1 = [
                    (norm_cdf(c21[0] - mu2) - norm_cdf(c - mu2)) / den1,
                    (norm_cdf(c21[1] - mu2) - norm_cdf(c21[0] - mu2)) / den1,
                    (1.0 - norm_cdf(c21[1] - mu2)) / den1,
                ];
                let probs = [
                    p_r0 * p0[0],
                    p_r0 * p0[1],
                    p_r0 * p0[2],
                    p_r1 * p1[0],
                    p_r1 * p1[1],
                    p_r1 * p1[2],
                ];
                // 80 trials per stimulus per subject
                for _ in 0..80 {
                    let u = rng.next_f64();
                    let mut acc = 0.0;
                    let mut chosen = 5;
                    for k in 0..6 {
                        acc += probs[k];
                        if u < acc {
                            chosen = k;
                            break;
                        }
                    }
                    let resp = chosen / 3;
                    let conf = chosen % 3;
                    tbl[stim][resp][conf] += 1.0;
                }
            }
            counts.push(tbl);
        }
        Self { n_subj: 4, counts }
    }

    /// Coordinates (dim = 22):
    /// [0..6]: mu_d, log_tau_d, mu_c, log_tau_c, mu_logM, log_tau_logM
    /// [6..10]: d'_s (s=0..3)
    /// [10..14]: c_s (s=0..3)
    /// [14..18]: logM_s (s=0..3)
    /// [18..22]: shared confidence threshold log-increments [dc0_1, dc0_0, dc1_0, dc1_1]
    pub fn dim(&self) -> usize {
        6 + 3 * self.n_subj + 4
    }

    pub fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        grad.fill(0.0);
        if x.len() != self.dim() || x.iter().any(|v| !v.is_finite()) {
            return f64::NEG_INFINITY;
        }
        let log_td = x[1];
        let log_tc = x[3];
        let log_tm = x[5];
        if !(-20.0..=15.0).contains(&log_td)
            || !(-20.0..=15.0).contains(&log_tc)
            || !(-20.0..=15.0).contains(&log_tm)
        {
            return f64::NEG_INFINITY;
        }
        for i in 18..22 {
            if !(-15.0..=10.0).contains(&x[i]) {
                return f64::NEG_INFINITY;
            }
        }
        for s in 0..self.n_subj {
            if !(-10.0..=10.0).contains(&x[14 + s]) {
                return f64::NEG_INFINITY;
            }
        }

        let mut lp = 0.0;
        // Hyperpriors
        let (l, g) = log_normal(x[0], 1.0, 2.0);
        lp += l;
        grad[0] += g;
        let (l, g) = log_normal(x[2], 0.0, 1.5);
        lp += l;
        grad[2] += g;
        let (l, g) = log_normal(x[4], 0.0, 1.0);
        lp += l;
        grad[4] += g;

        let td = log_td.exp();
        let (l, g) = log_half_normal(td, 1.0);
        lp += l + log_td;
        grad[1] += g * td + 1.0;

        let tc = log_tc.exp();
        let (l, g) = log_half_normal(tc, 1.0);
        lp += l + log_tc;
        grad[3] += g * tc + 1.0;

        let tm = log_tm.exp();
        let (l, g) = log_half_normal(tm, 1.0);
        lp += l + log_tm;
        grad[5] += g * tm + 1.0;

        // Priors on confidence threshold log-increments
        let e01 = x[18].exp();
        let e00 = x[19].exp();
        let e10 = x[20].exp();
        let e11 = x[21].exp();
        for i in 18..22 {
            let (l, g) = log_normal(x[i], -0.5, 1.0);
            lp += l;
            grad[i] += g;
        }

        let inv_td2 = 1.0 / (td * td);
        let inv_tc2 = 1.0 / (tc * tc);
        let inv_tm2 = 1.0 / (tm * tm);

        for s in 0..self.n_subj {
            let dp = x[6 + s];
            let c = x[10 + s];
            let lm = x[14 + s];

            // Hierarchical normal priors
            let dd = dp - x[0];
            lp += -0.5 * dd * dd * inv_td2 - log_td;
            grad[6 + s] += -dd * inv_td2;
            grad[0] += dd * inv_td2;
            grad[1] += dd * dd * inv_td2 - 1.0;

            let dc = c - x[2];
            lp += -0.5 * dc * dc * inv_tc2 - log_tc;
            grad[10 + s] += -dc * inv_tc2;
            grad[2] += dc * inv_tc2;
            grad[3] += dc * dc * inv_tc2 - 1.0;

            let dm = lm - x[4];
            lp += -0.5 * dm * dm * inv_tm2 - log_tm;
            grad[14 + s] += -dm * inv_tm2;
            grad[4] += dm * inv_tm2;
            grad[5] += dm * dm * inv_tm2 - 1.0;

            let em = lm.exp();
            let md = dp * em; // meta-d' = exp(logM) * d'
            let c20_1 = c - e01;
            let c20_0 = c20_1 - e00;
            let c21_0 = c + e10;
            let c21_1 = c21_0 + e11;

            for stim in 0..2 {
                let sign = if stim == 1 { 0.5 } else { -0.5 };

                // Type 1: z1 = c - sign * dp
                let z1 = c - sign * dp;
                let phi1_c = norm_cdf(z1).clamp(1e-15, 1.0 - 1e-15);
                let pdf1_c = norm_pdf(z1);
                let p_r0 = phi1_c;
                let p_r1 = 1.0 - phi1_c;

                let n_r0: f64 = self.counts[s][stim][0].iter().sum();
                let n_r1: f64 = self.counts[s][stim][1].iter().sum();

                lp += n_r0 * p_r0.ln() + n_r1 * p_r1.ln();
                let dlog_pr0_dz1 = pdf1_c / p_r0;
                let dlog_pr1_dz1 = -pdf1_c / p_r1;
                let g_z1 = n_r0 * dlog_pr0_dz1 + n_r1 * dlog_pr1_dz1;
                grad[10 + s] += g_z1;
                grad[6 + s] -= sign * g_z1;

                // Type 2: mu2 = sign * md
                let mu2 = sign * md;
                let zc = c - mu2;
                let cdf_c = norm_cdf(zc).clamp(1e-15, 1.0 - 1e-15);
                let pdf_c = norm_pdf(zc);

                // R = 0 cells: (-inf, c20_0], (c20_0, c20_1], (c20_1, c]
                let z00 = c20_0 - mu2;
                let z01 = c20_1 - mu2;
                let f00 = norm_cdf(z00);
                let f01 = norm_cdf(z01);
                let p00 = norm_pdf(z00);
                let p01 = norm_pdf(z01);

                let num0 = [
                    f00.max(1e-15),
                    (f01 - f00).max(1e-15),
                    (cdf_c - f01).max(1e-15),
                ];
                let mut g_mu2 = 0.0;
                let mut g_c_t2 = 0.0;
                let mut g_c20_0 = 0.0;
                let mut g_c20_1 = 0.0;

                for m in 0..3 {
                    let cnt = self.counts[s][stim][0][m];
                    if cnt > 0.0 {
                        lp += cnt * (num0[m].ln() - cdf_c.ln());
                        g_c_t2 -= cnt * pdf_c / cdf_c;
                        g_mu2 += cnt * pdf_c / cdf_c;
                        match m {
                            0 => {
                                g_c20_0 += cnt * p00 / num0[0];
                                g_mu2 -= cnt * p00 / num0[0];
                            }
                            1 => {
                                g_c20_1 += cnt * p01 / num0[1];
                                g_c20_0 -= cnt * p00 / num0[1];
                                g_mu2 -= cnt * (p01 - p00) / num0[1];
                            }
                            _ => {
                                g_c_t2 += cnt * pdf_c / num0[2];
                                g_c20_1 -= cnt * p01 / num0[2];
                                g_mu2 -= cnt * (pdf_c - p01) / num0[2];
                            }
                        }
                    }
                }

                // R = 1 cells: (c, c21_0], (c21_0, c21_1], (c21_1, inf)
                let z10 = c21_0 - mu2;
                let z11 = c21_1 - mu2;
                let f10 = norm_cdf(z10);
                let f11 = norm_cdf(z11);
                let p10 = norm_pdf(z10);
                let p11 = norm_pdf(z11);
                let den1 = (1.0 - cdf_c).max(1e-15);

                let num1 = [
                    (f10 - cdf_c).max(1e-15),
                    (f11 - f10).max(1e-15),
                    (1.0 - f11).max(1e-15),
                ];
                let mut g_c21_0 = 0.0;
                let mut g_c21_1 = 0.0;

                for m in 0..3 {
                    let cnt = self.counts[s][stim][1][m];
                    if cnt > 0.0 {
                        lp += cnt * (num1[m].ln() - den1.ln());
                        g_c_t2 += cnt * pdf_c / den1;
                        g_mu2 -= cnt * pdf_c / den1;
                        match m {
                            0 => {
                                g_c21_0 += cnt * p10 / num1[0];
                                g_c_t2 -= cnt * pdf_c / num1[0];
                                g_mu2 -= cnt * (p10 - pdf_c) / num1[0];
                            }
                            1 => {
                                g_c21_1 += cnt * p11 / num1[1];
                                g_c21_0 -= cnt * p10 / num1[1];
                                g_mu2 -= cnt * (p11 - p10) / num1[1];
                            }
                            _ => {
                                g_c21_1 -= cnt * p11 / num1[2];
                                g_mu2 += cnt * p11 / num1[2];
                            }
                        }
                    }
                }

                // Chain rule:
                // c20_1 = c - e01, c20_0 = c - e01 - e00
                // c21_0 = c + e10, c21_1 = c + e10 + e11
                grad[10 + s] += g_c_t2 + g_c20_0 + g_c20_1 + g_c21_0 + g_c21_1;
                grad[18] -= (g_c20_0 + g_c20_1) * e01;
                grad[19] -= g_c20_0 * e00;
                grad[20] += (g_c21_0 + g_c21_1) * e10;
                grad[21] += g_c21_1 * e11;

                // mu2 = sign * dp * exp(lm)
                grad[6 + s] += g_mu2 * sign * em;
                grad[14 + s] += g_mu2 * sign * dp * em;
            }
        }
        lp
    }
}

// ---------------------------------------------------------------------------
// 4. Hierarchical / Additive GP (gp_lengthscale_funnel, N = 24, dim = 27)
// ---------------------------------------------------------------------------

pub struct GpLengthscaleFunnel {
    pub x_obs: Vec<f64>,
    pub y_obs: Vec<f64>,
}

impl Default for GpLengthscaleFunnel {
    fn default() -> Self {
        Self::new()
    }
}

impl GpLengthscaleFunnel {
    pub fn new() -> Self {
        let n = 24;
        let mut rng = DetRng::new(2026_04);
        let mut x_obs = Vec::with_capacity(n);
        let mut y_obs = Vec::with_capacity(n);
        for i in 0..n {
            let x = -3.0 + 6.0 * (i as f64) / ((n - 1) as f64);
            let f = 1.2 * (1.5 * x).sin() + 0.4 * x;
            let y = f + 0.25 * rng.normal();
            x_obs.push(x);
            y_obs.push(y);
        }
        Self { x_obs, y_obs }
    }

    pub fn n(&self) -> usize {
        self.x_obs.len()
    }

    /// Uncollapsed brms-style GP: [log_alpha, log_ell, log_sigma, z_0..z_{N-1}]
    pub fn dim(&self) -> usize {
        3 + self.n()
    }

    /// Build Cholesky L of K + jitter*I, returning None if not PD.
    fn cholesky_cov(&self, alpha: f64, ell: f64) -> Option<Vec<f64>> {
        let n = self.n();
        let a2 = alpha * alpha;
        let inv_2l2 = 0.5 / (ell * ell);
        let mut l = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..=i {
                let dx = self.x_obs[i] - self.x_obs[j];
                let mut k = a2 * (-dx * dx * inv_2l2).exp();
                if i == j {
                    k += 1e-6;
                }
                let mut sum = k;
                for m in 0..j {
                    sum -= l[i * n + m] * l[j * n + m];
                }
                if i == j {
                    if sum <= 0.0 || !sum.is_finite() {
                        return None;
                    }
                    l[i * n + j] = sum.sqrt();
                } else {
                    l[i * n + j] = sum / l[j * n + j];
                }
            }
        }
        Some(l)
    }

    /// Collapsed marginal GP log-density over (log_alpha, log_ell, log_sigma)
    /// for exact 3D ground truth / collapsed comparison.
    pub fn collapsed_log_density(&self, log_alpha: f64, log_ell: f64, log_sigma: f64) -> f64 {
        if !(-12.0..=8.0).contains(&log_alpha)
            || !(-8.0..=8.0).contains(&log_ell)
            || !(-12.0..=8.0).contains(&log_sigma)
        {
            return f64::NEG_INFINITY;
        }
        let alpha = log_alpha.exp();
        let ell = log_ell.exp();
        let sigma = log_sigma.exp();

        let (lp_a, _) = log_half_normal(alpha, 2.0);
        let (lp_l, _) = log_normal(log_ell, 0.0, 0.7);
        let (lp_s, _) = log_half_normal(sigma, 1.0);
        let lp_prior = lp_a + log_alpha + lp_l + lp_s + log_sigma;

        let n = self.n();
        let a2 = alpha * alpha;
        let s2 = sigma * sigma + 1e-6;
        let inv_2l2 = 0.5 / (ell * ell);
        let mut l = vec![0.0_f64; n * n];
        let mut log_det = 0.0;
        for i in 0..n {
            for j in 0..=i {
                let dx = self.x_obs[i] - self.x_obs[j];
                let mut k = a2 * (-dx * dx * inv_2l2).exp();
                if i == j {
                    k += s2;
                }
                let mut sum = k;
                for m in 0..j {
                    sum -= l[i * n + m] * l[j * n + m];
                }
                if i == j {
                    if sum <= 0.0 || !sum.is_finite() {
                        return f64::NEG_INFINITY;
                    }
                    let d = sum.sqrt();
                    l[i * n + j] = d;
                    log_det += 2.0 * d.ln();
                } else {
                    l[i * n + j] = sum / l[j * n + j];
                }
            }
        }
        // Solve L w = y
        let mut w = vec![0.0_f64; n];
        for i in 0..n {
            let mut s = self.y_obs[i];
            for j in 0..i {
                s -= l[i * n + j] * w[j];
            }
            w[i] = s / l[i * n + i];
        }
        let quad: f64 = w.iter().map(|v| v * v).sum();
        lp_prior - 0.5 * log_det - 0.5 * quad - 0.5 * (n as f64) * (2.0 * PI).ln()
    }

    pub fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        grad.fill(0.0);
        let n = self.n();
        if x.len() != self.dim() || x.iter().any(|v| !v.is_finite()) {
            return f64::NEG_INFINITY;
        }
        let log_alpha = x[0];
        let log_ell = x[1];
        let log_sigma = x[2];
        if !(-12.0..=8.0).contains(&log_alpha)
            || !(-8.0..=8.0).contains(&log_ell)
            || !(-12.0..=8.0).contains(&log_sigma)
        {
            return f64::NEG_INFINITY;
        }
        let alpha = log_alpha.exp();
        let ell = log_ell.exp();
        let sigma = log_sigma.exp();

        let (lp_a, g_a) = log_half_normal(alpha, 2.0);
        let (lp_l, g_l) = log_normal(log_ell, 0.0, 0.7);
        let (lp_s, g_s) = log_half_normal(sigma, 1.0);
        let mut lp = lp_a + log_alpha + lp_l + lp_s + log_sigma;
        grad[0] += g_a * alpha + 1.0;
        grad[1] += g_l;
        grad[2] += g_s * sigma + 1.0;

        let Some(l) = self.cholesky_cov(alpha, ell) else {
            return f64::NEG_INFINITY;
        };

        // f = L z, z ~ N(0, I)
        let z = &x[3..];
        let mut f = vec![0.0_f64; n];
        for i in 0..n {
            lp += -0.5 * z[i] * z[i];
            grad[3 + i] += -z[i];
            let mut s = 0.0;
            for j in 0..=i {
                s += l[i * n + j] * z[j];
            }
            f[i] = s;
        }

        // y ~ N(f, sigma^2)
        let inv_s2 = 1.0 / (sigma * sigma);
        let mut g_f = vec![0.0_f64; n];
        for i in 0..n {
            let r = self.y_obs[i] - f[i];
            lp += -0.5 * r * r * inv_s2 - log_sigma;
            g_f[i] = r * inv_s2;
            grad[2] += r * r * inv_s2 - 1.0;
        }

        // Gradient w.r.t. z: L^T g_f
        for j in 0..n {
            let mut s = 0.0;
            for i in j..n {
                s += l[i * n + j] * g_f[i];
            }
            grad[3 + j] += s;
        }

        // Reverse-mode Cholesky sensitivity for d(log_lik)/d(log_alpha) and d(log_lik)/d(log_ell)
        // Since d(log_lik)/dL_{ij} = g_f[i] * z[j] for i >= j,
        // Let's backprop through Cholesky L -> K (O(N^3) with N=24 is tiny: ~13k ops).
        let mut l_bar = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..=i {
                l_bar[i * n + j] = g_f[i] * z[j];
            }
        }
        let mut k_bar = vec![0.0_f64; n * n];
        for j in (0..n).rev() {
            // Diagonal l_{jj} = sqrt(k_{jj} - sum_{m<j} l_{jm}^2)
            let mut sum_diag = l_bar[j * n + j];
            for i in (j + 1)..n {
                // l_{ij} = (k_{ij} - sum_{m<j} l_{im} l_{jm}) / l_{jj}
                let b = l_bar[i * n + j] / l[j * n + j];
                k_bar[i * n + j] += b;
                sum_diag -= b * l[i * n + j];
                for m in 0..j {
                    l_bar[i * n + m] -= b * l[j * n + m];
                    l_bar[j * n + m] -= b * l[i * n + m];
                }
            }
            let b_diag = 0.5 * sum_diag / l[j * n + j];
            k_bar[j * n + j] += b_diag;
            for m in 0..j {
                l_bar[j * n + m] -= 2.0 * b_diag * l[j * n + m];
            }
        }

        let a2 = alpha * alpha;
        let inv_2l2 = 0.5 / (ell * ell);
        let mut g_log_a = 0.0;
        let mut g_log_l = 0.0;
        for i in 0..n {
            for j in 0..=i {
                let kb = k_bar[i * n + j];
                let dx = self.x_obs[i] - self.x_obs[j];
                let dx2 = dx * dx;
                let k_ij = a2 * (-dx2 * inv_2l2).exp();
                g_log_a += kb * 2.0 * k_ij;
                g_log_l += kb * k_ij * (dx2 / (ell * ell));
            }
        }
        grad[0] += g_log_a;
        grad[1] += g_log_l;
        lp
    }
}

// ---------------------------------------------------------------------------
// 5. Non-trivial Bayesian Neural Network (2 -> 6 -> 1 tanh MLP, dim = 28)
// ---------------------------------------------------------------------------

pub struct Bnn2LayerMoons {
    pub x_train: Vec<[f64; 2]>,
    pub y_train: Vec<f64>, // 0.0 or 1.0
    pub x_test: Vec<[f64; 2]>,
    pub y_test: Vec<f64>,
}

impl Default for Bnn2LayerMoons {
    fn default() -> Self {
        Self::new()
    }
}

impl Bnn2LayerMoons {
    pub fn new() -> Self {
        let mut rng = DetRng::new(2026_05);
        let mut make_moons = |n: usize| {
            let mut xs = Vec::with_capacity(n);
            let mut ys = Vec::with_capacity(n);
            for i in 0..n {
                let c = i % 2;
                let t = PI * rng.next_f64();
                let (x1, x2) = if c == 0 {
                    (t.cos(), t.sin())
                } else {
                    (1.0 - t.cos(), 0.5 - t.sin())
                };
                xs.push([x1 + 0.15 * rng.normal(), x2 + 0.15 * rng.normal()]);
                ys.push(c as f64);
            }
            (xs, ys)
        };
        let (x_train, y_train) = make_moons(60);
        let (x_test, y_test) = make_moons(40);
        Self {
            x_train,
            y_train,
            x_test,
            y_test,
        }
    }

    pub const HIDDEN: usize = 6;

    /// Coordinates (dim = 28):
    /// [0..12]: W1 (6 x 2, row-major: h*2 + j)
    /// [12..18]: b1 (6)
    /// [18..24]: W2 (6)
    /// [24]: b2 (1)
    /// [25..28]: log_sigma_w1, log_sigma_b1, log_sigma_w2
    pub fn dim(&self) -> usize {
        28
    }

    /// Length of one hidden-unit block in blocked layout:
    /// `(W1[h, :] (2), b1[h] (1), W2[h] (1))`.
    pub const BLOCK_DIM: usize = 4;

    /// Exact hyperoctahedral symmetry group `B_6 = S_6 ⋉ {±1}^6` in blocked
    /// coordinates (see [`Self::symmetry_blocked_perm`]): permuting hidden
    /// units or flipping `(W1[h, :], b1[h], W2[h])` (odd `tanh`) leaves the
    /// logit — hence the likelihood and the per-layer scale priors — exactly
    /// invariant.
    pub fn symmetry_group(
    ) -> Result<
        numenomics_vnext::symmetry::SymmetryGroup,
        numenomics_vnext::symmetry::SymmetryError,
    > {
        numenomics_vnext::symmetry::SymmetryGroup::hyperoctahedral(28, Self::BLOCK_DIM, Self::HIDDEN)
    }

    /// Blocked-layout permutation: `blocked[i] = original[perm[i]]`, grouping
    /// each hidden unit's scattered parameters contiguously, followed by the
    /// untouched remainder `(b2, log_sigma_w1, log_sigma_b1, log_sigma_w2)`.
    pub fn symmetry_blocked_perm() -> Vec<usize> {
        let mut perm = Vec::with_capacity(28);
        for h in 0..Self::HIDDEN {
            perm.push(h * 2);
            perm.push(h * 2 + 1);
            perm.push(12 + h);
            perm.push(18 + h);
        }
        perm.extend(24..28);
        perm
    }

    pub fn forward_logit(&self, x: &[f64], pt: [f64; 2]) -> f64 {
        let mut out = x[24];
        for h in 0..Self::HIDDEN {
            let z = x[h * 2] * pt[0] + x[h * 2 + 1] * pt[1] + x[12 + h];
            out += x[18 + h] * z.tanh();
        }
        out
    }

    pub fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        grad.fill(0.0);
        if x.len() != 28 || x.iter().any(|v| !v.is_finite()) {
            return f64::NEG_INFINITY;
        }
        let ls_w1 = x[25];
        let ls_b1 = x[26];
        let ls_w2 = x[27];
        if !(-12.0..=8.0).contains(&ls_w1)
            || !(-12.0..=8.0).contains(&ls_b1)
            || !(-12.0..=8.0).contains(&ls_w2)
        {
            return f64::NEG_INFINITY;
        }
        let sw1 = ls_w1.exp();
        let sb1 = ls_b1.exp();
        let sw2 = ls_w2.exp();

        let (lp1, g1) = log_half_normal(sw1, 1.5);
        let (lp2, g2) = log_half_normal(sb1, 1.5);
        let (lp3, g3) = log_half_normal(sw2, 1.5);
        let mut lp = lp1 + ls_w1 + lp2 + ls_b1 + lp3 + ls_w2;
        grad[25] += g1 * sw1 + 1.0;
        grad[26] += g2 * sb1 + 1.0;
        grad[27] += g3 * sw2 + 1.0;

        let inv_sw1 = 1.0 / (sw1 * sw1);
        let inv_sb1 = 1.0 / (sb1 * sb1);
        let inv_sw2 = 1.0 / (sw2 * sw2);

        for h in 0..Self::HIDDEN {
            for j in 0..2 {
                let w = x[h * 2 + j];
                lp += -0.5 * w * w * inv_sw1 - ls_w1;
                grad[h * 2 + j] += -w * inv_sw1;
                grad[25] += w * w * inv_sw1 - 1.0;
            }
            let b = x[12 + h];
            lp += -0.5 * b * b * inv_sb1 - ls_b1;
            grad[12 + h] += -b * inv_sb1;
            grad[26] += b * b * inv_sb1 - 1.0;

            let w2 = x[18 + h];
            lp += -0.5 * w2 * w2 * inv_sw2 - ls_w2;
            grad[18 + h] += -w2 * inv_sw2;
            grad[27] += w2 * w2 * inv_sw2 - 1.0;
        }
        let (lb2, gb2) = log_normal(x[24], 0.0, 2.0);
        lp += lb2;
        grad[24] += gb2;

        for (pt, &yi) in self.x_train.iter().zip(self.y_train.iter()) {
            let mut a = [0.0_f64; Self::HIDDEN];
            let mut logit = x[24];
            for h in 0..Self::HIDDEN {
                let z = x[h * 2] * pt[0] + x[h * 2 + 1] * pt[1] + x[12 + h];
                let th = z.tanh();
                a[h] = th;
                logit += x[18 + h] * th;
            }
            let p = sigmoid(logit);
            lp += yi * logit - log1p_exp(logit);
            let g_logit = yi - p;
            grad[24] += g_logit;
            for h in 0..Self::HIDDEN {
                grad[18 + h] += g_logit * a[h];
                let g_z = g_logit * x[18 + h] * (1.0 - a[h] * a[h]);
                grad[12 + h] += g_z;
                grad[h * 2] += g_z * pt[0];
                grad[h * 2 + 1] += g_z * pt[1];
            }
        }
        lp
    }

    /// Evaluate predictive log-likelihood (elpd) and Brier score on held-out test data
    /// given posterior draws (each draw is a slice of length 28).
    pub fn test_metrics(&self, draws: &[Vec<f64>]) -> (f64, f64) {
        if draws.is_empty() {
            return (f64::NEG_INFINITY, 1.0);
        }
        let m = draws.len() as f64;
        let mut elpd = 0.0;
        let mut brier = 0.0;
        for (pt, &y) in self.x_test.iter().zip(self.y_test.iter()) {
            let mut p_mean = 0.0;
            let mut log_ps = Vec::with_capacity(draws.len());
            for d in draws {
                let logit = self.forward_logit(d, *pt);
                let p = sigmoid(logit);
                p_mean += p;
                let lp = if y > 0.5 {
                    -log1p_exp(-logit)
                } else {
                    -log1p_exp(logit)
                };
                log_ps.push(lp);
            }
            p_mean /= m;
            brier += (y - p_mean) * (y - p_mean);
            let max_lp = log_ps.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let lse =
                max_lp + log_ps.iter().map(|&v| (v - max_lp).exp()).sum::<f64>().ln() - m.ln();
            elpd += lse;
        }
        (elpd, brier / (self.x_test.len() as f64))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_grad<F>(dim: usize, x: &[f64], f: F, name: &str)
    where
        F: Fn(&[f64], &mut [f64]) -> f64,
    {
        let mut g = vec![0.0; dim];
        let lp = f(x, &mut g);
        assert!(lp.is_finite(), "{name}: lp not finite");
        let eps = 1e-6;
        let mut xp = x.to_vec();
        let mut xm = x.to_vec();
        let mut dummy = vec![0.0; dim];
        for i in 0..dim {
            xp[i] = x[i] + eps;
            xm[i] = x[i] - eps;
            let fd = (f(&xp, &mut dummy) - f(&xm, &mut dummy)) / (2.0 * eps);
            xp[i] = x[i];
            xm[i] = x[i];
            let err = (g[i] - fd).abs();
            assert!(
                err < 1e-4 * (1.0 + fd.abs()),
                "{name} coord {i}: analytic={} fd={} err={err}",
                g[i],
                fd
            );
        }
    }

    #[test]
    fn verify_all_gradients() {
        let m1 = FewGroupMultilevel::new();
        let x1 = [0.3, -0.7, 0.9, 0.2, 0.6, 0.4];
        check_grad(m1.dim(), &x1, |x, g| m1.log_density_grad(x, g), "m1");

        let m2 = MultilevelOrdinal::new();
        let mut x2 = vec![0.1; m2.dim()];
        x2[0] = -1.0;
        x2[1] = 0.2;
        x2[2] = 0.3;
        check_grad(m2.dim(), &x2, |x, g| m2.log_density_grad(x, g), "m2");

        let m3 = HmetadCrossedSdt::new();
        let mut x3 = vec![0.15; m3.dim()];
        for s in 0..4 {
            x3[6 + s] = 0.8 + 0.2 * (s as f64);
            x3[10 + s] = -0.1 + 0.05 * (s as f64);
            x3[14 + s] = -0.2 + 0.1 * (s as f64);
        }
        for i in 18..22 {
            x3[i] = -0.4;
        }
        check_grad(m3.dim(), &x3, |x, g| m3.log_density_grad(x, g), "m3");

        let m4 = GpLengthscaleFunnel::new();
        let mut x4 = vec![0.2; m4.dim()];
        x4[0] = 0.3;
        x4[1] = -0.2;
        x4[2] = -1.0;
        check_grad(m4.dim(), &x4, |x, g| m4.log_density_grad(x, g), "m4");

        let m5 = Bnn2LayerMoons::new();
        let mut x5 = vec![0.15; m5.dim()];
        x5[25] = -0.3;
        x5[26] = -0.2;
        x5[27] = -0.1;
        check_grad(m5.dim(), &x5, |x, g| m5.log_density_grad(x, g), "m5");
    }

    #[test]
    fn moons_symmetry_quotient_structure_verified() {
        use numenomics_vnext::symmetry::{CoordinatePermutation, PermutedTarget};
        use numenomics_vnext::target::FnTarget;

        let m = Bnn2LayerMoons::new();
        let group = Bnn2LayerMoons::symmetry_group().unwrap();
        let perm =
            CoordinatePermutation::new(m.dim(), Bnn2LayerMoons::symmetry_blocked_perm()).unwrap();
        let target = FnTarget::new(
            m.dim(),
            |x: &[f64]| {
                let mut g = vec![0.0; x.len()];
                m.log_density_grad(x, &mut g)
            },
            |x: &[f64], g: &mut [f64]| m.log_density_grad(x, g),
        );
        let blocked = PermutedTarget::new(&target, &perm);
        let report = group
            .verify_invariance(&blocked, &vec![0.0; m.dim()], 13)
            .unwrap();
        assert!(report.n_checked > 0);
        // Every generator leaves every test logit invariant (to rounding).
        let orig: Vec<f64> = (0..m.dim()).map(|i| 0.11 * (i as f64 - 9.0)).collect();
        let blocked_x = perm.apply(&orig).unwrap();
        for generator in group.generators() {
            let moved = perm
                .apply_inverse(&group.apply(&blocked_x, &generator).unwrap())
                .unwrap();
            for &pt in &m.x_test {
                let a = m.forward_logit(&orig, pt);
                let b = m.forward_logit(&moved, pt);
                assert!(
                    (a - b).abs() < 1e-9 * (1.0 + a.abs()),
                    "moons generator logit drift {a} vs {b}"
                );
            }
        }
    }
}
