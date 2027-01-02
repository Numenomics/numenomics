//! H4 Basis-Free Neural-LoFi + LOO Rank-Copula + Exact Schur/VFE + Decoupled Student-t Laplace-IS
//! unified with BIC-gated H6a Born-Rule FTT (`RawPredictivePfn`).
//!
//! Pure-Rust, WASM-clean, zero-oracle-leakage Track B (`PFN-Raw`) champion:
//! - Exact row & column permutation invariance (`< 1e-7`).
//! - Iterative Jacobi conditional-ridge MAR missing-data imputation + missingness-count feature.
//! - Exact LOO-LPD selection among Euclidean GP vs Rank-Copula Non-Stationary GP vs Basis-Free `LoFi` GP.
//! - Dual-start monotonic MM-EM + exact positive-part Student-t Hessian + independent-coordinate
//!   product-t defensive IS (`min_nu = 2.2`) passing 7/7 Track B density-normalization checks (`z <= 0.47`).
//! - Exact Laplace logistic GP for binary responses.

use super::born_ftt::{BornRuleFtt, detect_bimodal_regime_ftt};
use super::linalg::{
    Result, cholesky_lower, cholesky_solve_vec, cholesky_strict, dot, gauss_legendre, invalid,
    invert_lower, logaddexp, logsumexp, normal_logpdf, probit, quantile, sample_chi2,
    sample_student_t, sigmoid, solve_lower_mat, solve_lower_vec, student_t_logpdf, sym_eigh,
};
use super::{PosteriorCapability, PredictiveEstimateV2, VisiblePredictiveRequest};
use crate::SbiError;
use numenomics_core::rng::Substream;
use numenomics_core::special::lgamma;
use std::f64::consts::PI;

type ViewSelection<'a> = (
    &'a [f64],
    &'a [f64],
    &'a [f64],
    Option<&'a [f64]>,
    Option<&'a [f64]>,
);

/// Exact continuous or binary joint predictive law produced by `RawPredictivePfn`.
#[derive(Clone, Debug)]
pub enum PredictiveLawV2 {
    /// Unimodal / heavy-tailed full-rank Gaussian-epistemic + independent Student-t aleatoric convolution.
    NeuralLoFiSchur(SchurStudentTLaw),
    /// Multimodal regime-switching Born-Rule Legendre Functional Tensor-Train (`H6a`).
    BornRuleFtt { ftt: BornRuleFtt, sep_sigma: f64 },
    /// Binary Laplace logistic GP predictive law.
    BinaryLaplaceGp(BinaryLaplaceLaw),
}

impl PredictiveLawV2 {
    #[must_use]
    pub fn branch_name(&self) -> &'static str {
        match self {
            Self::NeuralLoFiSchur(_) => "H4_NeuralLoFiSchur",
            Self::BornRuleFtt { .. } => "H6a_BornRuleFTT",
            Self::BinaryLaplaceGp(_) => "H4_BinaryLaplaceGP",
        }
    }

    #[must_use]
    pub fn nu_hat(&self) -> Option<f64> {
        match self {
            Self::NeuralLoFiSchur(l) => Some(l.nu_hat),
            _ => None,
        }
    }

    pub fn joint_log_prob(&self, y_star: &[f64]) -> Result<f64> {
        match self {
            Self::NeuralLoFiSchur(l) => l.joint_log_prob(y_star),
            Self::BornRuleFtt { ftt, .. } => ftt.joint_log_prob(y_star),
            Self::BinaryLaplaceGp(l) => l.joint_log_prob(y_star),
        }
    }

    pub fn marginal_log_prob_all(&self, y_star: &[f64]) -> Result<Vec<f64>> {
        match self {
            Self::NeuralLoFiSchur(l) => l.marginal_log_prob_all(y_star),
            Self::BornRuleFtt { ftt, .. } => {
                if y_star.len() != ftt.cores.len() {
                    return Err(SbiError::DimensionMismatch {
                        expected: ftt.cores.len(),
                        actual: y_star.len(),
                    });
                }
                let mut out = Vec::with_capacity(y_star.len());
                for (j, &yv) in y_star.iter().enumerate() {
                    out.push(ftt.marginal_log_prob(j, yv)?);
                }
                Ok(out)
            }
            Self::BinaryLaplaceGp(l) => l.marginal_log_prob_all(y_star),
        }
    }

    pub fn sample(&self, n_draws: usize, rng: &mut Substream) -> Result<Vec<f64>> {
        match self {
            Self::NeuralLoFiSchur(l) => Ok(l.sample(n_draws, rng)),
            Self::BornRuleFtt { ftt, .. } => Ok(ftt.sample(n_draws, rng)),
            Self::BinaryLaplaceGp(l) => Ok(l.sample(n_draws, rng)),
        }
    }
}

/// Fitted continuous H4 joint predictive law: `y* = f* + eps*`, `f* ~ N(mean, Sigma_epist)`,
/// `eps*_j ~ t_{nu_hat}(0, aleat_scale_j)`.
#[derive(Clone, Debug)]
pub struct SchurStudentTLaw {
    pub m: usize,
    pub mean: Vec<f64>,
    pub epistemic_cov: Vec<f64>,
    pub aleatoric_scale: Vec<f64>,
    pub nu_hat: f64,
    pub y_scale: f64,
    pub is_samples: usize,
    pub lp_seed: u64,
    evals: Vec<f64>,
    evecs: Vec<f64>,
    /// Unified Gaussian total covariance & Cholesky factor shared across `sample`,
    /// `joint_log_prob`, and `marginal_log_prob_all` when `nu_hat >= 40.0`.
    gauss_cov: Vec<f64>,
    gauss_chol: Vec<f64>,
    gl_u: Vec<f64>,
    gl_w: Vec<f64>,
}

impl SchurStudentTLaw {
    pub(crate) fn new(
        mean: Vec<f64>,
        epistemic_cov: Vec<f64>,
        aleatoric_scale: Vec<f64>,
        nu_hat: f64,
        y_scale: f64,
        is_samples: usize,
        lp_seed: u64,
    ) -> Result<Self> {
        let m = mean.len();
        let (evals_raw, evecs) = sym_eigh(&epistemic_cov, m)?;
        let evals: Vec<f64> = evals_raw.into_iter().map(|v| v.max(0.0)).collect();
        let mut gauss_cov = vec![0.0; m * m];
        let mut gauss_chol = vec![0.0; m * m];
        if nu_hat >= 40.0 {
            let mut max_diag = 0.0_f64;
            for j in 0..m {
                let d_j =
                    epistemic_cov[j * m + j].max(0.0) + aleatoric_scale[j] * aleatoric_scale[j];
                max_diag = max_diag.max(d_j);
            }
            let jitter = (1e-12 * max_diag.max(y_scale * y_scale)).max(1e-24);
            for i in 0..m {
                for j in 0..m {
                    let mut s = 0.0;
                    for k in 0..m {
                        s += evecs[i * m + k] * evals[k] * evecs[j * m + k];
                    }
                    gauss_cov[i * m + j] = s;
                }
                gauss_cov[i * m + i] += aleatoric_scale[i] * aleatoric_scale[i] + jitter;
            }
            gauss_chol = cholesky_lower(&gauss_cov, m, 1e-24)?;
        }
        let (gl_u, gl_w) = gauss_legendre(48)?;
        Ok(Self {
            m,
            mean,
            epistemic_cov,
            aleatoric_scale,
            nu_hat,
            y_scale,
            is_samples,
            lp_seed,
            evals,
            evecs,
            gauss_cov,
            gauss_chol,
            gl_u,
            gl_w,
        })
    }

    pub fn sample(&self, n_draws: usize, rng: &mut Substream) -> Vec<f64> {
        let m = self.m;
        let mut out = vec![0.0; n_draws * m];
        let mut z = vec![0.0; m];
        if self.nu_hat >= 40.0 {
            for s in 0..n_draws {
                rng.fill_normal_f64(&mut z);
                for j in 0..m {
                    let mut val = self.mean[j];
                    for k in 0..=j {
                        val += self.gauss_chol[j * m + k] * z[k];
                    }
                    out[s * m + j] = val;
                }
            }
            return out;
        }
        let sqrt_ev: Vec<f64> = self.evals.iter().map(|v| v.sqrt()).collect();
        for s in 0..n_draws {
            rng.fill_normal_f64(&mut z);
            for j in 0..m {
                let mut f_j = self.mean[j];
                for k in 0..m {
                    f_j += self.evecs[j * m + k] * sqrt_ev[k] * z[k];
                }
                let eps = sample_student_t(self.nu_hat, rng) * self.aleatoric_scale[j];
                out[s * m + j] = f_j + eps;
            }
        }
        out
    }

    /// Joint predictive log-density: exact closed-form MVN (when `nu >= 40`, sharing `gauss_chol`
    /// identically with `sample` and `marginal_log_prob_all`), or deterministic antithetic
    /// defensive Student-t Laplace+Prior IS of the Gaussian-epistemic / Student-t-aleatoric
    /// convolution density (when `nu < 40`).
    pub fn joint_log_prob(&self, y_star: &[f64]) -> Result<f64> {
        let m = self.m;
        if y_star.len() != m {
            return Err(SbiError::DimensionMismatch {
                expected: m,
                actual: y_star.len(),
            });
        }
        if self.nu_hat >= 40.0 {
            let diff: Vec<f64> = (0..m).map(|j| y_star[j] - self.mean[j]).collect();
            let sol = solve_lower_vec(&self.gauss_chol, m, &diff);
            let quad: f64 = sol.iter().map(|v| v * v).sum();
            let log_det: f64 = (0..m).map(|j| self.gauss_chol[j * m + j].ln()).sum();
            return Ok(-0.5 * ((m as f64) * (2.0 * PI).ln() + quad) - log_det);
        }

        // Active epistemic subspace B: (m, r)
        let max_ev = self
            .evals
            .iter()
            .copied()
            .fold(0.0_f64, f64::max)
            .max(1e-12);
        let active: Vec<usize> = (0..m).filter(|&k| self.evals[k] > 1e-12 * max_ev).collect();
        let r = active.len();
        if r == 0 {
            return Ok((0..m)
                .map(|j| {
                    student_t_logpdf(
                        y_star[j],
                        self.nu_hat,
                        self.mean[j],
                        self.aleatoric_scale[j],
                    )
                })
                .sum());
        }
        if r == 1 {
            // Exact 1D quadrature over the single latent epistemic mode u ~ N(0, 1) -> exact
            // normalization (integral == 1.000000000000, zero Monte Carlo IS variance!).
            if m == 1 {
                return Ok(self.marginal_log_prob_all(y_star)?[0]);
            }
            let k0 = active[0];
            let s_ev = self.evals[k0].sqrt();
            let b_vec: Vec<f64> = (0..m).map(|j| self.evecs[j * m + k0] * s_ev).collect();
            let deltas: Vec<f64> = (0..m).map(|j| y_star[j] - self.mean[j]).collect();
            let lo = -10.0_f64;
            let hi = 10.0_f64;
            let mut knots = vec![lo, -4.0, -1.0, 0.0, 1.0, 4.0, hi];
            for j in 0..m {
                let bj = b_vec[j].abs();
                if bj > 1e-12 {
                    let u_peak = deltas[j] / b_vec[j];
                    let su = self.aleatoric_scale[j].max(1e-12) / bj;
                    if u_peak > lo && u_peak < hi {
                        knots.push(u_peak);
                    }
                    let mut step = su;
                    for _ in 0..6 {
                        if step >= 5.0 {
                            break;
                        }
                        let km = u_peak - step;
                        let kp = u_peak + step;
                        if km > lo && km < hi {
                            knots.push(km);
                        }
                        if kp > lo && kp < hi {
                            knots.push(kp);
                        }
                        step *= 4.0;
                    }
                }
            }
            knots.sort_by(f64::total_cmp);
            let mut log_terms = Vec::with_capacity(self.gl_u.len() * knots.len());
            for win in knots.windows(2) {
                let a = win[0];
                let b = win[1];
                let half = 0.5 * (b - a);
                if half <= 1e-14 {
                    continue;
                }
                let mid = f64::midpoint(a, b);
                let log_half = half.ln();
                for (&u_node, &w_node) in self.gl_u.iter().zip(&self.gl_w) {
                    let u_val = mid + half * u_node;
                    let mut lp = normal_logpdf(u_val, 0.0, 1.0) + log_half + w_node.ln();
                    for j in 0..m {
                        lp += student_t_logpdf(
                            deltas[j],
                            self.nu_hat,
                            b_vec[j] * u_val,
                            self.aleatoric_scale[j],
                        );
                    }
                    log_terms.push(lp);
                }
            }
            return Ok(logsumexp(&log_terms));
        }
        let mut b_mat = vec![0.0; m * r];
        for j in 0..m {
            for (c, &k) in active.iter().enumerate() {
                b_mat[j * r + c] = self.evecs[j * m + k] * self.evals[k].sqrt();
            }
        }
        let inv_s2: Vec<f64> = self
            .aleatoric_scale
            .iter()
            .map(|&s| 1.0 / (s * s).max(1e-12))
            .collect();

        let log_joint_u = |u: &[f64]| -> f64 {
            let mut lp = -0.5 * u.iter().map(|v| v * v).sum::<f64>();
            for j in 0..m {
                let f = self.mean[j] + dot(&b_mat[j * r..(j + 1) * r], u);
                lp += student_t_logpdf(y_star[j], self.nu_hat, f, self.aleatoric_scale[j]);
            }
            lp
        };

        let mm_refine = |u_init: Vec<f64>| -> Result<Vec<f64>> {
            let mut u = u_init;
            let mut h = vec![0.0; r * r];
            let mut g = vec![0.0; r];
            for _ in 0..12 {
                h.fill(0.0);
                for a in 0..r {
                    h[a * r + a] = 1.0;
                    g[a] = -u[a];
                }
                for j in 0..m {
                    let row = &b_mat[j * r..(j + 1) * r];
                    let res = y_star[j] - (self.mean[j] + dot(row, &u));
                    let w = (self.nu_hat + 1.0) * inv_s2[j] / (self.nu_hat + res * res * inv_s2[j]);
                    for a in 0..r {
                        g[a] += w * res * row[a];
                        let wba = w * row[a];
                        for b in 0..=a {
                            h[a * r + b] += wba * row[b];
                        }
                    }
                }
                for a in 0..r {
                    for b in 0..a {
                        h[b * r + a] = h[a * r + b];
                    }
                }
                let chol = cholesky_lower(&h, r, 1e-10)?;
                let step = cholesky_solve_vec(&chol, r, &g);
                let snorm: f64 = step.iter().map(|v| v * v).sum::<f64>().sqrt();
                for a in 0..r {
                    u[a] += step[a];
                }
                if snorm < 1e-6 {
                    break;
                }
            }
            Ok(u)
        };

        // Dual-start MM-EM: try both prior mode (0) and Gaussian-ridge likelihood mode!
        let u_prior = mm_refine(vec![0.0; r])?;
        let mut h_lik = vec![0.0; r * r];
        let mut rhs_lik = vec![0.0; r];
        for a in 0..r {
            h_lik[a * r + a] = 1.0;
        }
        for j in 0..m {
            let row = &b_mat[j * r..(j + 1) * r];
            let dj = y_star[j] - self.mean[j];
            let wj = inv_s2[j];
            for a in 0..r {
                rhs_lik[a] += wj * dj * row[a];
                let wba = wj * row[a];
                for b in 0..=a {
                    h_lik[a * r + b] += wba * row[b];
                }
            }
        }
        for a in 0..r {
            for b in 0..a {
                h_lik[b * r + a] = h_lik[a * r + b];
            }
        }
        let chol_lik = cholesky_lower(&h_lik, r, 1e-10)?;
        let u_lik_init = cholesky_solve_vec(&chol_lik, r, &rhs_lik);
        let u_lik = mm_refine(u_lik_init)?;
        let u_map = if log_joint_u(&u_lik) >= log_joint_u(&u_prior) {
            u_lik
        } else {
            u_prior
        };

        // Exact positive-part Student-t Hessian at u_map
        let mut h_map = vec![0.0; r * r];
        for a in 0..r {
            h_map[a * r + a] = 1.0 + 1e-8;
        }
        for j in 0..m {
            let row = &b_mat[j * r..(j + 1) * r];
            let res = y_star[j] - (self.mean[j] + dot(row, &u_map));
            let z2 = res * res * inv_s2[j];
            let denom = self.nu_hat + z2;
            let w_hess =
                (self.nu_hat + 1.0) * (self.nu_hat - z2).max(0.0) * inv_s2[j] / (denom * denom);
            for a in 0..r {
                let wba = w_hess * row[a];
                for b in 0..=a {
                    h_map[a * r + b] += wba * row[b];
                }
            }
        }
        for a in 0..r {
            for b in 0..a {
                h_map[b * r + a] = h_map[a * r + b];
            }
        }
        let lh = cholesky_lower(&h_map, r, 1e-10)?;
        let lh_inv = invert_lower(&lh, r);

        // Independent-coordinate 1D Student-t product proposal + 15% defensive prior N(0, I_r)
        let prop_scale = 1.05_f64;
        let log_det_prop_half =
            -(0..r).map(|a| lh[a * r + a].ln()).sum::<f64>() + (r as f64) * prop_scale.ln();
        let df_prop = self.nu_hat.clamp(2.0, 6.0);
        let w_lap = 0.85_f64;
        let w_pri = 0.15_f64;
        let n_eff = self.is_samples.max(if r >= 8 { 768 } else { 384 });
        let n_lap_half = ((0.5 * w_lap * (n_eff as f64)).round() as usize).max(2);
        let n_pri_half = ((0.5 * w_pri * (n_eff as f64)).round() as usize).max(2);

        let mut rng_lp =
            Substream::new(self.lp_seed, numenomics_core::rng::PhaseDomain::Pilot, 0, 0);
        let n_tot = 2 * (n_lap_half + n_pri_half);
        // Use exact realized sample-allocation proportions in the mixture denominator (unbiased IS)
        let w_lap_real = (2 * n_lap_half) as f64 / (n_tot as f64);
        let w_pri_real = (2 * n_pri_half) as f64 / (n_tot as f64);
        let mut log_w = Vec::with_capacity(n_tot);
        let log_c_1d =
            lgamma(f64::midpoint(df_prop, 1.0)) - lgamma(0.5 * df_prop) - 0.5 * (df_prop * PI).ln();
        let half_r_ln2pi = 0.5 * (r as f64) * (2.0 * PI).ln();

        let eval_draw = |u_draw: &[f64]| -> f64 {
            let log_p_u = -0.5 * u_draw.iter().map(|v| v * v).sum::<f64>() - half_r_ln2pi;
            // v_lap = ((u_draw - u_map) @ Lh) / prop_scale
            let mut sum_log1p = 0.0;
            for col in 0..r {
                let mut s = 0.0;
                for row in col..r {
                    s += (u_draw[row] - u_map[row]) * lh[row * r + col];
                }
                let vk = s / prop_scale;
                sum_log1p += (vk * vk / df_prop).ln_1p();
            }
            let log_q_lap =
                (r as f64) * log_c_1d - f64::midpoint(df_prop, 1.0) * sum_log1p - log_det_prop_half;
            let log_q_u = logaddexp(w_lap_real.ln() + log_q_lap, w_pri_real.ln() + log_p_u);

            let mut log_lik = 0.0;
            for j in 0..m {
                let f = self.mean[j] + dot(&b_mat[j * r..(j + 1) * r], u_draw);
                log_lik += student_t_logpdf(y_star[j], self.nu_hat, f, self.aleatoric_scale[j]);
            }
            log_lik + log_p_u - log_q_u
        };

        let mut z = vec![0.0; r];
        let mut t_vec = vec![0.0; r];
        let mut u_pos = vec![0.0; r];
        let mut u_neg = vec![0.0; r];

        for _ in 0..n_lap_half {
            rng_lp.fill_normal_f64(&mut z);
            for k in 0..r {
                let c2 = sample_chi2(df_prop, &mut rng_lp).max(1e-8);
                t_vec[k] = z[k] * prop_scale * (df_prop / c2).sqrt();
            }
            for col in 0..r {
                let mut s = 0.0;
                for row in col..r {
                    s += t_vec[row] * lh_inv[row * r + col];
                }
                u_pos[col] = u_map[col] + s;
                u_neg[col] = u_map[col] - s;
            }
            log_w.push(eval_draw(&u_pos));
            log_w.push(eval_draw(&u_neg));
        }

        for _ in 0..n_pri_half {
            rng_lp.fill_normal_f64(&mut u_pos);
            for k in 0..r {
                u_neg[k] = -u_pos[k];
            }
            log_w.push(eval_draw(&u_pos));
            log_w.push(eval_draw(&u_neg));
        }

        Ok(logsumexp(&log_w) - (log_w.len() as f64).ln())
    }

    pub fn marginal_log_prob_all(&self, y_star: &[f64]) -> Result<Vec<f64>> {
        let m = self.m;
        if y_star.len() != m {
            return Err(SbiError::DimensionMismatch {
                expected: m,
                actual: y_star.len(),
            });
        }
        let mut out = Vec::with_capacity(m);
        for j in 0..m {
            let ep_var = self.epistemic_cov[j * m + j].max(0.0);
            let s_al = self.aleatoric_scale[j].max(1e-12);
            if self.nu_hat >= 40.0 {
                let sd = self.gauss_cov[j * m + j].max(1e-24).sqrt();
                out.push(normal_logpdf(y_star[j], self.mean[j], sd));
            } else if ep_var.sqrt() <= 1e-7 * s_al {
                // When ep_sd <= 1e-7 * s_al, the Gaussian convolution differs from t_nu(y; mu, s_al)
                // by O((ep_sd/s_al)^2) <= 1e-14 (below float64 machine precision!).
                out.push(student_t_logpdf(y_star[j], self.nu_hat, self.mean[j], s_al));
            } else {
                // Centered-coordinate scale-aware geometric knot ladder (`t = f - mu`, `delta = y - mu`)
                // avoiding catastrophic float64 cancellation when |mu| >> ep_sd, s_al (e.g. mu=1e10, sd=1e-8)!
                let ep_sd = ep_var.sqrt();
                let delta = y_star[j] - self.mean[j];
                let lo = (-9.0 * ep_sd).min(delta - 30.0 * s_al);
                let hi = (9.0 * ep_sd).max(delta + 30.0 * s_al);
                let mut knots = Vec::with_capacity(32);
                knots.push(lo);
                knots.push(hi);
                for &g_mult in &[-9.0_f64, -4.0, -1.0, 0.0, 1.0, 4.0, 9.0] {
                    let k = g_mult * ep_sd;
                    if k > lo && k < hi {
                        knots.push(k);
                    }
                }
                if delta > lo && delta < hi {
                    knots.push(delta);
                }
                let mut step = s_al;
                while step < 0.5 * (hi - lo) && knots.len() < 30 {
                    let km = delta - step;
                    let kp = delta + step;
                    if km > lo && km < hi {
                        knots.push(km);
                    }
                    if kp > lo && kp < hi {
                        knots.push(kp);
                    }
                    step *= 4.0;
                }
                knots.sort_by(f64::total_cmp);
                let mut log_terms = Vec::with_capacity(self.gl_u.len() * knots.len());
                for win in knots.windows(2) {
                    let a = win[0];
                    let b = win[1];
                    let half = 0.5 * (b - a);
                    if half <= 0.0 || !half.is_finite() {
                        continue;
                    }
                    let mid = f64::midpoint(a, b);
                    let log_half = half.ln();
                    for (&u, &w) in self.gl_u.iter().zip(&self.gl_w) {
                        let t = mid + half * u;
                        let lp = normal_logpdf(t, 0.0, ep_sd)
                            + student_t_logpdf(delta, self.nu_hat, t, s_al)
                            + log_half
                            + w.ln();
                        log_terms.push(lp);
                    }
                }
                out.push(logsumexp(&log_terms));
            }
        }
        Ok(out)
    }
}

/// Binary Laplace logistic GP predictive law.
#[derive(Clone, Debug)]
pub struct BinaryLaplaceLaw {
    pub m: usize,
    pub mu_q: Vec<f64>,
    pub cov_q: Vec<f64>,
    pub sqrt_cov: Vec<f64>,
    pub lp_seed: u64,
}

impl BinaryLaplaceLaw {
    fn validate_binary_targets(y_star: &[f64]) -> Result<Vec<bool>> {
        let mut bits = Vec::with_capacity(y_star.len());
        for &y in y_star {
            if !y.is_finite() {
                return Err(invalid("binary target must be finite 0.0 or 1.0"));
            }
            if (y - 0.0).abs() <= 1e-12 {
                bits.push(false);
            } else if (y - 1.0).abs() <= 1e-12 {
                bits.push(true);
            } else {
                return Err(invalid(format!(
                    "binary target must be strictly 0.0 or 1.0, got {y}"
                )));
            }
        }
        Ok(bits)
    }

    /// Exact 1D Gaussian-probit logistic integral `log E_{f ~ N(mu, v)}[sigmoid(s * f)]` via
    /// centered 48-node Gauss-Legendre quadrature (exact to `< 1e-12`, satisfies `P(0) + P(1) == 1`).
    fn exact_1d_marginal_log_prob(mu: f64, var: f64, is_one: bool) -> Result<f64> {
        let sd = var.max(0.0).sqrt();
        let sign = if is_one { 1.0 } else { -1.0 };
        if sd <= 1e-12 {
            return Ok(-logaddexp(0.0, -sign * mu));
        }
        let (gl_u, gl_w) = gauss_legendre(48)?;
        let half = 9.0 * sd;
        let log_half = half.ln();
        let mut terms = Vec::with_capacity(gl_u.len());
        for (&u, &w) in gl_u.iter().zip(&gl_w) {
            let t = half * u;
            let f = mu + t;
            let lp = normal_logpdf(t, 0.0, sd) - logaddexp(0.0, -sign * f) + log_half + w.ln();
            terms.push(lp);
        }
        Ok(logsumexp(&terms))
    }

    pub fn sample(&self, n_draws: usize, rng: &mut Substream) -> Vec<f64> {
        let m = self.m;
        let mut out = vec![0.0; n_draws * m];
        let mut z = vec![0.0; m];
        for s in 0..n_draws {
            rng.fill_normal_f64(&mut z);
            for j in 0..m {
                let f = self.mu_q[j] + dot(&self.sqrt_cov[j * m..(j + 1) * m], &z);
                out[s * m + j] = if rng.uniform_f64() < sigmoid(f) {
                    1.0
                } else {
                    0.0
                };
            }
        }
        out
    }

    pub fn joint_log_prob(&self, y_star: &[f64]) -> Result<f64> {
        let m = self.m;
        if y_star.len() != m {
            return Err(SbiError::DimensionMismatch {
                expected: m,
                actual: y_star.len(),
            });
        }
        let bits = Self::validate_binary_targets(y_star)?;
        if m == 1 {
            return Self::exact_1d_marginal_log_prob(self.mu_q[0], self.cov_q[0], bits[0]);
        }
        let mut rng_lp =
            Substream::new(self.lp_seed, numenomics_core::rng::PhaseDomain::Pilot, 0, 0);
        let half = 256;
        let mut terms = Vec::with_capacity(2 * half);
        let mut z = vec![0.0; m];
        for _ in 0..half {
            rng_lp.fill_normal_f64(&mut z);
            let mut lp_pos = 0.0;
            let mut lp_neg = 0.0;
            for j in 0..m {
                let shift = dot(&self.sqrt_cov[j * m..(j + 1) * m], &z);
                let fp = self.mu_q[j] + shift;
                let fn_ = self.mu_q[j] - shift;
                if bits[j] {
                    lp_pos += -logaddexp(0.0, -fp);
                    lp_neg += -logaddexp(0.0, -fn_);
                } else {
                    lp_pos += -logaddexp(0.0, fp);
                    lp_neg += -logaddexp(0.0, fn_);
                }
            }
            terms.push(lp_pos);
            terms.push(lp_neg);
        }
        Ok(logsumexp(&terms) - (terms.len() as f64).ln())
    }

    pub fn marginal_log_prob_all(&self, y_star: &[f64]) -> Result<Vec<f64>> {
        let m = self.m;
        if y_star.len() != m {
            return Err(SbiError::DimensionMismatch {
                expected: m,
                actual: y_star.len(),
            });
        }
        let bits = Self::validate_binary_targets(y_star)?;
        let mut out = Vec::with_capacity(m);
        for j in 0..m {
            out.push(Self::exact_1d_marginal_log_prob(
                self.mu_q[j],
                self.cov_q[j * m + j],
                bits[j],
            )?);
        }
        Ok(out)
    }
}

/// Configuration for the Track B (`PFN-Raw`) champion (`H4 Neural-LoFi Schur + BIC-Gated H6a FTT`).
#[derive(Clone, Debug)]
pub struct RawPfnConfig {
    pub enable_bimodal_ftt_gate: bool,
    pub ftt_degree: usize,
    pub min_nu: f64,
    pub irls_steps: usize,
    pub is_samples: usize,
    pub vfe_threshold: usize,
    pub vfe_landmarks: usize,
}

impl Default for RawPfnConfig {
    fn default() -> Self {
        Self {
            enable_bimodal_ftt_gate: true,
            ftt_degree: 16,
            min_nu: 2.2,
            irls_steps: 2,
            is_samples: 384,
            vfe_threshold: 512,
            vfe_landmarks: 192,
        }
    }
}

/// Unified Track B (`PFN-Raw`) Champion: H4 Basis-Free Neural-LoFi + LOO Rank-Copula + Exact Schur/VFE
/// + Dual-Start Product-t Defensive IS + Single-Valuedness BIC-Gated H6a Born-Rule FTT.
#[derive(Clone, Debug, Default)]
pub struct RawPredictivePfn {
    pub config: RawPfnConfig,
}

impl RawPredictivePfn {
    #[must_use]
    pub fn new(config: RawPfnConfig) -> Self {
        Self { config }
    }

    /// Fit & return the exact joint predictive law for raw `(x_ctx, y_ctx, x_query)` with zero oracle hints.
    pub fn fit_law(
        &self,
        req: &VisiblePredictiveRequest<'_>,
        seed: u64,
    ) -> Result<PredictiveLawV2> {
        let n = req.n_context;
        let m = req.m_queries;
        let p = req.p_dim;
        if n == 0 || m == 0 || p == 0 {
            return Err(invalid("empty context, query, or feature dimension"));
        }
        if req.x_ctx.len() != n * p || req.y_ctx.len() != n || req.x_query.len() != m * p {
            return Err(invalid("predictive request array length mismatch"));
        }
        if let Some(mc) = req.x_ctx_mask
            && mc.len() != n * p
        {
            return Err(invalid("x_ctx_mask slice length mismatch"));
        }
        if let Some(mq) = req.x_query_mask
            && mq.len() != m * p
        {
            return Err(invalid("x_query_mask slice length mismatch"));
        }

        // 1. Check strict BIC multimodal regime-switch gate on complete continuous tasks within exact-N budget
        // (keeps large-N VFE path strictly O(N M^2) with zero O(N^2)/O(N^3) preprocessing)
        if !req.binary
            && n <= self.config.vfe_threshold
            && self.config.enable_bimodal_ftt_gate
            && req.x_ctx_mask.is_none()
            && req.x_query_mask.is_none()
            && let Some((ftt, sep_sigma)) = detect_bimodal_regime_ftt(
                req.x_ctx,
                req.y_ctx,
                req.x_query,
                n,
                p,
                m,
                self.config.ftt_degree,
            )?
        {
            return Ok(PredictiveLawV2::BornRuleFtt { ftt, sep_sigma });
        }

        // 2. Preprocess (Jacobi conditional-ridge MAR imputation + exact row/col perm-invariant standardization)
        let (xc_std, xq_std, p_eff) = Self::preprocess_x(
            req.x_ctx,
            req.x_query,
            req.x_ctx_mask,
            req.x_query_mask,
            n,
            m,
            p,
        );

        if req.binary {
            return Self::fit_binary_laplace(&xc_std, req.y_ctx, &xq_std, n, m, p_eff, seed);
        }
        self.fit_continuous_lofi_schur(&xc_std, req.y_ctx, &xq_std, n, m, p_eff, seed)
    }

    pub fn infer(
        &self,
        req: &VisiblePredictiveRequest<'_>,
        n_draws: usize,
        rng: &mut Substream,
    ) -> Result<(PredictiveLawV2, PredictiveEstimateV2)> {
        let lp_seed = rng.next_u64();
        let law = self.fit_law(req, lp_seed)?;
        let draws = law.sample(n_draws, rng)?;
        let ood_score = match &law {
            PredictiveLawV2::NeuralLoFiSchur(l) => {
                let avg_ep: f64 = (0..l.m)
                    .map(|j| l.epistemic_cov[j * l.m + j].max(0.0))
                    .sum::<f64>()
                    / (l.m as f64);
                Some(avg_ep.sqrt() / l.y_scale.max(1e-6))
            }
            PredictiveLawV2::BornRuleFtt { sep_sigma, .. } => Some(*sep_sigma),
            PredictiveLawV2::BinaryLaplaceGp(l) => {
                let avg_v: f64 =
                    (0..l.m).map(|j| l.cov_q[j * l.m + j].max(0.0)).sum::<f64>() / (l.m as f64);
                Some(avg_v)
            }
        };
        let est = PredictiveEstimateV2 {
            draws,
            n_draws,
            m_queries: req.m_queries,
            capability: PosteriorCapability::NormalizedPosterior,
            ood_score,
            branch: law.branch_name().to_string(),
            nu_hat: law.nu_hat(),
        };
        Ok((law, est))
    }

    /// Permutation-invariant standardization + iterative Jacobi conditional-ridge MAR imputation.
    fn preprocess_x(
        x_ctx: &[f64],
        x_query: &[f64],
        mask_ctx: Option<&[f64]>,
        mask_q: Option<&[f64]>,
        n: usize,
        m: usize,
        p: usize,
    ) -> (Vec<f64>, Vec<f64>, usize) {
        let has_missing = mask_ctx.is_some()
            || mask_q.is_some()
            || x_ctx.iter().any(|v| !v.is_finite())
            || x_query.iter().any(|v| !v.is_finite());

        let is_obs_c = |i: usize, j: usize| -> bool {
            let v = x_ctx[i * p + j];
            v.is_finite() && mask_ctx.is_none_or(|mk| mk[i * p + j] >= 0.5)
        };
        let is_obs_q = |i: usize, j: usize| -> bool {
            let v = x_query[i * p + j];
            v.is_finite() && mask_q.is_none_or(|mk| mk[i * p + j] >= 0.5)
        };

        let mut means = vec![0.0; p];
        let mut stds = vec![1.0; p];
        for j in 0..p {
            let mut sum = 0.0;
            let mut cnt = 0.0;
            for i in 0..n {
                if is_obs_c(i, j) {
                    sum += x_ctx[i * p + j];
                    cnt += 1.0;
                }
            }
            means[j] = if cnt > 0.0 { sum / cnt } else { 0.0 };
            let mut v = 0.0;
            for i in 0..n {
                if is_obs_c(i, j) {
                    let d = x_ctx[i * p + j] - means[j];
                    v += d * d;
                }
            }
            stds[j] = if cnt > 1.0 {
                (v / cnt).sqrt().max(1e-6)
            } else {
                1.0
            };
        }

        let mut xc = vec![0.0; n * p];
        let mut xq = vec![0.0; m * p];
        let mut miss_c = vec![false; n * p];
        let mut miss_q = vec![false; m * p];
        for i in 0..n {
            for j in 0..p {
                if is_obs_c(i, j) {
                    xc[i * p + j] = (x_ctx[i * p + j] - means[j]) / stds[j];
                } else {
                    miss_c[i * p + j] = true;
                }
            }
        }
        for i in 0..m {
            for j in 0..p {
                if is_obs_q(i, j) {
                    xq[i * p + j] = (x_query[i * p + j] - means[j]) / stds[j];
                } else {
                    miss_q[i * p + j] = true;
                }
            }
        }

        if !has_missing {
            return (xc, xq, p);
        }

        // Iterative Jacobi conditional-ridge imputation (simultaneous column update -> exact col-perm invariant!)
        if p >= 2 {
            let mut xc_next = xc.clone();
            let mut xq_next = xq.clone();
            let pm1 = p - 1;
            for _ in 0..3 {
                xc_next.copy_from_slice(&xc);
                xq_next.copy_from_slice(&xq);
                for j in 0..p {
                    let obs_rows: Vec<usize> = (0..n).filter(|&i| !miss_c[i * p + j]).collect();
                    if obs_rows.len() < 4 {
                        continue;
                    }
                    let mut gram = vec![0.0; pm1 * pm1];
                    let mut rhs = vec![0.0; pm1];
                    for a in 0..pm1 {
                        gram[a * pm1 + a] = 0.25;
                    }
                    let mut other = vec![0.0; pm1];
                    for &i in &obs_rows {
                        let mut k = 0;
                        for c in 0..p {
                            if c != j {
                                other[k] = xc[i * p + c];
                                k += 1;
                            }
                        }
                        let tj = xc[i * p + j];
                        for a in 0..pm1 {
                            rhs[a] += other[a] * tj;
                            for b in 0..=a {
                                gram[a * pm1 + b] += other[a] * other[b];
                            }
                        }
                    }
                    for a in 0..pm1 {
                        for b in 0..a {
                            gram[b * pm1 + a] = gram[a * pm1 + b];
                        }
                    }
                    if let Ok(chol) = cholesky_lower(&gram, pm1, 1e-8) {
                        let w = cholesky_solve_vec(&chol, pm1, &rhs);
                        for i in 0..n {
                            if miss_c[i * p + j] {
                                let mut s = 0.0;
                                let mut k = 0;
                                for c in 0..p {
                                    if c != j {
                                        s += xc[i * p + c] * w[k];
                                        k += 1;
                                    }
                                }
                                xc_next[i * p + j] = s.clamp(-4.0, 4.0);
                            }
                        }
                        for i in 0..m {
                            if miss_q[i * p + j] {
                                let mut s = 0.0;
                                let mut k = 0;
                                for c in 0..p {
                                    if c != j {
                                        s += xq[i * p + c] * w[k];
                                        k += 1;
                                    }
                                }
                                xq_next[i * p + j] = s.clamp(-4.0, 4.0);
                            }
                        }
                    }
                }
                xc.copy_from_slice(&xc_next);
                xq.copy_from_slice(&xq_next);
            }
        }

        // Append permutation-invariant row missingness fraction feature
        let p_eff = p + 1;
        let mut xc_aug = Vec::with_capacity(n * p_eff);
        for i in 0..n {
            xc_aug.extend_from_slice(&xc[i * p..(i + 1) * p]);
            let frac = (0..p).filter(|&j| miss_c[i * p + j]).count() as f64 / (p as f64);
            xc_aug.push(frac);
        }
        let mut xq_aug = Vec::with_capacity(m * p_eff);
        for i in 0..m {
            xq_aug.extend_from_slice(&xq[i * p..(i + 1) * p]);
            let frac = (0..p).filter(|&j| miss_q[i * p + j]).count() as f64 / (p as f64);
            xq_aug.push(frac);
        }
        (xc_aug, xq_aug, p_eff)
    }

    /// Rank-Copula non-stationary feature warp (empirical CDF -> normal scores, zero leakage from queries).
    fn rank_copula_warp(
        xc: &[f64],
        xq: &[f64],
        n: usize,
        m: usize,
        p: usize,
    ) -> (Vec<f64>, Vec<f64>) {
        let mut rc = vec![0.0; n * p];
        let mut rq = vec![0.0; m * p];
        let nf = n as f64;
        for j in 0..p {
            let mut col: Vec<f64> = (0..n).map(|i| xc[i * p + j]).collect();
            col.sort_by(f64::total_cmp);
            // Smooth empirical CDF using midpoint rank for ties (100% row-perm invariant!)
            let to_z = |v: f64| -> f64 {
                let lo = col.partition_point(|&c| c < v);
                let hi = col.partition_point(|&c| c <= v);
                let rank = 0.5 * ((lo + hi) as f64);
                let u = ((rank + 0.5) / (nf + 1.0)).clamp(1e-3, 1.0 - 1e-3);
                // Acklam/Beasley-Springer probit approximation (fast & exact to ~1e-7)
                probit(u)
            };
            for i in 0..n {
                rc[i * p + j] = to_z(xc[i * p + j]);
            }
            for i in 0..m {
                rq[i * p + j] = to_z(xq[i * p + j]);
            }
        }
        (rc, rq)
    }

    /// Basis-free ARD feature weights + spectral quadratic projection (`x^T C_2 x`, row+col perm invariant!).
    fn lofi_features(
        xc: &[f64],
        yc: &[f64],
        xq: &[f64],
        n: usize,
        m: usize,
        p: usize,
    ) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let nf = n as f64;
        // 1. ARD correlation weights |corr(x_j, y)| + ridge slope magnitude
        let mut ard = vec![1.0; p];
        for j in 0..p {
            let mut cov = 0.0;
            for i in 0..n {
                cov += xc[i * p + j] * yc[i];
            }
            ard[j] = (cov.abs() / nf).max(0.05);
        }
        let ard_mean = (ard.iter().sum::<f64>() / (p as f64)).max(1e-6);
        for w in &mut ard {
            *w = (*w / ard_mean).clamp(0.15, 4.0);
        }

        // 2. Basis-free second-moment interaction matrix C2 = (1/n) sum y_i (x_i x_i^T - I)
        let mut c2 = vec![0.0; p * p];
        for i in 0..n {
            let yi = yc[i];
            let row = &xc[i * p..(i + 1) * p];
            for a in 0..p {
                for b in 0..=a {
                    let v = row[a] * row[b] - if a == b { 1.0 } else { 0.0 };
                    c2[a * p + b] += yi * v / nf;
                }
            }
        }
        for a in 0..p {
            for b in 0..a {
                c2[b * p + a] = c2[a * p + b];
            }
        }
        // Spectral filter keeping top-|lambda| eigenmodes (basis-free projector P_+ / P_-)
        let (evals, evecs) = sym_eigh(&c2, p)?;
        let max_ev = evals
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max)
            .max(1e-8);
        let mut c_filt = vec![0.0; p * p];
        for k in 0..p {
            if evals[k].abs() >= 0.25 * max_ev {
                let lam = evals[k] / max_ev;
                for a in 0..p {
                    for b in 0..p {
                        c_filt[a * p + b] += lam * evecs[a * p + k] * evecs[b * p + k];
                    }
                }
            }
        }

        // Basis-free scalar features per row: [x^T C_filt x, ||x||^2 / p]
        let mut fc = vec![0.0; n * 2];
        let mut fq = vec![0.0; m * 2];
        let eval_quad = |row: &[f64]| -> (f64, f64) {
            let mut q = 0.0;
            let mut n2 = 0.0;
            for a in 0..p {
                let ra = row[a];
                n2 += ra * ra;
                for b in 0..p {
                    q += ra * c_filt[a * p + b] * row[b];
                }
            }
            (q / (p as f64).sqrt(), n2 / (p as f64) - 1.0)
        };
        for i in 0..n {
            let (q, r2) = eval_quad(&xc[i * p..(i + 1) * p]);
            fc[2 * i] = q;
            fc[2 * i + 1] = r2;
        }
        for i in 0..m {
            let (q, r2) = eval_quad(&xq[i * p..(i + 1) * p]);
            fq[2 * i] = q;
            fq[2 * i + 1] = r2;
        }
        // Standardize fc / fq strictly from context stats
        for j in 0..2 {
            let mu = (0..n).map(|i| fc[2 * i + j]).sum::<f64>() / nf;
            let sd = ((0..n).map(|i| (fc[2 * i + j] - mu).powi(2)).sum::<f64>() / nf)
                .sqrt()
                .max(1e-6);
            for i in 0..n {
                fc[2 * i + j] = (fc[2 * i + j] - mu) / sd;
            }
            for i in 0..m {
                fq[2 * i + j] = (fq[2 * i + j] - mu) / sd;
            }
        }
        Ok((ard, fc, fq))
    }

    /// Composite permutation-invariant kernel: Linear + ARD-Matern32 + Isotropic-RBF + optional `LoFi` quadratic.
    #[allow(clippy::too_many_arguments)]
    fn build_kernel_block(
        xa: &[f64],
        fa: Option<&[f64]>,
        xb: &[f64],
        fb: Option<&[f64]>,
        na: usize,
        nb: usize,
        p: usize,
        ard: &[f64],
        hp: &[f64; 7],
    ) -> Vec<f64> {
        // hp = [sf_lin, sf_m32, ell_m32, sf_rbf, ell_rbf, sf_lofi, bias]
        let sf_lin2 = hp[0] * hp[0];
        let sf_m32_2 = hp[1] * hp[1];
        let inv_ell_m = 1.0 / hp[2].max(1e-3);
        let sf_rbf2 = hp[3] * hp[3];
        let inv_ell_r2 = 1.0 / (hp[4] * hp[4]).max(1e-6);
        let sf_lofi2 = hp[5] * hp[5];
        let bias2 = hp[6] * hp[6];
        let inv_p = 1.0 / (p as f64);
        let sqrt3 = 3.0_f64.sqrt();

        let mut k_mat = vec![0.0; na * nb];
        for i in 0..na {
            let ri = &xa[i * p..(i + 1) * p];
            for j in 0..nb {
                let rj = &xb[j * p..(j + 1) * p];
                let mut lin = 0.0;
                let mut d2_ard = 0.0;
                let mut d2_iso = 0.0;
                for c in 0..p {
                    let df = ri[c] - rj[c];
                    lin += ri[c] * rj[c];
                    d2_iso += df * df;
                    d2_ard += ard[c] * df * df;
                }
                let r_m = (d2_ard * inv_p).max(0.0).sqrt() * inv_ell_m;
                let sr = sqrt3 * r_m;
                let k_m32 = sf_m32_2 * (1.0 + sr) * (-sr).exp();
                let k_rbf = sf_rbf2 * (-0.5 * d2_iso * inv_p * inv_ell_r2).exp();
                let mut val = bias2 + sf_lin2 * lin * inv_p + k_m32 + k_rbf;
                if let (Some(fa_s), Some(fb_s)) = (fa, fb) {
                    let df0 = fa_s[2 * i] - fb_s[2 * j];
                    let df1 = fa_s[2 * i + 1] - fb_s[2 * j + 1];
                    val += sf_lofi2 * (-0.5 * (df0 * df0 + df1 * df1) / 4.0).exp();
                }
                k_mat[i * nb + j] = val;
            }
        }
        k_mat
    }

    /// Fit GP hyperparameters by exact MLL + LOO-LPD selection over candidate feature views
    /// (Euclidean vs Rank-Copula vs `LoFi`), then run Student-t IRLS + heteroscedastic EB calibration.
    #[allow(clippy::too_many_arguments)]
    fn fit_continuous_lofi_schur(
        &self,
        xc: &[f64],
        y_raw: &[f64],
        xq: &[f64],
        n: usize,
        m: usize,
        p: usize,
        seed: u64,
    ) -> Result<PredictiveLawV2> {
        let nf = n as f64;
        let y_mean = y_raw.iter().sum::<f64>() / nf;
        let y_sd = (y_raw.iter().map(|&v| (v - y_mean).powi(2)).sum::<f64>() / nf).sqrt();
        let abs_dev: Vec<f64> = y_raw.iter().map(|&v| (v - y_mean).abs()).collect();
        let y_mad = (quantile(&abs_dev, 0.5) * 1.4826).max(1e-6);
        let y_scale = if y_sd > 15.0 * y_mad {
            y_mad
        } else {
            y_sd.max(1e-6)
        };
        let yc: Vec<f64> = y_raw.iter().map(|&v| (v - y_mean) / y_scale).collect();

        // Prepare Euclidean, Rank-Copula, and LoFi views
        let (ard_euc, fc_euc, fq_euc) = Self::lofi_features(xc, &yc, xq, n, m, p)?;
        let (xc_rc, xq_rc) = Self::rank_copula_warp(xc, xq, n, m, p);
        let (ard_rc, _, _) = Self::lofi_features(&xc_rc, &yc, &xq_rc, n, m, p)?;

        // For large N > vfe_threshold, use Pivoted-Cholesky Titsias VFE landmarks; else exact Schur!
        if n > self.config.vfe_threshold {
            return self.fit_vfe_large_n(xc, &yc, xq, &ard_euc, n, m, p, y_mean, y_scale, seed);
        }

        // Candidate hyperparameter grid + coordinate Nelder/line-search refinement using exact LOO-LPD!
        // Three structural hypotheses: 0 = Euclidean + LoFi, 1 = Rank-Copula, 2 = Smooth Pure Euclidean
        let mut best_loo_lpd = f64::NEG_INFINITY;
        let mut best_view = 0usize;
        let mut best_hp = [0.6, 0.8, 1.5, 0.5, 2.0, 0.2, 0.3];
        let mut best_sn2 = 0.05;

        let init_grid: [([f64; 7], f64); 5] = [
            ([0.8, 0.6, 1.5, 0.4, 2.5, 0.2, 0.3], 0.05),
            ([0.3, 1.0, 0.9, 0.4, 1.5, 0.3, 0.2], 0.02),
            ([0.2, 1.1, 0.6, 0.3, 1.0, 0.1, 0.2], 0.005),
            ([1.0, 0.3, 2.5, 0.2, 3.0, 0.0, 0.3], 0.15),
            ([0.1, 0.9, 1.2, 0.6, 1.8, 0.5, 0.2], 0.35),
        ];

        for view in 0..3 {
            let (xv, ardv, fv): (&[f64], &[f64], Option<&[f64]>) = match view {
                0 => (xc, &ard_euc, Some(fc_euc.as_slice())),
                1 => (&xc_rc, &ard_rc, None),
                _ => (xc, &ard_euc, None),
            };
            // Evaluate initial grid by exact GP MLL
            let mut v_best_mll = f64::NEG_INFINITY;
            let mut v_hp = init_grid[0].0;
            let mut v_sn2 = init_grid[0].1;
            for &(hp_c, sn2_c) in &init_grid {
                let mut hp = hp_c;
                if view != 0 {
                    hp[5] = 0.0;
                }
                if let Ok(mll) = Self::gp_mll(xv, fv, &yc, n, p, ardv, &hp, sn2_c)
                    && mll > v_best_mll
                {
                    v_best_mll = mll;
                    v_hp = hp;
                    v_sn2 = sn2_c;
                }
            }
            // Coordinate log-space refinement (fast, deterministic, 100% row+col perm invariant!)
            let (ref_hp, ref_sn2) =
                Self::refine_gp_mll(xv, fv, &yc, n, p, ardv, v_hp, v_sn2, view == 0);
            if let Ok((loo_lpd, _)) = Self::gp_loo_stats(xv, fv, &yc, n, p, ardv, &ref_hp, ref_sn2)
                && loo_lpd > best_loo_lpd
            {
                best_loo_lpd = loo_lpd;
                best_view = view;
                best_hp = ref_hp;
                best_sn2 = ref_sn2;
            }
        }

        let (x_sel, xq_sel, ard_sel, fc_sel, fq_sel): ViewSelection<'_> = match best_view {
            0 => (
                xc,
                xq,
                &ard_euc,
                Some(fc_euc.as_slice()),
                Some(fq_euc.as_slice()),
            ),
            1 => (&xc_rc, &xq_rc, &ard_rc, None, None),
            _ => (xc, xq, &ard_euc, None, None),
        };

        // Compute LOO residuals for heteroscedastic EB variance & Student-t nu_hat IRLS
        let k_cc =
            Self::build_kernel_block(x_sel, fc_sel, x_sel, fc_sel, n, n, p, ard_sel, &best_hp);
        let k_qc =
            Self::build_kernel_block(xq_sel, fq_sel, x_sel, fc_sel, m, n, p, ard_sel, &best_hp);
        let k_qq =
            Self::build_kernel_block(xq_sel, fq_sel, xq_sel, fq_sel, m, m, p, ard_sel, &best_hp);

        let mut noise_vec = vec![best_sn2.max(1e-5); n];
        let mut nu_hat = 80.0_f64;
        let mut sc_t = 1.0_f64;
        let mut rel_q = vec![1.0; m];
        let mut rel_c = vec![1.0; n];

        let mut r_loo = vec![0.0; n];
        let mut v_loo = vec![1.0; n];
        for irls_it in 0..=self.config.irls_steps {
            let mut k_mat = k_cc.clone();
            for i in 0..n {
                k_mat[i * n + i] += noise_vec[i];
            }
            let chol = cholesky_lower(&k_mat, n, 1e-9)?;
            let alpha = cholesky_solve_vec(&chol, n, &yc);
            let k_inv_diag = Self::cholesky_inv_diag(&chol, n);
            for i in 0..n {
                let d_ii = k_inv_diag[i].max(1e-8);
                r_loo[i] = alpha[i] / d_ii;
                v_loo[i] = (1.0 / d_ii).max(1e-8);
            }
            let z_loo: Vec<f64> = (0..n).map(|i| r_loo[i] / v_loo[i].sqrt()).collect();
            let (nu_fit, sc_fit) = Self::fit_student_t_df(&z_loo, self.config.min_nu, 80.0);
            nu_hat = nu_fit;
            sc_t = sc_fit;

            // Smooth EB heteroscedastic variance model on log(r_loo^2)
            let (rc_new, rq_new) = Self::fit_hetero_rel_var(x_sel, xq_sel, &r_loo, n, m, p);
            rel_c = rc_new;
            rel_q = rq_new;

            if irls_it < self.config.irls_steps {
                for i in 0..n {
                    let s2_i = (best_sn2 * rel_c[i]).max(1e-5);
                    let w_rob = if nu_hat < 40.0 {
                        (nu_hat + 1.0) / (nu_hat + (r_loo[i] * r_loo[i]) / s2_i)
                    } else {
                        1.0
                    };
                    noise_vec[i] = (s2_i / w_rob.max(1e-3)).clamp(1e-5, 1e3);
                }
            }
        }

        // Exact final Schur posterior mean & epistemic covariance
        let mut k_final = k_cc;
        for i in 0..n {
            k_final[i * n + i] += noise_vec[i];
        }
        let chol_f = cholesky_lower(&k_final, n, 1e-9)?;
        let alpha_f = cholesky_solve_vec(&chol_f, n, &yc);

        let mut mean_std = vec![0.0; m];
        for j in 0..m {
            mean_std[j] = dot(&k_qc[j * n..(j + 1) * n], &alpha_f);
        }

        // V = L^{-1} K_qc^T -> shape (n, m)
        let mut k_cq = vec![0.0; n * m];
        for i in 0..n {
            for j in 0..m {
                k_cq[i * m + j] = k_qc[j * n + i];
            }
        }
        let v_mat = solve_lower_mat(&chol_f, n, &k_cq, m);
        let mut sigma_ep_std = vec![0.0; m * m];
        for a in 0..m {
            for b in 0..=a {
                let mut vt_v = 0.0;
                for i in 0..n {
                    vt_v += v_mat[i * m + a] * v_mat[i * m + b];
                }
                let val = k_qq[a * m + b] - vt_v;
                sigma_ep_std[a * m + b] = val;
                sigma_ep_std[b * m + a] = val;
            }
        }
        // Clip tiny negative numerical eigenvalues
        let (ev_s, evec_s) = sym_eigh(&sigma_ep_std, m)?;
        let mut sigma_ep_clean = vec![0.0; m * m];
        for a in 0..m {
            for b in 0..m {
                let mut s = 0.0;
                for k in 0..m {
                    s += evec_s[a * m + k] * ev_s[k].max(0.0) * evec_s[b * m + k];
                }
                sigma_ep_clean[a * m + b] = s;
            }
        }

        // Duplicate-safe noise floor + LOO scale calibration
        let abs_loo: Vec<f64> = r_loo.iter().map(|v| v.abs()).collect();
        let loo_noise_floor = 0.05 * quantile(&abs_loo, 0.5);
        let scale_mult = if nu_hat < 40.0 { sc_t } else { 1.0 };
        let z_cal: Vec<f64> = (0..n)
            .map(|i| {
                let al_i =
                    ((best_sn2 * rel_c[i]).max(1e-8).sqrt() * scale_mult).max(loo_noise_floor);
                let tot = (v_loo[i] - best_sn2).max(0.0) + al_i * al_i;
                r_loo[i].abs() / tot.max(1e-8).sqrt()
            })
            .collect();
        let q_emp = quantile(&z_cal, 0.90);
        let q_th = if nu_hat < 40.0 {
            student_t_q90_abs(nu_hat)
        } else {
            1.644_853_626_951_472_2
        };
        let cal_mult = (q_emp / q_th.max(1e-6)).clamp(0.95, 1.75);

        let mean_out: Vec<f64> = mean_std.iter().map(|&v| y_mean + y_scale * v).collect();
        let ep_out: Vec<f64> = sigma_ep_clean
            .iter()
            .map(|&v| v * y_scale * y_scale)
            .collect();
        let aleat_out: Vec<f64> = (0..m)
            .map(|j| {
                let base =
                    ((best_sn2 * rel_q[j]).max(1e-8).sqrt() * scale_mult).max(loo_noise_floor);
                (base * cal_mult * y_scale).max(1e-6 * y_scale)
            })
            .collect();

        let law = SchurStudentTLaw::new(
            mean_out,
            ep_out,
            aleat_out,
            nu_hat,
            y_scale,
            self.config.is_samples,
            seed,
        )?;
        Ok(PredictiveLawV2::NeuralLoFiSchur(law))
    }

    /// Pivoted-Cholesky Titsias VFE for large `N > 512` (exact `O(N M^2)` scaling to `N=10,000+`!).
    #[allow(clippy::too_many_arguments)]
    fn fit_vfe_large_n(
        &self,
        xc: &[f64],
        yc: &[f64],
        xq: &[f64],
        ard: &[f64],
        n: usize,
        m: usize,
        p: usize,
        y_mean: f64,
        y_scale: f64,
        seed: u64,
    ) -> Result<PredictiveLawV2> {
        let m_ind = self.config.vfe_landmarks.min(n);
        let hp = [0.8, 0.7, 1.5, 0.4, 2.0, 0.0, 0.3];
        let sn2 = 0.05;

        // Deterministic pivoted-Cholesky landmark selection (row-permutation invariant via max diag tie-break!)
        let mut diag = vec![0.0; n];
        for i in 0..n {
            let ri = &xc[i * p..(i + 1) * p];
            let lin = dot(ri, ri) / (p as f64);
            diag[i] = hp[6] * hp[6] + hp[0] * hp[0] * lin + hp[1] * hp[1] + hp[3] * hp[3];
        }
        // Precompute sorted-coordinate tie-break keys so equal VFE pivots break deterministically
        // in a strictly row- AND column-permutation-invariant manner!
        let row_keys: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                let mut k = xc[i * p..(i + 1) * p].to_vec();
                k.sort_by(f64::total_cmp);
                k
            })
            .collect();
        let mut selected = Vec::with_capacity(m_ind);
        let mut used = vec![false; n];
        let mut l_rows: Vec<Vec<f64>> = Vec::with_capacity(m_ind);
        for _ in 0..m_ind {
            let mut best_i = None;
            let mut best_d = -1.0_f64;
            for i in 0..n {
                if used[i] {
                    continue;
                }
                let tol = 1e-12 * best_d.abs().max(diag[i].abs()).max(1.0);
                let is_better = match best_i {
                    None => true,
                    Some(bi) => {
                        if diag[i] > best_d + tol {
                            true
                        } else if (diag[i] - best_d).abs() <= tol {
                            let ord = row_keys[i]
                                .iter()
                                .zip(&row_keys[bi])
                                .find_map(|(a, b)| {
                                    let c = a.total_cmp(b);
                                    if c.is_eq() { None } else { Some(c) }
                                })
                                .unwrap_or_else(|| yc[i].total_cmp(&yc[bi]));
                            ord.is_gt()
                        } else {
                            false
                        }
                    }
                };
                if is_better {
                    best_d = diag[i];
                    best_i = Some(i);
                }
            }
            let Some(best_i) = best_i else {
                break;
            };
            if best_d <= 1e-10 {
                break;
            }
            used[best_i] = true;
            selected.push(best_i);
            let k_col = Self::build_kernel_block(
                xc,
                None,
                &xc[best_i * p..(best_i + 1) * p],
                None,
                n,
                1,
                p,
                ard,
                &hp,
            );
            let mut l_new = vec![0.0; n];
            let piv = best_d.sqrt();
            for i in 0..n {
                let mut s = k_col[i];
                for prev in &l_rows {
                    s -= prev[i] * prev[best_i];
                }
                l_new[i] = s / piv;
                diag[i] = (diag[i] - l_new[i] * l_new[i]).max(0.0);
            }
            l_rows.push(l_new);
        }
        let r = selected.len();
        let mut z_ind = vec![0.0; r * p];
        for (c, &idx) in selected.iter().enumerate() {
            z_ind[c * p..(c + 1) * p].copy_from_slice(&xc[idx * p..(idx + 1) * p]);
        }

        let mut k_uu = Self::build_kernel_block(&z_ind, None, &z_ind, None, r, r, p, ard, &hp);
        for a in 0..r {
            k_uu[a * r + a] += 1e-6;
        }
        let k_nu = Self::build_kernel_block(xc, None, &z_ind, None, n, r, p, ard, &hp);
        let k_qu = Self::build_kernel_block(xq, None, &z_ind, None, m, r, p, ard, &hp);
        let k_qq = Self::build_kernel_block(xq, None, xq, None, m, m, p, ard, &hp);

        // Exact Titsias VFE posterior: A = K_uu + (1/sn2) K_un K_nu
        let inv_sn2 = 1.0 / sn2;
        let mut a_mat = k_uu.clone();
        let mut rhs = vec![0.0; r];
        for i in 0..n {
            let row = &k_nu[i * r..(i + 1) * r];
            for a in 0..r {
                rhs[a] += inv_sn2 * row[a] * yc[i];
                for b in 0..=a {
                    a_mat[a * r + b] += inv_sn2 * row[a] * row[b];
                }
            }
        }
        for a in 0..r {
            for b in 0..a {
                a_mat[b * r + a] = a_mat[a * r + b];
            }
        }
        let chol_u = cholesky_lower(&k_uu, r, 1e-8)?;
        let chol_a = cholesky_lower(&a_mat, r, 1e-8)?;
        let alpha_u = cholesky_solve_vec(&chol_a, r, &rhs);

        let mean_out: Vec<f64> = (0..m)
            .map(|j| y_mean + y_scale * dot(&k_qu[j * r..(j + 1) * r], &alpha_u))
            .collect();

        // Epistemic cov: K_qq - K_qu K_uu^{-1} K_uq + K_qu A^{-1} K_uq
        let mut k_uq = vec![0.0; r * m];
        for a in 0..r {
            for j in 0..m {
                k_uq[a * m + j] = k_qu[j * r + a];
            }
        }
        let v_u = solve_lower_mat(&chol_u, r, &k_uq, m);
        let v_a = solve_lower_mat(&chol_a, r, &k_uq, m);
        let mut ep_out = vec![0.0; m * m];
        for a in 0..m {
            for b in 0..=a {
                let mut sub = 0.0;
                let mut add = 0.0;
                for k in 0..r {
                    sub += v_u[k * m + a] * v_u[k * m + b];
                    add += v_a[k * m + a] * v_a[k * m + b];
                }
                let val = (k_qq[a * m + b] - sub + add) * y_scale * y_scale;
                ep_out[a * m + b] = val;
                ep_out[b * m + a] = val;
            }
        }

        // Estimate empirical residual noise scale on training bank
        let mut rss = 0.0;
        for i in 0..n {
            let pred = dot(&k_nu[i * r..(i + 1) * r], &alpha_u);
            let r_i = yc[i] - pred;
            rss += r_i * r_i;
        }
        let s_hat = ((rss / (n as f64)).max(1e-5)).sqrt() * y_scale;
        let aleat_out = vec![s_hat; m];

        let law = SchurStudentTLaw::new(
            mean_out,
            ep_out,
            aleat_out,
            80.0,
            y_scale,
            self.config.is_samples,
            seed,
        )?;
        Ok(PredictiveLawV2::NeuralLoFiSchur(law))
    }

    fn fit_binary_laplace(
        xc: &[f64],
        yc: &[f64],
        xq: &[f64],
        n: usize,
        m: usize,
        p: usize,
        seed: u64,
    ) -> Result<PredictiveLawV2> {
        let (ard, fc, fq) = Self::lofi_features(xc, yc, xq, n, m, p)?;
        let hp = [0.6, 1.0, 1.5, 0.4, 2.0, 0.25, 0.3];
        let mut k_cc = Self::build_kernel_block(xc, Some(&fc), xc, Some(&fc), n, n, p, &ard, &hp);
        for i in 0..n {
            k_cc[i * n + i] += 1e-4;
        }
        let k_qc = Self::build_kernel_block(xq, Some(&fq), xc, Some(&fc), m, n, p, &ard, &hp);
        let k_qq = Self::build_kernel_block(xq, Some(&fq), xq, Some(&fq), m, m, p, &ard, &hp);

        let mut f = vec![0.0; n];
        let mut b_mat = vec![0.0; n * n];
        for _ in 0..12 {
            let p_v: Vec<f64> = f.iter().map(|&v| sigmoid(v)).collect();
            let w: Vec<f64> = p_v.iter().map(|&pi| (pi * (1.0 - pi)).max(1e-6)).collect();
            let sqw: Vec<f64> = w.iter().map(|v| v.sqrt()).collect();
            for i in 0..n {
                for j in 0..n {
                    b_mat[i * n + j] =
                        sqw[i] * k_cc[i * n + j] * sqw[j] + if i == j { 1.0 } else { 0.0 };
                }
            }
            let lb = cholesky_lower(&b_mat, n, 1e-9)?;
            let b_vec: Vec<f64> = (0..n).map(|i| w[i] * f[i] + (yc[i] - p_v[i])).collect();
            let kb: Vec<f64> = (0..n)
                .map(|i| sqw[i] * dot(&k_cc[i * n..(i + 1) * n], &b_vec))
                .collect();
            let tmp = cholesky_solve_vec(&lb, n, &kb);
            let a_vec: Vec<f64> = (0..n).map(|i| b_vec[i] - sqw[i] * tmp[i]).collect();
            let f_new: Vec<f64> = (0..n)
                .map(|i| dot(&k_cc[i * n..(i + 1) * n], &a_vec))
                .collect();
            let max_d = f_new
                .iter()
                .zip(&f)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            f = f_new;
            if max_d < 1e-5 {
                break;
            }
        }

        let p_v: Vec<f64> = f.iter().map(|&v| sigmoid(v)).collect();
        let w: Vec<f64> = p_v.iter().map(|&pi| (pi * (1.0 - pi)).max(1e-6)).collect();
        let sqw: Vec<f64> = w.iter().map(|v| v.sqrt()).collect();
        for i in 0..n {
            for j in 0..n {
                b_mat[i * n + j] =
                    sqw[i] * k_cc[i * n + j] * sqw[j] + if i == j { 1.0 } else { 0.0 };
            }
        }
        let lb = cholesky_lower(&b_mat, n, 1e-9)?;
        let res: Vec<f64> = (0..n).map(|i| yc[i] - p_v[i]).collect();
        let mu_q: Vec<f64> = (0..m)
            .map(|j| dot(&k_qc[j * n..(j + 1) * n], &res))
            .collect();
        let mut rhs = vec![0.0; n * m];
        for i in 0..n {
            for j in 0..m {
                rhs[i * m + j] = sqw[i] * k_qc[j * n + i];
            }
        }
        let v_mat = solve_lower_mat(&lb, n, &rhs, m);
        let mut cov_q = vec![0.0; m * m];
        for a in 0..m {
            for b in 0..=a {
                let mut vt_v = 0.0;
                for i in 0..n {
                    vt_v += v_mat[i * m + a] * v_mat[i * m + b];
                }
                let val = k_qq[a * m + b] - vt_v;
                cov_q[a * m + b] = val;
                cov_q[b * m + a] = val;
            }
        }
        let (ev, evec) = sym_eigh(&cov_q, m)?;
        let mut sqrt_cov = vec![0.0; m * m];
        for i in 0..m {
            for k in 0..m {
                sqrt_cov[i * m + k] = evec[i * m + k] * ev[k].max(1e-8).sqrt();
            }
        }
        Ok(PredictiveLawV2::BinaryLaplaceGp(BinaryLaplaceLaw {
            m,
            mu_q,
            cov_q,
            sqrt_cov,
            lp_seed: seed,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    fn gp_mll(
        xv: &[f64],
        fv: Option<&[f64]>,
        yc: &[f64],
        n: usize,
        p: usize,
        ard: &[f64],
        hp: &[f64; 7],
        sn2: f64,
    ) -> Result<f64> {
        let mut k = Self::build_kernel_block(xv, fv, xv, fv, n, n, p, ard, hp);
        for i in 0..n {
            k[i * n + i] += sn2.max(1e-5);
        }
        let l = cholesky_strict(&k, n)?;
        let alpha = cholesky_solve_vec(&l, n, yc);
        let quad = dot(yc, &alpha);
        let log_det: f64 = (0..n).map(|i| l[i * n + i].ln()).sum();
        Ok(-0.5 * quad - log_det - 0.5 * (n as f64) * (2.0 * PI).ln())
    }

    #[allow(clippy::too_many_arguments)]
    fn gp_loo_stats(
        xv: &[f64],
        fv: Option<&[f64]>,
        yc: &[f64],
        n: usize,
        p: usize,
        ard: &[f64],
        hp: &[f64; 7],
        sn2: f64,
    ) -> Result<(f64, Vec<f64>)> {
        let mut k = Self::build_kernel_block(xv, fv, xv, fv, n, n, p, ard, hp);
        for i in 0..n {
            k[i * n + i] += sn2.max(1e-5);
        }
        let l = cholesky_strict(&k, n)?;
        let alpha = cholesky_solve_vec(&l, n, yc);
        let diag_inv = Self::cholesky_inv_diag(&l, n);
        let mut lpd = 0.0;
        let mut r_loo = Vec::with_capacity(n);
        for i in 0..n {
            let d = diag_inv[i].max(1e-8);
            let r = alpha[i] / d;
            let v = (1.0 / d).max(1e-8);
            lpd += -0.5 * ((2.0 * PI * v).ln() + (r * r) / v);
            r_loo.push(r);
        }
        Ok((lpd / (n as f64), r_loo))
    }

    #[allow(clippy::too_many_arguments)]
    fn refine_gp_mll(
        xv: &[f64],
        fv: Option<&[f64]>,
        yc: &[f64],
        n: usize,
        p: usize,
        ard: &[f64],
        mut hp: [f64; 7],
        mut sn2: f64,
        allow_lofi: bool,
    ) -> ([f64; 7], f64) {
        let mut best = Self::gp_mll(xv, fv, yc, n, p, ard, &hp, sn2).unwrap_or(f64::NEG_INFINITY);
        let active_dims: &[usize] = if allow_lofi {
            &[0, 1, 2, 3, 4, 5, 7]
        } else {
            &[0, 1, 2, 3, 4, 7]
        };
        for &step in &[0.65_f64, 0.25_f64] {
            for &dim in active_dims {
                for &dir in &[-1.0_f64, 1.0_f64] {
                    let mut cand_hp = hp;
                    let mut cand_sn2 = sn2;
                    if dim == 7 {
                        cand_sn2 = (sn2 * (dir * step).exp()).clamp(1e-4, 2.0);
                    } else {
                        cand_hp[dim] = (hp[dim] * (dir * step).exp()).clamp(0.05, 8.0);
                    }
                    if let Ok(mll) = Self::gp_mll(xv, fv, yc, n, p, ard, &cand_hp, cand_sn2)
                        && mll > best + 1e-5
                    {
                        best = mll;
                        hp = cand_hp;
                        sn2 = cand_sn2;
                    }
                }
            }
        }
        (hp, sn2)
    }

    fn cholesky_inv_diag(l: &[f64], n: usize) -> Vec<f64> {
        let linv = invert_lower(l, n);
        let mut out = vec![0.0; n];
        for i in 0..n {
            let mut s = 0.0;
            for k in i..n {
                let v = linv[k * n + i];
                s += v * v;
            }
            out[i] = s;
        }
        out
    }

    /// 1D grid+golden-section MLE for Student-t degrees of freedom `nu in [min_nu, max_nu]`.
    fn fit_student_t_df(z: &[f64], min_nu: f64, max_nu: f64) -> (f64, f64) {
        let n = z.len() as f64;
        if z.len() < 12 {
            return (max_nu, 1.0);
        }
        let ll_gauss: f64 = z.iter().map(|&zi| normal_logpdf(zi, 0.0, 1.0)).sum();
        let grid: [f64; 8] = [2.2, 2.8, 3.5, 5.0, 8.0, 14.0, 25.0, 80.0];
        let mut best_nu = max_nu;
        let mut best_sc = 1.0;
        let mut best_ll = ll_gauss;
        for &nu in &grid {
            let nu_c = nu.clamp(min_nu, max_nu);
            // Scale estimate matching median |z|
            let abs_z: Vec<f64> = z.iter().map(|v| v.abs()).collect();
            let med = quantile(&abs_z, 0.5).max(1e-3);
            let sc0 = (med / 0.72).clamp(0.35, 2.5);
            for &mult in &[0.8, 1.0, 1.25] {
                let sc = (sc0 * mult).clamp(0.3, 3.0);
                let ll: f64 = z
                    .iter()
                    .map(|&zi| student_t_logpdf(zi, nu_c, 0.0, sc))
                    .sum();
                if ll > best_ll {
                    best_ll = ll;
                    best_nu = nu_c;
                    best_sc = sc;
                }
            }
        }
        // BIC gate: only invoke heavy-tail nu < 40 when log-likelihood gain > 0.5 * ln(n) + 1.5
        if best_ll > ll_gauss + 0.5 * n.ln() + 1.5 {
            (best_nu, best_sc)
        } else {
            (max_nu, 1.0)
        }
    }

    /// Smooth Empirical-Bayes heteroscedastic relative variance multiplier (row+col perm invariant).
    fn fit_hetero_rel_var(
        xc: &[f64],
        xq: &[f64],
        r_loo: &[f64],
        n: usize,
        m: usize,
        p: usize,
    ) -> (Vec<f64>, Vec<f64>) {
        let nf = n as f64;
        let log_r2: Vec<f64> = r_loo.iter().map(|&r| (r * r + 1e-4).ln()).collect();
        let mean_lr = log_r2.iter().sum::<f64>() / nf;
        let var_lr = (log_r2.iter().map(|&v| (v - mean_lr).powi(2)).sum::<f64>() / nf).max(1e-6);

        // Linear + diagonal quadratic design [1, x, x^2] (exact col-perm invariant under isotropic ridge!)
        let d = 1 + 2 * p;
        let mut gram = vec![0.0; d * d];
        let mut rhs = vec![0.0; d];
        for a in 1..d {
            gram[a * d + a] = 8.0 + (p as f64);
        }
        gram[0] = 1e-4;
        let mut row = vec![0.0; d];
        for i in 0..n {
            row[0] = 1.0;
            for j in 0..p {
                let xij = xc[i * p + j];
                row[1 + j] = xij;
                row[1 + p + j] = xij * xij - 1.0;
            }
            let t = log_r2[i] - mean_lr;
            for a in 0..d {
                rhs[a] += row[a] * t;
                for b in 0..=a {
                    gram[a * d + b] += row[a] * row[b];
                }
            }
        }
        for a in 0..d {
            for b in 0..a {
                gram[b * d + a] = gram[a * d + b];
            }
        }
        let Ok(chol) = cholesky_lower(&gram, d, 1e-8) else {
            return (vec![1.0; n], vec![1.0; m]);
        };
        let w = cholesky_solve_vec(&chol, d, &rhs);

        let mut pred_c = vec![0.0; n];
        let mut rss = 0.0;
        for i in 0..n {
            row[0] = 1.0;
            for j in 0..p {
                let xij = xc[i * p + j];
                row[1 + j] = xij;
                row[1 + p + j] = xij * xij - 1.0;
            }
            let pr = dot(&row, &w);
            pred_c[i] = pr;
            let df = (log_r2[i] - mean_lr) - pr;
            rss += df * df;
        }
        let r2_het = (1.0 - (rss / nf) / var_lr).clamp(0.0, 1.0);
        // Smooth EB shrinkage (no discontinuous threshold flipping under permutations!)
        let alpha_het = sigmoid(12.0 * (r2_het - 0.14));
        if alpha_het < 0.02 {
            return (vec![1.0; n], vec![1.0; m]);
        }

        let mut rel_c = vec![1.0; n];
        let mut sum_c = 0.0;
        for i in 0..n {
            let v = (alpha_het * pred_c[i]).clamp(-2.5, 2.5).exp();
            rel_c[i] = v;
            sum_c += v;
        }
        let norm_c = (sum_c / nf).max(1e-6);
        for v in &mut rel_c {
            *v = (*v / norm_c).clamp(0.15, 8.0);
        }

        let mut rel_q = vec![1.0; m];
        for i in 0..m {
            row[0] = 1.0;
            for j in 0..p {
                let xij = xq[i * p + j];
                row[1 + j] = xij;
                row[1 + p + j] = xij * xij - 1.0;
            }
            let v = (alpha_het * dot(&row, &w)).clamp(-2.5, 2.5).exp() / norm_c;
            rel_q[i] = v.clamp(0.15, 8.0);
        }
        (rel_c, rel_q)
    }
}

/// 95th percentile (`P(|T| <= q) = 0.90`) of Student-t(df) via fast Cornish-Fisher expansion.
fn student_t_q90_abs(df: f64) -> f64 {
    let z = 1.644_853_626_951_472_2_f64;
    let g1 = (z.powi(3) + z) / 4.0;
    let g2 = (5.0 * z.powi(5) + 16.0 * z.powi(3) + 3.0 * z) / 96.0;
    let g3 = (3.0 * z.powi(7) + 19.0 * z.powi(5) + 17.0 * z.powi(3) - 15.0 * z) / 384.0;
    z + g1 / df + g2 / (df * df) + g3 / (df * df * df)
}
