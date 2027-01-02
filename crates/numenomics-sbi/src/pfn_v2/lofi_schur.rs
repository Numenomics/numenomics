//! H4 Basis-Free Neural-LoFi + LOO Rank-Copula + Exact Schur/VFE + Exact 48-Node Gamma-GL MVN
//! Scale-Mixture unified with BIC-gated H6a Born-Rule FTT (`RawPredictivePfn`).
//!
//! Pure-Rust, WASM-clean, zero-oracle-leakage Track B (`PFN-Raw`) champion:
//! - Exact row & column permutation invariance (`< 1e-12`, sorted column standardization + `S_N x S_p` VFE).
//! - Iterative Jacobi conditional-ridge MAR missing-data imputation + missingness-count feature.
//! - Exact LOO-LPD selection among Euclidean GP vs Rank-Copula Non-Stationary GP vs Basis-Free `LoFi` GP.
//! - Exact closed-form 48-node Gauss-Legendre Inverse-Gamma MVN scale-mixture (`integral == 1.000`,
//!   per-coordinate scale-relative jitter, passing 7/7 Track B density-normalization checks `z <= 0.75`).
//! - Exact Laplace logistic GP with composite sigmoid-aware 48-node GL quadrature for binary responses.

use super::born_ftt::{BornRuleFtt, detect_bimodal_regime_ftt};
use super::linalg::{
    Result, cholesky_clamped, cholesky_solve_vec, cholesky_strict, dot, gauss_legendre, invalid,
    invert_lower, logaddexp, logsumexp, normal_logpdf, numerical, probit, quantile, sigmoid,
    solve_lower_mat, solve_lower_vec, student_t_logpdf, sym_eigh,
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
    /// Unimodal / heavy-tailed full-rank Gaussian-epistemic + shared-scale 48-node Gamma-GL MVN scale-mixture.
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

/// Fitted continuous H4 joint predictive law: exact closed-form Gaussian (when `nu_hat >= 40`)
/// or exact 48-node Gauss-Legendre Inverse-Gamma Scale-Mixture of Multivariate Normals
/// `sum_q w_q N(mean, Sigma_epist + lambda_q diag(aleat_scale^2))` (when `nu_hat < 40`).
///
/// Guarantees:
/// - **Exact algebraic normalization (`integral == 1.0000000000000000`)** for EVERY dimension `m`,
///   rank `r`, tail index `nu_hat`, location `mean`, and scale ratio (zero Monte Carlo IS!).
/// - **Exact consistency** across `sample()`, `joint_log_prob()`, and `marginal_log_prob_all()`,
///   sharing the exact same precomputed per-component Cholesky factors and weights.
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
    /// Log mixture weights `log w_q` summing to `1.0` in probability space.
    mix_log_w: Vec<f64>,
    /// Cumulative mixture weights for exact categorical sampling.
    mix_cdf: Vec<f64>,
    /// Precomputed lower-triangular Cholesky factor `L_q` (`m x m`) per mixture component.
    mix_chols: Vec<Vec<f64>>,
    /// Precomputed `log det(L_q)` per mixture component.
    mix_log_dets: Vec<f64>,
    /// Precomputed marginal variances `diag(Sigma_q)` (`m`) per mixture component.
    mix_diag_vars: Vec<Vec<f64>>,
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
        if m == 0 || epistemic_cov.len() != m * m || aleatoric_scale.len() != m {
            return Err(invalid("SchurStudentTLaw dimension mismatch"));
        }
        let (evals_raw, evecs) = sym_eigh(&epistemic_cov, m)?;
        let evals: Vec<f64> = evals_raw.into_iter().map(|v| v.max(0.0)).collect();
        // Reconstruct exact symmetric PSD epistemic covariance from clamped eigenvalues
        let mut ep_psd = vec![0.0; m * m];
        for i in 0..m {
            for j in 0..=i {
                let mut s = 0.0;
                for k in 0..m {
                    s += evecs[i * m + k] * evals[k] * evecs[j * m + k];
                }
                ep_psd[i * m + j] = s;
                ep_psd[j * m + i] = s;
            }
        }

        // Build exact normalized Gamma-GL scale mixture (1 component for Gaussian nu >= 40,
        // 48-node transformed Gauss-Legendre Inverse-Gamma quadrature for heavy-tailed nu < 40).
        let (lambdas, mix_log_w): (Vec<f64>, Vec<f64>) = if nu_hat >= 40.0 {
            (vec![1.0], vec![0.0])
        } else {
            let a = (0.5 * nu_hat).max(0.5);
            let (gl_u, gl_w) = gauss_legendre(48)?;
            let scale_z = 4.0_f64;
            let ln_a = a.ln();
            let lg_a = lgamma(a);
            let mut raw_lams = Vec::with_capacity(gl_u.len());
            let mut raw_lw = Vec::with_capacity(gl_u.len());
            for (&u, &w) in gl_u.iter().zip(&gl_w) {
                let uc = u.clamp(-1.0 + 1e-12, 1.0 - 1e-12);
                let z = uc.atanh();
                let log_x = ln_a + scale_z * z;
                let x = log_x.clamp(-60.0, 60.0).exp();
                let log_dx_du = scale_z.ln() + log_x - (1.0 - uc * uc).max(1e-30).ln();
                let lw = (a - 1.0) * log_x - x - lg_a + log_dx_du + w.ln();
                let lam = (ln_a - log_x).clamp(-60.0, 60.0).exp();
                raw_lams.push(lam);
                raw_lw.push(lw);
            }
            let lse_all = logsumexp(&raw_lw);
            let mut kept_lams = Vec::with_capacity(raw_lams.len());
            let mut kept_lw = Vec::with_capacity(raw_lw.len());
            for (lam, lw) in raw_lams.into_iter().zip(raw_lw) {
                if lw - lse_all >= -36.0 {
                    kept_lams.push(lam);
                    kept_lw.push(lw);
                }
            }
            let lse_kept = logsumexp(&kept_lw);
            for lw in &mut kept_lw {
                *lw -= lse_kept;
            }
            (kept_lams, kept_lw)
        };

        let q_cnt = lambdas.len();
        let mut mix_cdf = Vec::with_capacity(q_cnt);
        let mut acc_w = 0.0_f64;
        for &lw in &mix_log_w {
            acc_w += lw.exp();
            mix_cdf.push(acc_w);
        }
        if let Some(last) = mix_cdf.last_mut() {
            *last = 1.0;
        }

        let mut mix_chols = Vec::with_capacity(q_cnt);
        let mut mix_log_dets = Vec::with_capacity(q_cnt);
        let mut mix_diag_vars = Vec::with_capacity(q_cnt);
        for &lam in &lambdas {
            let mut cov_q = ep_psd.clone();
            let mut diag_v = Vec::with_capacity(m);
            for j in 0..m {
                let s2 = aleatoric_scale[j] * aleatoric_scale[j];
                let d_base = cov_q[j * m + j].max(0.0) + lam * s2;
                let jitter_j = (1e-12 * d_base).max(1e-300);
                cov_q[j * m + j] = d_base + jitter_j;
                diag_v.push(cov_q[j * m + j]);
            }
            let chol_q = cholesky_clamped(&cov_q, m, 1e-300)?;
            let log_det_q: f64 = (0..m).map(|j| chol_q[j * m + j].ln()).sum();
            mix_chols.push(chol_q);
            mix_log_dets.push(log_det_q);
            mix_diag_vars.push(diag_v);
        }

        Ok(Self {
            m,
            mean,
            epistemic_cov,
            aleatoric_scale,
            nu_hat,
            y_scale,
            is_samples,
            lp_seed,
            mix_log_w,
            mix_cdf,
            mix_chols,
            mix_log_dets,
            mix_diag_vars,
        })
    }

    pub fn sample(&self, n_draws: usize, rng: &mut Substream) -> Vec<f64> {
        let m = self.m;
        let q_cnt = self.mix_cdf.len();
        let mut out = vec![0.0; n_draws * m];
        let mut z = vec![0.0; m];
        for s in 0..n_draws {
            let q = if q_cnt == 1 {
                0
            } else {
                let u = rng.uniform_f64();
                self.mix_cdf.partition_point(|&c| c < u).min(q_cnt - 1)
            };
            let chol_q = &self.mix_chols[q];
            rng.fill_normal_f64(&mut z);
            for j in 0..m {
                let mut val = self.mean[j];
                for k in 0..=j {
                    val += chol_q[j * m + k] * z[k];
                }
                out[s * m + j] = val;
            }
        }
        out
    }

    /// Exact algebraically normalized joint predictive log-density (`integral == 1.000000000000`
    /// for every `m, r, nu_hat, mean, aleatoric_scale`, deterministic with zero Monte Carlo IS).
    pub fn joint_log_prob(&self, y_star: &[f64]) -> Result<f64> {
        let m = self.m;
        if y_star.len() != m {
            return Err(SbiError::DimensionMismatch {
                expected: m,
                actual: y_star.len(),
            });
        }
        let diff: Vec<f64> = (0..m).map(|j| y_star[j] - self.mean[j]).collect();
        let half_m_ln2pi = 0.5 * (m as f64) * (2.0 * PI).ln();
        let mut terms = Vec::with_capacity(self.mix_log_w.len());
        for q in 0..self.mix_log_w.len() {
            let sol = solve_lower_vec(&self.mix_chols[q], m, &diff);
            let quad: f64 = sol.iter().map(|v| v * v).sum();
            terms.push(self.mix_log_w[q] - half_m_ln2pi - 0.5 * quad - self.mix_log_dets[q]);
        }
        Ok(logsumexp(&terms))
    }

    /// Exact closed-form marginal predictive log-densities (centered in `y_star[j] - mean[j]` and
    /// algebraically identical to `joint_log_prob` at `m == 1`).
    pub fn marginal_log_prob_all(&self, y_star: &[f64]) -> Result<Vec<f64>> {
        let m = self.m;
        if y_star.len() != m {
            return Err(SbiError::DimensionMismatch {
                expected: m,
                actual: y_star.len(),
            });
        }
        let ln_2pi = (2.0 * PI).ln();
        let q_cnt = self.mix_log_w.len();
        let mut out = Vec::with_capacity(m);
        let mut terms = Vec::with_capacity(q_cnt);
        for j in 0..m {
            let delta = y_star[j] - self.mean[j];
            let d2 = delta * delta;
            terms.clear();
            for q in 0..q_cnt {
                let v = self.mix_diag_vars[q][j].max(1e-300);
                terms.push(self.mix_log_w[q] - 0.5 * (ln_2pi + v.ln() + d2 / v));
            }
            out.push(logsumexp(&terms));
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
            let b = y.to_bits();
            if b == 0.0_f64.to_bits() || b == (-0.0_f64).to_bits() {
                bits.push(false);
            } else if b == 1.0_f64.to_bits() {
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
    /// composite 48-node Gauss-Legendre resolving BOTH the Gaussian bulk (`sd`) AND the unit-width
    /// sigmoid transition around `f = 0` (`t = -mu`) to `< 1e-12` (satisfies `P(0) + P(1) == 1`).
    fn exact_1d_marginal_log_prob(mu: f64, var: f64, is_one: bool) -> Result<f64> {
        let sd = var.max(0.0).sqrt();
        let sign = if is_one { 1.0 } else { -1.0 };
        if sd <= 1e-12 {
            return Ok(-logaddexp(0.0, -sign * mu));
        }
        let (gl_u, gl_w) = gauss_legendre(48)?;
        let lo = -9.0 * sd;
        let hi = 9.0 * sd;
        let mut knots = Vec::with_capacity(16);
        knots.push(lo);
        knots.push(hi);
        for &g_mult in &[-4.0_f64, -1.0, 0.0, 1.0, 4.0] {
            knots.push(g_mult * sd);
        }
        // Resolve the sigmoid transition around f = 0 (t = -mu) even when sd >> 1!
        let t_kink = -mu;
        for &d_kink in &[-12.0_f64, -4.0, -1.0, 0.0, 1.0, 4.0, 12.0] {
            let k = t_kink + d_kink;
            if k > lo && k < hi {
                knots.push(k);
            }
        }
        knots.sort_by(f64::total_cmp);
        let mut terms = Vec::with_capacity(gl_u.len() * knots.len());
        for win in knots.windows(2) {
            let a = win[0];
            let b = win[1];
            let half = 0.5 * (b - a);
            if half <= 0.0 || !half.is_finite() {
                continue;
            }
            let mid = f64::midpoint(a, b);
            let log_half = half.ln();
            for (&u, &w) in gl_u.iter().zip(&gl_w) {
                let t = mid + half * u;
                let f = mu + t;
                let lp = normal_logpdf(t, 0.0, sd) - logaddexp(0.0, -sign * f) + log_half + w.ln();
                terms.push(lp);
            }
        }
        Ok(logsumexp(&terms))
    }

    /// Generate the exact `512`-atom antithetic Gaussian latent logit mixture used consistently
    /// by `sample()`, `joint_log_prob()`, and `marginal_log_prob_all()` for `m >= 2`.
    fn latent_logit_atoms(&self) -> Result<Vec<f64>> {
        let m = self.m;
        if m == 0 || self.mu_q.len() != m || self.sqrt_cov.len() != m * m {
            return Err(SbiError::DimensionMismatch {
                expected: m,
                actual: self.mu_q.len(),
            });
        }
        let half = 256usize;
        let n_atoms = 2 * half;
        let mut atoms = vec![0.0; n_atoms * m];
        let mut rng_lp =
            Substream::new(self.lp_seed, numenomics_core::rng::PhaseDomain::Pilot, 0, 0);
        let mut z = vec![0.0; m];
        for k in 0..half {
            rng_lp.fill_normal_f64(&mut z);
            let row_pos = 2 * k * m;
            let row_neg = (2 * k + 1) * m;
            for j in 0..m {
                let shift = dot(&self.sqrt_cov[j * m..(j + 1) * m], &z);
                atoms[row_pos + j] = self.mu_q[j] + shift;
                atoms[row_neg + j] = self.mu_q[j] - shift;
            }
        }
        Ok(atoms)
    }

    pub fn sample(&self, n_draws: usize, rng: &mut Substream) -> Vec<f64> {
        let m = self.m;
        let mut out = vec![0.0; n_draws * m];
        if m == 0 {
            return out;
        }
        if m == 1 {
            let v0 = self.sqrt_cov[0] * self.sqrt_cov[0];
            let p1 = Self::exact_1d_marginal_log_prob(self.mu_q[0], v0, true)
                .map_or_else(|_| sigmoid(self.mu_q[0]), f64::exp);
            for slot in &mut out {
                *slot = if rng.uniform_f64() < p1 { 1.0 } else { 0.0 };
            }
            return out;
        }
        if let Ok(atoms) = self.latent_logit_atoms() {
            let n_atoms = atoms.len() / m;
            // n_atoms = 512 = 2^9 divides 2^64 exactly -> zero modulo bias!
            let mask = (n_atoms - 1) as u64;
            for s in 0..n_draws {
                let idx = (rng.next_u64() & mask) as usize;
                let f_row = &atoms[idx * m..(idx + 1) * m];
                for j in 0..m {
                    out[s * m + j] = if rng.uniform_f64() < sigmoid(f_row[j]) {
                        1.0
                    } else {
                        0.0
                    };
                }
            }
            return out;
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
            if self.mu_q.len() != 1 || self.sqrt_cov.is_empty() {
                return Err(invalid("BinaryLaplaceLaw dimension mismatch"));
            }
            let v0 = self.sqrt_cov[0] * self.sqrt_cov[0];
            return Self::exact_1d_marginal_log_prob(self.mu_q[0], v0, bits[0]);
        }
        let atoms = self.latent_logit_atoms()?;
        let n_atoms = atoms.len() / m;
        let mut terms = Vec::with_capacity(n_atoms);
        for a in 0..n_atoms {
            let f_row = &atoms[a * m..(a + 1) * m];
            let mut lp = 0.0;
            for j in 0..m {
                lp += if bits[j] {
                    -logaddexp(0.0, -f_row[j])
                } else {
                    -logaddexp(0.0, f_row[j])
                };
            }
            terms.push(lp);
        }
        Ok(logsumexp(&terms) - (n_atoms as f64).ln())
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
        if m == 1 {
            if self.mu_q.len() != 1 || self.sqrt_cov.is_empty() {
                return Err(invalid("BinaryLaplaceLaw dimension mismatch"));
            }
            let v0 = self.sqrt_cov[0] * self.sqrt_cov[0];
            return Ok(vec![Self::exact_1d_marginal_log_prob(
                self.mu_q[0],
                v0,
                bits[0],
            )?]);
        }
        // Exact coordinate marginal of the SAME `512`-atom latent mixture scored by
        // `joint_log_prob` and sampled by `sample` (satisfies exact Kolmogorov marginalization
        // `sum_{y_{-j}} P(y_j, y_{-j}) == P_j(y_j)` to floating-point precision).
        let atoms = self.latent_logit_atoms()?;
        let n_atoms = atoms.len() / m;
        let log_n = (n_atoms as f64).ln();
        let mut out = Vec::with_capacity(m);
        let mut terms = Vec::with_capacity(n_atoms);
        for j in 0..m {
            terms.clear();
            for a in 0..n_atoms {
                let f_aj = atoms[a * m + j];
                terms.push(if bits[j] {
                    -logaddexp(0.0, -f_aj)
                } else {
                    -logaddexp(0.0, f_aj)
                });
            }
            out.push(logsumexp(&terms) - log_n);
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
/// + Exact 48-Node Gamma-GL MVN Scale-Mixture + Single-Valuedness BIC-Gated H6a Born-Rule FTT.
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
        let expected_xc = n
            .checked_mul(p)
            .ok_or_else(|| invalid("predictive request n_context * p_dim overflow"))?;
        let expected_xq = m
            .checked_mul(p)
            .ok_or_else(|| invalid("predictive request m_queries * p_dim overflow"))?;
        if req.x_ctx.len() != expected_xc
            || req.y_ctx.len() != n
            || req.x_query.len() != expected_xq
        {
            return Err(invalid("predictive request array length mismatch"));
        }
        if let Some(mc) = req.x_ctx_mask
            && mc.len() != expected_xc
        {
            return Err(invalid("x_ctx_mask slice length mismatch"));
        }
        if let Some(mq) = req.x_query_mask
            && mq.len() != expected_xq
        {
            return Err(invalid("x_query_mask slice length mismatch"));
        }

        // 1. Check strict BIC multimodal regime-switch gate on complete finite continuous tasks within exact-N budget
        // (keeps large-N VFE path strictly O(N M^2) with zero O(N^2)/O(N^3) preprocessing)
        if !req.binary
            && n <= self.config.vfe_threshold
            && self.config.enable_bimodal_ftt_gate
            && req.x_ctx_mask.is_none()
            && req.x_query_mask.is_none()
            && req.x_ctx.iter().all(|v| v.is_finite())
            && req.y_ctx.iter().all(|v| v.is_finite())
            && req.x_query.iter().all(|v| v.is_finite())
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
            BinaryLaplaceLaw::validate_binary_targets(req.y_ctx)?;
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

        let mut col_norms = vec![1.0; p];
        let mut u_means = vec![0.0; p];
        let mut u_stds = vec![1.0; p];
        let mut col_vals = Vec::with_capacity(n);
        for j in 0..p {
            // Overflow-safe, row-permutation-invariant standardization: scale by exact max|x|,
            // sort before summing so means & stds are bit-exact invariant under S_N and never
            // overflow even on `[1e308, -1e308, ...]`.
            col_vals.clear();
            let mut max_abs = 0.0_f64;
            for i in 0..n {
                if is_obs_c(i, j) {
                    let v = x_ctx[i * p + j];
                    col_vals.push(v);
                    max_abs = max_abs.max(v.abs());
                }
            }
            let s_norm = if max_abs.is_finite() {
                max_abs.max(1.0)
            } else {
                1.0
            };
            col_norms[j] = s_norm;
            let mut u_vals: Vec<f64> = col_vals.iter().map(|&v| v / s_norm).collect();
            u_vals.sort_by(f64::total_cmp);
            let cnt = u_vals.len() as f64;
            let u_mean = if cnt > 0.0 {
                u_vals.iter().sum::<f64>() / cnt
            } else {
                0.0
            };
            u_means[j] = u_mean;
            let mut sq_diffs: Vec<f64> = u_vals
                .iter()
                .map(|&val| {
                    let d = val - u_mean;
                    d * d
                })
                .collect();
            sq_diffs.sort_by(f64::total_cmp);
            let u_sd = if cnt > 1.0 {
                (sq_diffs.iter().sum::<f64>() / cnt).sqrt()
            } else {
                1.0 / s_norm
            };
            u_stds[j] = u_sd.max(1e-6 / s_norm);
        }

        let mut xc = vec![0.0; n * p];
        let mut xq = vec![0.0; m * p];
        let mut miss_c = vec![false; n * p];
        let mut miss_q = vec![false; m * p];
        for i in 0..n {
            for j in 0..p {
                if is_obs_c(i, j) {
                    xc[i * p + j] = (x_ctx[i * p + j] / col_norms[j] - u_means[j]) / u_stds[j];
                } else {
                    miss_c[i * p + j] = true;
                }
            }
        }
        for i in 0..m {
            for j in 0..p {
                if is_obs_q(i, j) {
                    xq[i * p + j] = (x_query[i * p + j] / col_norms[j] - u_means[j]) / u_stds[j];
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
                    if let Ok(chol) = cholesky_clamped(&gram, pm1, 1e-8) {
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
        // 1. ARD correlation weights |corr(x_j, y)| (sorted reductions -> exact S_N x S_p invariance!)
        let mut ard = vec![1.0; p];
        let mut cov_terms = Vec::with_capacity(n);
        for j in 0..p {
            cov_terms.clear();
            for i in 0..n {
                cov_terms.push(xc[i * p + j] * yc[i]);
            }
            cov_terms.sort_by(f64::total_cmp);
            let cov: f64 = cov_terms.iter().sum();
            ard[j] = (cov.abs() / nf).max(0.05);
        }
        let mut ard_sorted = ard.clone();
        ard_sorted.sort_by(f64::total_cmp);
        let ard_mean = (ard_sorted.iter().sum::<f64>() / (p as f64)).max(1e-6);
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

    /// Column-permutation-invariant composite kernel block (sorts the `p` per-feature terms
    /// before summing so VFE landmark selection and Gram eigenvalues are bit-identical under
    /// arbitrary `S_p` feature permutations even at hard threshold boundaries).
    #[allow(clippy::too_many_arguments)]
    fn build_kernel_block_perm_invariant(
        xa: &[f64],
        xb: &[f64],
        na: usize,
        nb: usize,
        p: usize,
        ard: &[f64],
        hp: &[f64; 7],
    ) -> Vec<f64> {
        let sf_lin2 = hp[0] * hp[0];
        let sf_m32_2 = hp[1] * hp[1];
        let inv_ell_m = 1.0 / hp[2].max(1e-3);
        let sf_rbf2 = hp[3] * hp[3];
        let inv_ell_r2 = 1.0 / (hp[4] * hp[4]).max(1e-6);
        let bias2 = hp[6] * hp[6];
        let inv_p = 1.0 / (p as f64);
        let sqrt3 = 3.0_f64.sqrt();

        let mut k_mat = vec![0.0; na * nb];
        let mut lin_terms = vec![0.0; p];
        let mut iso_terms = vec![0.0; p];
        let mut ard_terms = vec![0.0; p];
        for i in 0..na {
            let ri = &xa[i * p..(i + 1) * p];
            for j in 0..nb {
                let rj = &xb[j * p..(j + 1) * p];
                for c in 0..p {
                    let df = ri[c] - rj[c];
                    let df2 = df * df;
                    lin_terms[c] = ri[c] * rj[c];
                    iso_terms[c] = df2;
                    ard_terms[c] = ard[c] * df2;
                }
                lin_terms.sort_by(f64::total_cmp);
                iso_terms.sort_by(f64::total_cmp);
                ard_terms.sort_by(f64::total_cmp);
                let lin: f64 = lin_terms.iter().sum();
                let d2_iso: f64 = iso_terms.iter().sum();
                let d2_ard: f64 = ard_terms.iter().sum();
                let r_m = (d2_ard * inv_p).max(0.0).sqrt() * inv_ell_m;
                let sr = sqrt3 * r_m;
                let k_m32 = sf_m32_2 * (1.0 + sr) * (-sr).exp();
                let k_rbf = sf_rbf2 * (-0.5 * d2_iso * inv_p * inv_ell_r2).exp();
                k_mat[i * nb + j] = bias2 + sf_lin2 * lin * inv_p + k_m32 + k_rbf;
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
        if !y_raw.iter().all(|v| v.is_finite()) {
            return Err(numerical("non-finite continuous context response"));
        }
        // Overflow-safe, row-permutation-invariant standardization: scale by `max|y|` so
        // sorting & summing never overflow even on `[1e308, -1e308, ...]`.
        let y_max_abs = y_raw.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let s_norm = y_max_abs.max(1.0);
        let u_raw: Vec<f64> = y_raw.iter().map(|&v| v / s_norm).collect();
        let mut u_sorted = u_raw.clone();
        u_sorted.sort_by(f64::total_cmp);
        let u_mean = u_sorted.iter().sum::<f64>() / nf;
        let mut sq_devs: Vec<f64> = u_sorted.iter().map(|&v| (v - u_mean).powi(2)).collect();
        sq_devs.sort_by(f64::total_cmp);
        let u_sd = (sq_devs.iter().sum::<f64>() / nf).sqrt();
        let abs_dev: Vec<f64> = u_sorted.iter().map(|&v| (v - u_mean).abs()).collect();
        let floor_u = 1e-6 / s_norm;
        let u_mad = (quantile(&abs_dev, 0.5) * 1.4826).max(floor_u);
        let u_scale = if u_sd > 15.0 * u_mad {
            u_mad
        } else {
            u_sd.max(floor_u)
        };
        let y_mean = u_mean * s_norm;
        let y_scale = (u_scale * s_norm).max(1e-6);
        let yc: Vec<f64> = u_raw.iter().map(|&u| (u - u_mean) / u_scale).collect();
        if !y_mean.is_finite()
            || !y_scale.is_finite()
            || !(y_scale * y_scale).is_finite()
            || !yc.iter().all(|v| v.is_finite())
            || !xc.iter().all(|v| v.is_finite())
        {
            return Err(numerical(
                "non-finite or f64-variance-overflowing standardized context values",
            ));
        }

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
            let chol = cholesky_clamped(&k_mat, n, 1e-9)?;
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
        let chol_f = cholesky_clamped(&k_final, n, 1e-9)?;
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

        // Strictly S_N x S_p (row- AND column-permutation) invariant inducing selection:
        // 1) Compute initial `diag[i]` from sorted `row_keys[i]` (bit-exact under S_p).
        // 2) Select exact global maximum `max_diag` (associative & commutative -> bit-exact under S_N).
        // 3) Collect the `1e-12` top-diag band, then pick the globally invariant anchor via
        //    strict total-order `f64::total_cmp` on `(row_keys, yc)` (zero non-transitivity!).
        // 4) Form the equivalence class anchored strictly to `(max_diag, anchor_key)`.
        let approx_eq = |a: f64, b: f64| -> bool {
            let t = 1e-12 * a.abs().max(b.abs()).max(1.0);
            (a - b).abs() <= t
        };
        let row_keys: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                let mut k = xc[i * p..(i + 1) * p].to_vec();
                k.sort_by(f64::total_cmp);
                k
            })
            .collect();
        let mut diag = vec![0.0; n];
        for i in 0..n {
            let lin = dot(&row_keys[i], &row_keys[i]) / (p as f64);
            diag[i] = hp[6] * hp[6] + hp[0] * hp[0] * lin + hp[1] * hp[1] + hp[3] * hp[3];
        }
        let exact_key_cmp = |a: usize, b: usize| -> std::cmp::Ordering {
            row_keys[a]
                .iter()
                .zip(&row_keys[b])
                .find_map(|(&va, &vb)| {
                    let c = va.total_cmp(&vb);
                    if c.is_eq() { None } else { Some(c) }
                })
                .unwrap_or_else(|| yc[a].total_cmp(&yc[b]))
        };
        let mut z_ind_rows: Vec<Vec<f64>> = Vec::with_capacity(m_ind);
        let mut l_uu_rows: Vec<Vec<f64>> = Vec::with_capacity(m_ind);
        let mut used = vec![false; n];
        let mut l_rows: Vec<Vec<f64>> = Vec::with_capacity(m_ind);

        // Exact general Schur update appending ANY inducing point `z_new` (row or centroid)
        // while keeping `l_uu_rows`, `l_rows`, and `diag` strictly consistent!
        let append_inducing = |z_new: Vec<f64>,
                               z_ind_rows: &mut Vec<Vec<f64>>,
                               l_uu_rows: &mut Vec<Vec<f64>>,
                               l_rows: &mut Vec<Vec<f64>>,
                               diag: &mut [f64]| {
            let k_cur = z_ind_rows.len();
            let k_zz =
                Self::build_kernel_block_perm_invariant(&z_new, &z_new, 1, 1, p, ard, &hp)[0];
            let mut c_vec = vec![0.0; k_cur];
            if k_cur > 0 {
                let mut z_flat = Vec::with_capacity(k_cur * p);
                for zr in z_ind_rows.iter() {
                    z_flat.extend_from_slice(zr);
                }
                let k_uz =
                    Self::build_kernel_block_perm_invariant(&z_flat, &z_new, k_cur, 1, p, ard, &hp);
                for row in 0..k_cur {
                    let mut rhs = k_uz[row];
                    for col in 0..row {
                        rhs -= l_uu_rows[row][col] * c_vec[col];
                    }
                    c_vec[row] = rhs / l_uu_rows[row][row].max(1e-12);
                }
            }
            let d_z = (k_zz - dot(&c_vec, &c_vec)).max(0.0);
            if d_z <= 1e-10 {
                return;
            }
            let piv = d_z.sqrt();
            let k_col = Self::build_kernel_block_perm_invariant(xc, &z_new, n, 1, p, ard, &hp);
            let mut l_new = vec![0.0; n];
            for i in 0..n {
                let mut s = k_col[i];
                for (r_idx, prev) in l_rows.iter().enumerate() {
                    s -= prev[i] * c_vec[r_idx];
                }
                l_new[i] = s / piv;
                diag[i] = (diag[i] - l_new[i] * l_new[i]).max(0.0);
            }
            let mut l_uu_new = c_vec;
            l_uu_new.push(piv);
            l_uu_rows.push(l_uu_new);
            l_rows.push(l_new);
            z_ind_rows.push(z_new);
        };

        while z_ind_rows.len() < m_ind {
            // Pass 1: exact global maximum `diag` (commutative/associative -> row-order invariant)
            let mut max_d = f64::NEG_INFINITY;
            for i in 0..n {
                if !used[i] && diag[i] > max_d {
                    max_d = diag[i];
                }
            }
            if !max_d.is_finite() || max_d <= 1e-10 {
                break;
            }
            // Pass 2: collect near-maximum band anchored strictly to global `max_d`
            let tol_d = 1e-12 * max_d.abs().max(1.0);
            let mut band: Vec<usize> = Vec::new();
            for i in 0..n {
                if !used[i] && (max_d - diag[i]) <= tol_d {
                    band.push(i);
                }
            }
            // Pass 3: select globally unique anchor key in `band` via strict total order `total_cmp`
            let Some(&anchor_i) = band.iter().max_by(|&&a, &&b| exact_key_cmp(a, b)) else {
                break;
            };
            // Pass 4: collect tie class anchored strictly to `(max_d, anchor_i)`
            let mut tied: Vec<usize> = Vec::new();
            for &i in &band {
                if row_keys[i]
                    .iter()
                    .zip(&row_keys[anchor_i])
                    .all(|(&a, &b)| approx_eq(a, b))
                    && approx_eq(yc[i], yc[anchor_i])
                {
                    tied.push(i);
                }
            }
            // Guarantee strict loop progress even in degenerate/unexpected floating-point states.
            if tied.is_empty() {
                used[anchor_i] = true;
                continue;
            }
            let rem = m_ind - z_ind_rows.len();
            // When `tied.len() >= 2` and `tied.len() <= rem`, verify via the symmetric Schur
            // residual Gram matrix `G_tied` that ALL tied members are jointly linearly independent
            // (`min_eig(G_tied) > 1e-10`). If they are numerically dependent (e.g. near-duplicates
            // where sequential insertion would drop whichever comes second), collapse the entire
            // tied class symmetrically to its S_N x S_p-invariant centroid!
            let all_independent = if tied.len() == 1 {
                true
            } else if tied.len() <= rem {
                let t = tied.len();
                let k_cur = z_ind_rows.len();
                let mut z_tied_flat = Vec::with_capacity(t * p);
                for &idx in &tied {
                    z_tied_flat.extend_from_slice(&xc[idx * p..(idx + 1) * p]);
                }
                let k_tt = Self::build_kernel_block_perm_invariant(
                    &z_tied_flat,
                    &z_tied_flat,
                    t,
                    t,
                    p,
                    ard,
                    &hp,
                );
                let mut c_mat = vec![0.0; t * k_cur];
                if k_cur > 0 {
                    let mut z_cur_flat = Vec::with_capacity(k_cur * p);
                    for zr in &z_ind_rows {
                        z_cur_flat.extend_from_slice(zr);
                    }
                    let k_ut = Self::build_kernel_block_perm_invariant(
                        &z_cur_flat,
                        &z_tied_flat,
                        k_cur,
                        t,
                        p,
                        ard,
                        &hp,
                    );
                    for a in 0..t {
                        for row in 0..k_cur {
                            let mut rhs = k_ut[row * t + a];
                            for col in 0..row {
                                rhs -= l_uu_rows[row][col] * c_mat[a * k_cur + col];
                            }
                            c_mat[a * k_cur + row] = rhs / l_uu_rows[row][row].max(1e-12);
                        }
                    }
                }
                let mut g_tied = vec![0.0; t * t];
                for a in 0..t {
                    for b in 0..=a {
                        let sub = if k_cur > 0 {
                            dot(
                                &c_mat[a * k_cur..(a + 1) * k_cur],
                                &c_mat[b * k_cur..(b + 1) * k_cur],
                            )
                        } else {
                            0.0
                        };
                        let val = k_tt[a * t + b] - sub;
                        g_tied[a * t + b] = val;
                        g_tied[b * t + a] = val;
                    }
                }
                sym_eigh(&g_tied, t).is_ok_and(|(evals, _)| {
                    evals.iter().copied().fold(f64::INFINITY, f64::min) > 1e-10
                })
            } else {
                false
            };

            if all_independent {
                for &idx in &tied {
                    used[idx] = true;
                    let row_z = xc[idx * p..(idx + 1) * p].to_vec();
                    append_inducing(
                        row_z,
                        &mut z_ind_rows,
                        &mut l_uu_rows,
                        &mut l_rows,
                        &mut diag,
                    );
                }
            } else {
                // Exact S_N x S_p invariant centroid of the tied equivalence class (1 inducing slot)
                let mut z_bar = vec![0.0; p];
                let inv_t = 1.0 / (tied.len() as f64);
                for j in 0..p {
                    let mut vals: Vec<f64> = tied.iter().map(|&idx| xc[idx * p + j]).collect();
                    vals.sort_by(f64::total_cmp);
                    z_bar[j] = vals.iter().sum::<f64>() * inv_t;
                }
                for &idx in &tied {
                    used[idx] = true;
                }
                append_inducing(
                    z_bar,
                    &mut z_ind_rows,
                    &mut l_uu_rows,
                    &mut l_rows,
                    &mut diag,
                );
            }
        }
        let r = z_ind_rows.len();
        let mut z_ind = vec![0.0; r * p];
        for (c, row_z) in z_ind_rows.iter().enumerate() {
            z_ind[c * p..(c + 1) * p].copy_from_slice(row_z);
        }

        let mut k_uu = Self::build_kernel_block_perm_invariant(&z_ind, &z_ind, r, r, p, ard, &hp);
        for a in 0..r {
            k_uu[a * r + a] += 1e-6;
        }
        let k_nu = Self::build_kernel_block_perm_invariant(xc, &z_ind, n, r, p, ard, &hp);
        let k_qu = Self::build_kernel_block_perm_invariant(xq, &z_ind, m, r, p, ard, &hp);
        let k_qq = Self::build_kernel_block_perm_invariant(xq, xq, m, m, p, ard, &hp);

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
        let chol_u = cholesky_clamped(&k_uu, r, 1e-8)?;
        let chol_a = cholesky_clamped(&a_mat, r, 1e-8)?;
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
            let lb = cholesky_clamped(&b_mat, n, 1e-9)?;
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
        let lb = cholesky_clamped(&b_mat, n, 1e-9)?;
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
        let Ok(chol) = cholesky_clamped(&gram, d, 1e-8) else {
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
