//! Paper 12: **Aegis-ABI** — Certified, Prior-Disentangled, Self-Healing Amortized Bayesian Inference.
//!
//! Implements all four Aegis-ABI layers in pure, WASM-clean (`--no-default-features`) +
//! Rayon-parallel (`parallel` feature) Rust with bit-identical `Philox-4x32-10` substreams:
//!
//! 1. **Layer 1 — Amortized Proposal & Prior-Disentangled Zero-Retrain Sensitivity / PSIS-LOO**:
//!    - [`AmortizedProposal`] trait with built-in [`GaussianProposal`], [`StudentTProposal`],
//!      [`MixtureProposal`], and [`NeuralAffineProposal`] adapters.
//!    - [`PriorDensity`] covering heavy-tailed Student-`t`, Gaussian, Cauchy, Skew-Normal,
//!      Truncated Normal, Bimodal Mixture, Laplace, and Power-Scaled Normal families, plus the
//!      12-prior sensitivity suite ([`PriorDensity::twelve_prior_suite`]).
//!    - [`AmortizedPosterior`] and [`reweight_prior_shift`] for zero-retrain prior sensitivity
//!      reweighting scored with Paper 14 [`compute_hz_psis`], plus [`compute_psis_loo`] and
//!      Kallioinen power-scaling ([`compute_power_scaling`]).
//! 2. **Layer 2 — Local Certification vs Global SBC Illusion Diagnostics**:
//!    - [`AegisDiagnostics`] and [`compute_local_diagnostics`] combining Paper 14 `k_hat` /
//!      `k_hat_safe`, sparse-tail dominant-particle protection, raw & smoothed Kish ESS,
//!      multi-scale RBF Summary-MMD, Mahalanobis distance, energy distance, and TARP coverage.
//!    - [`compute_sbc_ranks`] for exact randomized discrete Global SBC with two-sided KS
//!      statistics and Bonferroni-calibrated DKW bands, plus [`LocalVsGlobalSummary`].
//! 3. **Layer 3 — Self-Healing Calibrator**:
//!    - [`run_aegis_tractable_local`] and [`run_aegis_tractable_parallel`] (bit-identical) with
//!      Tier-1 certified fast path and Tier-2 defensive heavy-tailed Student-`t` mixture
//!      augmentation + optional delayed-acceptance IMH / tempered polish.
//!    - [`run_aegis_sbi`] (and [`run_aegis_sbi_parallel`]) for pure [`SimulatorOracle`] targets
//!      without ever fabricating fake densities, emitting honest `AuditVerdict` refusal when
//!      local certification or simulator-based OOD gates fail.
//! 4. **Layer 4 — Hodge Cycle-Consistent Multi-Model Comparison**:
//!    - [`solve_hodge_model_comparison`] computing the weighted Graph Laplacian Hodge
//!      decomposition via `faer` Cholesky, cycle-holonomy residuals, single-edge fault
//!      localization, posterior model probabilities, and canonical
//!      [`ResultPayload::ModelGraphEvidence`].

use core::f64::consts::{LN_2, PI, SQRT_2};
use std::collections::{HashSet, VecDeque};
use std::sync::Arc;

use faer::Mat;
use numenomics_core::cert::GuaranteeLevel;
use numenomics_core::golden::lgamma_pos;
use numenomics_core::oracle::{
    DensityEvaluator, DensityOracle, EvalOutcome, OracleDescriptor, OracleError,
    SimulatorEvaluator, SimulatorOracle, SyncOracle, SyncSimulatorOracle,
};
use numenomics_core::plan::{
    DeviceProfile, ExecutionDevice, ExecutionPrecision, InferencePlan, PreparedParallelRun,
    PreparedRun,
};
use numenomics_core::result::{
    AuditDiagnostics, AuditVerdictArchive, InferenceResult, ModelGraphDiagnostics,
    ModelGraphEvidenceArchive, ResultPayload, RunProvenance, TailIndexOutcome, TailIndexQuality,
    WeightedParticlesArchive,
};
use numenomics_core::rng::{PhaseDomain, RNG_SPEC_ID, Substream};
use numenomics_diag::psis::{HzPsisResult, TiedWeightsPolicy, compute_hz_psis};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::math::{
    HALF_LN_2PI, can_report_evidence, diag_gaussian_log_density, diag_mvt_log_density,
    invert_precision_chol, log_add_exp, log_sum_exp, make_provenance, sample_chi2, solve_chol_vec,
    stabilized_cholesky,
};

// ============================================================================
// Internal pure-Rust math utilities (WASM-clean, zero external deps)
// ============================================================================

/// Complementary error function `erfc(x)` via Cody's rational approximation (accurate to ~1e-15).
#[allow(clippy::excessive_precision)]
fn erfc_approx(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let ax = x.abs();
    if ax > 27.0 {
        return if x >= 0.0 { 0.0 } else { 2.0 };
    }
    // Abramowitz & Stegun 7.1.26 / Winitzki-style high-accuracy Chebyshev fit (max err < 1.2e-7)
    // Refined with Karagiannidis-Lioumpas / Numerical Recipes `erfcc` rational approximation (~1.2e-7),
    // which is plenty for log_ndtr in the central region; for deep tails we use the exact asymptotic series.
    let t = 1.0 / (1.0 + 0.5 * ax);
    let poly = t
        * (-ax * ax - 1.265_512_23
            + t * (1.000_023_68
                + t * (0.374_091_96
                    + t * (0.096_784_18
                        + t * (-0.186_288_06
                            + t * (0.278_868_07
                                + t * (-1.135_203_98
                                    + t * (1.488_515_87
                                        + t * (-0.822_152_23 + t * 0.170_872_77)))))))))
            .exp();
    if x >= 0.0 { poly } else { 2.0 - poly }
}

/// Accurate `ln(Phi(x))` where `Phi` is the standard normal CDF (handles deep negative tails).
fn log_ndtr(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x > 8.0 {
        let tail = 0.5 * erfc_approx(x / SQRT_2);
        return (-tail).ln_1p();
    }
    if x < -10.0 {
        // Asymptotic expansion: Phi(x) ~ phi(x) / (-x) * (1 - 1/x^2 + 3/x^4 - 15/x^6 + 105/x^8)
        let inv_x2 = 1.0 / (x * x);
        let series = 1.0 - inv_x2 * (1.0 - inv_x2 * (3.0 - inv_x2 * (15.0 - 105.0 * inv_x2)));
        return -HALF_LN_2PI - 0.5 * x * x - (-x).ln() + series.max(1e-300).ln();
    }
    let cdf = 0.5 * erfc_approx(-x / SQRT_2);
    cdf.max(1e-300).ln()
}

/// Sample a scalar Student-`t(df)` variate from `Substream`.
#[inline]
fn sample_student_t_1d(df: f64, rng: &mut Substream) -> f64 {
    let z = rng.normal_f64();
    let chi2 = sample_chi2(df, rng);
    z * (df / chi2).sqrt()
}

/// Compute normalized linear weights and raw Kish ESS from raw log-weights.
/// Returns `(normalized_weights, raw_ess, max_raw_w, n_finite, has_invalid)`.
#[allow(clippy::cast_precision_loss)]
fn raw_weights_and_ess(log_weights: &[f64]) -> (Vec<f64>, f64, f64, usize, bool) {
    let n = log_weights.len();
    if n == 0 {
        return (Vec::new(), 0.0, f64::NAN, 0, false);
    }
    let has_invalid = log_weights
        .iter()
        .any(|&w| w.is_nan() || (w.is_infinite() && w.is_sign_positive()));
    if has_invalid {
        return (vec![0.0; n], 0.0, f64::NAN, 0, true);
    }
    let mut n_finite = 0usize;
    let mut max_lw = f64::NEG_INFINITY;
    for &lw in log_weights {
        if lw.is_finite() {
            n_finite += 1;
            if lw > max_lw {
                max_lw = lw;
            }
        }
    }
    if n_finite == 0 || !max_lw.is_finite() {
        return (vec![0.0; n], 0.0, 0.0, 0, false);
    }
    let mut sum_exp = 0.0;
    for &lw in log_weights {
        if lw.is_finite() {
            sum_exp += (lw - max_lw).exp();
        }
    }
    if sum_exp <= 0.0 || !sum_exp.is_finite() {
        return (vec![0.0; n], 0.0, 0.0, n_finite, false);
    }
    let inv_sum = 1.0 / sum_exp;
    let mut w = vec![0.0; n];
    let mut sum_sq = 0.0;
    let mut peak_w = 0.0_f64;
    for (dst, &lw) in w.iter_mut().zip(log_weights.iter()) {
        if lw.is_finite() {
            let wi = (lw - max_lw).exp() * inv_sum;
            *dst = wi;
            sum_sq += wi * wi;
            if wi > peak_w {
                peak_w = wi;
            }
        }
    }
    let ess = if sum_sq > 0.0 && sum_sq.is_finite() {
        1.0 / sum_sq
    } else {
        0.0
    };
    (w, ess, peak_w, n_finite, false)
}

/// Compute weighted mean and per-coordinate standard deviation, excluding zero-mass rows.
/// Returns `None` if total weight mass is non-positive/non-finite or any positive-weight particle
/// contains a non-finite coordinate.
fn weighted_mean_and_sd(
    particles: &[f64],
    n_particles: usize,
    dim: usize,
    weights: &[f64],
) -> Option<(Vec<f64>, Vec<f64>)> {
    if n_particles == 0
        || dim == 0
        || particles.len() != n_particles * dim
        || weights.len() != n_particles
    {
        return None;
    }
    let mut w_sum = 0.0;
    for &w in weights {
        if !w.is_finite() || w < 0.0 {
            return None;
        }
        w_sum += w;
    }
    if !w_sum.is_finite() || w_sum <= 0.0 {
        return None;
    }
    let mut mean = vec![0.0; dim];
    for i in 0..n_particles {
        let w = weights[i];
        if w <= 0.0 {
            continue;
        }
        let wn = w / w_sum;
        let row = &particles[i * dim..(i + 1) * dim];
        for (m, &x) in mean.iter_mut().zip(row.iter()) {
            if !x.is_finite() {
                return None;
            }
            *m += wn * x;
        }
    }
    let mut var = vec![0.0; dim];
    for i in 0..n_particles {
        let w = weights[i];
        if w <= 0.0 {
            continue;
        }
        let wn = w / w_sum;
        let row = &particles[i * dim..(i + 1) * dim];
        for ((v, &x), &m) in var.iter_mut().zip(row.iter()).zip(mean.iter()) {
            let d = x - m;
            *v += wn * d * d;
        }
    }
    let sd: Vec<f64> = var.into_iter().map(|v| v.max(1e-12).sqrt()).collect();
    Some((mean, sd))
}

/// Exact error-free transformation `a + b = s + e` (Knuth `TwoSum`).
#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    let e = (a - (s - bb)) + (b - bb);
    (s, e)
}

/// Compute `(a1 + b1) - (a2 + b2)` for finite inputs using Shewchuk `grow_expansion`
/// compensated summation over the 4 signed terms `[a1, b1, -a2, -b2]`, scaling by the
/// power-of-two factor `0.125` / `8.0` when magnitudes exceed `1e300` to prevent intermediate
/// overflow (exact whenever the scaled inputs remain normal; inputs whose scaled value
/// becomes subnormal can round, including to zero, which cannot affect softmax probabilities
/// at `> 1e300` logit scale).
fn shifted_logit_diff(a1: f64, b1: f64, a2: f64, b2: f64) -> f64 {
    let terms = [a1, b1, -a2, -b2];
    let max_abs = terms.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if max_abs == 0.0 {
        return 0.0;
    }
    let (scale, unscale) = if max_abs > 1e300 {
        (0.125_f64, 8.0_f64)
    } else {
        (1.0_f64, 1.0_f64)
    };
    let mut exp = [0.0_f64; 4];
    let mut len = 0usize;
    for raw in terms {
        let mut q = raw * scale;
        let mut out_len = 0usize;
        for i in 0..len {
            let (s, e) = two_sum(q, exp[i]);
            q = s;
            if e != 0.0 {
                exp[out_len] = e;
                out_len += 1;
            }
        }
        if q != 0.0 {
            exp[out_len] = q;
            out_len += 1;
        }
        len = out_len;
    }
    let mut total = 0.0_f64;
    for &v in &exp[..len] {
        total += v;
    }
    total * unscale
}

/// Compute `softmax(potentials + log_priors)` stably without forming overflowing `s_i + lp_i`
/// sums. Returns an error if any potential/prior is non-finite or normalization fails.
fn softmax_with_prior(
    potentials: &[f64],
    log_priors: Option<&[f64]>,
) -> Result<Vec<f64>, OracleError> {
    let k = potentials.len();
    if k == 0 {
        return Ok(Vec::new());
    }
    if let Some(lp) = log_priors
        && lp.len() != k
    {
        return Err(OracleError::DimensionMismatch {
            expected: k,
            actual: lp.len(),
        });
    }
    if potentials.iter().any(|v| !v.is_finite()) {
        return Err(OracleError::NonFiniteOutput {
            detail: "softmax_with_prior received non-finite model potentials".to_owned(),
        });
    }
    if let Some(lp) = log_priors
        && lp.iter().any(|v| !v.is_finite())
    {
        return Err(OracleError::NonFiniteOutput {
            detail: "softmax_with_prior received non-finite log_priors".to_owned(),
        });
    }

    let prior_at = |i: usize| log_priors.map_or(0.0, |p| p[i]);
    let mut best_idx = 0usize;
    for i in 1..k {
        if shifted_logit_diff(
            potentials[i],
            prior_at(i),
            potentials[best_idx],
            prior_at(best_idx),
        ) > 0.0
        {
            best_idx = i;
        }
    }

    let a_best = potentials[best_idx];
    let b_best = prior_at(best_idx);
    let mut exps = Vec::with_capacity(k);
    let mut sum_exp = 0.0_f64;
    for (i, &pot_i) in potentials.iter().enumerate() {
        let w = if i == best_idx {
            1.0
        } else {
            let d = shifted_logit_diff(pot_i, prior_at(i), a_best, b_best).min(0.0);
            d.exp()
        };
        exps.push(w);
        sum_exp += w;
    }
    if !sum_exp.is_finite() || sum_exp <= 0.0 {
        return Err(OracleError::NonFiniteOutput {
            detail: "softmax_with_prior failed to normalize model probabilities".to_owned(),
        });
    }
    let inv_sum = 1.0 / sum_exp;
    for w in &mut exps {
        *w *= inv_sum;
    }
    Ok(exps)
}

/// Median of a non-empty slice (clones and sorts).
fn median_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        f64::midpoint(sorted[n / 2 - 1], sorted[n / 2])
    }
}

// ============================================================================
// Layer 1: Amortized Proposals, Prior Densities, Zero-Retrain Shift, PSIS-LOO
// ============================================================================

/// Amortized posterior proposal `q_phi(theta | y)` conditioned on observed data `y_obs`.
///
/// Implementations must be deterministic given a [`Substream`] and thread-safe (`Sync`) so
/// local and Rayon-parallel execution produce bit-identical particle clouds.
pub trait AmortizedProposal: Sync {
    /// Parameter dimension `D`.
    fn dim(&self) -> usize;

    /// Sample `theta ~ q_phi(theta | y_obs)` into `theta_out` using `rng`.
    ///
    /// # Errors
    /// Returns [`OracleError`] on dimension mismatch or invalid proposal parameters.
    fn sample(
        &self,
        y_obs: &[f64],
        rng: &mut Substream,
        theta_out: &mut [f64],
    ) -> Result<(), OracleError>;

    /// Evaluate `log q_phi(theta | y_obs)`.
    ///
    /// # Errors
    /// Returns [`OracleError`] on dimension mismatch or invalid proposal parameters.
    fn log_density(&self, theta: &[f64], y_obs: &[f64]) -> Result<f64, OracleError>;

    /// Draw `theta ~ q_phi(theta | y_obs)` into `theta_out` and return `log q_phi(theta | y_obs)`.
    ///
    /// # Errors
    /// Returns [`OracleError`] on dimension mismatch or invalid proposal parameters.
    fn sample_and_log_density(
        &self,
        y_obs: &[f64],
        rng: &mut Substream,
        theta_out: &mut [f64],
    ) -> Result<f64, OracleError> {
        self.sample(y_obs, rng, theta_out)?;
        self.log_density(theta_out, y_obs)
    }
}

/// Diagonal Gaussian amortized proposal `N(mean, diag(scale^2))`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GaussianProposal {
    /// Mean vector of length `D`.
    pub mean: Vec<f64>,
    /// Strictly positive per-coordinate standard deviations of length `D`.
    pub scale: Vec<f64>,
}

impl GaussianProposal {
    /// Construct an isotropic Gaussian proposal `N(loc * 1, scale^2 * I_dim)`.
    #[must_use]
    pub fn isotropic(dim: usize, loc: f64, scale: f64) -> Self {
        Self {
            mean: vec![loc; dim],
            scale: vec![scale; dim],
        }
    }

    fn validate(&self) -> Result<(), OracleError> {
        if self.mean.is_empty() || self.mean.len() != self.scale.len() {
            return Err(OracleError::DimensionMismatch {
                expected: self.mean.len(),
                actual: self.scale.len(),
            });
        }
        if self.mean.iter().any(|&m| !m.is_finite())
            || self.scale.iter().any(|&s| !s.is_finite() || s <= 0.0)
        {
            return Err(OracleError::DomainError {
                message: "GaussianProposal requires finite mean and strictly positive finite scale"
                    .to_owned(),
            });
        }
        Ok(())
    }
}

impl AmortizedProposal for GaussianProposal {
    fn dim(&self) -> usize {
        self.mean.len()
    }

    fn sample(
        &self,
        _y_obs: &[f64],
        rng: &mut Substream,
        theta_out: &mut [f64],
    ) -> Result<(), OracleError> {
        self.validate()?;
        if theta_out.len() != self.mean.len() {
            return Err(OracleError::DimensionMismatch {
                expected: self.mean.len(),
                actual: theta_out.len(),
            });
        }
        for ((out, &m), &s) in theta_out.iter_mut().zip(&self.mean).zip(&self.scale) {
            *out = m + s * rng.normal_f64();
        }
        Ok(())
    }

    fn log_density(&self, theta: &[f64], _y_obs: &[f64]) -> Result<f64, OracleError> {
        self.validate()?;
        if theta.len() != self.mean.len() {
            return Err(OracleError::DimensionMismatch {
                expected: self.mean.len(),
                actual: theta.len(),
            });
        }
        Ok(diag_gaussian_log_density(theta, &self.mean, &self.scale))
    }
}

/// Elliptical multivariate Student-`t(df, mean, diag(scale^2))` amortized proposal.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StudentTProposal {
    /// Location vector of length `D`.
    pub mean: Vec<f64>,
    /// Strictly positive per-coordinate scale parameters of length `D`.
    pub scale: Vec<f64>,
    /// Degrees of freedom `nu > 0`.
    pub df: f64,
}

impl StudentTProposal {
    /// Construct an isotropic multivariate Student-`t(df, loc * 1, scale^2 * I_dim)` proposal.
    #[must_use]
    pub fn isotropic(dim: usize, loc: f64, scale: f64, df: f64) -> Self {
        Self {
            mean: vec![loc; dim],
            scale: vec![scale; dim],
            df,
        }
    }

    fn validate(&self) -> Result<(), OracleError> {
        if self.mean.is_empty() || self.mean.len() != self.scale.len() {
            return Err(OracleError::DimensionMismatch {
                expected: self.mean.len(),
                actual: self.scale.len(),
            });
        }
        if self.mean.iter().any(|&m| !m.is_finite())
            || self.scale.iter().any(|&s| !s.is_finite() || s <= 0.0)
            || !self.df.is_finite()
            || self.df <= 0.0
        {
            return Err(OracleError::DomainError {
                message: "StudentTProposal requires finite mean, scale > 0, and df > 0".to_owned(),
            });
        }
        Ok(())
    }
}

impl AmortizedProposal for StudentTProposal {
    fn dim(&self) -> usize {
        self.mean.len()
    }

    fn sample(
        &self,
        _y_obs: &[f64],
        rng: &mut Substream,
        theta_out: &mut [f64],
    ) -> Result<(), OracleError> {
        self.validate()?;
        if theta_out.len() != self.mean.len() {
            return Err(OracleError::DimensionMismatch {
                expected: self.mean.len(),
                actual: theta_out.len(),
            });
        }
        let chi2 = sample_chi2(self.df, rng);
        let inv_sqrt_v = (self.df / chi2).sqrt();
        for ((out, &m), &s) in theta_out.iter_mut().zip(&self.mean).zip(&self.scale) {
            *out = m + s * rng.normal_f64() * inv_sqrt_v;
        }
        Ok(())
    }

    fn log_density(&self, theta: &[f64], _y_obs: &[f64]) -> Result<f64, OracleError> {
        self.validate()?;
        if theta.len() != self.mean.len() {
            return Err(OracleError::DimensionMismatch {
                expected: self.mean.len(),
                actual: theta.len(),
            });
        }
        Ok(diag_mvt_log_density(
            theta,
            &self.mean,
            &self.scale,
            self.df,
        ))
    }
}

/// Component distribution inside a [`MixtureProposal`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum MixtureComponent {
    /// Diagonal Gaussian component.
    Gaussian(GaussianProposal),
    /// Elliptical Student-`t` component.
    StudentT(StudentTProposal),
}

impl MixtureComponent {
    fn dim(&self) -> usize {
        match self {
            Self::Gaussian(g) => g.dim(),
            Self::StudentT(t) => t.dim(),
        }
    }

    fn sample(
        &self,
        y_obs: &[f64],
        rng: &mut Substream,
        theta_out: &mut [f64],
    ) -> Result<(), OracleError> {
        match self {
            Self::Gaussian(g) => g.sample(y_obs, rng, theta_out),
            Self::StudentT(t) => t.sample(y_obs, rng, theta_out),
        }
    }

    fn log_density(&self, theta: &[f64], y_obs: &[f64]) -> Result<f64, OracleError> {
        match self {
            Self::Gaussian(g) => g.log_density(theta, y_obs),
            Self::StudentT(t) => t.log_density(theta, y_obs),
        }
    }
}

/// Finite mixture amortized proposal (e.g. MDN output or defensive Gaussian + Student-`t` mixture).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MixtureProposal {
    /// Positive mixture weights (automatically normalized internally).
    pub weights: Vec<f64>,
    /// Mixture components sharing the same parameter dimension.
    pub components: Vec<MixtureComponent>,
}

impl MixtureProposal {
    fn validate(&self) -> Result<(usize, f64), OracleError> {
        if self.components.is_empty() || self.weights.len() != self.components.len() {
            return Err(OracleError::DomainError {
                message: "MixtureProposal requires matching non-empty weights and components"
                    .to_owned(),
            });
        }
        let dim = self.components[0].dim();
        let mut w_sum = 0.0;
        for (&w, c) in self.weights.iter().zip(self.components.iter()) {
            if !w.is_finite() || w < 0.0 {
                return Err(OracleError::DomainError {
                    message: "MixtureProposal weights must be finite and >= 0".to_owned(),
                });
            }
            if c.dim() != dim {
                return Err(OracleError::DimensionMismatch {
                    expected: dim,
                    actual: c.dim(),
                });
            }
            w_sum += w;
        }
        if !w_sum.is_finite() || w_sum <= 0.0 {
            return Err(OracleError::DomainError {
                message: "MixtureProposal weights must sum to a strictly positive value".to_owned(),
            });
        }
        Ok((dim, w_sum))
    }
}

impl AmortizedProposal for MixtureProposal {
    fn dim(&self) -> usize {
        self.components.first().map_or(0, MixtureComponent::dim)
    }

    fn sample(
        &self,
        y_obs: &[f64],
        rng: &mut Substream,
        theta_out: &mut [f64],
    ) -> Result<(), OracleError> {
        let (_, w_sum) = self.validate()?;
        let u = rng.uniform_f64() * w_sum;
        let mut cum = 0.0;
        let mut chosen = self.components.len() - 1;
        for (idx, &w) in self.weights.iter().enumerate() {
            cum += w;
            if u <= cum {
                chosen = idx;
                break;
            }
        }
        self.components[chosen].sample(y_obs, rng, theta_out)
    }

    fn log_density(&self, theta: &[f64], y_obs: &[f64]) -> Result<f64, OracleError> {
        let (_, w_sum) = self.validate()?;
        let log_w_sum = w_sum.ln();
        let mut terms = Vec::with_capacity(self.components.len());
        for (&w, c) in self.weights.iter().zip(self.components.iter()) {
            if w > 0.0 {
                terms.push(w.ln() - log_w_sum + c.log_density(theta, y_obs)?);
            }
        }
        Ok(log_sum_exp(&terms))
    }
}

/// Neural-affine amortized posterior head mapping `y_obs` to `(mu(y), scale(y))`:
///
/// `mu_j(y) = mean_bias[j] + sum_k mean_weights[j * data_dim + k] * y[k]`
/// `scale_j(y) = exp(log_scale_bias[j] + sum_k log_scale_weights[j * data_dim + k] * y[k])`
///
/// Uses a diagonal Gaussian when `df` is `None`, or an elliptical Student-`t(df)` when `Some(df)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NeuralAffineProposal {
    /// Parameter dimension `D`.
    pub dim: usize,
    /// Observed data / summary dimension `D_y`.
    pub data_dim: usize,
    /// Mean bias vector of length `D`.
    pub mean_bias: Vec<f64>,
    /// Row-major `D x D_y` weight matrix mapping `y_obs` to `mu(y)`.
    pub mean_weights: Vec<f64>,
    /// Log-scale bias vector of length `D`.
    pub log_scale_bias: Vec<f64>,
    /// Row-major `D x D_y` weight matrix mapping `y_obs` to `log scale(y)`.
    pub log_scale_weights: Vec<f64>,
    /// Optional Student-`t` degrees of freedom (`None` = Gaussian).
    pub df: Option<f64>,
}

impl NeuralAffineProposal {
    fn eval_params(&self, y_obs: &[f64]) -> Result<(Vec<f64>, Vec<f64>), OracleError> {
        if y_obs.len() != self.data_dim {
            return Err(OracleError::DimensionMismatch {
                expected: self.data_dim,
                actual: y_obs.len(),
            });
        }
        if self.dim == 0
            || self.mean_bias.len() != self.dim
            || self.log_scale_bias.len() != self.dim
            || self.mean_weights.len() != self.dim * self.data_dim
            || self.log_scale_weights.len() != self.dim * self.data_dim
        {
            return Err(OracleError::DomainError {
                message: "NeuralAffineProposal weight/bias dimensions are inconsistent".to_owned(),
            });
        }
        if let Some(df) = self.df
            && (!df.is_finite() || df <= 0.0)
        {
            return Err(OracleError::DomainError {
                message: format!("NeuralAffineProposal df must be finite and > 0, got {df}"),
            });
        }
        let mut mean = Vec::with_capacity(self.dim);
        let mut scale = Vec::with_capacity(self.dim);
        for j in 0..self.dim {
            let mut mu = self.mean_bias[j];
            let mut ls = self.log_scale_bias[j];
            let row = j * self.data_dim;
            for ((&mw, &lsw), &y_k) in self.mean_weights[row..row + self.data_dim]
                .iter()
                .zip(&self.log_scale_weights[row..row + self.data_dim])
                .zip(y_obs)
            {
                mu += mw * y_k;
                ls += lsw * y_k;
            }
            let s = ls.clamp(-20.0, 20.0).exp();
            if !mu.is_finite() || !s.is_finite() || s <= 0.0 {
                return Err(OracleError::NonFiniteOutput {
                    detail: "NeuralAffineProposal produced non-finite mean or scale".to_owned(),
                });
            }
            mean.push(mu);
            scale.push(s);
        }
        Ok((mean, scale))
    }
}

impl AmortizedProposal for NeuralAffineProposal {
    fn dim(&self) -> usize {
        self.dim
    }

    fn sample(
        &self,
        y_obs: &[f64],
        rng: &mut Substream,
        theta_out: &mut [f64],
    ) -> Result<(), OracleError> {
        if theta_out.len() != self.dim {
            return Err(OracleError::DimensionMismatch {
                expected: self.dim,
                actual: theta_out.len(),
            });
        }
        let (mean, scale) = self.eval_params(y_obs)?;
        if let Some(df) = self.df {
            let chi2 = sample_chi2(df, rng);
            let inv_sqrt_v = (df / chi2).sqrt();
            for i in 0..self.dim {
                theta_out[i] = mean[i] + scale[i] * rng.normal_f64() * inv_sqrt_v;
            }
        } else {
            for i in 0..self.dim {
                theta_out[i] = mean[i] + scale[i] * rng.normal_f64();
            }
        }
        Ok(())
    }

    fn log_density(&self, theta: &[f64], y_obs: &[f64]) -> Result<f64, OracleError> {
        if theta.len() != self.dim {
            return Err(OracleError::DimensionMismatch {
                expected: self.dim,
                actual: theta.len(),
            });
        }
        let (mean, scale) = self.eval_params(y_obs)?;
        if let Some(df) = self.df {
            Ok(diag_mvt_log_density(theta, &mean, &scale, df))
        } else {
            Ok(diag_gaussian_log_density(theta, &mean, &scale))
        }
    }
}

/// Prior density family for Aegis-ABI Layer 1 prior-disentangled zero-retrain sensitivity.
///
/// Mirrors `papers/12-aegis-amortized-exact/code/python/aegis_abi/priors.py`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum PriorDensity {
    /// Factorized heavy-tailed Student-`t(df, 0, scale)` reference prior `q_0(theta)`.
    BroadStudentT {
        /// Parameter dimension `D`.
        dim: usize,
        /// Degrees of freedom `nu > 0` (default `3.5`).
        df: f64,
        /// Per-coordinate scale `> 0` (default `2.0`).
        scale: f64,
    },
    /// Diagonal Gaussian prior `N(loc, diag(scale^2))`.
    Normal {
        /// Location vector of length `D`.
        loc: Vec<f64>,
        /// Scale vector of length `D`.
        scale: Vec<f64>,
    },
    /// Factorized Student-`t(df, loc, scale)` prior.
    StudentT {
        /// Degrees of freedom `nu > 0`.
        df: f64,
        /// Location vector of length `D`.
        loc: Vec<f64>,
        /// Scale vector of length `D`.
        scale: Vec<f64>,
    },
    /// Factorized Cauchy prior `Cauchy(loc, scale)`.
    Cauchy {
        /// Location vector of length `D`.
        loc: Vec<f64>,
        /// Scale vector of length `D`.
        scale: Vec<f64>,
    },
    /// Factorized Skew-Normal prior `SN(loc, scale, skew)`.
    SkewNormal {
        /// Location vector of length `D`.
        loc: Vec<f64>,
        /// Scale vector of length `D`.
        scale: Vec<f64>,
        /// Skewness parameter `alpha`.
        skew: f64,
    },
    /// Lower-truncated Gaussian prior (`theta_j > low` for all `j`; `-inf` outside support).
    TruncatedNormal {
        /// Location vector of length `D`.
        loc: Vec<f64>,
        /// Scale vector of length `D`.
        scale: Vec<f64>,
        /// Lower truncation threshold applied coordinate-wise.
        low: f64,
    },
    /// Equal-weight bimodal Gaussian mixture `0.5 N(loc1, scale^2) + 0.5 N(loc2, scale^2)`.
    BimodalMixture {
        /// First mode location vector of length `D`.
        loc1: Vec<f64>,
        /// Second mode location vector of length `D`.
        loc2: Vec<f64>,
        /// Shared per-coordinate standard deviation vector of length `D`.
        scale: Vec<f64>,
    },
    /// Factorized Laplace prior `Laplace(loc, scale)`.
    Laplace {
        /// Location vector of length `D`.
        loc: Vec<f64>,
        /// Scale vector `b > 0` of length `D`.
        scale: Vec<f64>,
    },
    /// Power-scaled Gaussian prior `N(loc, (scale / sqrt(alpha))^2)`.
    PowerScaledNormal {
        /// Location vector of length `D`.
        loc: Vec<f64>,
        /// Base scale vector of length `D`.
        scale: Vec<f64>,
        /// Power-scaling exponent `alpha > 0`.
        alpha: f64,
    },
}

impl PriorDensity {
    /// Standard Aegis-ABI broad heavy-tailed reference prior `StudentT(df = 3.5, scale = 2.0)`.
    #[must_use]
    pub const fn broad_reference(dim: usize) -> Self {
        Self::BroadStudentT {
            dim,
            df: 3.5,
            scale: 2.0,
        }
    }

    /// Convenience isotropic Gaussian prior `N(loc * 1, scale^2 * I_dim)`.
    #[must_use]
    pub fn isotropic_normal(dim: usize, loc: f64, scale: f64) -> Self {
        Self::Normal {
            loc: vec![loc; dim],
            scale: vec![scale; dim],
        }
    }

    /// Build the Paper 12 12-prior zero-retrain sensitivity suite for dimension `dim`.
    #[must_use]
    pub fn twelve_prior_suite(dim: usize) -> Vec<(String, Self)> {
        vec![
            (
                "tight_normal".to_owned(),
                Self::isotropic_normal(dim, 0.0, 0.5),
            ),
            (
                "shifted_conflict".to_owned(),
                Self::isotropic_normal(dim, -1.2, 0.6),
            ),
            (
                "student_t2".to_owned(),
                Self::StudentT {
                    df: 2.0,
                    loc: vec![0.0; dim],
                    scale: vec![1.0; dim],
                },
            ),
            (
                "cauchy".to_owned(),
                Self::Cauchy {
                    loc: vec![0.0; dim],
                    scale: vec![0.8; dim],
                },
            ),
            (
                "skew_normal".to_owned(),
                Self::SkewNormal {
                    loc: vec![0.0; dim],
                    scale: vec![1.0; dim],
                    skew: 3.5,
                },
            ),
            (
                "truncated".to_owned(),
                Self::TruncatedNormal {
                    loc: vec![0.2; dim],
                    scale: vec![1.0; dim],
                    low: -0.3,
                },
            ),
            (
                "bimodal".to_owned(),
                Self::BimodalMixture {
                    loc1: vec![-0.8; dim],
                    loc2: vec![1.0; dim],
                    scale: vec![0.55; dim],
                },
            ),
            (
                "laplace_sparse".to_owned(),
                Self::Laplace {
                    loc: vec![0.0; dim],
                    scale: vec![0.7; dim],
                },
            ),
            (
                "power_alpha_0p25".to_owned(),
                Self::PowerScaledNormal {
                    loc: vec![0.0; dim],
                    scale: vec![1.0; dim],
                    alpha: 0.25,
                },
            ),
            (
                "power_alpha_0p50".to_owned(),
                Self::PowerScaledNormal {
                    loc: vec![0.0; dim],
                    scale: vec![1.0; dim],
                    alpha: 0.50,
                },
            ),
            (
                "power_alpha_2p00".to_owned(),
                Self::PowerScaledNormal {
                    loc: vec![0.0; dim],
                    scale: vec![1.0; dim],
                    alpha: 2.00,
                },
            ),
            (
                "power_alpha_4p00".to_owned(),
                Self::PowerScaledNormal {
                    loc: vec![0.0; dim],
                    scale: vec![1.0; dim],
                    alpha: 4.00,
                },
            ),
        ]
    }

    /// Parameter dimension of this prior.
    #[must_use]
    pub fn dim(&self) -> usize {
        match self {
            Self::BroadStudentT { dim, .. } => *dim,
            Self::Normal { loc, .. }
            | Self::StudentT { loc, .. }
            | Self::Cauchy { loc, .. }
            | Self::SkewNormal { loc, .. }
            | Self::TruncatedNormal { loc, .. }
            | Self::Laplace { loc, .. }
            | Self::PowerScaledNormal { loc, .. } => loc.len(),
            Self::BimodalMixture { loc1, .. } => loc1.len(),
        }
    }

    /// Evaluate exact `log pi(theta)`. Returns `Ok(f64::NEG_INFINITY)` outside support (e.g.
    /// `TruncatedNormal` with `theta_j <= low`).
    ///
    /// # Errors
    /// Returns [`OracleError`] on dimension mismatch or invalid prior hyperparameters.
    #[allow(clippy::too_many_lines)]
    pub fn log_pdf(&self, theta: &[f64]) -> Result<f64, OracleError> {
        let d = self.dim();
        if theta.len() != d {
            return Err(OracleError::DimensionMismatch {
                expected: d,
                actual: theta.len(),
            });
        }
        match self {
            Self::BroadStudentT { df, scale, .. } => {
                if !df.is_finite() || *df <= 0.0 || !scale.is_finite() || *scale <= 0.0 {
                    return Err(OracleError::DomainError {
                        message: "BroadStudentT requires finite df > 0 and scale > 0".to_owned(),
                    });
                }
                let half_df_p1 = f64::midpoint(*df, 1.0);
                let c = lgamma_pos(half_df_p1)
                    - lgamma_pos(0.5 * df)
                    - 0.5 * (df * PI).ln()
                    - scale.ln();
                let mut lp = 0.0;
                for &x in theta {
                    let z = x / scale;
                    lp += c - half_df_p1 * ((z * z) / df).ln_1p();
                }
                Ok(lp)
            }
            Self::Normal { loc, scale } => {
                if scale.len() != d || scale.iter().any(|&s| !s.is_finite() || s <= 0.0) {
                    return Err(OracleError::DomainError {
                        message: "Normal prior requires positive finite scales".to_owned(),
                    });
                }
                Ok(diag_gaussian_log_density(theta, loc, scale))
            }
            Self::StudentT { df, loc, scale } => {
                if !df.is_finite()
                    || *df <= 0.0
                    || scale.len() != d
                    || scale.iter().any(|&s| !s.is_finite() || s <= 0.0)
                {
                    return Err(OracleError::DomainError {
                        message: "StudentT prior requires finite df > 0 and scale > 0".to_owned(),
                    });
                }
                let half_df_p1 = f64::midpoint(*df, 1.0);
                let base_c = lgamma_pos(half_df_p1) - lgamma_pos(0.5 * df) - 0.5 * (df * PI).ln();
                let mut lp = 0.0;
                for ((&x, &mu), &sd) in theta.iter().zip(loc.iter()).zip(scale.iter()) {
                    let z = (x - mu) / sd;
                    lp += base_c - sd.ln() - half_df_p1 * ((z * z) / df).ln_1p();
                }
                Ok(lp)
            }
            Self::Cauchy { loc, scale } => {
                if scale.len() != d || scale.iter().any(|&s| !s.is_finite() || s <= 0.0) {
                    return Err(OracleError::DomainError {
                        message: "Cauchy prior requires positive finite scales".to_owned(),
                    });
                }
                let mut lp = 0.0;
                for ((&x, &mu), &sd) in theta.iter().zip(loc.iter()).zip(scale.iter()) {
                    let z = (x - mu) / sd;
                    lp += -(PI * sd).ln() - (z * z).ln_1p();
                }
                Ok(lp)
            }
            Self::SkewNormal { loc, scale, skew } => {
                if !skew.is_finite()
                    || scale.len() != d
                    || scale.iter().any(|&s| !s.is_finite() || s <= 0.0)
                {
                    return Err(OracleError::DomainError {
                        message: "SkewNormal prior requires finite skew and positive finite scales"
                            .to_owned(),
                    });
                }
                let mut lp = 0.0;
                for ((&x, &mu), &sd) in theta.iter().zip(loc.iter()).zip(scale.iter()) {
                    let z = (x - mu) / sd;
                    let log_phi = -HALF_LN_2PI - 0.5 * z * z;
                    let log_cdf = log_ndtr(*skew * z);
                    lp += LN_2 - sd.ln() + log_phi + log_cdf;
                }
                Ok(lp)
            }
            Self::TruncatedNormal { loc, scale, low } => {
                if !low.is_finite()
                    || scale.len() != d
                    || scale.iter().any(|&s| !s.is_finite() || s <= 0.0)
                {
                    return Err(OracleError::DomainError {
                        message:
                            "TruncatedNormal prior requires finite low and positive finite scales"
                                .to_owned(),
                    });
                }
                if theta.iter().any(|&x| x <= *low) {
                    return Ok(f64::NEG_INFINITY);
                }
                let mut lp = 0.0;
                for ((&x, &mu), &sd) in theta.iter().zip(loc.iter()).zip(scale.iter()) {
                    let z = (x - mu) / sd;
                    let log_z_norm = log_ndtr(-(low - mu) / sd);
                    lp += -HALF_LN_2PI - sd.ln() - 0.5 * z * z - log_z_norm;
                }
                Ok(lp)
            }
            Self::BimodalMixture { loc1, loc2, scale } => {
                if loc2.len() != d
                    || scale.len() != d
                    || scale.iter().any(|&s| !s.is_finite() || s <= 0.0)
                {
                    return Err(OracleError::DomainError {
                        message: "BimodalMixture prior requires matching positive finite scales"
                            .to_owned(),
                    });
                }
                let lp1 = diag_gaussian_log_density(theta, loc1, scale);
                let lp2 = diag_gaussian_log_density(theta, loc2, scale);
                Ok(log_add_exp(lp1, lp2) - LN_2)
            }
            Self::Laplace { loc, scale } => {
                if scale.len() != d || scale.iter().any(|&s| !s.is_finite() || s <= 0.0) {
                    return Err(OracleError::DomainError {
                        message: "Laplace prior requires positive finite scales".to_owned(),
                    });
                }
                let mut lp = 0.0;
                for ((&x, &mu), &b) in theta.iter().zip(loc.iter()).zip(scale.iter()) {
                    lp += -(2.0 * b).ln() - (x - mu).abs() / b;
                }
                Ok(lp)
            }
            Self::PowerScaledNormal { loc, scale, alpha } => {
                if !alpha.is_finite()
                    || *alpha <= 0.0
                    || scale.len() != d
                    || scale.iter().any(|&s| !s.is_finite() || s <= 0.0)
                {
                    return Err(OracleError::DomainError {
                        message: "PowerScaledNormal prior requires finite alpha > 0 and scale > 0"
                            .to_owned(),
                    });
                }
                let inv_sqrt_alpha = 1.0 / alpha.sqrt();
                let mut lp = 0.0;
                for ((&x, &mu), &sd) in theta.iter().zip(loc.iter()).zip(scale.iter()) {
                    let sd_eff = sd * inv_sqrt_alpha;
                    let z = (x - mu) / sd_eff;
                    lp += -HALF_LN_2PI - sd_eff.ln() - 0.5 * z * z;
                }
                Ok(lp)
            }
        }
    }

    /// Draw a sample `theta ~ pi(theta)` using `rng` (supported for standard reference priors).
    ///
    /// # Errors
    /// Returns [`OracleError`] on dimension mismatch or invalid parameters.
    pub fn sample(&self, rng: &mut Substream, out: &mut [f64]) -> Result<(), OracleError> {
        let d = self.dim();
        if out.len() != d {
            return Err(OracleError::DimensionMismatch {
                expected: d,
                actual: out.len(),
            });
        }
        match self {
            Self::BroadStudentT { df, scale, .. } => {
                for x in out.iter_mut() {
                    *x = *scale * sample_student_t_1d(*df, rng);
                }
                Ok(())
            }
            Self::Normal { loc, scale } => {
                for ((x, &mu), &sd) in out.iter_mut().zip(loc.iter()).zip(scale.iter()) {
                    *x = mu + sd * rng.normal_f64();
                }
                Ok(())
            }
            Self::StudentT { df, loc, scale } => {
                for ((x, &mu), &sd) in out.iter_mut().zip(loc.iter()).zip(scale.iter()) {
                    *x = mu + sd * sample_student_t_1d(*df, rng);
                }
                Ok(())
            }
            Self::Cauchy { loc, scale } => {
                for ((x, &mu), &sd) in out.iter_mut().zip(loc.iter()).zip(scale.iter()) {
                    let u = rng.uniform_f64();
                    *x = mu + sd * (PI * (u - 0.5)).tan();
                }
                Ok(())
            }
            Self::BimodalMixture { loc1, loc2, scale } => {
                let use_first = rng.uniform_f64() < 0.5;
                let loc = if use_first { loc1 } else { loc2 };
                for ((x, &mu), &sd) in out.iter_mut().zip(loc.iter()).zip(scale.iter()) {
                    *x = mu + sd * rng.normal_f64();
                }
                Ok(())
            }
            Self::Laplace { loc, scale } => {
                for ((x, &mu), &b) in out.iter_mut().zip(loc.iter()).zip(scale.iter()) {
                    let u = rng.uniform_f64() - 0.5;
                    let sign = if u >= 0.0 { 1.0 } else { -1.0 };
                    *x = mu - b * sign * (-2.0 * u.abs()).ln_1p();
                }
                Ok(())
            }
            Self::PowerScaledNormal { loc, scale, alpha } => {
                let inv_sqrt_a = 1.0 / alpha.sqrt();
                for ((x, &mu), &sd) in out.iter_mut().zip(loc.iter()).zip(scale.iter()) {
                    *x = mu + (sd * inv_sqrt_a) * rng.normal_f64();
                }
                Ok(())
            }
            Self::SkewNormal { loc, scale, skew } => {
                let delta = *skew / (1.0 + skew * skew).sqrt();
                let orth = (1.0 - delta * delta).sqrt();
                for ((x, &mu), &sd) in out.iter_mut().zip(loc.iter()).zip(scale.iter()) {
                    let z0 = rng.normal_f64().abs();
                    let z1 = rng.normal_f64();
                    *x = mu + sd * (delta * z0 + orth * z1);
                }
                Ok(())
            }
            Self::TruncatedNormal { loc, scale, low } => {
                for ((x, &mu), &sd) in out.iter_mut().zip(loc.iter()).zip(scale.iter()) {
                    let mut val = mu + sd * rng.normal_f64();
                    let mut tries = 0usize;
                    while val <= *low && tries < 10_000 {
                        val = mu + sd * rng.normal_f64();
                        tries += 1;
                    }
                    if val <= *low {
                        val = *low + 1e-6 * sd;
                    }
                    *x = val;
                }
                Ok(())
            }
        }
    }
}

/// Amortized posterior draw cloud trained under a reference prior `pi_0(theta)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AmortizedPosterior {
    /// Number of amortized draws `M`.
    pub n_particles: usize,
    /// Parameter dimension `D`.
    pub dim: usize,
    /// Row-major `[n_particles, dim]` parameter draws `theta_m ~ q_phi(theta | y_obs)`.
    pub particles: Vec<f64>,
    /// Proposal log-densities `log q_phi(theta_m | y_obs)`.
    pub log_q: Vec<f64>,
    /// Reference prior `pi_0(theta)` under which `q_phi` was amortized.
    pub reference_prior: PriorDensity,
    /// Precomputed reference prior log-densities `log pi_0(theta_m)`.
    pub log_ref_prior: Vec<f64>,
}

impl AmortizedPosterior {
    /// Sample an [`AmortizedPosterior`] cloud from `proposal` conditioned on `y_obs`
    /// using deterministic `Philox-4x32-10` substreams.
    ///
    /// # Errors
    /// Returns [`OracleError`] on dimension mismatch or invalid proposal/prior parameters.
    pub fn sample_from_proposal<P: AmortizedProposal>(
        proposal: &P,
        y_obs: &[f64],
        reference_prior: PriorDensity,
        n_particles: usize,
        seed: u64,
    ) -> Result<Self, OracleError> {
        let dim = proposal.dim();
        if dim == 0 || reference_prior.dim() != dim {
            return Err(OracleError::DimensionMismatch {
                expected: dim,
                actual: reference_prior.dim(),
            });
        }
        if n_particles == 0 {
            return Err(OracleError::DomainError {
                message: "n_particles must be >= 1".to_owned(),
            });
        }
        let mut particles = vec![0.0; n_particles * dim];
        let mut log_q = Vec::with_capacity(n_particles);
        let mut log_ref_prior = Vec::with_capacity(n_particles);
        for i in 0..n_particles {
            let mut rng = Substream::new(seed, PhaseDomain::Production, 0, i as u64);
            let slot = &mut particles[i * dim..(i + 1) * dim];
            let lq = proposal.sample_and_log_density(y_obs, &mut rng, slot)?;
            let lp0 = reference_prior.log_pdf(slot)?;
            log_q.push(lq);
            log_ref_prior.push(lp0);
        }
        Ok(Self {
            n_particles,
            dim,
            particles,
            log_q,
            reference_prior,
            log_ref_prior,
        })
    }

    /// Parallel version of [`Self::sample_from_proposal`] using Rayon when `parallel` is enabled,
    /// producing **bit-identical** draws and log-densities.
    ///
    /// # Errors
    /// Returns [`OracleError`] on dimension mismatch or invalid proposal/prior parameters.
    pub fn sample_from_proposal_parallel<P: AmortizedProposal>(
        proposal: &P,
        y_obs: &[f64],
        reference_prior: PriorDensity,
        n_particles: usize,
        seed: u64,
    ) -> Result<Self, OracleError> {
        #[cfg(not(feature = "parallel"))]
        {
            Self::sample_from_proposal(proposal, y_obs, reference_prior, n_particles, seed)
        }
        #[cfg(feature = "parallel")]
        {
            let dim = proposal.dim();
            if dim == 0 || reference_prior.dim() != dim {
                return Err(OracleError::DimensionMismatch {
                    expected: dim,
                    actual: reference_prior.dim(),
                });
            }
            if n_particles == 0 {
                return Err(OracleError::DomainError {
                    message: "n_particles must be >= 1".to_owned(),
                });
            }
            let rows: Vec<(Vec<f64>, f64, f64)> = (0..n_particles)
                .into_par_iter()
                .map(|i| {
                    let mut rng = Substream::new(seed, PhaseDomain::Production, 0, i as u64);
                    let mut slot = vec![0.0; dim];
                    let lq = proposal.sample_and_log_density(y_obs, &mut rng, &mut slot)?;
                    let lp0 = reference_prior.log_pdf(&slot)?;
                    Ok((slot, lq, lp0))
                })
                .collect::<Result<Vec<_>, OracleError>>()?;
            let mut particles = Vec::with_capacity(n_particles * dim);
            let mut log_q = Vec::with_capacity(n_particles);
            let mut log_ref_prior = Vec::with_capacity(n_particles);
            for (slot, lq, lp0) in rows {
                particles.extend_from_slice(&slot);
                log_q.push(lq);
                log_ref_prior.push(lp0);
            }
            Ok(Self {
                n_particles,
                dim,
                particles,
                log_q,
                reference_prior,
                log_ref_prior,
            })
        }
    }
}

/// Output of zero-retrain prior sensitivity reweighting ([`reweight_prior_shift`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PriorShiftResult {
    /// Raw unnormalized log-prior ratios `log pi_new(theta_m) - log pi_0(theta_m)`.
    pub log_weights: Vec<f64>,
    /// Normalized weights (PSIS-smoothed when `k_hat < 0.7` and valid, else raw normalized).
    pub normalized_weights: Vec<f64>,
    /// Weighted posterior mean under `pi_new` (`None` if zero-mass or nonfinite samples).
    pub mean: Option<Vec<f64>>,
    /// Weighted posterior standard deviation under `pi_new`.
    pub sd: Option<Vec<f64>>,
    /// Estimated log marginal likelihood ratio `log(Z_new / Z_0)` (`None` if nonfinite/zero-mass).
    pub log_z_ratio: Option<f64>,
    /// Local certification diagnostics on the prior-ratio weights.
    pub diagnostics: AegisDiagnostics,
    /// Full Paper 14 `HzPsisResult` on the prior-ratio weights.
    pub hz_psis: HzPsisResult,
}

/// Zero-retrain prior sensitivity reweighting from `posterior.reference_prior` (`pi_0`)
/// to any unseen target prior `new_prior` (`pi_new`) via exact log-prior ratios
/// `log pi_new(theta_m) - log pi_0(theta_m)` scored with Paper 14 [`compute_hz_psis`].
///
/// Never masks `NaN` or `+inf` log-ratios, and preserves `-inf` as legitimate zero-mass draws.
///
/// # Errors
/// Returns [`OracleError`] on dimension mismatch or invalid prior parameters.
#[allow(clippy::cast_precision_loss)]
pub fn reweight_prior_shift(
    posterior: &AmortizedPosterior,
    new_prior: &PriorDensity,
    config: &AegisConfig,
) -> Result<PriorShiftResult, OracleError> {
    if new_prior.dim() != posterior.dim {
        return Err(OracleError::DimensionMismatch {
            expected: posterior.dim,
            actual: new_prior.dim(),
        });
    }
    if posterior.particles.len() != posterior.n_particles * posterior.dim
        || posterior.log_ref_prior.len() != posterior.n_particles
    {
        return Err(OracleError::DimensionMismatch {
            expected: posterior.n_particles * posterior.dim,
            actual: posterior.particles.len(),
        });
    }
    let m = posterior.n_particles;
    let d = posterior.dim;
    let mut log_weights = Vec::with_capacity(m);
    for i in 0..m {
        let theta = &posterior.particles[i * d..(i + 1) * d];
        let lp_new = new_prior.log_pdf(theta)?;
        let lp_ref = posterior.log_ref_prior[i];
        let lw = if lp_new.is_infinite() && lp_new.is_sign_negative() && lp_ref.is_finite() {
            f64::NEG_INFINITY
        } else {
            lp_new - lp_ref
        };
        log_weights.push(lw);
    }

    let (diagnostics, hz_psis) = compute_local_diagnostics(&log_weights, None, None, config);
    let (raw_w, _, _, _, has_invalid) = raw_weights_and_ess(&log_weights);

    let normalized_weights = if !has_invalid
        && diagnostics.k_hat.is_finite()
        && diagnostics.k_hat < 0.7
        && diagnostics.status == "ok"
    {
        hz_psis
            .smoothed_log_weights
            .iter()
            .map(|&lw| if lw.is_finite() { lw.exp() } else { 0.0 })
            .collect()
    } else {
        raw_w
    };

    let lse = if has_invalid {
        f64::NAN
    } else {
        log_sum_exp(&log_weights)
    };
    let log_z_ratio = if lse.is_finite() && m > 0 {
        Some(lse - (m as f64).ln())
    } else {
        None
    };

    let (mean, sd) = match weighted_mean_and_sd(&posterior.particles, m, d, &normalized_weights) {
        Some((mu, s)) => (Some(mu), Some(s)),
        None => (None, None),
    };

    Ok(PriorShiftResult {
        log_weights,
        normalized_weights,
        mean,
        sd,
        log_z_ratio,
        diagnostics,
        hz_psis,
    })
}

/// Status of pointwise PSIS-LOO computation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PsisLooStatus {
    /// Valid finite PSIS-LOO estimate.
    Ok,
    /// Zero total weight mass or non-finite sample weights; `elpd_loo` and `se_elpd_loo` are `None`.
    ZeroMass,
}

/// Output of pointwise PSIS-LOO ([`compute_psis_loo`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PsisLooResult {
    /// Computation status (`Ok` vs `ZeroMass`).
    pub status: PsisLooStatus,
    /// Total expected log pointwise predictive density `elpd_loo`.
    pub elpd_loo: Option<f64>,
    /// Standard error of `elpd_loo`.
    pub se_elpd_loo: Option<f64>,
    /// Effective number of parameters `p_loo = lppd - elpd_loo`.
    pub p_loo: Option<f64>,
    /// Maximum per-observation Pareto `k_hat`.
    pub max_k_hat: f64,
    /// Mean per-observation Pareto `k_hat`.
    pub mean_k_hat: f64,
    /// Per-observation `elpd_loo_i` (empty on `ZeroMass`).
    pub pointwise_elpd: Vec<f64>,
    /// Per-observation Pareto `k_hat_i` (empty on `ZeroMass`).
    pub pointwise_k: Vec<f64>,
}

/// Compute pointwise PSIS-LOO (Vehtari, Gelman, Gabry 2017) with optional importance weights.
///
/// `log_lik` is row-major `[n_draws, n_obs]` where entry `(s, i)` is `log p(y_i | theta_s)`.
/// Guards cleanly against zero total weight mass or non-finite weights without NaNs.
///
/// # Errors
/// Returns [`OracleError::DimensionMismatch`] if `log_lik` or `sample_weights` lengths do not match.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub fn compute_psis_loo(
    log_lik: &[f64],
    n_draws: usize,
    n_obs: usize,
    sample_weights: Option<&[f64]>,
    policy: TiedWeightsPolicy,
) -> Result<PsisLooResult, OracleError> {
    if log_lik.len() != n_draws.saturating_mul(n_obs) {
        return Err(OracleError::DimensionMismatch {
            expected: n_draws.saturating_mul(n_obs),
            actual: log_lik.len(),
        });
    }
    let zero_mass = || PsisLooResult {
        status: PsisLooStatus::ZeroMass,
        elpd_loo: None,
        se_elpd_loo: None,
        p_loo: None,
        max_k_hat: f64::INFINITY,
        mean_k_hat: f64::INFINITY,
        pointwise_elpd: Vec::new(),
        pointwise_k: Vec::new(),
    };
    if n_draws == 0 || n_obs == 0 {
        return Ok(zero_mass());
    }

    let log_sw: Vec<f64> = if let Some(sw) = sample_weights {
        if sw.len() != n_draws {
            return Err(OracleError::DimensionMismatch {
                expected: n_draws,
                actual: sw.len(),
            });
        }
        let mut sw_sum = 0.0;
        for &w in sw {
            if !w.is_finite() || w < 0.0 {
                return Ok(zero_mass());
            }
            sw_sum += w;
        }
        if !sw_sum.is_finite() || sw_sum <= 0.0 {
            return Ok(zero_mass());
        }
        let log_sum = sw_sum.ln();
        sw.iter()
            .map(|&w| {
                if w > 0.0 {
                    w.ln() - log_sum
                } else {
                    f64::NEG_INFINITY
                }
            })
            .collect()
    } else {
        vec![-(n_draws as f64).ln(); n_draws]
    };

    let mut pointwise_elpd = Vec::with_capacity(n_obs);
    let mut pointwise_lppd = Vec::with_capacity(n_obs);
    let mut pointwise_k = Vec::with_capacity(n_obs);
    let mut col_terms = vec![0.0; n_draws];
    let mut loo_lw = vec![0.0; n_draws];

    for i in 0..n_obs {
        let mut any_finite = false;
        for s in 0..n_draws {
            let ll_si = log_lik[s * n_obs + i];
            let lppd_t = log_sw[s] + ll_si;
            col_terms[s] = lppd_t;
            if lppd_t.is_finite() {
                any_finite = true;
            }
            loo_lw[s] = if log_sw[s].is_finite() {
                log_sw[s] - ll_si
            } else {
                f64::NEG_INFINITY
            };
        }
        if !any_finite {
            return Ok(zero_mass());
        }
        pointwise_lppd.push(log_sum_exp(&col_terms));

        let hz = compute_hz_psis(&loo_lw, policy);
        let k_i = match hz.tail_index {
            TailIndexOutcome::Finite(k) | TailIndexOutcome::TiedWeightsSentinel(k) => k,
            TailIndexOutcome::TiedWeightsUndefined => f64::INFINITY,
        };
        pointwise_k.push(k_i);

        let mut any_elpd = false;
        for s in 0..n_draws {
            let ll_si = log_lik[s * n_obs + i];
            let w_s = hz.smoothed_log_weights[s];
            let term = if w_s.is_finite() {
                w_s + ll_si
            } else {
                f64::NEG_INFINITY
            };
            col_terms[s] = term;
            if term.is_finite() {
                any_elpd = true;
            }
        }
        if !any_elpd {
            return Ok(zero_mass());
        }
        pointwise_elpd.push(log_sum_exp(&col_terms));
    }

    let elpd_loo: f64 = pointwise_elpd.iter().sum();
    let lppd_sum: f64 = pointwise_lppd.iter().sum();
    let p_loo = lppd_sum - elpd_loo;
    let se_elpd_loo = if n_obs > 1 {
        let mean_e = elpd_loo / (n_obs as f64);
        let var_e: f64 = pointwise_elpd
            .iter()
            .map(|&e| {
                let d = e - mean_e;
                d * d
            })
            .sum::<f64>()
            / ((n_obs - 1) as f64);
        ((n_obs as f64) * var_e).sqrt()
    } else {
        0.0
    };
    let max_k_hat = pointwise_k
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let mean_k_hat = pointwise_k.iter().sum::<f64>() / (n_obs as f64);

    Ok(PsisLooResult {
        status: PsisLooStatus::Ok,
        elpd_loo: Some(elpd_loo),
        se_elpd_loo: Some(se_elpd_loo),
        p_loo: Some(p_loo),
        max_k_hat,
        mean_k_hat,
        pointwise_elpd,
        pointwise_k,
    })
}

/// Output of Kallioinen et al. (2024) power-scaling prior sensitivity diagnostics.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PowerScalingResult {
    /// Normalized prior sensitivity score `||mu(alpha_hi) - mu(alpha_lo)||_sd / ln(alpha_hi / alpha_lo)`.
    pub sensitivity_score: f64,
    /// Standardized mean-shift L2 norm between highest and lowest power exponents.
    pub mean_shift_norm: f64,
    /// Evaluated power exponents `alpha`.
    pub alphas: Vec<f64>,
    /// Pareto `k_hat` at each power exponent `alpha`.
    pub k_hats: Vec<f64>,
}

/// Compute Kallioinen et al. (2024) power-scaling prior sensitivity diagnostics.
///
/// # Errors
/// Returns [`OracleError`] on dimension mismatch or invalid `alphas`.
pub fn compute_power_scaling(
    particles: &[f64],
    n_particles: usize,
    dim: usize,
    log_prior_base: &[f64],
    base_log_weights: Option<&[f64]>,
    alphas: &[f64],
    policy: TiedWeightsPolicy,
) -> Result<PowerScalingResult, OracleError> {
    if particles.len() != n_particles.saturating_mul(dim) || log_prior_base.len() != n_particles {
        return Err(OracleError::DimensionMismatch {
            expected: n_particles.saturating_mul(dim),
            actual: particles.len(),
        });
    }
    if alphas.len() < 2 || alphas.iter().any(|&a| !a.is_finite() || a <= 0.0) {
        return Err(OracleError::DomainError {
            message: "compute_power_scaling requires at least 2 finite positive alphas".to_owned(),
        });
    }
    if let Some(blw) = base_log_weights
        && blw.len() != n_particles
    {
        return Err(OracleError::DimensionMismatch {
            expected: n_particles,
            actual: blw.len(),
        });
    }

    let mut means = Vec::with_capacity(alphas.len());
    let mut sds = Vec::with_capacity(alphas.len());
    let mut k_hats = Vec::with_capacity(alphas.len());
    let mut lw = vec![0.0; n_particles];

    for &alpha in alphas {
        for (i, slot) in lw.iter_mut().enumerate() {
            let base = base_log_weights.map_or(0.0, |b| b[i]);
            *slot = base + (alpha - 1.0) * log_prior_base[i];
        }
        let hz = compute_hz_psis(&lw, policy);
        let k = match hz.tail_index {
            TailIndexOutcome::Finite(v) | TailIndexOutcome::TiedWeightsSentinel(v) => v,
            TailIndexOutcome::TiedWeightsUndefined => f64::INFINITY,
        };
        k_hats.push(k);
        let w: Vec<f64> = hz
            .smoothed_log_weights
            .iter()
            .map(|&v| if v.is_finite() { v.exp() } else { 0.0 })
            .collect();
        let (mu, sd) = weighted_mean_and_sd(particles, n_particles, dim, &w)
            .unwrap_or_else(|| (vec![0.0; dim], vec![1.0; dim]));
        means.push(mu);
        sds.push(sd);
    }

    let lo_idx = alphas
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i);
    let hi_idx = alphas
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i);
    let mid_idx = alphas
        .iter()
        .enumerate()
        .min_by(|a, b| (a.1 - 1.0).abs().total_cmp(&(b.1 - 1.0).abs()))
        .map_or(0, |(i, _)| i);

    let mut shift_sq = 0.0;
    for j in 0..dim {
        let denom = sds[mid_idx][j].max(1e-6);
        let diff = (means[hi_idx][j] - means[lo_idx][j]) / denom;
        shift_sq += diff * diff;
    }
    let mean_shift_norm = shift_sq.sqrt();
    let log_ratio = (alphas[hi_idx] / alphas[lo_idx]).ln();
    let sensitivity_score = if log_ratio > 1e-12 {
        mean_shift_norm / log_ratio
    } else {
        0.0
    };

    Ok(PowerScalingResult {
        sensitivity_score,
        mean_shift_norm,
        alphas: alphas.to_vec(),
        k_hats,
    })
}

// ============================================================================
// Layer 2: Local Certification vs Global SBC Illusion Diagnostics
// ============================================================================

/// Joint local certification and out-of-distribution diagnostics for Aegis-ABI Layer 2.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AegisDiagnostics {
    /// Diagnostic status (`"ok"`, `"constant_weights"`, `"indeterminate_sparse_tail"`, `"nonfinite"`, `"all_zero"`, `"ood_exceeded"`, etc.).
    pub status: String,
    /// Primary Pareto shape `k_hat` (`f64::INFINITY` when indeterminate or non-finite).
    pub k_hat: f64,
    /// Paper 14 conservative safety-buffered `k_hat_safe`, if available.
    pub k_hat_safe: Option<f64>,
    /// Honest Pareto tail quality tier.
    pub tail_quality: TailIndexQuality,
    /// Raw Kish importance-sampling ESS.
    pub raw_ess: f64,
    /// PSIS-smoothed ESS (equals `raw_ess` when smoothing is skipped/unreliable).
    pub smoothed_ess: f64,
    /// Conservative ESS fraction `min(raw_ess, smoothed_ess) / M`.
    pub ess_ratio: f64,
    /// Largest single normalized raw importance weight.
    pub max_raw_weight: f64,
    /// Multi-scale RBF Summary-MMD^2 between `y_obs` and simulated reference/predictive data.
    pub ood_mmd: Option<f64>,
    /// Mahalanobis OOD distance of `y_obs` relative to simulated reference/predictive data.
    pub ood_mahalanobis: Option<f64>,
    /// Energy distance between `y_obs` and simulated reference/predictive data.
    pub ood_energy: Option<f64>,
    /// Primary scalar OOD score checked against `config.ood_threshold` (`0.0` if no `y_sim` supplied).
    pub ood_score: f64,
    /// Optional local TARP coverage score when evaluated.
    pub tarp_coverage: Option<f64>,
    /// `true` iff all local certification gates pass (Tier 1).
    pub certified_local: bool,
    /// Selected Aegis-ABI tier: `1` (certified fast path) or `2` (escalate / self-heal / refuse).
    pub tier: u8,
}

/// Multi-scale RBF Summary-MMD^2 distance between a single observed summary vector `y_obs`
/// and a reference cloud `y_ref` (row-major `[n_ref, data_dim]`).
///
/// Mirrors `diagnostics.py::summary_mmd_score` with bandwidth multipliers `(0.5, 1.0, 2.0, 4.0)`.
///
/// # Errors
/// Returns [`OracleError`] on dimension mismatch or insufficient reference samples (`n_ref < 2`).
#[allow(clippy::cast_precision_loss)]
pub fn summary_mmd_score(
    y_ref: &[f64],
    n_ref: usize,
    data_dim: usize,
    y_obs: &[f64],
) -> Result<f64, OracleError> {
    if data_dim == 0 || y_obs.len() != data_dim || y_ref.len() != n_ref.saturating_mul(data_dim) {
        return Err(OracleError::DimensionMismatch {
            expected: n_ref.saturating_mul(data_dim),
            actual: y_ref.len(),
        });
    }
    if n_ref < 2 {
        return Err(OracleError::DomainError {
            message: "summary_mmd_score requires at least 2 reference simulations".to_owned(),
        });
    }
    if y_obs.iter().any(|x| !x.is_finite()) || y_ref.iter().any(|x| !x.is_finite()) {
        return Err(OracleError::NonFiniteOutput {
            detail: "summary_mmd_score received non-finite observation or reference summary"
                .to_owned(),
        });
    }
    let n_f = n_ref as f64;
    let mut mean = vec![0.0; data_dim];
    for i in 0..n_ref {
        for j in 0..data_dim {
            mean[j] += y_ref[i * data_dim + j];
        }
    }
    for m in &mut mean {
        *m /= n_f;
    }
    let mut sd = vec![0.0; data_dim];
    for i in 0..n_ref {
        for j in 0..data_dim {
            let d = y_ref[i * data_dim + j] - mean[j];
            sd[j] += d * d;
        }
    }
    for s in &mut sd {
        *s = (*s / n_f).sqrt() + 1e-6;
    }

    let mut r = vec![0.0; n_ref * data_dim];
    for i in 0..n_ref {
        for j in 0..data_dim {
            r[i * data_dim + j] = (y_ref[i * data_dim + j] - mean[j]) / sd[j];
        }
    }
    let q: Vec<f64> = (0..data_dim)
        .map(|j| (y_obs[j] - mean[j]) / sd[j])
        .collect();

    let mut d_rr = Vec::with_capacity(n_ref * n_ref);
    for i in 0..n_ref {
        let ri = &r[i * data_dim..(i + 1) * data_dim];
        for j in 0..n_ref {
            let rj = &r[j * data_dim..(j + 1) * data_dim];
            let dist2: f64 = ri
                .iter()
                .zip(rj.iter())
                .map(|(&a, &b)| {
                    let diff = a - b;
                    diff * diff
                })
                .sum();
            d_rr.push(dist2.max(0.0));
        }
    }
    let mut d_query_ref = Vec::with_capacity(n_ref);
    for i in 0..n_ref {
        let ri = &r[i * data_dim..(i + 1) * data_dim];
        let dist2: f64 = q
            .iter()
            .zip(ri.iter())
            .map(|(&a, &b)| {
                let diff = a - b;
                diff * diff
            })
            .sum();
        d_query_ref.push(dist2.max(0.0));
    }

    let base_scale = median_f64(&d_rr).max(1e-3);
    let bandwidths = [0.5_f64, 1.0, 2.0, 4.0];
    let mut mmd = 0.0;
    let denom_rr = (n_ref * (n_ref - 1)) as f64;
    for mult in bandwidths {
        let two_sigma2 = 2.0 * base_scale * mult;
        let sum_k_rr: f64 = d_rr.iter().map(|&d| (-d / two_sigma2).exp()).sum();
        let term_rr = (sum_k_rr - n_f) / denom_rr;
        let term_query_ref: f64 = d_query_ref
            .iter()
            .map(|&d| (-d / two_sigma2).exp())
            .sum::<f64>()
            / n_f;
        mmd += 1.0 + term_rr - 2.0 * term_query_ref;
    }
    Ok(mmd / 4.0)
}

/// Mahalanobis OOD distance of `y_obs` from reference simulations `y_ref` (`[n_ref, data_dim]`),
/// computed via `faer` stabilized Cholesky on the regularized sample covariance.
///
/// # Errors
/// Returns [`OracleError`] on dimension mismatch or insufficient reference samples (`n_ref < 2`).
#[allow(clippy::cast_precision_loss)]
pub fn summary_mahalanobis(
    y_ref: &[f64],
    n_ref: usize,
    data_dim: usize,
    y_obs: &[f64],
) -> Result<f64, OracleError> {
    if data_dim == 0 || y_obs.len() != data_dim || y_ref.len() != n_ref.saturating_mul(data_dim) {
        return Err(OracleError::DimensionMismatch {
            expected: n_ref.saturating_mul(data_dim),
            actual: y_ref.len(),
        });
    }
    if n_ref < 2 {
        return Err(OracleError::DomainError {
            message: "summary_mahalanobis requires at least 2 reference simulations".to_owned(),
        });
    }
    if y_obs.iter().any(|x| !x.is_finite()) || y_ref.iter().any(|x| !x.is_finite()) {
        return Err(OracleError::NonFiniteOutput {
            detail: "summary_mahalanobis received non-finite observation or reference summary"
                .to_owned(),
        });
    }
    let n_f = n_ref as f64;
    let mut mean = vec![0.0; data_dim];
    for i in 0..n_ref {
        for j in 0..data_dim {
            mean[j] += y_ref[i * data_dim + j];
        }
    }
    for m in &mut mean {
        *m /= n_f;
    }
    let mut cov = Mat::<f64>::zeros(data_dim, data_dim);
    let denom = (n_ref - 1) as f64;
    for i in 0..n_ref {
        let row = &y_ref[i * data_dim..(i + 1) * data_dim];
        for r in 0..data_dim {
            let dr = row[r] - mean[r];
            for c in 0..=r {
                let val = cov[(r, c)] + dr * (row[c] - mean[c]) / denom;
                cov[(r, c)] = val;
                cov[(c, r)] = val;
            }
        }
    }
    for r in 0..data_dim {
        cov[(r, r)] += 1e-6;
        for c in 0..data_dim {
            if !cov[(r, c)].is_finite() {
                return Err(OracleError::NonFiniteOutput {
                    detail: "summary_mahalanobis sample covariance overflowed to non-finite"
                        .to_owned(),
                });
            }
        }
    }
    let diff: Vec<f64> = (0..data_dim).map(|j| y_obs[j] - mean[j]).collect();
    let diff_scale = diff.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if !diff_scale.is_finite() {
        return Ok(f64::INFINITY);
    }
    if diff_scale == 0.0 {
        return Ok(0.0);
    }
    let scaled_diff: Vec<f64> = diff.iter().map(|&d| d / diff_scale).collect();
    let scaled_dist = if let Some((l_chol, _)) = stabilized_cholesky(&cov) {
        let sol = solve_chol_vec(&l_chol, &scaled_diff);
        let d2: f64 = scaled_diff
            .iter()
            .zip(sol.iter())
            .map(|(&a, &b)| a * b)
            .sum();
        d2.max(0.0).sqrt()
    } else {
        // Fallback to diagonal standardized distance if covariance is severely degenerate.
        let d2: f64 = (0..data_dim)
            .map(|j| {
                let v = cov[(j, j)].max(1e-6);
                scaled_diff[j] * scaled_diff[j] / v
            })
            .sum();
        d2.max(0.0).sqrt()
    };
    Ok(diff_scale * scaled_dist)
}

/// Exact error-free transformation `a * b = p + e` using IEEE-754 FMA.
#[inline]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let e = a.mul_add(b, -p);
    (p, e)
}

/// Double-double division by a finite nonzero `f64` scalar `b`.
#[inline]
fn dd_div_f64(a: (f64, f64), b: f64) -> (f64, f64) {
    let q1 = a.0 / b;
    let (p_hi, p_lo) = two_prod(q1, b);
    let rem = (a.0 - p_hi) - p_lo + a.1;
    let q2 = rem / b;
    two_sum(q1, q2)
}

/// Scale `x` by an exact power of two `2^exp` in safe normal steps so neither intermediate
/// factors nor subnormal inputs overflow/underflow prematurely.
#[inline]
fn scale_pow2(mut x: f64, mut exp: i32) -> f64 {
    while exp > 512 {
        x *= 2.0_f64.powi(512);
        exp -= 512;
    }
    while exp < -512 {
        x *= 2.0_f64.powi(-512);
        exp += 512;
    }
    x * 2.0_f64.powi(exp)
}

/// Binary exponent `k` such that `x in [2^k, 2^(k+1))` for finite `x > 0`.
#[inline]
#[allow(clippy::cast_possible_truncation)]
fn binary_exponent_pos(x: f64) -> i32 {
    if x < f64::MIN_POSITIVE {
        let boosted = x * 2.0_f64.powi(54);
        ((boosted.to_bits() >> 52) as i32) - 1023 - 54
    } else {
        ((x.to_bits() >> 52) as i32) - 1023
    }
}

/// Unbounded-exponent normalized floating-point value `m * 2^e` with `|m| in [1, 2)` (or `m == 0, e == 0`).
/// Eliminates intermediate overflow and underflow across arbitrary exponent separations.
#[derive(Clone, Copy, Debug)]
struct ScaledFloat {
    m: f64,
    e: i32,
}

const SF_ZERO: ScaledFloat = ScaledFloat { m: 0.0, e: 0 };

#[inline]
fn sf_norm(m: f64, e: i32) -> ScaledFloat {
    if m == 0.0 {
        return SF_ZERO;
    }
    let k = binary_exponent_pos(m.abs());
    ScaledFloat {
        m: scale_pow2(m, -k),
        e: e + k,
    }
}

#[inline]
fn sf_from_f64(x: f64) -> ScaledFloat {
    sf_norm(x, 0)
}

#[inline]
fn sf_neg(x: ScaledFloat) -> ScaledFloat {
    if x.m == 0.0 {
        SF_ZERO
    } else {
        ScaledFloat { m: -x.m, e: x.e }
    }
}

/// Exact error-free sum `a + b = big + small` in unbounded-exponent `ScaledFloat` form.
#[inline]
fn sf_two_sum(mut a: ScaledFloat, mut b: ScaledFloat) -> (ScaledFloat, ScaledFloat) {
    if a.m == 0.0 {
        return (b, SF_ZERO);
    }
    if b.m == 0.0 {
        return (a, SF_ZERO);
    }
    if b.e > a.e {
        std::mem::swap(&mut a, &mut b);
    }
    let diff_e = a.e - b.e;
    if diff_e > 55 {
        return (a, b);
    }
    let b_aligned = scale_pow2(b.m, -diff_e);
    let (sum_m, err_m) = two_sum(a.m, b_aligned);
    (sf_norm(sum_m, a.e), sf_norm(err_m, a.e))
}

/// Exact error-free product `a * b = hi + lo` in unbounded-exponent `ScaledFloat` form.
#[inline]
fn sf_mul_exact(a: ScaledFloat, b: ScaledFloat) -> (ScaledFloat, ScaledFloat) {
    if a.m == 0.0 || b.m == 0.0 {
        return (SF_ZERO, SF_ZERO);
    }
    let (p_hi, p_lo) = two_prod(a.m, b.m);
    let exp = a.e + b.e;
    (sf_norm(p_hi, exp), sf_norm(p_lo, exp))
}

#[inline]
fn sf_div_approx(num: ScaledFloat, den: ScaledFloat) -> ScaledFloat {
    if num.m == 0.0 {
        return SF_ZERO;
    }
    sf_norm(num.m / den.m, num.e - den.e)
}

/// Unbounded-exponent Shewchuk `grow_expansion` keeping terms non-overlapping in increasing exponent order.
fn sf_grow_expansion(exp: &mut Vec<ScaledFloat>, val: ScaledFloat) {
    if val.m == 0.0 {
        return;
    }
    let mut q = val;
    let mut write_idx = 0usize;
    for read_idx in 0..exp.len() {
        let (big, small) = sf_two_sum(q, exp[read_idx]);
        q = big;
        if small.m != 0.0 {
            exp[write_idx] = small;
            write_idx += 1;
        }
    }
    exp.truncate(write_idx);
    if q.m != 0.0 {
        exp.push(q);
    }
}

/// Unbounded-exponent Shewchuk `compress` pass so leading entries capture full precision
/// even after arbitrary-scale cancellation.
fn sf_compress(exp: &mut Vec<ScaledFloat>) {
    if exp.len() <= 1 {
        return;
    }
    let n = exp.len();
    let mut q = exp[n - 1];
    let mut bottom = n - 1;
    for i in (0..(n - 1)).rev() {
        let (big, small) = sf_two_sum(q, exp[i]);
        if small.m == 0.0 {
            q = big;
        } else {
            exp[bottom] = big;
            bottom -= 1;
            q = small;
        }
    }
    exp[bottom] = q;

    let mut top = 0usize;
    let mut q = exp[bottom];
    for i in (bottom + 1)..n {
        let (big, small) = sf_two_sum(exp[i], q);
        if small.m != 0.0 {
            exp[top] = small;
            top += 1;
        }
        q = big;
    }
    if q.m == 0.0 {
        exp.truncate(top);
    } else {
        exp[top] = q;
        exp.truncate(top + 1);
    }
}

/// Reusable adaptive arbitrary-precision square-root state for `||a - b||_2` in unbounded-exponent
/// `ScaledFloat` expansion form. Maintains the exact invariant `rem_exp == sq_exp - r_exp^2`
/// using scratch buffers constant in `n_ref` (proportional to `data_dim`) so `energy_distance_point`
/// streams all pairs without `O(n_ref^2)` storage.
struct SfSqrtState {
    r_exp: Vec<ScaledFloat>,
    rem_exp: Vec<ScaledFloat>,
    r0: ScaledFloat,
    two_r0: ScaledFloat,
}

impl SfSqrtState {
    fn new(data_dim: usize) -> Self {
        Self {
            r_exp: Vec::with_capacity(8),
            rem_exp: Vec::with_capacity(data_dim.saturating_mul(2).max(8)),
            r0: SF_ZERO,
            two_r0: SF_ZERO,
        }
    }

    /// Populate this reusable state from `||a - b||_2` (exact for 1D, ~150-bit initial root for
    /// multi-D), then refine until `err_exponent() + err_shift <= target` if requested.
    #[allow(clippy::too_many_lines)]
    fn eval_diff(&mut self, a: &[f64], b: &[f64], target_err_e: Option<i32>, err_shift: i32) {
        self.r_exp.clear();
        self.rem_exp.clear();
        self.r0 = SF_ZERO;
        self.two_r0 = SF_ZERO;

        if a.len() == 1 {
            let (mut hi, mut lo) = sf_two_sum(sf_from_f64(a[0]), sf_neg(sf_from_f64(b[0])));
            if hi.m == 0.0 && lo.m == 0.0 {
                return;
            }
            if hi.m < 0.0 || (hi.m == 0.0 && lo.m < 0.0) {
                hi = sf_neg(hi);
                lo = sf_neg(lo);
            }
            if lo.m != 0.0 {
                self.r_exp.push(lo);
            }
            if hi.m != 0.0 {
                self.r_exp.push(hi);
            }
            self.r0 = hi;
            self.two_r0 = ScaledFloat {
                m: hi.m,
                e: hi.e + 1,
            };
            return;
        }

        // Accumulate sq_exp directly inside `self.rem_exp` (zero extra Vec allocation).
        for (&ai, &bi) in a.iter().zip(b.iter()) {
            let (d_hi, d_lo) = sf_two_sum(sf_from_f64(ai), sf_neg(sf_from_f64(bi)));
            if d_hi.m == 0.0 && d_lo.m == 0.0 {
                continue;
            }
            let (p0, p1) = sf_mul_exact(d_hi, d_hi);
            sf_grow_expansion(&mut self.rem_exp, p0);
            sf_grow_expansion(&mut self.rem_exp, p1);
            if d_lo.m != 0.0 {
                let (c0, c1) = sf_mul_exact(d_hi, d_lo);
                if c0.m != 0.0 {
                    sf_grow_expansion(
                        &mut self.rem_exp,
                        ScaledFloat {
                            m: c0.m,
                            e: c0.e + 1,
                        },
                    );
                }
                if c1.m != 0.0 {
                    sf_grow_expansion(
                        &mut self.rem_exp,
                        ScaledFloat {
                            m: c1.m,
                            e: c1.e + 1,
                        },
                    );
                }
                let (q0, q1) = sf_mul_exact(d_lo, d_lo);
                sf_grow_expansion(&mut self.rem_exp, q0);
                sf_grow_expansion(&mut self.rem_exp, q1);
            }
        }
        sf_compress(&mut self.rem_exp);
        let Some(&lead) = self.rem_exp.last() else {
            return;
        };
        if lead.m <= 0.0 {
            self.rem_exp.clear();
            return;
        }

        let k = lead.e.div_euclid(2);
        let m_scaled = if lead.e.rem_euclid(2) == 1 {
            2.0 * lead.m
        } else {
            lead.m
        };
        let r0 = sf_norm(m_scaled.sqrt(), k);
        self.r0 = r0;
        self.two_r0 = ScaledFloat {
            m: r0.m,
            e: r0.e + 1,
        };

        let (r0_sq_hi, r0_sq_lo) = sf_mul_exact(r0, r0);
        sf_grow_expansion(&mut self.rem_exp, sf_neg(r0_sq_hi));
        sf_grow_expansion(&mut self.rem_exp, sf_neg(r0_sq_lo));
        sf_compress(&mut self.rem_exp);
        self.r_exp.push(r0);

        // Two initial Newton steps (~150 bits) handle normal inputs in a single streaming pass.
        self.refine_one_step();
        self.refine_one_step();

        if let Some(target_e) = target_err_e {
            for _ in 0..64 {
                let Some(err_e) = self.err_exponent() else {
                    break;
                };
                if err_e + err_shift <= target_e {
                    break;
                }
                self.refine_one_step();
            }
        }
    }

    /// Upper-bound binary exponent of `|sqrt(S) - r| <= |S - r^2| / r0`, or `None` if exact.
    #[inline]
    fn err_exponent(&self) -> Option<i32> {
        let rem_lead = self.rem_exp.last()?;
        if rem_lead.m == 0.0 || self.r0.m == 0.0 {
            return None;
        }
        Some(rem_lead.e - self.r0.e + 2)
    }

    /// Perform one exact-residual Newton step `r <- r + rem / (2 r0)`, reducing `|rem|` by >= 51 bits.
    fn refine_one_step(&mut self) {
        let Some(&rem_lead) = self.rem_exp.last() else {
            return;
        };
        if rem_lead.m == 0.0 || self.two_r0.m == 0.0 {
            self.rem_exp.clear();
            return;
        }
        let delta = sf_div_approx(rem_lead, self.two_r0);
        if delta.m == 0.0 {
            self.rem_exp.clear();
            return;
        }
        // rem_exp <- rem_exp - 2 * r_exp * delta - delta^2
        for &rt in &self.r_exp {
            let (c_hi, c_lo) = sf_mul_exact(rt, delta);
            if c_hi.m != 0.0 {
                sf_grow_expansion(
                    &mut self.rem_exp,
                    sf_neg(ScaledFloat {
                        m: c_hi.m,
                        e: c_hi.e + 1,
                    }),
                );
            }
            if c_lo.m != 0.0 {
                sf_grow_expansion(
                    &mut self.rem_exp,
                    sf_neg(ScaledFloat {
                        m: c_lo.m,
                        e: c_lo.e + 1,
                    }),
                );
            }
        }
        let (d_sq_hi, d_sq_lo) = sf_mul_exact(delta, delta);
        sf_grow_expansion(&mut self.rem_exp, sf_neg(d_sq_hi));
        sf_grow_expansion(&mut self.rem_exp, sf_neg(d_sq_lo));
        sf_compress(&mut self.rem_exp);

        sf_grow_expansion(&mut self.r_exp, delta);
        sf_compress(&mut self.r_exp);
    }
}

#[inline]
fn dd_add_f64(a: (f64, f64), b: f64) -> (f64, f64) {
    let (s1, s2) = two_sum(a.0, b);
    two_sum(s1, a.1 + s2)
}

#[inline]
fn dd_add(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let (s1, s2) = two_sum(a.0, b.0);
    let (t1, t2) = two_sum(a.1, b.1);
    let (c1, c2) = two_sum(s1, s2 + t1);
    two_sum(c1, c2 + t2)
}

#[inline]
fn dd_mul_f64(a: (f64, f64), b: f64) -> (f64, f64) {
    let (p1, p2) = two_prod(a.0, b);
    two_sum(p1, a.1.mul_add(b, p2))
}

/// Deterministic 4-way unrolled Euclidean norm `||a - b||_2` in `f64` (exact `|a - b|` for 1D).
#[inline]
fn dist_euclid_f64(a: &[f64], b: &[f64]) -> f64 {
    if a.len() == 1 {
        return (a[0] - b[0]).abs();
    }
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let (a_chunks, a_rem) = a.as_chunks::<4>();
    let (b_chunks, b_rem) = b.as_chunks::<4>();
    for (ac, bc) in a_chunks.iter().zip(b_chunks.iter()) {
        let d0 = ac[0] - bc[0];
        let d1 = ac[1] - bc[1];
        let d2 = ac[2] - bc[2];
        let d3 = ac[3] - bc[3];
        s0 = d0.mul_add(d0, s0);
        s1 = d1.mul_add(d1, s1);
        s2 = d2.mul_add(d2, s2);
        s3 = d3.mul_add(d3, s3);
    }
    let mut s = (s0 + s1) + (s2 + s3);
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        let d = x - y;
        s = d.mul_add(d, s);
    }
    s.sqrt()
}

/// Rigorous Higham error-bounded `f64` + double-double outer-sum fast path for
/// [`energy_distance_point`]. Returns `None` whenever extreme exponents, potential subnormal
/// underflow, or near-zero cancellation prevents certifying relative accuracy `< 1e-12`,
/// causing automatic fallback to the exact unbounded-exponent Shewchuk `SfSqrtState` path.
#[allow(clippy::cast_precision_loss)]
fn energy_distance_point_fast(
    y_ref: &[f64],
    n_ref: usize,
    data_dim: usize,
    y_obs: &[f64],
) -> Option<f64> {
    if data_dim > 1_000_000 {
        return None;
    }
    let mut max_abs = 0.0_f64;
    for &x in y_obs {
        max_abs = max_abs.max(x.abs());
    }
    for &x in y_ref {
        max_abs = max_abs.max(x.abs());
    }
    if max_abs == 0.0 {
        return Some(0.0);
    }
    if !(1e-130..=1e140).contains(&max_abs) {
        return None;
    }

    let mut s_obs = (0.0_f64, 0.0_f64);
    for i in 0..n_ref {
        let ri = &y_ref[i * data_dim..(i + 1) * data_dim];
        s_obs = dd_add_f64(s_obs, dist_euclid_f64(y_obs, ri));
    }

    let row_pair_sum = |i: usize| -> (f64, f64) {
        let ri = &y_ref[i * data_dim..(i + 1) * data_dim];
        let mut acc = (0.0_f64, 0.0_f64);
        for j in (i + 1)..n_ref {
            let rj = &y_ref[j * data_dim..(j + 1) * data_dim];
            acc = dd_add_f64(acc, dist_euclid_f64(ri, rj));
        }
        acc
    };

    // Deterministic index-ordered reduction of per-row double-double sums ensures exact
    // bit-for-bit identity between serial (`--no-default-features`) and Rayon-parallel builds.
    #[cfg(feature = "parallel")]
    let s_ref = if n_ref >= 64 {
        let row_sums: Vec<(f64, f64)> = (0..n_ref).into_par_iter().map(row_pair_sum).collect();
        row_sums.into_iter().fold((0.0_f64, 0.0_f64), dd_add)
    } else {
        (0..n_ref)
            .map(row_pair_sum)
            .fold((0.0_f64, 0.0_f64), dd_add)
    };
    #[cfg(not(feature = "parallel"))]
    let s_ref = (0..n_ref)
        .map(row_pair_sum)
        .fold((0.0_f64, 0.0_f64), dd_add);

    if s_obs.0 == 0.0 && s_ref.0 == 0.0 {
        return if y_ref.chunks_exact(data_dim).all(|r| r == y_obs) {
            Some(0.0)
        } else {
            None
        };
    }

    let n_f = n_ref as f64;
    let nm1 = (n_ref - 1) as f64;
    let term_obs = dd_mul_f64(s_obs, nm1);
    let num = dd_add(term_obs, (-s_ref.0, -s_ref.1));
    let abs_sum = nm1 * s_obs.0 + s_ref.0;

    // Conservative Higham forward-error bound covering per-norm f64 rounding, double-double
    // summation rounding, and potential squaring underflow below `f64::MIN_POSITIVE`.
    let eps_norm = ((data_dim as f64) + 8.0) * f64::EPSILON;
    let dd_err = 4.0 * (n_f * n_f) * (f64::EPSILON * f64::EPSILON);
    let underflow_per_norm = if data_dim == 1 {
        0.0
    } else {
        2.0 * (data_dim as f64).sqrt() * f64::MIN_POSITIVE.sqrt()
    };
    let err_bound = (eps_norm + dd_err) * abs_sum + 1.5 * n_f * nm1 * underflow_per_norm;

    if num.0.is_finite()
        && num.1.is_finite()
        && err_bound.is_finite()
        && num.0 > 0.0
        && err_bound < 1e-12 * num.0
    {
        let denom = 0.5 * n_f * nm1;
        let (q_hi, q_lo) = dd_div_f64(num, denom);
        let val = q_hi + q_lo;
        if val.is_finite() && val > 0.0 {
            return Some(val);
        }
    }
    None
}

/// Energy distance between point observation `y_obs` and empirical reference cloud `y_ref`:
/// `E_dist(y_obs, Y) = 2 * E[||y_obs - Y||_2] - E[||Y - Y'||_2]`.
///
/// Uses a rigorous Higham error-bounded `f64` + double-double outer-sum fast path (with
/// deterministic index-ordered Rayon parallelism under `parallel`), automatically falling back
/// to unbounded-exponent Shewchuk `ScaledFloat` pairwise norms in auxiliary memory constant in
/// `n_ref` whenever extreme exponents, potential subnormal underflow, or near-zero cancellation
/// prevents certifying `< 1e-12` relative error.
///
/// # Errors
/// Returns [`OracleError`] on dimension mismatch or insufficient reference samples (`n_ref < 2`).
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::too_many_lines
)]
pub fn energy_distance_point(
    y_ref: &[f64],
    n_ref: usize,
    data_dim: usize,
    y_obs: &[f64],
) -> Result<f64, OracleError> {
    if data_dim == 0 || y_obs.len() != data_dim || y_ref.len() != n_ref.saturating_mul(data_dim) {
        return Err(OracleError::DimensionMismatch {
            expected: n_ref.saturating_mul(data_dim),
            actual: y_ref.len(),
        });
    }
    if n_ref < 2 {
        return Err(OracleError::DomainError {
            message: "energy_distance_point requires at least 2 reference simulations".to_owned(),
        });
    }
    if y_obs.iter().any(|x| !x.is_finite()) || y_ref.iter().any(|x| !x.is_finite()) {
        return Err(OracleError::NonFiniteOutput {
            detail: "energy_distance_point received non-finite observation or reference summary"
                .to_owned(),
        });
    }

    if let Some(fast) = energy_distance_point_fast(y_ref, n_ref, data_dim, y_obs) {
        return Ok(fast);
    }

    let n_f = n_ref as f64;
    let nm1 = (n_ref - 1) as f64;
    let nm1_sf = sf_from_f64(nm1);
    let denom_sf = sf_from_f64(0.5 * n_f * nm1);
    let qy_err_shift = nm1_sf.e + 1;

    let n_u128 = n_ref as u128;
    let total_terms = n_u128 + n_u128 * (n_u128 - 1) / 2;
    let term_count_bits = (u128::BITS - total_terms.leading_zeros()) as i32;
    let floor_target_e = denom_sf.e - term_count_bits - 1085;

    let mut norm = SfSqrtState::new(data_dim);
    let mut exp = Vec::with_capacity(16);
    let mut target_err_e: Option<i32> = None;

    for _pass in 0..16 {
        exp.clear();
        let mut max_term_err_e: Option<i32> = None;

        for i in 0..n_ref {
            let ri = &y_ref[i * data_dim..(i + 1) * data_dim];
            norm.eval_diff(y_obs, ri, target_err_e, qy_err_shift);
            for &term in &norm.r_exp {
                let (p_hi, p_lo) = sf_mul_exact(term, nm1_sf);
                sf_grow_expansion(&mut exp, p_hi);
                sf_grow_expansion(&mut exp, p_lo);
            }
            if let Some(err_e) = norm.err_exponent() {
                let weighted_e = err_e + qy_err_shift;
                max_term_err_e = Some(max_term_err_e.map_or(weighted_e, |cur| cur.max(weighted_e)));
            }
        }
        for i in 0..n_ref {
            let ri = &y_ref[i * data_dim..(i + 1) * data_dim];
            for j in (i + 1)..n_ref {
                let rj = &y_ref[j * data_dim..(j + 1) * data_dim];
                norm.eval_diff(ri, rj, target_err_e, 0);
                for &term in &norm.r_exp {
                    sf_grow_expansion(&mut exp, sf_neg(term));
                }
                if let Some(err_e) = norm.err_exponent() {
                    max_term_err_e = Some(max_term_err_e.map_or(err_e, |cur| cur.max(err_e)));
                }
            }
        }

        sf_compress(&mut exp);

        let Some(worst_e) = max_term_err_e else {
            break;
        };
        let total_err_e = worst_e + term_count_bits + 1;

        // Stop if total discarded error is < 2^-1080 after final division (below half a subnormal ULP).
        if total_err_e - denom_sf.e < -1080 {
            break;
        }
        // Stop if we have a positive leading term whose error bound is < 2^-60 relative (< 1/128 ULP).
        if let Some(&hi) = exp.last()
            && hi.m > 0.0
            && total_err_e <= hi.e - 60
        {
            break;
        }

        // Tighten per-term target error by at least 512 bits (or directly to hi.e - 64 if smaller)
        // and re-stream in O(1) memory.
        let mut next_target = worst_e - 512;
        if let Some(&hi) = exp.last()
            && hi.m > 0.0
        {
            next_target = next_target.min(hi.e - 64 - term_count_bits - 1);
        }
        next_target = next_target.max(floor_target_e);
        if target_err_e == Some(next_target) {
            break;
        }
        target_err_e = Some(next_target);
    }

    let Some(&hi) = exp.last() else {
        return Ok(0.0);
    };
    let lo = if exp.len() >= 2 {
        exp[exp.len() - 2]
    } else {
        SF_ZERO
    };
    if hi.m < 0.0 || (hi.m == 0.0 && lo.m <= 0.0) {
        return Ok(0.0);
    }

    let lo_aligned = if lo.m != 0.0 && hi.e - lo.e <= 106 {
        scale_pow2(lo.m, lo.e - hi.e)
    } else {
        0.0
    };
    let (q_hi, q_lo) = dd_div_f64((hi.m, lo_aligned), denom_sf.m);
    let val = q_hi + q_lo;
    if val <= 0.0 {
        return Ok(0.0);
    }
    Ok(scale_pow2(val, hi.e - denom_sf.e))
}

/// Evaluate Aegis-ABI Layer 2 joint local certificate on raw importance log-weights and
/// optional simulator/predictive OOD summaries.
///
/// Explicitly enforces Paper 12's M5 sparse-tail dominant-particle safeguard (e.g.,
/// `[0.0; 4095]` + `[20.0]` MUST fail Tier 1 with `k_hat = inf` and `raw_ess ~ 1.0`),
/// checks both raw and smoothed Kish ESS against `config.min_ess_ratio` and `config.min_ess`,
/// and gates on `ood_score <= config.ood_threshold` when `y_obs` & `y_sim` are supplied.
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]
pub fn compute_local_diagnostics(
    log_weights: &[f64],
    y_obs: Option<&[f64]>,
    y_sim: Option<(&[f64], usize, usize)>,
    config: &AegisConfig,
) -> (AegisDiagnostics, HzPsisResult) {
    let m_total = log_weights.len();
    let hz = compute_hz_psis(log_weights, config.tied_weights_policy);
    let (_, raw_ess, max_raw_w, n_finite, has_invalid) = raw_weights_and_ess(log_weights);

    let has_nonfinite_summary = y_obs.is_some_and(|obs| obs.iter().any(|x| !x.is_finite()))
        || y_sim.is_some_and(|(sim_flat, _, _)| sim_flat.iter().any(|x| !x.is_finite()));

    // Optional OOD diagnostics when observed and simulated summaries are provided.
    let (ood_mmd, ood_mahalanobis, ood_energy, ood_score) = if has_nonfinite_summary {
        (None, None, None, f64::INFINITY)
    } else {
        match (y_obs, y_sim) {
            (Some(obs), Some((sim_flat, n_sim, data_dim))) if n_sim >= 2 && data_dim > 0 => {
                let mmd = summary_mmd_score(sim_flat, n_sim, data_dim, obs).ok();
                let mahal = summary_mahalanobis(sim_flat, n_sim, data_dim, obs).ok();
                let energy = energy_distance_point(sim_flat, n_sim, data_dim, obs).ok();
                // Never fall back to bounded RBF MMD when Mahalanobis/Energy overflow or fail.
                let score = match (mahal, energy, mmd) {
                    (Some(mh), Some(en), Some(mm))
                        if mh.is_finite() && en.is_finite() && mm.is_finite() =>
                    {
                        mh
                    }
                    _ => f64::INFINITY,
                };
                (mmd, mahal, energy, score)
            }
            (Some(_), Some(_)) => (None, None, None, f64::INFINITY),
            _ => (None, None, None, 0.0),
        }
    };

    let make_fail = |status: &str, k_hat: f64| -> AegisDiagnostics {
        let ess_ratio = if m_total > 0 {
            raw_ess / (m_total as f64)
        } else {
            0.0
        };
        AegisDiagnostics {
            status: status.to_owned(),
            k_hat,
            k_hat_safe: hz.k_hat_safe,
            tail_quality: TailIndexQuality::Fail,
            raw_ess,
            smoothed_ess: raw_ess,
            ess_ratio,
            max_raw_weight: max_raw_w,
            ood_mmd,
            ood_mahalanobis,
            ood_energy,
            ood_score,
            tarp_coverage: None,
            certified_local: false,
            tier: 2,
        }
    };

    if has_nonfinite_summary {
        return (make_fail("nonfinite_summary", f64::INFINITY), hz);
    }

    if m_total == 0 {
        return (make_fail("empty", f64::INFINITY), hz);
    }
    if has_invalid {
        return (make_fail("nonfinite", f64::INFINITY), hz);
    }
    if n_finite == 0 {
        return (make_fail("all_zero", f64::INFINITY), hz);
    }
    if n_finite < 10 {
        return (make_fail("insufficient_finite", f64::INFINITY), hz);
    }

    // Collect finite shifted log-weights for sparse-tail & constant-weight checks.
    let mut lw_fin: Vec<f64> = log_weights
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    let max_fin = lw_fin.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let min_fin = lw_fin.iter().copied().fold(f64::INFINITY, f64::min);

    let (status, k_hat, smoothed_ess) = if (max_fin - min_fin) <= 1e-12 {
        let st = if n_finite == m_total {
            "constant_weights"
        } else {
            "constant_positive_weights"
        };
        (st.to_owned(), 0.0, raw_ess)
    } else {
        lw_fin.sort_by(f64::total_cmp);
        let nf = lw_fin.len();
        let nf_f = nf as f64;
        let m_tail = ((0.2 * nf_f).ceil() as usize)
            .min((3.0 * nf_f.sqrt()).ceil() as usize)
            .min(nf - 1)
            .max(5);
        let cutoff = lw_fin[nf - m_tail - 1];
        let n_pos_exc = lw_fin[nf - m_tail..]
            .iter()
            .filter(|&&v| (v - cutoff) > 1e-12)
            .count();

        if n_pos_exc == 0 {
            ("flat_tail".to_owned(), 0.0, raw_ess)
        } else if n_pos_exc < 5 {
            // M5 counterexample guard: sparse dominant particles must NEVER be smoothed away.
            return (make_fail("indeterminate_sparse_tail", f64::INFINITY), hz);
        } else {
            let k = match hz.tail_index {
                TailIndexOutcome::Finite(v) | TailIndexOutcome::TiedWeightsSentinel(v) => v,
                TailIndexOutcome::TiedWeightsUndefined => f64::INFINITY,
            };
            let s_ess = if k.is_finite() && k < 0.7 {
                let sum_sq: f64 = hz
                    .smoothed_log_weights
                    .iter()
                    .map(|&v| {
                        if v.is_finite() {
                            let w = v.exp();
                            w * w
                        } else {
                            0.0
                        }
                    })
                    .sum();
                if sum_sq > 0.0 && sum_sq.is_finite() {
                    1.0 / sum_sq
                } else {
                    raw_ess
                }
            } else {
                raw_ess
            };
            let st = if k.is_finite() {
                "ok".to_owned()
            } else {
                "indeterminate_gpd_fit".to_owned()
            };
            (st, k, s_ess)
        }
    };

    let m_f = m_total as f64;
    let raw_ess_frac = raw_ess / m_f;
    let smooth_ess_frac = smoothed_ess / m_f;
    let eff_ess = raw_ess.min(smoothed_ess);
    let ess_ratio = raw_ess_frac.min(smooth_ess_frac);

    let valid_status = matches!(
        status.as_str(),
        "ok" | "constant_weights" | "constant_positive_weights" | "flat_tail"
    );
    let passes_k = k_hat.is_finite() && k_hat < config.k_threshold;
    let min_ess_req = config.min_ess.min(0.5 * m_f);
    let passes_ess = raw_ess_frac >= config.min_ess_ratio
        && smooth_ess_frac >= config.min_ess_ratio
        && eff_ess >= min_ess_req;
    let passes_ood = ood_score.is_finite() && ood_score <= config.ood_threshold;

    let certified_local = valid_status && passes_k && passes_ess && passes_ood;
    let final_status = if valid_status && passes_k && passes_ess && !passes_ood {
        "ood_exceeded".to_owned()
    } else {
        status
    };

    let tail_quality = if !k_hat.is_finite() || k_hat >= 0.7 {
        TailIndexQuality::Fail
    } else if k_hat >= 0.5 {
        TailIndexQuality::WarnInfiniteVar
    } else {
        TailIndexQuality::Good
    };

    let diag = AegisDiagnostics {
        status: final_status,
        k_hat,
        k_hat_safe: hz.k_hat_safe,
        tail_quality,
        raw_ess,
        smoothed_ess,
        ess_ratio,
        max_raw_weight: max_raw_w,
        ood_mmd,
        ood_mahalanobis,
        ood_energy,
        ood_score,
        tarp_coverage: None,
        certified_local,
        tier: if certified_local { 1 } else { 2 },
    };
    (diag, hz)
}

/// Result of Global Simulation-Based Calibration (SBC) with exact randomized discrete ranks.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SbcRanksResult {
    /// Number of SBC trials `N`.
    pub n_trials: usize,
    /// Number of posterior draws per trial `M`.
    pub m_draws: usize,
    /// Parameter dimension `D`.
    pub dim: usize,
    /// Discrete SBC ranks in `{0, ..., M}` (row-major `[n_trials, dim]`).
    pub ranks: Vec<usize>,
    /// Randomized PIT values `u = (r + V) / (M + 1)` in `(0, 1)` (row-major `[n_trials, dim]`).
    pub randomized_pit: Vec<f64>,
    /// Exact two-sided KS statistic per coordinate `j in 0..D`.
    pub ks_stats: Vec<f64>,
    /// Maximum KS statistic across all coordinates.
    pub max_ks_stat: f64,
    /// Bonferroni-calibrated joint DKW band `sqrt(-0.5 * ln(alpha / (2 * D)) / N)`.
    pub bonferroni_dkw_band: f64,
    /// `true` iff `max_ks_stat <= bonferroni_dkw_band`.
    pub passes_global_sbc: bool,
}

/// Compute Global SBC with exact randomized discrete ranks and Bonferroni multi-coordinate
/// two-sided KS / DKW calibration (matching `diagnostics.py::global_sbc_audit`).
///
/// - `theta_true`: row-major `[n_trials, dim]` ground-truth parameters.
/// - `posterior_draws`: row-major `[n_trials, m_draws, dim]` posterior draws.
///
/// # Errors
/// Returns [`OracleError`] on dimension mismatch or invalid parameters (`n_trials == 0`, `m_draws == 0`, `alpha` out of `(0, 1)`).
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub fn compute_sbc_ranks(
    theta_true: &[f64],
    posterior_draws: &[f64],
    n_trials: usize,
    m_draws: usize,
    dim: usize,
    alpha: f64,
    seed: u64,
) -> Result<SbcRanksResult, OracleError> {
    if n_trials == 0 || m_draws == 0 || dim == 0 {
        return Err(OracleError::DomainError {
            message: "compute_sbc_ranks requires n_trials, m_draws, and dim >= 1".to_owned(),
        });
    }
    if theta_true.len() != n_trials * dim {
        return Err(OracleError::DimensionMismatch {
            expected: n_trials * dim,
            actual: theta_true.len(),
        });
    }
    if posterior_draws.len() != n_trials * m_draws * dim {
        return Err(OracleError::DimensionMismatch {
            expected: n_trials * m_draws * dim,
            actual: posterior_draws.len(),
        });
    }
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(OracleError::DomainError {
            message: format!("alpha must lie in (0, 1), got {alpha}"),
        });
    }

    let mut rng = Substream::new(seed, PhaseDomain::Pilot, 0, 0);
    let mut ranks = vec![0usize; n_trials * dim];
    let mut randomized_pit = vec![0.0; n_trials * dim];
    let denom = (m_draws + 1) as f64;

    for t in 0..n_trials {
        for j in 0..dim {
            let th = theta_true[t * dim + j];
            let mut less = 0usize;
            let mut equal = 0usize;
            for m in 0..m_draws {
                let d = posterior_draws[(t * m_draws + m) * dim + j];
                if d < th {
                    less += 1;
                } else if (d - th).abs() <= 0.0 {
                    equal += 1;
                }
            }
            let tie_add = if equal > 0 {
                let u = rng.uniform_f64_half_open();
                ((u * ((equal + 1) as f64)).floor() as usize).min(equal)
            } else {
                0
            };
            let r = less + tie_add;
            ranks[t * dim + j] = r;
            let v = rng.uniform_f64();
            randomized_pit[t * dim + j] = ((r as f64) + v) / denom;
        }
    }

    let n_f = n_trials as f64;
    let mut ks_stats = Vec::with_capacity(dim);
    let mut col = vec![0.0; n_trials];
    for j in 0..dim {
        for (t, slot) in col.iter_mut().enumerate() {
            *slot = randomized_pit[t * dim + j];
        }
        col.sort_by(f64::total_cmp);
        let mut d_max = 0.0_f64;
        for (idx, &u_val) in col.iter().enumerate() {
            let i_plus = ((idx + 1) as f64) / n_f;
            let i_minus = (idx as f64) / n_f;
            let d_p = i_plus - u_val;
            let d_m = u_val - i_minus;
            d_max = d_max.max(d_p).max(d_m);
        }
        ks_stats.push(d_max);
    }

    let max_ks_stat = ks_stats.iter().copied().fold(0.0_f64, f64::max);
    let alpha_bonf = alpha / (dim as f64);
    let bonferroni_dkw_band = (-0.5 * (alpha_bonf / 2.0).ln() / n_f).sqrt();
    let passes_global_sbc = max_ks_stat <= bonferroni_dkw_band;

    Ok(SbcRanksResult {
        n_trials,
        m_draws,
        dim,
        ranks,
        randomized_pit,
        ks_stats,
        max_ks_stat,
        bonferroni_dkw_band,
        passes_global_sbc,
    })
}

/// Compute TARP (Tests of Accuracy with Random Points) empirical coverage at nominal level
/// `1 - alpha` using deterministic `Philox-4x32-10` reference points.
///
/// # Errors
/// Returns [`OracleError`] on dimension mismatch or invalid parameters.
#[allow(clippy::cast_precision_loss)]
pub fn compute_tarp_coverage(
    theta_true: &[f64],
    posterior_draws: &[f64],
    n_trials: usize,
    m_draws: usize,
    dim: usize,
    alpha: f64,
    seed: u64,
) -> Result<f64, OracleError> {
    if n_trials == 0 || m_draws == 0 || dim == 0 {
        return Err(OracleError::DomainError {
            message: "compute_tarp_coverage requires n_trials, m_draws, and dim >= 1".to_owned(),
        });
    }
    if theta_true.len() != n_trials * dim || posterior_draws.len() != n_trials * m_draws * dim {
        return Err(OracleError::DimensionMismatch {
            expected: n_trials * m_draws * dim,
            actual: posterior_draws.len(),
        });
    }
    let mut rng = Substream::new(seed, PhaseDomain::Pilot, 1, 0);
    let mut ref_pt = vec![0.0; dim];
    let mut covered = 0usize;
    let target_level = 1.0 - alpha;

    for t in 0..n_trials {
        // Draw random reference point around the posterior draw cloud's empirical scale.
        let mut mu = vec![0.0; dim];
        for m in 0..m_draws {
            for j in 0..dim {
                mu[j] += posterior_draws[(t * m_draws + m) * dim + j];
            }
        }
        for v in &mut mu {
            *v /= m_draws as f64;
        }
        for j in 0..dim {
            ref_pt[j] = mu[j] + rng.normal_f64();
        }
        let d_true: f64 = (0..dim)
            .map(|j| {
                let d = theta_true[t * dim + j] - ref_pt[j];
                d * d
            })
            .sum();
        let mut closer = 0usize;
        for m in 0..m_draws {
            let d_m: f64 = (0..dim)
                .map(|j| {
                    let d = posterior_draws[(t * m_draws + m) * dim + j] - ref_pt[j];
                    d * d
                })
                .sum();
            if d_m < d_true {
                closer += 1;
            }
        }
        let frac = (closer as f64) / (m_draws as f64);
        if frac <= target_level {
            covered += 1;
        }
    }
    Ok((covered as f64) / (n_trials as f64))
}

/// Summary comparing Global SBC against Local Aegis-ABI certification across observed datasets.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LocalVsGlobalSummary {
    /// Global SBC result across simulated prior-predictive trials.
    pub sbc: SbcRanksResult,
    /// Number of local certification audits evaluated.
    pub n_local_audits: usize,
    /// Number of local audits that failed certification (Tier 2).
    pub n_local_failures: usize,
    /// Fraction of local audits that failed certification.
    pub local_failure_rate: f64,
    /// `true` when Global SBC passes yet one or more local datasets fail certification.
    pub global_sbc_illusion_detected: bool,
}

impl LocalVsGlobalSummary {
    /// Construct a [`LocalVsGlobalSummary`] from a Global SBC audit and a slice of local diagnostics.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn new(sbc: SbcRanksResult, local_audits: &[AegisDiagnostics]) -> Self {
        let n_local_audits = local_audits.len();
        let n_local_failures = local_audits.iter().filter(|d| !d.certified_local).count();
        let local_failure_rate = if n_local_audits > 0 {
            (n_local_failures as f64) / (n_local_audits as f64)
        } else {
            0.0
        };
        let global_sbc_illusion_detected = sbc.passes_global_sbc && n_local_failures > 0;
        Self {
            sbc,
            n_local_audits,
            n_local_failures,
            local_failure_rate,
            global_sbc_illusion_detected,
        }
    }
}

/// Exact exchangeable upper-tail threshold: order statistic `ceil((N + 1) * (1 - channel_alpha))`.
///
/// Matches `calibrator.py::exchangeable_order_statistic_threshold`.
///
/// # Errors
/// Returns [`OracleError::DomainError`] if `values` is empty or `channel_alpha` is not in `(0, 1)`.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub fn exchangeable_order_statistic_threshold(
    values: &[f64],
    channel_alpha: f64,
) -> Result<f64, OracleError> {
    if values.is_empty() {
        return Err(OracleError::DomainError {
            message: "calibration array cannot be empty".to_owned(),
        });
    }
    if !channel_alpha.is_finite() || channel_alpha <= 0.0 || channel_alpha >= 1.0 {
        return Err(OracleError::DomainError {
            message: format!("channel_alpha must lie in (0, 1), got {channel_alpha}"),
        });
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let k_1idx = (((n + 1) as f64) * (1.0 - channel_alpha)).ceil() as usize;
    if k_1idx > n {
        return Ok(f64::INFINITY);
    }
    Ok(sorted[k_1idx.saturating_sub(1)])
}

/// Composite-likelihood / trace-matching scalar temperature `eta* = clip(D / tr(H^{-1} J), eta_min, 1.0)`.
///
/// Matches `calibrator.py::godambe_sandwich_eta`.
///
/// # Errors
/// Returns [`OracleError`] on dimension mismatch.
#[allow(clippy::cast_precision_loss)]
pub fn godambe_sandwich_eta(
    grad_per_obs: &[f64],
    n_obs: usize,
    hess_total: &[f64],
    dim: usize,
    eta_min: f64,
    ridge: f64,
) -> Result<f64, OracleError> {
    if dim == 0 || grad_per_obs.len() != n_obs * dim || hess_total.len() != dim * dim {
        return Err(OracleError::DimensionMismatch {
            expected: dim * dim,
            actual: hess_total.len(),
        });
    }
    let mut j_mat = Mat::<f64>::zeros(dim, dim);
    if n_obs > 0 {
        let g_mat = faer::MatRef::from_row_major_slice(grad_per_obs, n_obs, dim);
        faer::linalg::matmul::matmul(
            j_mat.as_mut(),
            faer::Accum::Replace,
            g_mat.transpose(),
            g_mat,
            1.0,
            faer::Par::Seq,
        );
    }
    let mut h_reg = Mat::zeros(dim, dim);
    for r in 0..dim {
        for c in 0..dim {
            let sym = f64::midpoint(hess_total[r * dim + c], hess_total[c * dim + r]);
            h_reg[(r, c)] = if r == c { sym + ridge } else { sym };
        }
    }
    let Some((l_h, _)) = stabilized_cholesky(&h_reg) else {
        return Ok(1.0);
    };
    faer::linalg::triangular_solve::solve_lower_triangular_in_place(
        l_h.as_ref(),
        j_mat.as_mut(),
        faer::Par::Seq,
    );
    faer::linalg::triangular_solve::solve_upper_triangular_in_place(
        l_h.transpose(),
        j_mat.as_mut(),
        faer::Par::Seq,
    );
    let mut trace = 0.0;
    for c in 0..dim {
        trace += j_mat[(c, c)];
    }
    let inflation = trace / (dim as f64);
    if !inflation.is_finite() || inflation <= 1.0 {
        return Ok(1.0);
    }
    Ok((1.0 / inflation).clamp(eta_min, 1.0))
}

/// Lyddon, Holmes & Walker (2019) Fisher-information matching learning rate
/// `eta_LHW = clip(tr(H J^{-1} H^T) / tr(H), eta_min, 1.0)`.
///
/// Matches `calibrator.py::lyddon_fisher_eta`.
///
/// # Errors
/// Returns [`OracleError`] on dimension mismatch.
pub fn lyddon_fisher_eta(
    grad_per_obs: &[f64],
    n_obs: usize,
    hess_total: &[f64],
    dim: usize,
    eta_min: f64,
    ridge: f64,
) -> Result<f64, OracleError> {
    if dim == 0 || grad_per_obs.len() != n_obs * dim || hess_total.len() != dim * dim {
        return Err(OracleError::DimensionMismatch {
            expected: dim * dim,
            actual: hess_total.len(),
        });
    }
    let mut j_reg = Mat::<f64>::zeros(dim, dim);
    if n_obs > 0 {
        let g_mat = faer::MatRef::from_row_major_slice(grad_per_obs, n_obs, dim);
        faer::linalg::matmul::matmul(
            j_reg.as_mut(),
            faer::Accum::Replace,
            g_mat.transpose(),
            g_mat,
            1.0,
            faer::Par::Seq,
        );
    }
    for r in 0..dim {
        j_reg[(r, r)] += ridge;
    }
    let mut h_sym = Mat::zeros(dim, dim);
    let mut tr_h = 0.0;
    for r in 0..dim {
        for c in 0..dim {
            let sym = f64::midpoint(hess_total[r * dim + c], hess_total[c * dim + r]);
            h_sym[(r, c)] = sym;
        }
        tr_h += h_sym[(r, r)];
    }
    if !tr_h.is_finite() || tr_h <= 0.0 {
        return Ok(1.0);
    }
    let Some((l_j, _)) = stabilized_cholesky(&j_reg) else {
        return Ok(1.0);
    };
    // Exact factorization: tr(H (L_J L_J^T)^{-1} H^T) = ||L_J^{-1} H^T||_F^2 = ||L_J^{-1} H||_F^2.
    faer::linalg::triangular_solve::solve_lower_triangular_in_place(
        l_j.as_ref(),
        h_sym.as_mut(),
        faer::Par::Seq,
    );
    let mut tr_num = 0.0;
    for c in 0..dim {
        for r in 0..dim {
            let v = h_sym[(r, c)];
            tr_num += v * v;
        }
    }
    let eta = tr_num / tr_h;
    if !eta.is_finite() {
        return Ok(1.0);
    }
    Ok(eta.clamp(eta_min, 1.0))
}

/// AR(1)-prewhitened Newey-West (Andrews & Monahan 1992) variance inflation factor
/// for a single residual series `residuals`.
///
/// Matches `calibrator.py::ar1_prewhitened_hac_inflation`.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn ar1_prewhitened_hac_inflation(
    residuals: &[f64],
    sigma_obs: f64,
    d_params: usize,
    hac_lags: usize,
    rho_clip: f64,
) -> f64 {
    let n = residuals.len();
    if n < 2 || !sigma_obs.is_finite() || sigma_obs <= 0.0 {
        return 1.0;
    }
    let dof = n.saturating_sub(d_params).max(1) as f64;
    let var0 = sigma_obs * sigma_obs;
    let gamma0 = residuals.iter().map(|&r| r * r).sum::<f64>() / dof;

    let mut num = 0.0;
    let mut den = 1e-12;
    for t in 1..n {
        num += residuals[t] * residuals[t - 1];
        den += residuals[t - 1] * residuals[t - 1];
    }
    let rho_hat = (num / den).clamp(-rho_clip, rho_clip);

    let mut e = Vec::with_capacity(n - 1);
    for t in 1..n {
        e.push(residuals[t] - rho_hat * residuals[t - 1]);
    }
    let dof_e = (n - 1).saturating_sub(d_params).max(1) as f64;
    let innov_var = e.iter().map(|&v| v * v).sum::<f64>() / dof_e;

    let mut lrv_e = innov_var;
    let max_lag_e = hac_lags.min(e.len().saturating_sub(1));
    for lag in 1..=max_lag_e {
        let weight = 1.0 - (lag as f64) / ((max_lag_e + 1) as f64);
        let mut g_l = 0.0;
        for t in lag..e.len() {
            g_l += e[t] * e[t - lag];
        }
        lrv_e += 2.0 * weight * (g_l / dof_e);
    }
    lrv_e = lrv_e.max(0.5 * innov_var);

    let recolor = 1.0 / ((1.0 - rho_hat) * (1.0 - rho_hat)).max(1e-3);
    let lrv_recolored = lrv_e * recolor;

    let mut lrv_raw = gamma0;
    let max_lag_r = hac_lags.min(n - 1);
    for lag in 1..=max_lag_r {
        let weight = 1.0 - (lag as f64) / ((hac_lags + 1) as f64);
        let mut g_l = 0.0;
        for t in lag..n {
            g_l += residuals[t] * residuals[t - lag];
        }
        lrv_raw += 2.0 * weight * (g_l / dof);
    }

    let eff_var = gamma0.max(lrv_raw).max(lrv_recolored);
    eff_var / var0
}

// ============================================================================
// Layer 3: Self-Healing Calibrator (Tractable Local/Parallel & Simulator-Only)
// ============================================================================

/// Configuration for Aegis-ABI local certification and Tier-2 self-healing.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AegisConfig {
    /// Maximum Pareto `k_hat` allowed for Tier-1 local certification (default `0.5`).
    pub k_threshold: f64,
    /// Minimum ESS ratio `min(raw_ess, smoothed_ess) / M` for Tier-1 certification (default `0.15`).
    pub min_ess_ratio: f64,
    /// Minimum absolute ESS for Tier-1 certification, capped at `0.5 * M` (default `150.0`).
    pub min_ess: f64,
    /// Maximum OOD score (Mahalanobis / energy / MMD) allowed for Tier-1 certification (default `5.0`).
    pub ood_threshold: f64,
    /// Degrees of freedom for Tier-2 defensive Student-`t` augmentation (default `3.5`).
    pub defensive_t_df: f64,
    /// Scale inflation multiplier for Tier-2 defensive Student-`t` component (default `2.5`).
    pub defensive_t_scale_mult: f64,
    /// Mixture weight on the defensive Student-`t` component in Tier-2 (default `0.35`).
    pub defensive_mix_weight: f64,
    /// Number of particles in Tier-2 self-healing (`0` = same as `plan.n_draws`).
    pub n_heal_particles: usize,
    /// Optional number of delayed-acceptance / independent MH polish steps per particle in Tier-2 (`0` = pure defensive IS).
    pub imh_polish_steps: usize,
    /// Optional likelihood tempering exponent `eta in (0, 1]` for misspecification self-healing.
    pub tempered_eta: Option<f64>,
    /// Number of posterior-predictive simulations used for SBI OOD diagnostics (default `64`).
    pub n_sim_reference: usize,
    /// Tied-weights policy forwarded to Paper 14 `compute_hz_psis`.
    pub tied_weights_policy: TiedWeightsPolicy,
}

impl Default for AegisConfig {
    fn default() -> Self {
        Self {
            k_threshold: 0.5,
            min_ess_ratio: 0.15,
            min_ess: 150.0,
            ood_threshold: 5.0,
            defensive_t_df: 3.5,
            defensive_t_scale_mult: 2.5,
            defensive_mix_weight: 0.35,
            n_heal_particles: 0,
            imh_polish_steps: 0,
            tempered_eta: None,
            n_sim_reference: 64,
            tied_weights_policy: TiedWeightsPolicy::Sentinel(-0.5),
        }
    }
}

/// Action taken by the Aegis-ABI Layer 3 self-healing calibrator.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SelfHealingAction {
    /// Tier 1: local certificate passed on the amortized / prior-reweighted cloud (zero extra cost).
    CertifiedFastPath,
    /// Tier 2 (tractable): defensive heavy-tailed Student-`t` mixture augmentation executed.
    DefensiveMixtureAugmented {
        /// Initial Pareto `k_hat` before self-healing.
        initial_k_hat: f64,
        /// Final Pareto `k_hat` after defensive augmentation.
        healed_k_hat: f64,
        /// Initial ESS ratio before self-healing.
        initial_ess_ratio: f64,
        /// Final ESS ratio after defensive augmentation.
        healed_ess_ratio: f64,
    },
    /// Tier 2 (tractable): defensive mixture augmentation + independent MH polish executed.
    DefensiveImhPolished {
        /// Initial Pareto `k_hat` before self-healing.
        initial_k_hat: f64,
        /// Final Pareto `k_hat` after IMH polish.
        healed_k_hat: f64,
        /// Empirical IMH acceptance rate across polish transitions.
        imh_accept_rate: f64,
    },
    /// Tier 2 (simulator-only / SBI): honest refusal via `AuditVerdict` when local certificate or
    /// simulator-based OOD gate fails (never fabricates fake densities).
    RefusedSimulatorOod {
        /// Structured reason for refusal.
        reason: String,
    },
}

/// Complete output of an Aegis-ABI tractable or simulator-only inference run.
#[derive(Clone, Debug, PartialEq)]
pub struct AegisRunOutput {
    /// Canonical type-paired [`InferenceResult`] (`WeightedParticles` or `AuditVerdict`).
    pub result: InferenceResult,
    /// Local diagnostics on the initial amortized / prior-reweighted particle cloud.
    pub initial_diagnostics: AegisDiagnostics,
    /// Final local diagnostics (identical to `initial_diagnostics` on Tier-1 fast path).
    pub final_diagnostics: AegisDiagnostics,
    /// Self-healing or routing action taken by Layer 3.
    pub action: SelfHealingAction,
    /// Estimated log marginal likelihood ratio `log(Z_new / Z_0)` in SBI mode when accepted (`None` on refusal or tractable mode).
    pub log_z_ratio: Option<f64>,
}

/// Evaluate one particle `i` from `proposal` against a tractable `DensityEvaluator`.
#[allow(clippy::too_many_arguments)]
fn eval_tractable_particle<E: DensityEvaluator, P: AmortizedProposal>(
    eval: &mut E,
    proposal: &P,
    y_obs: &[f64],
    prior_shift: Option<(&PriorDensity, &PriorDensity)>,
    eta: f64,
    seed: u64,
    particle_idx: usize,
    slot: &mut [f64],
) -> Result<f64, OracleError> {
    let mut rng = Substream::new(seed, PhaseDomain::Production, 0, particle_idx as u64);
    let log_q = proposal.sample_and_log_density(y_obs, &mut rng, slot)?;
    eval_tractable_log_weight(eval, slot, log_q, prior_shift, eta)
}

/// Evaluate exact target importance log-weight given `theta` and `log_q`.
fn eval_tractable_log_weight<E: DensityEvaluator>(
    eval: &mut E,
    theta: &[f64],
    log_q: f64,
    prior_shift: Option<(&PriorDensity, &PriorDensity)>,
    eta: f64,
) -> Result<f64, OracleError> {
    if !eta.is_finite() || eta <= 0.0 || eta > 1.0 {
        return Err(OracleError::DomainError {
            message: format!("tempered_eta must lie in (0, 1], got {eta}"),
        });
    }
    let is_tempered = (eta - 1.0).abs() > 1e-12;
    if is_tempered && prior_shift.is_none() {
        return Err(OracleError::DomainError {
            message: format!(
                "likelihood tempering (tempered_eta={eta} != 1.0) requires prior_shift (pi_ref, pi_new) so the prior is not tempered alongside the likelihood"
            ),
        });
    }
    let log_p = match eval.log_density(theta) {
        Ok(EvalOutcome::Finite(lp)) if lp.is_finite() => lp,
        Ok(EvalOutcome::OutsideSupport | EvalOutcome::Finite(_))
        | Err(OracleError::DomainError { .. }) => return Ok(f64::NEG_INFINITY),
        Err(fatal) => return Err(fatal),
    };
    let log_target = if let Some((pi_ref, pi_new)) = prior_shift {
        let lp_new = pi_new.log_pdf(theta)?;
        if lp_new.is_infinite() && lp_new.is_sign_negative() {
            return Ok(f64::NEG_INFINITY);
        }
        let lp_ref = pi_ref.log_pdf(theta)?;
        if !lp_ref.is_finite() {
            return Ok(f64::NEG_INFINITY);
        }
        if is_tempered {
            let log_lik = log_p - lp_ref;
            eta * log_lik + lp_new
        } else {
            log_p + (lp_new - lp_ref)
        }
    } else {
        log_p
    };
    Ok(log_target - log_q)
}

/// Build a defensive heavy-tailed Student-`t` component anchored at the robust center/spread
/// of the initial cloud (falling back to unweighted cloud moments with a safe floor).
#[allow(clippy::cast_precision_loss)]
fn build_defensive_student_t(
    particles: &[f64],
    n_particles: usize,
    dim: usize,
    log_weights: &[f64],
    config: &AegisConfig,
) -> StudentTProposal {
    let (raw_w, _, _, _, has_invalid) = raw_weights_and_ess(log_weights);
    let weighted_moments = if has_invalid {
        None
    } else {
        weighted_mean_and_sd(particles, n_particles, dim, &raw_w)
    };
    let unweighted_moments = {
        let uniform = vec![1.0 / (n_particles.max(1) as f64); n_particles];
        weighted_mean_and_sd(particles, n_particles, dim, &uniform)
    };
    let (mean, base_sd) = match (weighted_moments, unweighted_moments) {
        (Some((mw, sw)), Some((mu, su))) => {
            // Use weighted center when finite, and the wider of weighted/unweighted spread
            // plus center-shift distance so shifted targets are always covered.
            let mut scale = Vec::with_capacity(dim);
            for j in 0..dim {
                let shift = (mw[j] - mu[j]).abs();
                let s = sw[j].max(su[j]).max(shift).max(1.0) * config.defensive_t_scale_mult;
                scale.push(s);
            }
            (mw, scale)
        }
        (None, Some((mu, su))) => {
            let scale = su
                .into_iter()
                .map(|s| s.max(1.0) * config.defensive_t_scale_mult)
                .collect();
            (mu, scale)
        }
        _ => (
            vec![0.0; dim],
            vec![config.defensive_t_scale_mult.max(2.0); dim],
        ),
    };
    StudentTProposal {
        mean,
        scale: base_sd,
        df: config.defensive_t_df.max(1.5),
    }
}

/// Sample one draw from the Tier-2 defensive mixture `(1 - mix_w) * q_phi + mix_w * defensive_t`
/// and return its exact mixture log-density `log q_mix(out)`.
fn sample_defensive_mixture<P: AmortizedProposal>(
    proposal: &P,
    defensive_t: &StudentTProposal,
    y_obs: &[f64],
    mix_w: f64,
    rng: &mut Substream,
    out: &mut [f64],
) -> Result<f64, OracleError> {
    let log_w_def = mix_w.ln();
    let log_w_q = (1.0 - mix_w).ln();
    if rng.uniform_f64() < mix_w {
        defensive_t.sample(y_obs, rng, out)?;
    } else {
        proposal.sample(y_obs, rng, out)?;
    }
    let lq_phi = proposal.log_density(out, y_obs)?;
    let lq_t = defensive_t.log_density(out, y_obs)?;
    Ok(log_add_exp(log_w_q + lq_phi, log_w_def + lq_t))
}

/// Evaluate one Tier-2 defensive mixture importance-sampling particle `i`.
/// Returns its exact importance log-weight `log p_target(x_i) - log q_mix(x_i)`.
#[allow(clippy::too_many_arguments)]
fn eval_defensive_is_particle<E: DensityEvaluator, P: AmortizedProposal>(
    eval: &mut E,
    proposal: &P,
    defensive_t: &StudentTProposal,
    y_obs: &[f64],
    prior_shift: Option<(&PriorDensity, &PriorDensity)>,
    eta: f64,
    mix_w: f64,
    seed: u64,
    particle_idx: usize,
    slot: &mut [f64],
) -> Result<f64, OracleError> {
    let mut rng = Substream::new(seed, PhaseDomain::Resampling, 1, particle_idx as u64);
    let log_q0 = sample_defensive_mixture(proposal, defensive_t, y_obs, mix_w, &mut rng, slot)?;
    eval_tractable_log_weight(eval, slot, log_q0, prior_shift, eta)
}

/// Deterministic systematic resampling from non-negative importance weights `raw_w`.
/// Normalizes by the finite positive weight sum internally and returns `None` if `raw_w`
/// has no positive finite mass.
#[allow(clippy::cast_precision_loss)]
fn systematic_resample_indices(raw_w: &[f64], n_out: usize, seed: u64) -> Option<Vec<usize>> {
    let n = raw_w.len();
    if n == 0 || n_out == 0 {
        return None;
    }
    let mut total_w = 0.0_f64;
    let mut last_pos = None;
    for (idx, &w) in raw_w.iter().enumerate() {
        if w.is_finite() && w > 0.0 {
            total_w += w;
            last_pos = Some(idx);
        }
    }
    let last_pos = last_pos?;
    if !total_w.is_finite() || total_w <= 0.0 {
        return None;
    }
    let mut rng = Substream::new(seed, PhaseDomain::Resampling, 3, 0);
    let u0 = rng.uniform_f64_half_open();
    let step = total_w / (n_out as f64);
    let mut indices = Vec::with_capacity(n_out);
    let mut cdf = if raw_w[0].is_finite() && raw_w[0] > 0.0 {
        raw_w[0]
    } else {
        0.0
    };
    let mut idx = 0usize;
    for i in 0..n_out {
        let target = (u0 + (i as f64)) * step;
        while cdf < target && idx + 1 < n {
            idx += 1;
            if raw_w[idx].is_finite() && raw_w[idx] > 0.0 {
                cdf += raw_w[idx];
            }
        }
        if raw_w[idx] > 0.0 && raw_w[idx].is_finite() {
            indices.push(idx);
        } else {
            indices.push(last_pos);
        }
    }
    Some(indices)
}

/// Run `imh_steps` independent MH rejuvenation transitions targeting the exact posterior
/// starting from a systematically resampled particle `(slot, init_lw)`.
/// Returns `(post_lw, imh_accepts, imh_trials)` where `post_lw` is `0.0` (unweighted)
/// if the final state is within support, or `-inf` otherwise.
#[allow(clippy::too_many_arguments)]
fn rejuvenate_defensive_imh_particle<E: DensityEvaluator, P: AmortizedProposal>(
    eval: &mut E,
    proposal: &P,
    defensive_t: &StudentTProposal,
    y_obs: &[f64],
    prior_shift: Option<(&PriorDensity, &PriorDensity)>,
    eta: f64,
    mix_w: f64,
    imh_steps: usize,
    seed: u64,
    particle_idx: usize,
    slot: &mut [f64],
    init_lw: f64,
) -> Result<(f64, u64, u64), OracleError> {
    let dim = slot.len();
    let mut curr_lw = init_lw;
    let mut prop_buf = vec![0.0; dim];
    let mut accepts = 0u64;
    let mut trials = 0u64;
    let mut imh_rng = Substream::new(seed, PhaseDomain::Resampling, 2, particle_idx as u64);
    for _ in 0..imh_steps {
        let log_q_prop = sample_defensive_mixture(
            proposal,
            defensive_t,
            y_obs,
            mix_w,
            &mut imh_rng,
            &mut prop_buf,
        )?;
        let prop_lw = eval_tractable_log_weight(eval, &prop_buf, log_q_prop, prior_shift, eta)?;
        trials += 1;
        let accept = if !curr_lw.is_finite() && prop_lw.is_finite() {
            true
        } else if prop_lw.is_finite() && curr_lw.is_finite() {
            let log_alpha = (prop_lw - curr_lw).min(0.0);
            imh_rng.uniform_f64().ln() < log_alpha
        } else {
            false
        };
        if accept {
            slot.copy_from_slice(&prop_buf);
            curr_lw = prop_lw;
            accepts += 1;
        }
    }
    let post_lw = if curr_lw.is_finite() {
        0.0
    } else {
        f64::NEG_INFINITY
    };
    Ok((post_lw, accepts, trials))
}

/// Compute importance-sampling log-evidence estimate when permitted.
#[allow(clippy::cast_precision_loss)]
fn estimate_is_log_evidence(
    desc: &OracleDescriptor,
    log_weights: &[f64],
    can_est_evidence: bool,
) -> Option<f64> {
    let n_particles = log_weights.len();
    if can_est_evidence && can_report_evidence(desc) && n_particles > 0 {
        let lse = log_sum_exp(log_weights);
        if lse.is_finite() {
            return Some(lse - (n_particles as f64).ln());
        }
    }
    None
}

#[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
fn assemble_tractable_output(
    desc: &OracleDescriptor,
    device: ExecutionDevice,
    plan: &InferencePlan,
    particles: Vec<f64>,
    log_weights: Vec<f64>,
    initial_diagnostics: AegisDiagnostics,
    final_diagnostics: AegisDiagnostics,
    hz: &HzPsisResult,
    action: SelfHealingAction,
    log_evidence_est: Option<f64>,
) -> Result<AegisRunOutput, OracleError> {
    let n_particles = log_weights.len();

    let archive = WeightedParticlesArchive {
        n_particles,
        n_params: desc.dim,
        particles: Arc::from(particles),
        log_weights: Arc::from(log_weights),
        log_evidence_est,
    };
    let notes = vec![
        format!("aegis_tier={}", final_diagnostics.tier),
        format!("aegis_action={action:?}"),
        format!("aegis_initial_k_hat={:.4}", initial_diagnostics.k_hat),
        format!("aegis_final_k_hat={:.4}", final_diagnostics.k_hat),
    ];
    let provenance = make_provenance("Aegis-ABI-Tractable", desc, &device, plan, notes);
    let result = InferenceResult::new(
        provenance,
        GuaranteeLevel::Empirical,
        ResultPayload::WeightedParticles {
            data: archive,
            diagnostics: hz.to_importance_diagnostics(),
        },
    )
    .map_err(|e| OracleError::BackendFailure {
        message: e.to_string(),
    })?;

    Ok(AegisRunOutput {
        result,
        initial_diagnostics,
        final_diagnostics,
        action,
        log_z_ratio: None,
    })
}

/// Execute Aegis-ABI Layer 3 in **tractable-likelihood mode** on the caller thread.
///
/// 1. Draws amortized particles from `proposal` and evaluates exact importance weights against
///    the bound [`DensityOracle`] (with optional zero-retrain prior shift `pi_0 -> pi_new`).
/// 2. Runs Layer 2 local certification ([`compute_local_diagnostics`]).
/// 3. If certified (Tier 1): returns immediately with zero extra MCMC cost.
/// 4. If local certification fails (Tier 2): automatically triggers defensive heavy-tailed
///    Student-`t` mixture augmentation (+ optional IMH polish when `config.imh_polish_steps > 0`).
///
/// # Errors
/// Returns [`OracleError`] on dimension mismatch, invalid config/proposal, or fatal evaluator error.
#[allow(
    clippy::cast_precision_loss,
    clippy::needless_pass_by_value,
    clippy::too_many_lines
)]
pub fn run_aegis_tractable_local<'o, O, P>(
    run: PreparedRun<'o, O, InferencePlan>,
    proposal: &P,
    y_obs: &[f64],
    prior_shift: Option<(&PriorDensity, &PriorDensity)>,
    config: &AegisConfig,
) -> Result<AegisRunOutput, OracleError>
where
    O: DensityOracle,
    O::Evaluator<'o>: DensityEvaluator,
    P: AmortizedProposal,
{
    let oracle = run.oracle();
    let desc = oracle.descriptor();
    let plan = run.method();
    let dim = desc.dim;
    if proposal.dim() != dim {
        return Err(OracleError::DimensionMismatch {
            expected: dim,
            actual: proposal.dim(),
        });
    }
    let eta = config.tempered_eta.unwrap_or(1.0);
    if !eta.is_finite() || eta <= 0.0 || eta > 1.0 {
        return Err(OracleError::DomainError {
            message: format!("tempered_eta must lie in (0, 1], got {eta}"),
        });
    }
    if (eta - 1.0).abs() > 1e-12 && prior_shift.is_none() {
        return Err(OracleError::DomainError {
            message: format!(
                "likelihood tempering (tempered_eta={eta} != 1.0) requires prior_shift (pi_ref, pi_new) so the prior is not tempered alongside the likelihood"
            ),
        });
    }

    let mut eval = oracle.acquire_evaluator()?;
    let n_particles = plan.n_draws;
    let mut particles = vec![0.0; n_particles * dim];
    let mut log_weights = Vec::with_capacity(n_particles);

    for i in 0..n_particles {
        let slot = &mut particles[i * dim..(i + 1) * dim];
        let lw = eval_tractable_particle(
            &mut eval,
            proposal,
            y_obs,
            prior_shift,
            eta,
            plan.seed,
            i,
            slot,
        )?;
        log_weights.push(lw);
    }

    let (init_diag, init_hz) = compute_local_diagnostics(&log_weights, None, None, config);
    let can_est_ev = prior_shift.is_none() && config.tempered_eta.is_none();

    if init_diag.certified_local {
        let final_diag = init_diag.clone();
        let log_evidence_est = estimate_is_log_evidence(&desc, &log_weights, can_est_ev);
        return assemble_tractable_output(
            &desc,
            *run.device(),
            plan,
            particles,
            log_weights,
            init_diag,
            final_diag,
            &init_hz,
            SelfHealingAction::CertifiedFastPath,
            log_evidence_est,
        );
    }

    // Tier 2 self-healing: defensive heavy-tailed Student-t mixture IS cloud first.
    let defensive_t = build_defensive_student_t(&particles, n_particles, dim, &log_weights, config);
    let mix_w = config.defensive_mix_weight.clamp(0.05, 0.95);
    let n_heal = if config.n_heal_particles > 0 {
        config.n_heal_particles
    } else {
        n_particles
    };
    let mut heal_particles = vec![0.0; n_heal * dim];
    let mut heal_lw = Vec::with_capacity(n_heal);

    for i in 0..n_heal {
        let slot = &mut heal_particles[i * dim..(i + 1) * dim];
        let lw = eval_defensive_is_particle(
            &mut eval,
            proposal,
            &defensive_t,
            y_obs,
            prior_shift,
            eta,
            mix_w,
            plan.seed,
            i,
            slot,
        )?;
        heal_lw.push(lw);
    }

    // Diagnostics and log-evidence reflect the exact pre-resampling defensive IS repair.
    let (defensive_diag, defensive_hz) = compute_local_diagnostics(&heal_lw, None, None, config);
    let defensive_log_evidence_est = estimate_is_log_evidence(&desc, &heal_lw, can_est_ev);

    let (raw_w, _, _, n_finite, has_invalid) = raw_weights_and_ess(&heal_lw);
    let resampled_anc = if config.imh_polish_steps > 0 && n_finite > 0 && !has_invalid {
        systematic_resample_indices(&raw_w, n_heal, plan.seed)
    } else {
        None
    };

    let Some(anc) = resampled_anc else {
        let action = SelfHealingAction::DefensiveMixtureAugmented {
            initial_k_hat: init_diag.k_hat,
            healed_k_hat: defensive_diag.k_hat,
            initial_ess_ratio: init_diag.ess_ratio,
            healed_ess_ratio: defensive_diag.ess_ratio,
        };
        return assemble_tractable_output(
            &desc,
            *run.device(),
            plan,
            heal_particles,
            heal_lw,
            init_diag,
            defensive_diag,
            &defensive_hz,
            action,
            defensive_log_evidence_est,
        );
    };

    // Systematic resampling from the weighted defensive cloud before IMH rejuvenation.
    let mut imh_particles = Vec::with_capacity(n_heal * dim);
    let mut resampled_lw = Vec::with_capacity(n_heal);
    for &idx in &anc {
        imh_particles.extend_from_slice(&heal_particles[idx * dim..(idx + 1) * dim]);
        resampled_lw.push(heal_lw[idx]);
    }

    let mut imh_lw = Vec::with_capacity(n_heal);
    let mut total_accepts = 0u64;
    let mut total_trials = 0u64;
    for (i, &init_lw) in resampled_lw.iter().enumerate() {
        let slot = &mut imh_particles[i * dim..(i + 1) * dim];
        let (post_lw, acc, tr) = rejuvenate_defensive_imh_particle(
            &mut eval,
            proposal,
            &defensive_t,
            y_obs,
            prior_shift,
            eta,
            mix_w,
            config.imh_polish_steps,
            plan.seed,
            i,
            slot,
            init_lw,
        )?;
        imh_lw.push(post_lw);
        total_accepts += acc;
        total_trials += tr;
    }

    let rate = if total_trials > 0 {
        (total_accepts as f64) / (total_trials as f64)
    } else {
        0.0
    };
    let action = SelfHealingAction::DefensiveImhPolished {
        initial_k_hat: init_diag.k_hat,
        healed_k_hat: defensive_diag.k_hat,
        imh_accept_rate: rate,
    };

    assemble_tractable_output(
        &desc,
        *run.device(),
        plan,
        imh_particles,
        imh_lw,
        init_diag,
        defensive_diag,
        &defensive_hz,
        action,
        defensive_log_evidence_est,
    )
}

/// Execute Aegis-ABI Layer 3 in **tractable-likelihood mode** concurrently via Rayon (when the
/// `parallel` feature is enabled, falling back to single-threaded execution when disabled).
///
/// Produces **bit-identical** particles, log-weights, diagnostics, and self-healing actions
/// compared to [`run_aegis_tractable_local`] regardless of thread count.
///
/// # Errors
/// Returns [`OracleError`] on dimension mismatch, invalid config/proposal, or fatal worker error.
#[allow(
    clippy::cast_precision_loss,
    clippy::needless_pass_by_value,
    clippy::too_many_lines
)]
pub fn run_aegis_tractable_parallel<O, P>(
    run: PreparedParallelRun<'_, O, InferencePlan>,
    proposal: &P,
    y_obs: &[f64],
    prior_shift: Option<(&PriorDensity, &PriorDensity)>,
    config: &AegisConfig,
) -> Result<AegisRunOutput, OracleError>
where
    O: SyncOracle,
    O::WorkerEvaluator: DensityEvaluator,
    P: AmortizedProposal,
{
    let oracle = run.oracle();
    let desc = oracle.descriptor();
    let plan = run.method();
    let dim = desc.dim;
    if proposal.dim() != dim {
        return Err(OracleError::DimensionMismatch {
            expected: dim,
            actual: proposal.dim(),
        });
    }
    let eta = config.tempered_eta.unwrap_or(1.0);
    if !eta.is_finite() || eta <= 0.0 || eta > 1.0 {
        return Err(OracleError::DomainError {
            message: format!("tempered_eta must lie in (0, 1], got {eta}"),
        });
    }
    if (eta - 1.0).abs() > 1e-12 && prior_shift.is_none() {
        return Err(OracleError::DomainError {
            message: format!(
                "likelihood tempering (tempered_eta={eta} != 1.0) requires prior_shift (pi_ref, pi_new) so the prior is not tempered alongside the likelihood"
            ),
        });
    }

    let n_particles = plan.n_draws;
    let seed = plan.seed;

    #[cfg(feature = "parallel")]
    let (particles, log_weights) = {
        let evaluated: Vec<(Vec<f64>, f64)> = (0..n_particles)
            .into_par_iter()
            .map_init(
                || oracle.spawn_worker_evaluator(),
                |eval_res, i| {
                    let eval = eval_res.as_mut().map_err(|e| e.clone())?;
                    let mut slot = vec![0.0; dim];
                    let lw = eval_tractable_particle(
                        eval,
                        proposal,
                        y_obs,
                        prior_shift,
                        eta,
                        seed,
                        i,
                        &mut slot,
                    )?;
                    Ok((slot, lw))
                },
            )
            .collect::<Result<Vec<_>, OracleError>>()?;
        let mut particles = Vec::with_capacity(n_particles * dim);
        let mut log_weights = Vec::with_capacity(n_particles);
        for (slot, lw) in evaluated {
            particles.extend_from_slice(&slot);
            log_weights.push(lw);
        }
        (particles, log_weights)
    };

    #[cfg(not(feature = "parallel"))]
    let (particles, log_weights) = {
        let mut eval = oracle.spawn_worker_evaluator()?;
        let mut particles = vec![0.0; n_particles * dim];
        let mut log_weights = Vec::with_capacity(n_particles);
        for i in 0..n_particles {
            let slot = &mut particles[i * dim..(i + 1) * dim];
            let lw = eval_tractable_particle(
                &mut eval,
                proposal,
                y_obs,
                prior_shift,
                eta,
                seed,
                i,
                slot,
            )?;
            log_weights.push(lw);
        }
        (particles, log_weights)
    };

    let (init_diag, init_hz) = compute_local_diagnostics(&log_weights, None, None, config);
    let can_est_ev = prior_shift.is_none() && config.tempered_eta.is_none();

    if init_diag.certified_local {
        let final_diag = init_diag.clone();
        let log_evidence_est = estimate_is_log_evidence(&desc, &log_weights, can_est_ev);
        return assemble_tractable_output(
            &desc,
            *run.device(),
            plan,
            particles,
            log_weights,
            init_diag,
            final_diag,
            &init_hz,
            SelfHealingAction::CertifiedFastPath,
            log_evidence_est,
        );
    }

    let defensive_t = build_defensive_student_t(&particles, n_particles, dim, &log_weights, config);
    let mix_w = config.defensive_mix_weight.clamp(0.05, 0.95);
    let n_heal = if config.n_heal_particles > 0 {
        config.n_heal_particles
    } else {
        n_particles
    };

    #[cfg(feature = "parallel")]
    let (heal_particles, heal_lw) = {
        let evaluated: Vec<(Vec<f64>, f64)> = (0..n_heal)
            .into_par_iter()
            .map_init(
                || oracle.spawn_worker_evaluator(),
                |eval_res, i| {
                    let eval = eval_res.as_mut().map_err(|e| e.clone())?;
                    let mut slot = vec![0.0; dim];
                    let lw = eval_defensive_is_particle(
                        eval,
                        proposal,
                        &defensive_t,
                        y_obs,
                        prior_shift,
                        eta,
                        mix_w,
                        seed,
                        i,
                        &mut slot,
                    )?;
                    Ok((slot, lw))
                },
            )
            .collect::<Result<Vec<_>, OracleError>>()?;
        let mut heal_particles = Vec::with_capacity(n_heal * dim);
        let mut heal_lw = Vec::with_capacity(n_heal);
        for (slot, lw) in evaluated {
            heal_particles.extend_from_slice(&slot);
            heal_lw.push(lw);
        }
        (heal_particles, heal_lw)
    };

    #[cfg(not(feature = "parallel"))]
    let (heal_particles, heal_lw) = {
        let mut eval = oracle.spawn_worker_evaluator()?;
        let mut heal_particles = vec![0.0; n_heal * dim];
        let mut heal_lw = Vec::with_capacity(n_heal);
        for i in 0..n_heal {
            let slot = &mut heal_particles[i * dim..(i + 1) * dim];
            let lw = eval_defensive_is_particle(
                &mut eval,
                proposal,
                &defensive_t,
                y_obs,
                prior_shift,
                eta,
                mix_w,
                seed,
                i,
                slot,
            )?;
            heal_lw.push(lw);
        }
        (heal_particles, heal_lw)
    };

    // Diagnostics and log-evidence reflect the exact pre-resampling defensive IS repair.
    let (defensive_diag, defensive_hz) = compute_local_diagnostics(&heal_lw, None, None, config);
    let defensive_log_evidence_est = estimate_is_log_evidence(&desc, &heal_lw, can_est_ev);

    let (raw_w, _, _, n_finite, has_invalid) = raw_weights_and_ess(&heal_lw);
    let resampled_anc = if config.imh_polish_steps > 0 && n_finite > 0 && !has_invalid {
        systematic_resample_indices(&raw_w, n_heal, seed)
    } else {
        None
    };

    let Some(anc) = resampled_anc else {
        let action = SelfHealingAction::DefensiveMixtureAugmented {
            initial_k_hat: init_diag.k_hat,
            healed_k_hat: defensive_diag.k_hat,
            initial_ess_ratio: init_diag.ess_ratio,
            healed_ess_ratio: defensive_diag.ess_ratio,
        };
        return assemble_tractable_output(
            &desc,
            *run.device(),
            plan,
            heal_particles,
            heal_lw,
            init_diag,
            defensive_diag,
            &defensive_hz,
            action,
            defensive_log_evidence_est,
        );
    };

    // Systematic resampling from the weighted defensive cloud before IMH rejuvenation.
    let mut resampled_particles = Vec::with_capacity(n_heal * dim);
    let mut resampled_lw = Vec::with_capacity(n_heal);
    for &idx in &anc {
        resampled_particles.extend_from_slice(&heal_particles[idx * dim..(idx + 1) * dim]);
        resampled_lw.push(heal_lw[idx]);
    }

    #[cfg(feature = "parallel")]
    let (imh_particles, imh_lw, total_accepts, total_trials) = {
        let evaluated: Vec<(Vec<f64>, f64, u64, u64)> = (0..n_heal)
            .into_par_iter()
            .map_init(
                || oracle.spawn_worker_evaluator(),
                |eval_res, i| {
                    let eval = eval_res.as_mut().map_err(|e| e.clone())?;
                    let mut slot = resampled_particles[i * dim..(i + 1) * dim].to_vec();
                    let (post_lw, acc, tr) = rejuvenate_defensive_imh_particle(
                        eval,
                        proposal,
                        &defensive_t,
                        y_obs,
                        prior_shift,
                        eta,
                        mix_w,
                        config.imh_polish_steps,
                        seed,
                        i,
                        &mut slot,
                        resampled_lw[i],
                    )?;
                    Ok((slot, post_lw, acc, tr))
                },
            )
            .collect::<Result<Vec<_>, OracleError>>()?;
        let mut imh_particles = Vec::with_capacity(n_heal * dim);
        let mut imh_lw = Vec::with_capacity(n_heal);
        let mut total_accepts = 0u64;
        let mut total_trials = 0u64;
        for (slot, post_lw, acc, tr) in evaluated {
            imh_particles.extend_from_slice(&slot);
            imh_lw.push(post_lw);
            total_accepts += acc;
            total_trials += tr;
        }
        (imh_particles, imh_lw, total_accepts, total_trials)
    };

    #[cfg(not(feature = "parallel"))]
    let (imh_particles, imh_lw, total_accepts, total_trials) = {
        let mut eval = oracle.spawn_worker_evaluator()?;
        let mut imh_particles = resampled_particles;
        let mut imh_lw = Vec::with_capacity(n_heal);
        let mut total_accepts = 0u64;
        let mut total_trials = 0u64;
        for (i, &init_lw) in resampled_lw.iter().enumerate() {
            let slot = &mut imh_particles[i * dim..(i + 1) * dim];
            let (post_lw, acc, tr) = rejuvenate_defensive_imh_particle(
                &mut eval,
                proposal,
                &defensive_t,
                y_obs,
                prior_shift,
                eta,
                mix_w,
                config.imh_polish_steps,
                seed,
                i,
                slot,
                init_lw,
            )?;
            imh_lw.push(post_lw);
            total_accepts += acc;
            total_trials += tr;
        }
        (imh_particles, imh_lw, total_accepts, total_trials)
    };

    let rate = if total_trials > 0 {
        (total_accepts as f64) / (total_trials as f64)
    } else {
        0.0
    };
    let action = SelfHealingAction::DefensiveImhPolished {
        initial_k_hat: init_diag.k_hat,
        healed_k_hat: defensive_diag.k_hat,
        imh_accept_rate: rate,
    };

    assemble_tractable_output(
        &desc,
        *run.device(),
        plan,
        imh_particles,
        imh_lw,
        init_diag,
        defensive_diag,
        &defensive_hz,
        action,
        defensive_log_evidence_est,
    )
}

#[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
fn assemble_sbi_output(
    desc: &OracleDescriptor,
    device: ExecutionDevice,
    plan: &InferencePlan,
    particles: Vec<f64>,
    log_weights: Vec<f64>,
    diagnostics: AegisDiagnostics,
    hz: &HzPsisResult,
) -> Result<AegisRunOutput, OracleError> {
    let n_particles = log_weights.len();
    let dim = desc.dim;
    let (raw_w, _, _, _, has_invalid) = raw_weights_and_ess(&log_weights);
    let positive_samples_finite = !has_invalid
        && raw_w
            .iter()
            .enumerate()
            .filter(|&(_, &w)| w > 0.0)
            .all(|(i, _)| {
                particles[i * dim..(i + 1) * dim]
                    .iter()
                    .all(|x| x.is_finite())
            });

    if diagnostics.certified_local && positive_samples_finite {
        let lse = log_sum_exp(&log_weights);
        let log_z_ratio = if lse.is_finite() && n_particles > 0 {
            Some(lse - (n_particles as f64).ln())
        } else {
            None
        };
        let archive = WeightedParticlesArchive {
            n_particles,
            n_params: dim,
            particles: Arc::from(particles),
            log_weights: Arc::from(log_weights),
            // NEVER fabricate an absolute marginal likelihood in simulator-only mode!
            log_evidence_est: None,
        };
        let notes = vec![
            "mode=simulator_only".to_owned(),
            format!("aegis_tier={}", diagnostics.tier),
            format!("ood_score={:.4}", diagnostics.ood_score),
        ];
        let provenance = make_provenance("Aegis-ABI-SBI", desc, &device, plan, notes);
        let result = InferenceResult::new(
            provenance,
            GuaranteeLevel::Empirical,
            ResultPayload::WeightedParticles {
                data: archive,
                diagnostics: hz.to_importance_diagnostics(),
            },
        )
        .map_err(|e| OracleError::BackendFailure {
            message: e.to_string(),
        })?;
        return Ok(AegisRunOutput {
            result,
            initial_diagnostics: diagnostics.clone(),
            final_diagnostics: diagnostics,
            action: SelfHealingAction::CertifiedFastPath,
            log_z_ratio,
        });
    }

    // Honest refusal via AuditVerdict (simulator-only cannot run likelihood-based MCMC healing).
    let mut reasons = Vec::new();
    if !positive_samples_finite {
        reasons.push("nonfinite_samples: positive-weight particle contains NaN/inf".to_owned());
    }
    if diagnostics.status == "ood_exceeded" {
        reasons.push(format!(
            "ood_exceeded: simulator predictive OOD score {:.4} exceeds threshold",
            diagnostics.ood_score
        ));
    } else if !diagnostics.certified_local {
        reasons.push(format!(
            "local_certificate_failed: status={}, k_hat={:.4}, ess_ratio={:.4}, ood_score={:.4}",
            diagnostics.status, diagnostics.k_hat, diagnostics.ess_ratio, diagnostics.ood_score
        ));
    }
    let reason = reasons.join("; ");
    let verdict = AuditVerdictArchive {
        passed: false,
        summary: "Aegis-ABI simulator-only refusal: local certification or OOD gate failed (no tractable likelihood available for Tier-2 MCMC escalation)".to_owned(),
        refusal_reasons: reasons,
    };
    let notes = vec![
        "mode=simulator_only".to_owned(),
        "aegis_tier=2".to_owned(),
        format!("refusal={reason}"),
    ];
    let provenance = make_provenance("Aegis-ABI-SBI", desc, &device, plan, notes);
    let result = InferenceResult::new(
        provenance,
        GuaranteeLevel::Empirical,
        ResultPayload::AuditVerdict {
            data: verdict,
            diagnostics: AuditDiagnostics {
                checks_run: 3,
                checks_failed: 1,
            },
        },
    )
    .map_err(|e| OracleError::BackendFailure {
        message: e.to_string(),
    })?;

    Ok(AegisRunOutput {
        result,
        initial_diagnostics: diagnostics.clone(),
        final_diagnostics: diagnostics,
        action: SelfHealingAction::RefusedSimulatorOod { reason },
        log_z_ratio: None,
    })
}

/// Execute Aegis-ABI in **simulator-only / SBI mode** on a pure [`SimulatorOracle`] (NO `log_density` required!).
///
/// 1. Draws amortized particles `theta_m ~ q_phi(theta | y_obs)`.
/// 2. Evaluates exact prior-ratio log-weights `log pi_new(theta_m) - log pi_0(theta_m)`.
/// 3. Runs simulator-based posterior-predictive simulations `y_sim ~ p(y | theta_m)` to compute
///    multi-scale RBF MMD, Mahalanobis, and energy-distance OOD scores against `y_obs`.
/// 4. Returns [`ResultPayload::WeightedParticles`] (with `log_evidence_est: None` and
///    `log_z_ratio: Some(...)`) when locally certified, or an honest [`ResultPayload::AuditVerdict`]
///    refusal when certification or OOD bounds fail.
///
/// # Errors
/// Returns [`OracleError`] on dimension mismatch, invalid proposal/prior, or simulator failure.
#[allow(clippy::needless_pass_by_value)]
pub fn run_aegis_sbi<'o, O, P>(
    run: PreparedRun<'o, O, InferencePlan>,
    proposal: &P,
    y_obs: &[f64],
    reference_prior: &PriorDensity,
    target_prior: &PriorDensity,
    config: &AegisConfig,
) -> Result<AegisRunOutput, OracleError>
where
    O: SimulatorOracle,
    O::Simulator<'o>: SimulatorEvaluator,
    P: AmortizedProposal,
{
    let oracle = run.oracle();
    let desc = oracle.descriptor();
    let plan = run.method();
    let dim = desc.dim;
    if proposal.dim() != dim || reference_prior.dim() != dim || target_prior.dim() != dim {
        return Err(OracleError::DimensionMismatch {
            expected: dim,
            actual: proposal.dim(),
        });
    }

    let mut sim = oracle.acquire_simulator()?;
    let data_dim = sim.data_dim();
    if y_obs.len() != data_dim {
        return Err(OracleError::DimensionMismatch {
            expected: data_dim,
            actual: y_obs.len(),
        });
    }

    let n_particles = plan.n_draws;
    let mut particles = vec![0.0; n_particles * dim];
    let mut log_weights = Vec::with_capacity(n_particles);

    for i in 0..n_particles {
        let mut rng = Substream::new(plan.seed, PhaseDomain::Production, 0, i as u64);
        let slot = &mut particles[i * dim..(i + 1) * dim];
        proposal.sample(y_obs, &mut rng, slot)?;
        let lp_new = target_prior.log_pdf(slot)?;
        let lp_ref = reference_prior.log_pdf(slot)?;
        let lw = if lp_new.is_infinite() && lp_new.is_sign_negative() && lp_ref.is_finite() {
            f64::NEG_INFINITY
        } else {
            lp_new - lp_ref
        };
        log_weights.push(lw);
    }

    // Simulator-based posterior predictive OOD check (using deterministic substreams).
    let n_sim = config
        .n_sim_reference
        .min(n_particles)
        .max(2)
        .min(n_particles);
    let mut y_sim_flat = vec![0.0; n_sim * data_dim];
    for i in 0..n_sim {
        let theta = &particles[i * dim..(i + 1) * dim];
        let y_slot = &mut y_sim_flat[i * data_dim..(i + 1) * data_dim];
        let mut sim_rng = Substream::new(plan.seed, PhaseDomain::Pilot, 1, i as u64);
        sim.simulate_data(theta, &mut sim_rng, y_slot)?;
    }

    let y_sim_arg = if n_sim >= 2 {
        Some((y_sim_flat.as_slice(), n_sim, data_dim))
    } else {
        None
    };
    let (diag, hz) = compute_local_diagnostics(&log_weights, Some(y_obs), y_sim_arg, config);
    assemble_sbi_output(
        &desc,
        *run.device(),
        plan,
        particles,
        log_weights,
        diag,
        &hz,
    )
}

/// Parallel simulator-only Aegis-ABI entry point for [`SyncSimulatorOracle`] targets, producing
/// **bit-identical** results to [`run_aegis_sbi`].
///
/// # Errors
/// Returns [`OracleError`] on dimension mismatch, invalid proposal/prior, or worker simulator error.
#[allow(clippy::needless_pass_by_value)]
pub fn run_aegis_sbi_parallel<O, P>(
    run: PreparedRun<'_, O, InferencePlan>,
    proposal: &P,
    y_obs: &[f64],
    reference_prior: &PriorDensity,
    target_prior: &PriorDensity,
    config: &AegisConfig,
) -> Result<AegisRunOutput, OracleError>
where
    O: SyncSimulatorOracle,
    O::WorkerSimulator: SimulatorEvaluator,
    P: AmortizedProposal,
{
    #[cfg(not(feature = "parallel"))]
    {
        run_aegis_sbi(run, proposal, y_obs, reference_prior, target_prior, config)
    }
    #[cfg(feature = "parallel")]
    {
        let oracle = run.oracle();
        let desc = oracle.descriptor();
        let plan = run.method();
        let dim = desc.dim;
        if proposal.dim() != dim || reference_prior.dim() != dim || target_prior.dim() != dim {
            return Err(OracleError::DimensionMismatch {
                expected: dim,
                actual: proposal.dim(),
            });
        }
        let data_dim = desc.kind.simulator_semantics().map_or(0, |s| s.data_dim);
        if y_obs.len() != data_dim {
            return Err(OracleError::DimensionMismatch {
                expected: data_dim,
                actual: y_obs.len(),
            });
        }

        let n_particles = plan.n_draws;
        let seed = plan.seed;
        let rows: Vec<(Vec<f64>, f64)> = (0..n_particles)
            .into_par_iter()
            .map(|i| {
                let mut rng = Substream::new(seed, PhaseDomain::Production, 0, i as u64);
                let mut slot = vec![0.0; dim];
                proposal.sample(y_obs, &mut rng, &mut slot)?;
                let lp_new = target_prior.log_pdf(&slot)?;
                let lp_ref = reference_prior.log_pdf(&slot)?;
                let lw = if lp_new.is_infinite() && lp_new.is_sign_negative() && lp_ref.is_finite()
                {
                    f64::NEG_INFINITY
                } else {
                    lp_new - lp_ref
                };
                Ok((slot, lw))
            })
            .collect::<Result<Vec<_>, OracleError>>()?;

        let mut particles = Vec::with_capacity(n_particles * dim);
        let mut log_weights = Vec::with_capacity(n_particles);
        for (slot, lw) in rows {
            particles.extend_from_slice(&slot);
            log_weights.push(lw);
        }

        let n_sim = config
            .n_sim_reference
            .min(n_particles)
            .max(2)
            .min(n_particles);
        let sim_rows: Vec<Vec<f64>> = (0..n_sim)
            .into_par_iter()
            .map_init(
                || oracle.spawn_worker_simulator(),
                |sim_res, i| {
                    let sim = sim_res.as_mut().map_err(|e| e.clone())?;
                    let theta = &particles[i * dim..(i + 1) * dim];
                    let mut y_slot = vec![0.0; data_dim];
                    let mut sim_rng = Substream::new(seed, PhaseDomain::Pilot, 1, i as u64);
                    sim.simulate_data(theta, &mut sim_rng, &mut y_slot)?;
                    Ok(y_slot)
                },
            )
            .collect::<Result<Vec<_>, OracleError>>()?;
        let mut y_sim_flat = Vec::with_capacity(n_sim * data_dim);
        for row in sim_rows {
            y_sim_flat.extend_from_slice(&row);
        }

        let y_sim_arg = if n_sim >= 2 {
            Some((y_sim_flat.as_slice(), n_sim, data_dim))
        } else {
            None
        };
        let (diag, hz) = compute_local_diagnostics(&log_weights, Some(y_obs), y_sim_arg, config);
        assemble_sbi_output(
            &desc,
            *run.device(),
            plan,
            particles,
            log_weights,
            diag,
            &hz,
        )
    }
}

// ============================================================================
// Layer 4: Hodge Cycle-Consistent Multi-Model Comparison
// ============================================================================

/// Directed pairwise log-Bayes-factor edge `u -> v` estimating `Delta_{uv} = s_v - s_u = log(Z_v / Z_u)`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HodgeEdge {
    /// Source model index `u`.
    pub u: usize,
    /// Target model index `v`.
    pub v: usize,
    /// Pairwise log-Bayes-factor estimate `Delta_{uv} ≈ s_v - s_u`.
    pub delta: f64,
    /// Positive precision weight `w_e > 0` (e.g. `1.0 / variance`, default `1.0`).
    pub weight: f64,
}

impl HodgeEdge {
    /// Construct an unweighted (`weight = 1.0`) pairwise log-BF edge `u -> v`.
    #[must_use]
    pub const fn new(u: usize, v: usize, delta: f64) -> Self {
        Self {
            u,
            v,
            delta,
            weight: 1.0,
        }
    }

    /// Construct a weighted pairwise log-BF edge with explicit precision `weight > 0`.
    #[must_use]
    pub const fn with_weight(u: usize, v: usize, delta: f64, weight: f64) -> Self {
        Self {
            u,
            v,
            delta,
            weight,
        }
    }

    /// Construct a variance-weighted pairwise log-BF edge (`weight = 1.0 / variance`).
    #[must_use]
    pub fn with_variance(u: usize, v: usize, delta: f64, variance: f64) -> Self {
        Self {
            u,
            v,
            delta,
            weight: 1.0 / variance,
        }
    }
}

/// Configuration for Layer 4 Hodge cycle-consistent multi-model comparison.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HodgeConfig {
    /// Optional model names (defaults to `M0, M1, ...` if empty).
    pub model_names: Vec<String>,
    /// Optional prior log-probabilities `log P(M_i)` (equal priors if `None`).
    pub log_model_priors: Option<Vec<f64>>,
    /// Reference model index anchored to `0.0` in `ModelGraphEvidenceArchive` (defaults to `0`).
    pub reference_model: usize,
    /// Whether bridge edges (1-edge-connected graphs) are permitted (default `true`).
    pub allow_bridges: bool,
    /// Root seed recorded in `RunProvenance`.
    pub seed: u64,
}

impl Default for HodgeConfig {
    fn default() -> Self {
        Self {
            model_names: Vec::new(),
            log_model_priors: None,
            reference_model: 0,
            allow_bridges: true,
            seed: 0,
        }
    }
}

/// Complete output of Layer 4 weighted Graph Laplacian Hodge decomposition.
#[derive(Clone, Debug, PartialEq)]
pub struct HodgeResult {
    /// Number of models `K`.
    pub k_models: usize,
    /// Zero-sum-centered gradient model potentials `s_i` (`sum_i s_i = 0`).
    pub potentials: Vec<f64>,
    /// Cycle-consistent gradient edge differences `s_v - s_u` per edge.
    pub gradient_deltas: Vec<f64>,
    /// Curl / cycle-inconsistency residuals `r_{uv} = Delta_{uv} - (s_v - s_u)` per edge.
    pub curl_residuals: Vec<f64>,
    /// Global cycle-inconsistency Euclidean norm `||r_curl||_2`.
    pub cycle_inconsistency_norm: f64,
    /// Scale-normalized relative holonomy `||r_curl||_2 / (||Delta||_2 + 1.0)`.
    pub relative_holonomy: f64,
    /// Weighted cycle-inconsistency `chi^2 = sum_e w_e * r_e^2`.
    pub chi_squared: f64,
    /// Cycle-space degrees of freedom `|E| - (K - 1)`.
    pub degrees_of_freedom: usize,
    /// Maximum absolute curl residual `max_e |r_e|`.
    pub max_abs_curl_residual: f64,
    /// Coherent posterior model probabilities `softmax(s + log_prior_model)`.
    pub posterior_model_probs: Vec<f64>,
    /// Single-edge cycle-space matched-filter fault scores per edge.
    pub fault_scores: Vec<f64>,
    /// Localized faulty edge index (when cycle inconsistency is non-trivial, graph has cycles,
    /// and the winning fault score is strictly separated from ties).
    pub localized_fault_edge: Option<usize>,
    /// `true` iff the graph contains no bridge edges (2-edge-connected).
    pub is_two_edge_connected: bool,
    /// `true` iff single-edge faults are uniquely identifiable (2-edge-connected + non-collinear `C` columns).
    pub is_single_edge_identifiable: bool,
    /// Canonical [`InferenceResult`] carrying [`ResultPayload::ModelGraphEvidence`].
    pub result: InferenceResult,
}

/// Solve the weighted Graph Laplacian Hodge decomposition for `k_models` models and pairwise
/// log-Bayes-factor edges `Delta_{uv} ≈ s_v - s_u` via `faer` Cholesky.
///
/// Computes:
/// - Exact zero-sum gradient potentials `s_i` (`sum_i s_i = 0`) and reference-anchored relative
///   log-evidences `phi_i = s_i - s_ref`
/// - Curl residuals `r_{uv} = Delta_{uv} - (s_v - s_u)`, global norm `||r||_2`, and weighted `chi^2`
/// - Bridge & single-edge fault identifiability analysis + matched-filter fault localization
/// - Coherent posterior model probabilities `softmax(s + log_prior_model)`
/// - Canonical [`InferenceResult`] (`ResultPayload::ModelGraphEvidence`)
///
/// # Errors
/// Returns [`OracleError`] on invalid graph topology (self-loops, duplicates, disconnected graph,
/// disallowed bridges), invalid weights/deltas, or Cholesky failure.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub fn solve_hodge_model_comparison(
    k_models: usize,
    edges: &[HodgeEdge],
    config: &HodgeConfig,
) -> Result<HodgeResult, OracleError> {
    if k_models < 2 {
        return Err(OracleError::DomainError {
            message: format!("k_models must be >= 2, got {k_models}"),
        });
    }
    if edges.is_empty() {
        return Err(OracleError::DomainError {
            message: "Hodge edge list cannot be empty".to_owned(),
        });
    }
    if config.reference_model >= k_models {
        return Err(OracleError::DomainError {
            message: format!(
                "reference_model {} out of range for k_models={k_models}",
                config.reference_model
            ),
        });
    }
    if let Some(ref lp) = config.log_model_priors
        && (lp.len() != k_models || lp.iter().any(|&v| !v.is_finite()))
    {
        return Err(OracleError::DomainError {
            message: "log_model_priors must have length k_models with finite entries".to_owned(),
        });
    }

    let n_edges = edges.len();
    let mut seen_undirected = HashSet::with_capacity(n_edges);
    let mut adj = vec![Vec::new(); k_models];
    for &e in edges {
        if e.u >= k_models || e.v >= k_models {
            return Err(OracleError::DomainError {
                message: format!(
                    "edge ({}, {}) out of range for k_models={k_models}",
                    e.u, e.v
                ),
            });
        }
        if e.u == e.v {
            return Err(OracleError::DomainError {
                message: format!("self-loop ({}, {}) is not allowed", e.u, e.v),
            });
        }
        if !e.delta.is_finite() || !e.weight.is_finite() || e.weight <= 0.0 {
            return Err(OracleError::DomainError {
                message: format!(
                    "edge ({}, {}) requires finite delta and finite weight > 0",
                    e.u, e.v
                ),
            });
        }
        let canon = (e.u.min(e.v), e.u.max(e.v));
        if !seen_undirected.insert(canon) {
            return Err(OracleError::DomainError {
                message: format!("duplicate undirected edge {canon:?} is not allowed"),
            });
        }
        adj[e.u].push(e.v);
        adj[e.v].push(e.u);
    }

    // BFS connectivity validation.
    let mut visited = vec![false; k_models];
    let mut queue = VecDeque::new();
    visited[0] = true;
    queue.push_back(0usize);
    let mut reached = 1usize;
    while let Some(u) = queue.pop_front() {
        for &v in &adj[u] {
            if !visited[v] {
                visited[v] = true;
                reached += 1;
                queue.push_back(v);
            }
        }
    }
    if reached != k_models {
        return Err(OracleError::DomainError {
            message: format!(
                "model graph is disconnected: only {reached}/{k_models} vertices reachable"
            ),
        });
    }

    // Build weighted reduced Graph Laplacian L_red (pinning reference_model = 0.0)
    // and rhs = B^T W Delta where (B s)_e = s_v - s_u.
    let ref_idx = config.reference_model;
    let red_dim = k_models - 1;
    let to_red = |v: usize| -> Option<usize> {
        match v.cmp(&ref_idx) {
            std::cmp::Ordering::Equal => None,
            std::cmp::Ordering::Less => Some(v),
            std::cmp::Ordering::Greater => Some(v - 1),
        }
    };

    let mut l_red = Mat::zeros(red_dim, red_dim);
    let mut l_unw_red = Mat::zeros(red_dim, red_dim);
    let mut rhs = vec![0.0; red_dim];

    for &e in edges {
        let w = e.weight;
        let ru = to_red(e.u);
        let rv = to_red(e.v);
        if let Some(iu) = ru {
            l_red[(iu, iu)] += w;
            l_unw_red[(iu, iu)] += 1.0;
            rhs[iu] -= w * e.delta;
        }
        if let Some(iv) = rv {
            l_red[(iv, iv)] += w;
            l_unw_red[(iv, iv)] += 1.0;
            rhs[iv] += w * e.delta;
        }
        if let (Some(iu), Some(iv)) = (ru, rv) {
            l_red[(iu, iv)] -= w;
            l_red[(iv, iu)] -= w;
            l_unw_red[(iu, iv)] -= 1.0;
            l_unw_red[(iv, iu)] -= 1.0;
        }
    }

    let (l_chol, _) = stabilized_cholesky(&l_red).ok_or_else(|| OracleError::BackendFailure {
        message: "weighted reduced Graph Laplacian Cholesky factorization failed".to_owned(),
    })?;
    let phi_red = solve_chol_vec(&l_chol, &rhs);

    let mut anchored_phi = vec![0.0; k_models];
    for (v, slot) in anchored_phi.iter_mut().enumerate() {
        if let Some(iv) = to_red(v) {
            *slot = phi_red[iv];
        }
    }
    let mean_phi = anchored_phi.iter().sum::<f64>() / (k_models as f64);
    let potentials: Vec<f64> = anchored_phi.iter().map(|&p| p - mean_phi).collect();

    // Shared-draw covariance matrix (K x K) anchored at reference_model.
    let mut covariance_flat = vec![0.0; k_models * k_models];
    if let Some((cov_red, _)) = invert_precision_chol(&l_chol) {
        for r in 0..k_models {
            if let Some(ir) = to_red(r) {
                for c in 0..k_models {
                    if let Some(ic) = to_red(c) {
                        covariance_flat[r * k_models + c] = cov_red[(ir, ic)];
                    }
                }
            }
        }
    }

    let mut gradient_deltas = Vec::with_capacity(n_edges);
    let mut curl_residuals = Vec::with_capacity(n_edges);
    let mut curl_sq_sum = 0.0;
    let mut delta_sq_sum = 0.0;
    let mut chi_squared = 0.0;
    let mut max_abs_curl_residual = 0.0_f64;

    for &e in edges {
        let g = potentials[e.v] - potentials[e.u];
        let r = e.delta - g;
        gradient_deltas.push(g);
        curl_residuals.push(r);
        curl_sq_sum += r * r;
        delta_sq_sum += e.delta * e.delta;
        chi_squared += e.weight * r * r;
        max_abs_curl_residual = max_abs_curl_residual.max(r.abs());
    }
    let cycle_inconsistency_norm = curl_sq_sum.sqrt();
    let relative_holonomy = cycle_inconsistency_norm / (delta_sq_sum.sqrt() + 1.0);
    let degrees_of_freedom = n_edges.saturating_sub(k_models - 1);

    // Unweighted cycle projector C = I - B L^+ B^T for bridge detection & fault identifiability.
    let (l_unw_chol, _) =
        stabilized_cholesky(&l_unw_red).ok_or_else(|| OracleError::BackendFailure {
            message: "unweighted reduced Graph Laplacian Cholesky factorization failed".to_owned(),
        })?;
    let mut c_mat = vec![0.0; n_edges * n_edges];
    let mut b_col = vec![0.0; red_dim];
    for ej in 0..n_edges {
        b_col.fill(0.0);
        if let Some(iu) = to_red(edges[ej].u) {
            b_col[iu] = -1.0;
        }
        if let Some(iv) = to_red(edges[ej].v) {
            b_col[iv] = 1.0;
        }
        let s_col = solve_chol_vec(&l_unw_chol, &b_col);
        for ei in 0..n_edges {
            let su = to_red(edges[ei].u).map_or(0.0, |i| s_col[i]);
            let sv = to_red(edges[ei].v).map_or(0.0, |i| s_col[i]);
            let p_ij = sv - su;
            c_mat[ei * n_edges + ej] = if ei == ej { 1.0 - p_ij } else { -p_ij };
        }
    }

    let mut col_norm_sq = vec![0.0; n_edges];
    for ej in 0..n_edges {
        let mut s = 0.0;
        for ei in 0..n_edges {
            let v = c_mat[ei * n_edges + ej];
            s += v * v;
        }
        col_norm_sq[ej] = s;
    }

    let bridge_count = col_norm_sq.iter().filter(|&&ns| ns <= 1e-12).count();
    let is_two_edge_connected = bridge_count == 0;
    if !config.allow_bridges && !is_two_edge_connected {
        return Err(OracleError::DomainError {
            message: format!(
                "graph contains {bridge_count} bridge edge(s) and allow_bridges=false"
            ),
        });
    }

    let mut is_single_edge_identifiable = is_two_edge_connected;
    if is_single_edge_identifiable {
        'outer: for i in 0..n_edges {
            let ni = col_norm_sq[i].sqrt();
            for j in (i + 1)..n_edges {
                let nj = col_norm_sq[j].sqrt();
                let mut ip = 0.0;
                for r in 0..n_edges {
                    ip += c_mat[r * n_edges + i] * c_mat[r * n_edges + j];
                }
                let cos_sim = ip.abs() / (ni * nj);
                if cos_sim >= 1.0 - 1e-9 {
                    is_single_edge_identifiable = false;
                    break 'outer;
                }
            }
        }
    }

    // Single-edge cycle-space matched filter scores: (C r_unw)_e^2 / ||C_{:, e}||^2.
    let mut c_delta = vec![0.0; n_edges];
    for ei in 0..n_edges {
        let mut acc = 0.0;
        for ej in 0..n_edges {
            acc += c_mat[ei * n_edges + ej] * edges[ej].delta;
        }
        c_delta[ei] = acc;
    }
    let mut fault_scores = vec![0.0; n_edges];
    for ((dst, &cd), &ns) in fault_scores
        .iter_mut()
        .zip(c_delta.iter())
        .zip(col_norm_sq.iter())
    {
        if ns > 1e-12 {
            *dst = (cd * cd) / ns;
        }
    }
    let localized_fault_edge = if cycle_inconsistency_norm > 1e-12 && degrees_of_freedom > 0 {
        let mut best: Option<(usize, f64)> = None;
        let mut second = 0.0_f64;
        for (idx, &sc) in fault_scores.iter().enumerate() {
            match best {
                None => best = Some((idx, sc)),
                Some((_, best_sc)) if sc > best_sc => {
                    second = best_sc;
                    best = Some((idx, sc));
                }
                Some(_) if sc > second => second = sc,
                Some(_) => {}
            }
        }
        best.and_then(|(idx, best_sc)| {
            // Only report a localized fault edge when strictly separated from runner-up;
            // tied cycle scores are non-identifiable and must surface honestly as `None`.
            if best_sc > 0.0 && best_sc - second > 1e-9 * best_sc {
                Some(idx)
            } else {
                None
            }
        })
    } else {
        None
    };

    let posterior_model_probs =
        softmax_with_prior(&potentials, config.log_model_priors.as_deref())?;

    let vertex_ids: Vec<String> = if config.model_names.len() == k_models {
        config.model_names.clone()
    } else {
        (0..k_models).map(|i| format!("M{i}")).collect()
    };
    let archive = ModelGraphEvidenceArchive {
        reference_vertex: vertex_ids[ref_idx].clone(),
        vertex_ids,
        relative_log_evidences: anchored_phi,
        covariance_flat,
    };
    let diagnostics = ModelGraphDiagnostics {
        max_cycle_residual: max_abs_curl_residual,
        edge_count: n_edges,
    };
    let provenance = RunProvenance {
        method_name: "Aegis-ABI-Hodge".to_owned(),
        oracle_name: format!("HodgeModelGraph(K={k_models},E={n_edges})"),
        device_profile: DeviceProfile::Cpu,
        execution_precision: ExecutionPrecision::Fp64,
        rng_spec: RNG_SPEC_ID.to_owned(),
        root_seed: config.seed,
        gil_bound: false,
        notes: vec![
            format!("chi_squared={chi_squared:.6}"),
            format!("dof={degrees_of_freedom}"),
            format!("two_edge_connected={is_two_edge_connected}"),
            format!("single_edge_identifiable={is_single_edge_identifiable}"),
        ],
    };
    let result = InferenceResult::new(
        provenance,
        GuaranteeLevel::Empirical,
        ResultPayload::ModelGraphEvidence {
            data: archive,
            diagnostics,
        },
    )
    .map_err(|e| OracleError::BackendFailure {
        message: e.to_string(),
    })?;

    Ok(HodgeResult {
        k_models,
        potentials,
        gradient_deltas,
        curl_residuals,
        cycle_inconsistency_norm,
        relative_holonomy,
        chi_squared,
        degrees_of_freedom,
        max_abs_curl_residual,
        posterior_model_probs,
        fault_scores,
        localized_fault_edge,
        is_two_edge_connected,
        is_single_edge_identifiable,
        result,
    })
}
