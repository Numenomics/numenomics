//! Paper 04: Lévy-Curl Transport with strict Pilot -> Frozen Plan -> Production separation.
//!
//! Fits transport controls (base Gaussian, step-size schedule, and skew-symmetric curl
//! gauge `J = -J^T`) in `PhaseDomain::Pilot`, freezes them into [`FittedTransportPlan`],
//! and executes an even-sized antithetic particle ensemble in `PhaseDomain::Production`
//! using subordinated `(alpha/2)`-stable jumps and Metropolis-adjusted AIS exact weights.
//!
//! Native Rust core (SIMD + Rayon parallel by default; optional `default-features = false`
//! for `wasm32-unknown-unknown` with zero OS threads, I/O, or `std::time`).

use core::f64::consts::PI;
use std::sync::Arc;

use numenomics_core::cert::GuaranteeLevel;
use numenomics_core::oracle::{
    DensityOracle, EvalOutcome, GradEvaluator, OracleDescriptor, OracleError, SyncOracle,
};
use numenomics_core::plan::{ExecutionDevice, InferencePlan, PreparedParallelRun, PreparedRun};
use numenomics_core::result::{InferenceResult, ResultPayload, WeightedParticlesArchive};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::simd::gemv_row_major;
use numenomics_core::special::log_sum_exp;
use numenomics_diag::psis::{TiedWeightsPolicy, compute_hz_psis};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::math::{can_report_evidence, diag_gaussian_log_norm, make_provenance};

/// Configuration for Paper 04 Lévy-Curl Transport pilot fitting and execution.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LevyCurlConfig {
    /// Stability index `alpha in (1.0, 2.0]` (subordinator index is `alpha / 2`; default `1.85`).
    pub alpha: f64,
    /// Number of annealed bridge steps `T` (default `12`).
    pub n_steps: usize,
    /// Skew-symmetric curl gauge amplitude (default `0.15`).
    pub curl_strength: f64,
    /// Base step size for subordinated Lévy-Curl transitions (default `0.25`).
    pub step_size: f64,
    /// Pilot particle budget used strictly in `PhaseDomain::Pilot` (default `24`).
    pub pilot_budget: usize,
    /// Initial base Gaussian standard deviation (default `1.5`).
    pub base_scale: f64,
}

impl Default for LevyCurlConfig {
    fn default() -> Self {
        Self {
            alpha: 1.85,
            n_steps: 12,
            curl_strength: 0.15,
            step_size: 0.25,
            pilot_budget: 24,
            base_scale: 1.5,
        }
    }
}

/// Frozen pilot-fitted transport plan (strictly separated from production execution).
///
/// Fitted in `PhaseDomain::Pilot` and immutable during `PhaseDomain::Production`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FittedTransportPlan {
    /// Parameter dimension `d`.
    pub dim: usize,
    /// Stability index `alpha in (1.0, 2.0]`.
    pub alpha: f64,
    /// Monotone annealing schedule `0 = beta_0 < beta_1 < ... < beta_T = 1`.
    pub betas: Vec<f64>,
    /// Per-step diffusion step sizes (length `T`).
    pub step_sizes: Vec<f64>,
    /// Frozen row-major `d x d` skew-symmetric curl gauge matrix `J` (`J^T = -J`).
    pub curl_matrix: Vec<f64>,
    /// Frozen base Gaussian mean `mu_0`.
    pub base_mean: Vec<f64>,
    /// Frozen base Gaussian diagonal standard deviations `sigma_0`.
    pub base_scale: Vec<f64>,
}

impl FittedTransportPlan {
    /// Verify skew-symmetry `J^T = -J` and parameter validity.
    fn validate(&self, dim: usize) -> Result<(), OracleError> {
        if self.dim != dim
            || self.base_mean.len() != dim
            || self.base_scale.len() != dim
            || self.curl_matrix.len() != dim * dim
        {
            return Err(OracleError::DimensionMismatch {
                expected: dim,
                actual: self.dim,
            });
        }
        if !self.alpha.is_finite() || self.alpha <= 1.0 || self.alpha > 2.0 {
            return Err(OracleError::DomainError {
                message: format!("Levy-Curl alpha must lie in (1.0, 2.0], got {}", self.alpha),
            });
        }
        if self.betas.len() < 2 || self.step_sizes.len() + 1 != self.betas.len() {
            return Err(OracleError::DomainError {
                message: "invalid annealing schedule lengths in FittedTransportPlan".to_owned(),
            });
        }
        if self.betas.iter().any(|b| !b.is_finite()) {
            return Err(OracleError::DomainError {
                message: "annealing schedule betas must all be finite".to_owned(),
            });
        }
        #[allow(clippy::float_cmp)]
        if self.betas[0] != 0.0 || *self.betas.last().unwrap_or(&f64::NAN) != 1.0 {
            return Err(OracleError::DomainError {
                message: format!(
                    "annealing schedule must start at 0.0 and end at 1.0, got [{}, .., {}]",
                    self.betas[0],
                    self.betas.last().copied().unwrap_or(f64::NAN)
                ),
            });
        }
        for w in self.betas.windows(2) {
            if w[1] < w[0] {
                return Err(OracleError::DomainError {
                    message: format!(
                        "annealing schedule must be non-decreasing, found {} -> {}",
                        w[0], w[1]
                    ),
                });
            }
        }
        if self.step_sizes.iter().any(|&s| !s.is_finite() || s <= 0.0) {
            return Err(OracleError::DomainError {
                message: "all step_sizes in FittedTransportPlan must be finite and > 0".to_owned(),
            });
        }
        if self.base_scale.iter().any(|&s| !s.is_finite() || s <= 0.0)
            || self.base_mean.iter().any(|m| !m.is_finite())
        {
            return Err(OracleError::DomainError {
                message: "base_mean must be finite and base_scale must be finite and > 0"
                    .to_owned(),
            });
        }
        for i in 0..dim {
            if self.curl_matrix[i * dim + i].abs() > 1e-12 {
                return Err(OracleError::DomainError {
                    message: "curl_matrix diagonal must be zero (skew-symmetric)".to_owned(),
                });
            }
            for j in (i + 1)..dim {
                if (self.curl_matrix[i * dim + j] + self.curl_matrix[j * dim + i]).abs() > 1e-12 {
                    return Err(OracleError::DomainError {
                        message: "curl_matrix must be skew-symmetric (J^T = -J)".to_owned(),
                    });
                }
            }
        }
        Ok(())
    }
}

/// Summary distinguishing the unbiased linear-scale evidence estimate `Z_hat`
/// from the biased (by Jensen's inequality) log-scale `log Z_hat`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LevyCurlEvidenceSummary {
    /// Unbiased Monte Carlo normalizing constant estimate `Z_hat = mean(exp(log_w))`.
    pub z_hat_unbiased: f64,
    /// Biased log-evidence estimate `log(Z_hat)` (downward-biased by Jensen's inequality).
    pub log_z_hat_biased: f64,
}

/// Extract unbiased `Z_hat` and biased `log Z_hat` from raw AIS log-weights.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn summarize_levy_curl_evidence(log_weights: &[f64]) -> Option<LevyCurlEvidenceSummary> {
    if log_weights.is_empty() {
        return None;
    }
    let lse = log_sum_exp(log_weights);
    if !lse.is_finite() {
        return None;
    }
    let log_z_hat = lse - (log_weights.len() as f64).ln();
    Some(LevyCurlEvidenceSummary {
        z_hat_unbiased: log_z_hat.exp(),
        log_z_hat_biased: log_z_hat,
    })
}

/// Sample a positive `(alpha / 2)`-stable subordinator `S > 0` via the
/// Chambers–Mallows–Stuck (CMS) algorithm (Chambers et al. 1976).
///
/// For `alpha == 2.0`, returns `1.0` deterministically (pure Gaussian diffusion).
fn sample_positive_stable_subordinator(alpha: f64, rng: &mut Substream) -> f64 {
    if alpha >= 1.999_999 {
        return 1.0;
    }
    let gamma_idx = 0.5 * alpha; // in (0.5, 1.0)
    let u = rng.uniform_f64() * PI - 0.5 * PI; // (-pi/2, pi/2)
    let w = -rng.uniform_f64().ln(); // Exp(1)

    // Positive stable with index gamma_idx in (0, 1):
    // S = (sin(gamma * (u + pi/2)) / cos(u)^{1/gamma}) * (cos(u - gamma*(u + pi/2)) / w)^{(1-gamma)/gamma}
    let phi = u + 0.5 * PI; // (0, pi)
    let term1 = (gamma_idx * phi).sin() / u.cos().powf(1.0 / gamma_idx);
    let cos_diff = (u - gamma_idx * phi).cos().max(1e-12);
    let term2 = (cos_diff / w).powf((1.0 - gamma_idx) / gamma_idx);
    let s = (term1 * term2).abs();
    // Clamp extremes cleanly to keep subordinated step sizes numerically well-conditioned.
    if s.is_finite() {
        s.clamp(0.05, 25.0)
    } else {
        1.0
    }
}

/// Structural dispatch class for the frozen skew-symmetric curl matrix `J`.
#[derive(Clone, Copy, Debug, PartialEq)]
enum CompiledCurl {
    /// Identically zero curl matrix (`J = 0`).
    Zero,
    /// Exact checkerboard skew-symmetric gauge:
    /// `J_{i,k} = (-1)^(i+k) * c` for `k > i`, `-(-1)^(i+k) * c` for `k < i`, `0` on diagonal.
    Checkerboard(f64),
    /// General skew-symmetric matrix dispatched via SIMD `gemv_row_major`.
    Dense,
}

impl CompiledCurl {
    /// Detect `Zero`, `Checkerboard(c)`, or `Dense` in a single `O(d^2)` scan after `validate()`.
    #[allow(clippy::float_cmp)]
    fn detect(curl_matrix: &[f64], dim: usize) -> Self {
        if dim == 0 || curl_matrix.iter().all(|&v| v == 0.0) {
            return Self::Zero;
        }
        if dim == 1 {
            return Self::Dense;
        }
        // Entry (0, 1) has (-1)^(0+1) * c = -c, so candidate amplitude is c = -J[0, 1].
        let c = -curl_matrix[1];
        if !c.is_finite() || c == 0.0 {
            return Self::Dense;
        }
        for i in 0..dim {
            if curl_matrix[i * dim + i] != 0.0 {
                return Self::Dense;
            }
            let row_i = i * dim;
            for k in (i + 1)..dim {
                let expected = if (i + k) & 1 == 0 { c } else { -c };
                if curl_matrix[row_i + k] != expected || curl_matrix[k * dim + i] != -expected {
                    return Self::Dense;
                }
            }
        }
        Self::Checkerboard(c)
    }

    /// Compute curl-augmented drift `(0.5 * h^2 * I + h * J) * grad` into `drift_out`.
    #[inline]
    fn compute_drift(self, grad: &[f64], curl_matrix: &[f64], h: f64, drift_out: &mut [f64]) {
        let d = grad.len();
        let half_h2 = 0.5 * h * h;
        match self {
            Self::Zero => {
                for (out, &g) in drift_out.iter_mut().zip(grad.iter()) {
                    *out = half_h2 * g;
                }
            }
            Self::Checkerboard(c) => {
                // Exact O(d) alternating prefix-suffix identity (formally verified in Lean 4):
                // (J g)_i = (-1)^i * c * ((sum_k (-1)^k g_k) - 2 * (sum_{k < i} (-1)^k g_k) - (-1)^i g_i).
                // Process pairs (g_{2k}, g_{2k+1}) with rem_alt = total_alt - 2 * prefix_{2k}
                // to halve the loop-carried FADD dependency chain and eliminate sign flips.
                let mut total_alt = 0.0_f64;
                let (grad_pairs, grad_rem) = grad.as_chunks::<2>();
                for &[g0, g1] in grad_pairs {
                    total_alt += g0 - g1;
                }
                if let Some(&last) = grad_rem.first() {
                    total_alt += last;
                }

                let hc = h * c;
                let mut rem_alt = total_alt;
                let (out_pairs, out_rem) = drift_out.as_chunks_mut::<2>();
                for (op, &[g0, g1]) in out_pairs.iter_mut().zip(grad_pairs.iter()) {
                    op[0] = half_h2.mul_add(g0, hc * (rem_alt - g0));
                    op[1] = half_h2.mul_add(g1, hc * (2.0 * g0 - g1 - rem_alt));
                    rem_alt = (g1 - g0).mul_add(2.0, rem_alt);
                }
                if let (Some(o_last), Some(&g_last)) = (out_rem.first_mut(), grad_rem.first()) {
                    *o_last = half_h2.mul_add(g_last, hc * (rem_alt - g_last));
                }
            }
            Self::Dense => {
                gemv_row_major(curl_matrix, d, d, grad, drift_out);
                for (out, &g) in drift_out.iter_mut().zip(grad.iter()) {
                    *out = half_h2.mul_add(g, h * (*out));
                }
            }
        }
    }
}

/// Internal precompiled representation of a validated [`FittedTransportPlan`].
struct CompiledPlan<'a> {
    fitted: &'a FittedTransportPlan,
    curl: CompiledCurl,
    inv_var: Vec<f64>,
    log_norm_0: f64,
}

impl<'a> CompiledPlan<'a> {
    fn compile(fitted: &'a FittedTransportPlan) -> Self {
        let curl = CompiledCurl::detect(&fitted.curl_matrix, fitted.dim);
        let inv_var: Vec<f64> = fitted.base_scale.iter().map(|&s| 1.0 / (s * s)).collect();
        let log_norm_0 = diag_gaussian_log_norm(&fitted.base_scale);
        Self {
            fitted,
            curl,
            inv_var,
            log_norm_0,
        }
    }
}

/// Evaluate base Gaussian log-density using precomputed `inv_var` and `log_norm_0`
/// (zero `ln()` or division per step).
#[inline]
fn base_gaussian_log_density(x: &[f64], compiled: &CompiledPlan<'_>) -> f64 {
    let base_mean = &compiled.fitted.base_mean;
    let inv_var = &compiled.inv_var;
    let mut quad = 0.0_f64;
    for ((&xi, &mi), &iv) in x.iter().zip(base_mean.iter()).zip(inv_var.iter()) {
        let dx = xi - mi;
        quad += dx * dx * iv;
    }
    compiled.log_norm_0 - 0.5 * quad
}

/// Combine cached target `(lp_target, grad_target)` with fresh base Gaussian `(lp0, g0)`
/// at annealing temperature `beta`, writing annealed gradient into `grad_out` and returning
/// `(lp_beta, lp0)`. Performs zero `ln()` or divisions using precomputed `inv_var` and `log_norm_0`.
#[inline]
fn combine_annealed(
    x: &[f64],
    beta: f64,
    compiled: &CompiledPlan<'_>,
    lp_target: f64,
    grad_target: &[f64],
    grad_out: &mut [f64],
) -> (f64, f64) {
    let base_mean = &compiled.fitted.base_mean;
    let inv_var = &compiled.inv_var;
    let one_minus_beta = 1.0 - beta;
    let mut quad = 0.0_f64;
    for i in 0..x.len() {
        let dx = x[i] - base_mean[i];
        let iv = inv_var[i];
        quad += dx * dx * iv;
        let g0 = -dx * iv;
        grad_out[i] = one_minus_beta.mul_add(g0, beta * grad_target[i]);
    }
    let lp0 = compiled.log_norm_0 - 0.5 * quad;
    let lp_beta = one_minus_beta.mul_add(lp0, beta * lp_target);
    (lp_beta, lp0)
}

/// Fit and freeze a [`FittedTransportPlan`] strictly in `PhaseDomain::Pilot` using `eval`.
#[allow(clippy::cast_precision_loss)]
fn fit_levy_curl_plan_with_eval<E: GradEvaluator>(
    eval: &mut E,
    dim: usize,
    seed: u64,
    config: &LevyCurlConfig,
) -> Result<FittedTransportPlan, OracleError> {
    if !config.alpha.is_finite() || config.alpha <= 1.0 || config.alpha > 2.0 {
        return Err(OracleError::DomainError {
            message: format!(
                "Levy-Curl alpha must lie in (1.0, 2.0], got {}",
                config.alpha
            ),
        });
    }
    let n_steps = config.n_steps.max(2);

    // Pilot exploration in `PhaseDomain::Pilot`: short gradient-ascent probes to estimate
    // target location and rough scale without touching `PhaseDomain::Production`.
    let mut pilot_rng = Substream::new(seed, PhaseDomain::Pilot, 0, 0);
    let mut x = vec![0.0; dim];
    let mut grad = vec![0.0; dim];
    let mut best_x = vec![0.0; dim];
    let mut best_lp = f64::NEG_INFINITY;

    let pilot_iters = config.pilot_budget.max(8);
    for step in 0..pilot_iters {
        if step == 0 {
            x.fill(0.0);
        }
        match eval.log_density_grad(&x, &mut grad) {
            Ok(EvalOutcome::Finite(lp)) if lp.is_finite() => {
                if lp > best_lp {
                    best_lp = lp;
                    best_x.clone_from(&x);
                }
                let lr = 0.05 / (1.0 + 0.1 * (step as f64));
                for i in 0..dim {
                    let g = grad[i].clamp(-10.0, 10.0);
                    x[i] += lr * g + 0.05 * pilot_rng.normal_f64();
                }
            }
            Ok(EvalOutcome::OutsideSupport | EvalOutcome::Finite(_))
            | Err(OracleError::DomainError { .. } | OracleError::NonFiniteOutput { .. }) => {
                for i in 0..dim {
                    x[i] = best_x[i] + 0.25 * pilot_rng.normal_f64();
                }
            }
            Err(fatal) => return Err(fatal),
        }
    }

    // Build frozen skew-symmetric curl gauge J = -J^T.
    let mut curl_matrix = vec![0.0; dim * dim];
    if dim >= 2 && config.curl_strength.abs() > 0.0 {
        for i in 0..dim {
            for j in (i + 1)..dim {
                let sign = if (i + j) % 2 == 0 { 1.0 } else { -1.0 };
                let val = sign * config.curl_strength / (dim as f64).sqrt();
                curl_matrix[i * dim + j] = val;
                curl_matrix[j * dim + i] = -val;
            }
        }
    }

    // Quadratic-spaced annealing schedule 0 = beta_0 < ... < beta_T = 1.
    let mut betas = Vec::with_capacity(n_steps + 1);
    for t in 0..=n_steps {
        let frac = (t as f64) / (n_steps as f64);
        betas.push(frac * frac);
    }
    let step_sizes = vec![config.step_size.clamp(0.02, 1.0); n_steps];

    let fitted = FittedTransportPlan {
        dim,
        alpha: config.alpha,
        betas,
        step_sizes,
        curl_matrix,
        base_mean: best_x,
        base_scale: vec![config.base_scale.max(0.25); dim],
    };
    fitted.validate(dim)?;
    Ok(fitted)
}

/// Fit and freeze a [`FittedTransportPlan`] strictly in `PhaseDomain::Pilot`.
///
/// # Errors
/// Returns [`OracleError`] on invalid configuration or fatal evaluator error.
pub fn fit_levy_curl_plan<'o, O>(
    run: &PreparedRun<'o, O, InferencePlan>,
    config: &LevyCurlConfig,
) -> Result<FittedTransportPlan, OracleError>
where
    O: DensityOracle,
    O::Evaluator<'o>: GradEvaluator,
{
    let dim = run.oracle().descriptor().dim;
    let seed = run.method().seed;
    let mut eval = run.oracle().acquire_evaluator()?;
    fit_levy_curl_plan_with_eval(&mut eval, dim, seed, config)
}

/// Fit and freeze a [`FittedTransportPlan`] strictly in `PhaseDomain::Pilot` for a
/// [`PreparedParallelRun`].
///
/// # Errors
/// Returns [`OracleError`] on invalid configuration or fatal evaluator error.
pub fn fit_levy_curl_plan_parallel<O>(
    run: &PreparedParallelRun<'_, O, InferencePlan>,
    config: &LevyCurlConfig,
) -> Result<FittedTransportPlan, OracleError>
where
    O: SyncOracle,
    O::WorkerEvaluator: GradEvaluator,
{
    let dim = run.oracle().descriptor().dim;
    let seed = run.method().seed;
    let mut eval = run.oracle().spawn_worker_evaluator()?;
    fit_levy_curl_plan_with_eval(&mut eval, dim, seed, config)
}

/// Reusable per-worker scratch buffers for Paper 04 antithetic pair propagation.
struct LevyPairScratch {
    z0: Vec<f64>,
    z_step: Vec<f64>,
    grad_tgt_curr: [Vec<f64>; 2],
    grad_tgt_prop: Vec<f64>,
    grad_cur: Vec<f64>,
    grad_prop: Vec<f64>,
    drift_cur: Vec<f64>,
    drift_prop: Vec<f64>,
    x_prop: Vec<f64>,
}

impl LevyPairScratch {
    fn new(dim: usize) -> Self {
        Self {
            z0: vec![0.0; dim],
            z_step: vec![0.0; dim],
            grad_tgt_curr: [vec![0.0; dim], vec![0.0; dim]],
            grad_tgt_prop: vec![0.0; dim],
            grad_cur: vec![0.0; dim],
            grad_prop: vec![0.0; dim],
            drift_cur: vec![0.0; dim],
            drift_prop: vec![0.0; dim],
            x_prop: vec![0.0; dim],
        }
    }
}

/// Scalar statistics returned by a single antithetic particle pair in Paper 04.
#[derive(Clone, Copy, Debug)]
struct LevyPairStats {
    log_weights: [f64; 2],
    n_accepted: u64,
    n_proposed: u64,
}

/// Propagate a single antithetic particle pair `pair_idx` through the frozen transport plan,
/// writing final states directly into `pair_particles` (`[x_pos (dim), x_neg (dim)]`).
///
/// Caches `(lp_target, grad_target)` across annealing steps so accepted proposals reuse their
/// target evaluation at step `t + 1` and rejected proposals reuse `x_curr`'s cached evaluation.
#[allow(clippy::similar_names, clippy::too_many_lines)]
fn run_levy_curl_pair<E: GradEvaluator>(
    eval: &mut E,
    dim: usize,
    seed: u64,
    pair_idx: usize,
    compiled: &CompiledPlan<'_>,
    scratch: &mut LevyPairScratch,
    pair_particles: &mut [f64],
) -> Result<LevyPairStats, OracleError> {
    let fitted = compiled.fitted;
    let n_steps = fitted.step_sizes.len();
    let mut prod_rng = Substream::new(seed, PhaseDomain::Production, 0, pair_idx as u64);
    let mut pair_rng = Substream::new(seed, PhaseDomain::Resampling, 0, pair_idx as u64);

    // Antithetic base draws x0^{(+)} = mu_0 + sigma_0 * z0, x0^{(-)} = mu_0 - sigma_0 * z0.
    prod_rng.fill_normal_f64(&mut scratch.z0);
    let (x_pos, x_neg) = pair_particles.split_at_mut(dim);
    for d in 0..dim {
        x_pos[d] = fitted.base_mean[d] + fitted.base_scale[d] * scratch.z0[d];
        x_neg[d] = fitted.base_mean[d] - fitted.base_scale[d] * scratch.z0[d];
    }

    let mut states = [x_pos, x_neg];
    let mut lw_pair = [0.0_f64; 2];
    let mut cached_lp_tgt = [0.0_f64; 2];
    let mut n_accepted = 0_u64;
    let mut n_proposed = 0_u64;

    for t in 1..=n_steps {
        let beta_prev = fitted.betas[t - 1];
        let beta_curr = fitted.betas[t];
        let d_beta = beta_curr - beta_prev;

        // Shared subordinator S and antithetic Gaussian noise across the pair.
        let subordinator = sample_positive_stable_subordinator(fitted.alpha, &mut pair_rng);
        let h = fitted.step_sizes[t - 1] * subordinator.sqrt();
        prod_rng.fill_normal_f64(&mut scratch.z_step);
        let u_mh = [prod_rng.uniform_f64(), prod_rng.uniform_f64()];

        for (side, x_curr) in states.iter_mut().enumerate() {
            if !lw_pair[side].is_finite() {
                continue;
            }
            let sign = if side == 0 { 1.0 } else { -1.0 };

            // Evaluate target log-density & gradient once at t == 1; reuse cached value for t > 1.
            let lp_tgt_curr = if t == 1 {
                match eval.log_density_grad(x_curr, &mut scratch.grad_tgt_curr[side])? {
                    EvalOutcome::Finite(v)
                        if v.is_finite()
                            && scratch.grad_tgt_curr[side].iter().all(|g| g.is_finite()) =>
                    {
                        cached_lp_tgt[side] = v;
                        v
                    }
                    EvalOutcome::OutsideSupport | EvalOutcome::Finite(_) => {
                        lw_pair[side] = f64::NEG_INFINITY;
                        continue;
                    }
                }
            } else {
                cached_lp_tgt[side]
            };

            // Skip transition after final beta_T = 1 weight accumulation.
            if t == n_steps {
                let lp0_curr = base_gaussian_log_density(x_curr, compiled);
                lw_pair[side] += d_beta * (lp_tgt_curr - lp0_curr);
                continue;
            }

            let (lp_curr, lp0_curr) = combine_annealed(
                x_curr,
                beta_curr,
                compiled,
                lp_tgt_curr,
                &scratch.grad_tgt_curr[side],
                &mut scratch.grad_cur,
            );

            // Exact Metropolis-adjusted AIS (Neal 2001) incremental log-weight.
            lw_pair[side] += d_beta * (lp_tgt_curr - lp0_curr);

            // Subordinated Lévy-Curl proposal conditioned on S:
            // x' = x + (0.5*h^2 I + h J) grad log pi_beta(x) + h * (sign * z_step).
            compiled.curl.compute_drift(
                &scratch.grad_cur,
                &fitted.curl_matrix,
                h,
                &mut scratch.drift_cur,
            );
            for (d, &xc) in x_curr.iter().enumerate().take(dim) {
                scratch.x_prop[d] = xc + scratch.drift_cur[d] + h * sign * scratch.z_step[d];
            }
            n_proposed += 1;

            // Propagate fatal errors immediately; treat OutsideSupport/DomainError/NonFiniteOutput as MH rejection.
            let lp_tgt_prop = match eval
                .log_density_grad(&scratch.x_prop, &mut scratch.grad_tgt_prop)
            {
                Ok(EvalOutcome::Finite(v))
                    if v.is_finite() && scratch.grad_tgt_prop.iter().all(|g| g.is_finite()) =>
                {
                    v
                }
                Ok(EvalOutcome::OutsideSupport | EvalOutcome::Finite(_))
                | Err(OracleError::DomainError { .. } | OracleError::NonFiniteOutput { .. }) => {
                    continue;
                }
                Err(fatal) => return Err(fatal),
            };

            let (lp_prop, _) = combine_annealed(
                &scratch.x_prop,
                beta_curr,
                compiled,
                lp_tgt_prop,
                &scratch.grad_tgt_prop,
                &mut scratch.grad_prop,
            );

            compiled.curl.compute_drift(
                &scratch.grad_prop,
                &fitted.curl_matrix,
                h,
                &mut scratch.drift_prop,
            );

            // Exact forward/reverse conditional Gaussian proposal log-ratio given S.
            let inv_2h2 = 1.0 / (2.0 * h * h);
            let mut fwd_sq = 0.0;
            let mut rev_sq = 0.0;
            for (d, &xc) in x_curr.iter().enumerate().take(dim) {
                let df = scratch.x_prop[d] - (xc + scratch.drift_cur[d]);
                let dr = xc - (scratch.x_prop[d] + scratch.drift_prop[d]);
                fwd_sq += df * df;
                rev_sq += dr * dr;
            }
            let log_q_fwd = -fwd_sq * inv_2h2;
            let log_q_rev = -rev_sq * inv_2h2;
            let log_alpha = (lp_prop + log_q_rev) - (lp_curr + log_q_fwd);

            if log_alpha.is_finite() && u_mh[side].ln() < log_alpha.min(0.0) {
                x_curr.copy_from_slice(&scratch.x_prop);
                cached_lp_tgt[side] = lp_tgt_prop;
                scratch.grad_tgt_curr[side].copy_from_slice(&scratch.grad_tgt_prop);
                n_accepted += 1;
            }
        }
    }

    Ok(LevyPairStats {
        log_weights: lw_pair,
        n_accepted,
        n_proposed,
    })
}

/// Assemble the final Paper 04 [`InferenceResult`] from ordered antithetic pair outputs.
#[allow(clippy::cast_precision_loss)]
fn assemble_levy_curl_result(
    desc: &OracleDescriptor,
    device: ExecutionDevice,
    plan: &InferencePlan,
    fitted: &FittedTransportPlan,
    particles: Vec<f64>,
    pair_stats: &[LevyPairStats],
) -> Result<InferenceResult, OracleError> {
    let dim = desc.dim;
    let n_pairs = pair_stats.len();
    let n_particles = n_pairs * 2;
    let n_steps = fitted.step_sizes.len();

    let mut log_weights = Vec::with_capacity(n_particles);
    let mut n_accepted = 0_u64;
    let mut n_proposed = 0_u64;

    for pair in pair_stats {
        log_weights.push(pair.log_weights[0]);
        log_weights.push(pair.log_weights[1]);
        n_accepted += pair.n_accepted;
        n_proposed += pair.n_proposed;
    }

    let hz = compute_hz_psis(&log_weights, TiedWeightsPolicy::Sentinel(-0.5));
    let report_evidence = can_report_evidence(desc);
    let summary = if report_evidence {
        summarize_levy_curl_evidence(&log_weights)
    } else {
        None
    };

    let mut notes = vec![
        "algorithm=Paper04-LevyCurlTransport".to_owned(),
        format!("alpha={}", fitted.alpha),
        format!("n_steps={n_steps}"),
        format!("antithetic_pairs={n_pairs}"),
        format!(
            "mh_accept_rate={:.4}",
            if n_proposed > 0 {
                (n_accepted as f64) / (n_proposed as f64)
            } else {
                0.0
            }
        ),
        format!("evidence_reported={report_evidence}"),
    ];
    if let Some(ev) = summary {
        notes.push(format!("z_hat_unbiased={:.8e}", ev.z_hat_unbiased));
        notes.push(format!("log_z_hat_biased={:.8}", ev.log_z_hat_biased));
    }

    let archive = WeightedParticlesArchive {
        n_particles,
        n_params: dim,
        particles: Arc::from(particles),
        log_weights: Arc::from(log_weights),
        log_evidence_est: summary.map(|s| s.log_z_hat_biased),
    };

    let provenance = make_provenance("Levy-Curl Transport", desc, &device, plan, notes);

    InferenceResult::new(
        provenance,
        GuaranteeLevel::Empirical,
        ResultPayload::WeightedParticles {
            data: archive,
            diagnostics: hz.to_importance_diagnostics(),
        },
    )
    .map_err(|e| OracleError::BackendFailure {
        message: e.to_string(),
    })
}

/// Execute Paper 04 Lévy-Curl Transport with a pre-fitted frozen [`FittedTransportPlan`].
///
/// Requires an **even** particle count (`plan.n_draws % 2 == 0`) for exact antithetic pairing,
/// and draws all production randomness strictly from `PhaseDomain::Production`.
///
/// # Errors
/// Returns [`OracleError`] if `plan.n_draws` is odd, `fitted` is invalid, or evaluation fails.
#[allow(clippy::needless_pass_by_value)]
pub fn run_levy_curl_with_plan<'o, O>(
    run: PreparedRun<'o, O, InferencePlan>,
    fitted: &FittedTransportPlan,
) -> Result<InferenceResult, OracleError>
where
    O: DensityOracle,
    O::Evaluator<'o>: GradEvaluator,
{
    let oracle = run.oracle();
    let desc = oracle.descriptor();
    let plan = run.method();
    let dim = desc.dim;
    let n_particles = plan.n_draws;

    if n_particles % 2 != 0 {
        return Err(OracleError::DomainError {
            message: format!(
                "Paper 04 Levy-Curl requires an even antithetic particle count, got {n_particles}"
            ),
        });
    }
    fitted.validate(dim)?;
    let compiled = CompiledPlan::compile(fitted);

    let mut eval = oracle.acquire_evaluator()?;
    let n_pairs = n_particles / 2;
    let mut scratch = LevyPairScratch::new(dim);
    let mut particles = vec![0.0; n_particles * dim];
    let mut pair_stats = Vec::with_capacity(n_pairs);

    for pair_idx in 0..n_pairs {
        let pair_slot = &mut particles[pair_idx * 2 * dim..(pair_idx + 1) * 2 * dim];
        pair_stats.push(run_levy_curl_pair(
            &mut eval,
            dim,
            plan.seed,
            pair_idx,
            &compiled,
            &mut scratch,
            pair_slot,
        )?);
    }

    assemble_levy_curl_result(&desc, *run.device(), plan, fitted, particles, &pair_stats)
}

/// Execute Paper 04 Lévy-Curl Transport concurrently via `rayon` (with deterministic
/// single-threaded fallback when `parallel` is disabled) with a pre-fitted frozen
/// [`FittedTransportPlan`].
///
/// Produces **bit-identical** particles, log-weights, acceptance statistics, and diagnostics
/// compared to [`run_levy_curl_with_plan`].
///
/// # Errors
/// Returns [`OracleError`] if `plan.n_draws` is odd, `fitted` is invalid, or evaluation fails.
#[allow(clippy::needless_pass_by_value)]
pub fn run_levy_curl_with_plan_parallel<O>(
    run: PreparedParallelRun<'_, O, InferencePlan>,
    fitted: &FittedTransportPlan,
) -> Result<InferenceResult, OracleError>
where
    O: SyncOracle,
    O::WorkerEvaluator: GradEvaluator,
{
    let oracle = run.oracle();
    let desc = oracle.descriptor();
    let plan = run.method();
    let dim = desc.dim;
    let n_particles = plan.n_draws;

    if n_particles % 2 != 0 {
        return Err(OracleError::DomainError {
            message: format!(
                "Paper 04 Levy-Curl requires an even antithetic particle count, got {n_particles}"
            ),
        });
    }
    fitted.validate(dim)?;
    let compiled = CompiledPlan::compile(fitted);

    let n_pairs = n_particles / 2;
    let seed = plan.seed;
    let mut particles = vec![0.0; n_particles * dim];

    #[cfg(feature = "parallel")]
    let pair_stats: Vec<LevyPairStats> = if dim == 0 {
        (0..n_pairs)
            .into_par_iter()
            .map_init(
                || (oracle.spawn_worker_evaluator(), LevyPairScratch::new(0)),
                |(eval_res, scratch), pair_idx| {
                    let eval = eval_res.as_mut().map_err(|e| e.clone())?;
                    run_levy_curl_pair(eval, 0, seed, pair_idx, &compiled, scratch, &mut [])
                },
            )
            .collect::<Result<Vec<_>, OracleError>>()?
    } else {
        particles
            .par_chunks_mut(2 * dim)
            .enumerate()
            .map_init(
                || (oracle.spawn_worker_evaluator(), LevyPairScratch::new(dim)),
                |(eval_res, scratch), (pair_idx, pair_slot)| {
                    let eval = eval_res.as_mut().map_err(|e| e.clone())?;
                    run_levy_curl_pair(eval, dim, seed, pair_idx, &compiled, scratch, pair_slot)
                },
            )
            .collect::<Result<Vec<_>, OracleError>>()?
    };

    #[cfg(not(feature = "parallel"))]
    let pair_stats: Vec<LevyPairStats> = {
        let mut eval = oracle.spawn_worker_evaluator()?;
        let mut scratch = LevyPairScratch::new(dim);
        let mut out = Vec::with_capacity(n_pairs);
        for pair_idx in 0..n_pairs {
            let pair_slot = &mut particles[pair_idx * 2 * dim..(pair_idx + 1) * 2 * dim];
            out.push(run_levy_curl_pair(
                &mut eval,
                dim,
                seed,
                pair_idx,
                &compiled,
                &mut scratch,
                pair_slot,
            )?);
        }
        out
    };

    assemble_levy_curl_result(&desc, *run.device(), plan, fitted, particles, &pair_stats)
}

/// Convenience entry point: fits [`FittedTransportPlan`] in `PhaseDomain::Pilot`, freezes it,
/// and executes production Lévy-Curl Transport in `PhaseDomain::Production`.
///
/// # Errors
/// Returns [`OracleError`] if pilot fitting fails, `plan.n_draws` is odd, or evaluation fails.
pub fn run_levy_curl_local<'o, O>(
    run: PreparedRun<'o, O, InferencePlan>,
    config: &LevyCurlConfig,
) -> Result<InferenceResult, OracleError>
where
    O: DensityOracle,
    O::Evaluator<'o>: GradEvaluator,
{
    let fitted = fit_levy_curl_plan(&run, config)?;
    run_levy_curl_with_plan(run, &fitted)
}

/// Parallel convenience entry point: fits [`FittedTransportPlan`] in `PhaseDomain::Pilot`,
/// freezes it, and executes production Lévy-Curl Transport concurrently in `PhaseDomain::Production`.
///
/// # Errors
/// Returns [`OracleError`] if pilot fitting fails, `plan.n_draws` is odd, or evaluation fails.
pub fn run_levy_curl_parallel<O>(
    run: PreparedParallelRun<'_, O, InferencePlan>,
    config: &LevyCurlConfig,
) -> Result<InferenceResult, OracleError>
where
    O: SyncOracle,
    O::WorkerEvaluator: GradEvaluator,
{
    let fitted = fit_levy_curl_plan_parallel(&run, config)?;
    run_levy_curl_with_plan_parallel(run, &fitted)
}

#[cfg(test)]
mod win34_unit_tests {
    use super::*;

    fn naive_curl_drift(grad: &[f64], curl_matrix: &[f64], h: f64, drift_out: &mut [f64]) {
        let d = grad.len();
        let half_h2 = 0.5 * h * h;
        for i in 0..d {
            let mut jg = 0.0;
            let row = i * d;
            for k in 0..d {
                jg += curl_matrix[row + k] * grad[k];
            }
            drift_out[i] = half_h2 * grad[i] + h * jg;
        }
    }

    fn make_checkerboard(d: usize, c: f64) -> Vec<f64> {
        let mut mat = vec![0.0; d * d];
        for i in 0..d {
            for k in (i + 1)..d {
                let val = if (i + k) % 2 == 0 { c } else { -c };
                mat[i * d + k] = val;
                mat[k * d + i] = -val;
            }
        }
        mat
    }

    fn make_dense_skew(d: usize) -> Vec<f64> {
        let mut mat = vec![0.0; d * d];
        for i in 0..d {
            for k in (i + 1)..d {
                #[allow(clippy::cast_precision_loss)]
                let val = ((i as f64 + 1.0) * 0.37 - (k as f64 + 1.0) * 0.19).sin() * 0.25;
                mat[i * d + k] = val;
                mat[k * d + i] = -val;
            }
        }
        mat
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn compiled_curl_parity_zero_checkerboard_and_dense() {
        for &d in &[1_usize, 2, 3, 17, 64] {
            let grad: Vec<f64> = (0..d).map(|i| ((i as f64) * 0.73 - 0.4).cos()).collect();
            let mut out_fast = vec![0.0; d];
            let mut out_ref = vec![0.0; d];
            let h = 0.31_f64;

            // 1. Zero curl matrix
            let zero_mat = vec![0.0; d * d];
            let c_zero = CompiledCurl::detect(&zero_mat, d);
            assert_eq!(c_zero, CompiledCurl::Zero);
            c_zero.compute_drift(&grad, &zero_mat, h, &mut out_fast);
            naive_curl_drift(&grad, &zero_mat, h, &mut out_ref);
            for i in 0..d {
                assert!((out_fast[i] - out_ref[i]).abs() < 1e-14);
            }

            // 2. Checkerboard with positive, negative, and zero c
            for &c in &[0.0_f64, 0.17, -0.43] {
                let cb_mat = make_checkerboard(d, c);
                let detected = CompiledCurl::detect(&cb_mat, d);
                if d <= 1 || c == 0.0 {
                    assert_eq!(detected, CompiledCurl::Zero);
                } else {
                    assert_eq!(detected, CompiledCurl::Checkerboard(c));
                }
                detected.compute_drift(&grad, &cb_mat, h, &mut out_fast);
                naive_curl_drift(&grad, &cb_mat, h, &mut out_ref);
                for i in 0..d {
                    let err = (out_fast[i] - out_ref[i]).abs();
                    assert!(err < 1e-14, "d={d} c={c} i={i} err={err}");
                }
            }

            // 3. General non-checkerboard skew-symmetric matrix
            if d >= 3 {
                let dense_mat = make_dense_skew(d);
                let detected = CompiledCurl::detect(&dense_mat, d);
                assert_eq!(detected, CompiledCurl::Dense);
                detected.compute_drift(&grad, &dense_mat, h, &mut out_fast);
                naive_curl_drift(&grad, &dense_mat, h, &mut out_ref);
                for i in 0..d {
                    let err = (out_fast[i] - out_ref[i]).abs();
                    assert!(err < 1e-14, "dense d={d} i={i} err={err}");
                }
            }
        }
    }
}
