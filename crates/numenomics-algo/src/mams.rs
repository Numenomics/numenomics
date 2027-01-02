//! Metropolis-Adjusted Microcanonical Sampler (MAMS / Adjusted MCLMC; Robnik & Seljak 2024).
//!
//! Non-reversible microcanonical Hamiltonian dynamics on `(x, u) in R^d x S^{d-1}` in
//! whitened coordinates `x = S_lr^{-1} theta` with `O(k d)` diagonal-plus-low-rank
//! preconditioner `S_lr = D^{1/2} (I + sum_m (lambda_m^{1/2} - 1) u_m u_m^T)`
//! (`LowRankDiagMetric`, with zero-overhead diagonal fast path when `k == 0`):
//!
//! - Exact symmetric Omelyan–Mryglod–Folk minimal-norm 2nd-order (`MN2`, `lambda_c = 0.1931833275037836`)
//!   isokinetic integrator using `2 * m` gradient evaluations per trajectory and exact hyperbolic
//!   spherical kicks on `S^{d-1}` (with a clean 1D leapfrog HMC fallback for `dim == 1`).
//! - Exact Metropolis–Hastings acceptance ratio combining potential difference and the exact
//!   spherical kick log-Jacobian `-(d - 1) sum_t log(cosh(delta_t) + <e_t, u_{t-1}> sinh(delta_t))`,
//!   eliminating 100% of integrator step-size bias.
//! - Persistent non-reversible partial spherical velocity refresh (Horowitz 1991 / Neal 2011 /
//!   Robnik & Seljak 2024): keeps velocity on accept, flips `u <- -u` on reject, then applies
//!   a `Unif(S^{d-1})`-invariant partial geodesic refresh with `cos(gamma) = exp(-eps * L_step * nu)`,
//!   paired with state-independent per-transition `L`-jittering to eliminate periodic harmonic resonances.
//! - Automatic warmup with dual-averaging step-size adaptation, heavy-tail-proof MAD/Huber
//!   Fisher geometric-mean diagonal scaling, `O(k d)` low-rank subspace fitting, smooth
//!   `metric_scale_ratio` step-size rescaling, and warmup-frozen adaptive `(L, nu)`.
//!
//! 100% WASM-clean (`std` only, zero OS threads, zero `std::time`, zero unsafe).

use std::sync::Arc;

use numenomics_core::cert::GuaranteeLevel;
use numenomics_core::oracle::{
    DensityOracle, EvalOutcome, GradEvaluator, OracleDescriptor, OracleError, SyncOracle,
};
use numenomics_core::plan::{ExecutionDevice, InferencePlan, PreparedParallelRun, PreparedRun};
use numenomics_core::result::{
    ChainDiagnostics, ChainDrawsArchive, InferenceResult, ResultPayload,
};
use numenomics_core::rng::{PhaseDomain, Philox4x32, Substream};
use numenomics_core::simd;
use numenomics_core::special::log_add_exp;
use numenomics_core::stats;
use numenomics_diag::DiagnosticWorkspace;
#[cfg(test)]
use numenomics_diag::ess::bulk_tail_ess;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::math::make_provenance;
use crate::nuts::{
    LowRankDiagMetric, PairedMetricAdapter, all_finite, metric_scale_ratio, norm_sq_slice,
};

/// Energy-error threshold above which a finite-evaluation transition is flagged divergent.
pub(crate) const MAX_DELTA_E: f64 = 1000.0;

/// Maximum rapidity `|eta|` permitted at either endpoint of an isokinetic velocity kick.
///
/// Since time reversal maps `(eta_start, eta_end) <-> (-eta_end, -eta_start)`, rejecting
/// `|eta_start| > MAX_KICK_RAPIDITY || |eta_end| > MAX_KICK_RAPIDITY` is strictly symmetric
/// (exact involution) and guarantees `sech(|eta|) >= 2.25e-7`, preventing binary64 rounding
/// of the outgoing velocity onto `+/- e` that would erase the perpendicular component needed
/// for exact time reversal.
pub(crate) const MAX_KICK_RAPIDITY: f64 = 16.0;

/// Tolerance on perpendicular norm `‖u_⊥‖` for ULP-rounded exact poles (e.g. `u = [0.6, 0.8]` on
/// `force = [3.0, 4.0]`), well below `sech(MAX_KICK_RAPIDITY = 16) ≈ 2.25e-7`.
pub(crate) const POLE_PERP_TOL: f64 = 1e-12;

/// Tolerance on `a_half` / `b_half` for ULP-rounded exact poles, well below `exp(-32) ≈ 1.3e-14`.
pub(crate) const POLE_HALF_TOL: f64 = 1e-24;

/// Return `true` iff `u` matches `sign * unit_force` within 2 ULP of each non-zero coordinate.
///
/// Crucially, coordinates where `unit_force[i] == 0.0` require `u[i] == 0.0` exactly, so a
/// near-collinear velocity such as `u = (-1, 5e-16, 0, ...)` on `force = (2, 0, 0, ...)` is
/// NEVER snapped to the pole and is instead rejected by the symmetric rapidity guard.
#[inline]
pub(crate) fn is_ulp_pole(u: &[f64], unit_force: &[f64], sign: f64) -> bool {
    u.iter().zip(unit_force.iter()).all(|(&ui, &ei)| {
        let target = sign * ei;
        (ui - target).abs() <= 2.0 * f64::EPSILON * target.abs()
    })
}

/// Omelyan–Mryglod–Folk minimal-norm 2nd-order splitting constant (`lambda_c`).
pub(crate) const LAMBDA_MN2: f64 = 0.193_183_327_503_783_6;

/// Central drift fraction `1 - 2 * LAMBDA_MN2` inside a single `MN2` macro-step.
pub(crate) const MID_MN2: f64 = 1.0 - 2.0 * LAMBDA_MN2;

/// Number of `MN2` macro-steps `m` for a requested gradient-step count `n_grad_steps`,
/// enforcing an even gradient-evaluation count `2 * m >= 2` so every trajectory is a
/// palindromic composition of `m` exact `MN2` macro-steps.
#[inline]
#[must_use]
pub(crate) const fn mn2_macro_steps(n_grad_steps: usize) -> usize {
    let clamped = if n_grad_steps < 2 { 2 } else { n_grad_steps };
    clamped.div_ceil(2)
}

/// Configuration parameters for the Metropolis-Adjusted Microcanonical Sampler (`MAMS`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MamsConfig {
    /// Number of warmup transitions for step-size and diagonal scale adaptation (default `500`).
    pub n_warmup: usize,
    /// Number of post-warmup production draws (default `1000`).
    pub n_draws: usize,
    /// Target Metropolis acceptance rate for dual averaging in `(0, 1)` (default `0.75`).
    pub target_accept: f64,
    /// Number of symmetric isokinetic steps per trajectory (`0` = auto `clamp(round(1.5 * d^{1/4}), 4, 24)`).
    pub n_leapfrog_steps: usize,
    /// Partial velocity refresh rate `1 / ell_refresh` (`0.0` = auto `1 / sqrt(d)`).
    pub refresh_rate: f64,
    /// Whether to adapt diagonal whitening scales via Fisher geometric mean during warmup (default `true`).
    pub adapt_scales: bool,
}

impl Default for MamsConfig {
    fn default() -> Self {
        Self {
            n_warmup: 500,
            n_draws: 1000,
            target_accept: 0.75,
            n_leapfrog_steps: 0,
            refresh_rate: 0.0,
            adapt_scales: true,
        }
    }
}

impl MamsConfig {
    /// Resolve the effective number of leapfrog/isokinetic steps `L` for dimension `dim`.
    ///
    /// When `self.n_leapfrog_steps == 0`, computes `clamp(round(1.5 * dim^{1/4}), 4, 24)`.
    #[must_use]
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    pub fn effective_n_leapfrog(&self, dim: usize) -> usize {
        if self.n_leapfrog_steps > 0 {
            return self.n_leapfrog_steps;
        }
        let d_f = dim.max(1) as f64;
        let auto_steps = (1.5 * d_f.powf(0.25)).round() as usize;
        auto_steps.clamp(4, 24)
    }

    /// Resolve the effective velocity refresh rate `nu = 1 / ell_refresh` for dimension `dim`.
    ///
    /// When `self.refresh_rate == 0.0`, uses `ell_refresh = sqrt(max(dim, 1))`, matching the
    /// typical-set radius in whitened coordinates.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn effective_refresh_rate(&self, dim: usize) -> f64 {
        if self.refresh_rate > 0.0 {
            self.refresh_rate
        } else {
            let d_f = dim.max(1) as f64;
            1.0 / d_f.sqrt()
        }
    }

    pub(crate) fn validate(&self) -> Result<(), OracleError> {
        if !self.target_accept.is_finite() || self.target_accept <= 0.0 || self.target_accept >= 1.0
        {
            return Err(OracleError::DomainError {
                message: format!(
                    "MamsConfig::target_accept must lie in (0, 1), got {}",
                    self.target_accept
                ),
            });
        }
        if !self.refresh_rate.is_finite() || self.refresh_rate < 0.0 {
            return Err(OracleError::DomainError {
                message: format!(
                    "MamsConfig::refresh_rate must be finite and >= 0, got {}",
                    self.refresh_rate
                ),
            });
        }
        Ok(())
    }
}

/// Output of a single MAMS chain execution.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MamsChainOutput {
    /// Post-warmup draws in row-major `[n_draws, dim]` order.
    pub draws: Vec<f64>,
    /// Target log-densities `log p(theta)` recorded at each post-warmup draw.
    pub log_densities: Vec<f64>,
    /// Empirical post-warmup Metropolis acceptance rate in `[0, 1]`.
    pub accept_rate: f64,
    /// Count of numerically divergent transitions during post-warmup sampling.
    pub n_divergent: u64,
    /// Final adapted step size `eps` used during post-warmup sampling.
    pub step_size: f64,
    /// Final adapted diagonal whitening scales `s` (`x = S^{-1} theta`).
    pub scales: Vec<f64>,
    /// Total oracle evaluations (`log_density_grad` + `log_density`) across warmup and production.
    pub eval_count: u64,
    /// Effective number of symmetric microcanonical steps `L` per trajectory.
    pub n_leapfrog: usize,
}

/// Reusable per-chain scratch buffers for zero-allocation MAMS inner loops.
#[derive(Clone, Debug)]
pub struct MamsWorkspace {
    pub(crate) x_cur: Vec<f64>,
    pub(crate) u_cur: Vec<f64>,
    pub(crate) theta_cur: Vec<f64>,
    pub(crate) grad_cur: Vec<f64>,
    x_prop: Vec<f64>,
    u_prop: Vec<f64>,
    theta_prop: Vec<f64>,
    grad_prop: Vec<f64>,
    force_x: Vec<f64>,
    unit_force: Vec<f64>,
    xi: Vec<f64>,
}

impl MamsWorkspace {
    /// Allocate all scratch buffers for dimension `dim` once up front.
    #[must_use]
    pub fn new(dim: usize) -> Self {
        Self {
            x_cur: vec![0.0; dim],
            u_cur: vec![0.0; dim],
            theta_cur: vec![0.0; dim],
            grad_cur: vec![0.0; dim],
            x_prop: vec![0.0; dim],
            u_prop: vec![0.0; dim],
            theta_prop: vec![0.0; dim],
            grad_prop: vec![0.0; dim],
            force_x: vec![0.0; dim],
            unit_force: vec![0.0; dim],
            xi: vec![0.0; dim],
        }
    }
}

/// Euclidean L2 norm of a slice.
#[inline]
#[must_use]
fn l2_norm(v: &[f64]) -> f64 {
    norm_sq_slice(v).sqrt()
}

/// Draw a uniform unit vector on `S^{d-1}` (`d >= 2`) into `out`
/// (preserving exact `Philox` draw order and count).
pub(crate) fn draw_unit_sphere(out: &mut [f64], rng: &mut Substream) {
    debug_assert!(out.len() >= 2);
    for _ in 0..16 {
        rng.fill_normal_f64(out);
        let norm = l2_norm(out);
        if norm.is_finite() && norm > 1e-15 {
            let inv = 1.0 / norm;
            for x in out.iter_mut() {
                *x *= inv;
            }
            return;
        }
    }
    out.fill(0.0);
    out[0] = 1.0;
}

/// Apply a `Unif(S^{d-1})`-preserving partial geodesic refresh to unit vector `u` (`d >= 2`)
/// with optional sign flip (`signed_cos_gamma = +/- cos(gamma)`):
/// `u_next = signed_cos_gamma * u + sin(gamma) * xi_perp`, where `xi_perp` is uniform on
/// `S^{d-2} subset u^perp`.
///
/// Fuses RNG generation with `<xi, u>`, uses 4-way SIMD accumulators for projection and
/// renormalization, and preserves exact `Philox` RNG draw order and count.
#[allow(clippy::too_many_lines)]
pub(crate) fn partial_spherical_refresh_signed(
    u: &mut [f64],
    xi: &mut [f64],
    signed_cos_gamma: f64,
    sin_gamma: f64,
    rng: &mut Substream,
) {
    let n = u.len();
    debug_assert!(n >= 2);
    assert_eq!(xi.len(), n);
    let u = &mut u[..n];
    let xi = &mut xi[..n];

    if signed_cos_gamma == 0.0 {
        draw_unit_sphere(u, rng);
        return;
    }
    if sin_gamma <= 0.0 {
        if signed_cos_gamma < 0.0 {
            for uj in u.iter_mut() {
                *uj = -*uj;
            }
        }
        return;
    }

    for _ in 0..8 {
        // Pass 1: fill xi ~ N(0, I) via tight fill_normal_f64 (so LLVM pairs Box-Muller draws),
        // then compute proj = <xi, u> with 8-way SIMD dot_slice.
        rng.fill_normal_f64(xi);
        let proj = simd::dot(xi, u);

        // Pass 2: orthogonalize xi_perp = xi - proj * u and compute ||xi_perp||^2.
        let perp_sq = if n < 16 {
            let mut acc = 0.0_f64;
            for i in 0..n {
                let v = xi[i] - proj * u[i];
                xi[i] = v;
                acc += v * v;
            }
            acc
        } else {
            let mut s0 = 0.0_f64;
            let mut s1 = 0.0_f64;
            let mut s2 = 0.0_f64;
            let mut s3 = 0.0_f64;
            let (xi_c, xi_r) = xi.as_chunks_mut::<4>();
            let (u_c, u_r) = u.as_chunks::<4>();
            for (xxi, xu) in xi_c.iter_mut().zip(u_c) {
                let v0 = xxi[0] - proj * xu[0];
                let v1 = xxi[1] - proj * xu[1];
                let v2 = xxi[2] - proj * xu[2];
                let v3 = xxi[3] - proj * xu[3];
                xxi[0] = v0;
                xxi[1] = v1;
                xxi[2] = v2;
                xxi[3] = v3;
                s0 += v0 * v0;
                s1 += v1 * v1;
                s2 += v2 * v2;
                s3 += v3 * v3;
            }
            let mut st = 0.0_f64;
            for (xij, &uj) in xi_r.iter_mut().zip(u_r) {
                let v = *xij - proj * uj;
                *xij = v;
                st += v * v;
            }
            ((s0 + s1) + (s2 + s3)) + st
        };
        let perp_norm = perp_sq.sqrt();

        if perp_norm.is_finite() && perp_norm > 1e-15 {
            let scale_perp = sin_gamma / perp_norm;
            // Pass 3: combine u_next = signed_cos_gamma * u + scale_perp * xi_perp and ||u_next||^2.
            let new_sq = if n < 16 {
                let mut acc = 0.0_f64;
                for i in 0..n {
                    let val = signed_cos_gamma * u[i] + scale_perp * xi[i];
                    u[i] = val;
                    acc += val * val;
                }
                acc
            } else {
                let mut n0 = 0.0_f64;
                let mut n1 = 0.0_f64;
                let mut n2 = 0.0_f64;
                let mut n3 = 0.0_f64;
                let (u_c, u_r) = u.as_chunks_mut::<4>();
                let (xi_c, xi_r) = xi.as_chunks::<4>();
                for (xu, xxi) in u_c.iter_mut().zip(xi_c) {
                    let v0 = signed_cos_gamma * xu[0] + scale_perp * xxi[0];
                    let v1 = signed_cos_gamma * xu[1] + scale_perp * xxi[1];
                    let v2 = signed_cos_gamma * xu[2] + scale_perp * xxi[2];
                    let v3 = signed_cos_gamma * xu[3] + scale_perp * xxi[3];
                    xu[0] = v0;
                    xu[1] = v1;
                    xu[2] = v2;
                    xu[3] = v3;
                    n0 += v0 * v0;
                    n1 += v1 * v1;
                    n2 += v2 * v2;
                    n3 += v3 * v3;
                }
                let mut nt = 0.0_f64;
                for (uj, &xij) in u_r.iter_mut().zip(xi_r) {
                    let val = signed_cos_gamma * *uj + scale_perp * xij;
                    *uj = val;
                    nt += val * val;
                }
                ((n0 + n1) + (n2 + n3)) + nt
            };
            let new_norm = new_sq.sqrt();
            if new_norm.is_finite() && new_norm > 0.0 {
                let inv = 1.0 / new_norm;
                for uj in u.iter_mut() {
                    *uj *= inv;
                }
                return;
            }
        }
    }

    draw_unit_sphere(u, rng);
}

/// Compute `(cos(gamma), sin(gamma))` for `cos(gamma) = exp(-traj_len * refresh_rate)`
/// without catastrophic cancellation when `traj_len * refresh_rate` is small.
#[inline]
#[must_use]
pub(crate) fn refresh_trig(traj_len: f64, refresh_rate: f64) -> (f64, f64) {
    let decay = (traj_len * refresh_rate).max(0.0);
    if !decay.is_finite() || decay > 40.0 {
        return (0.0, 1.0);
    }
    if decay == 0.0 {
        return (1.0, 0.0);
    }
    let cos_gamma = (-decay).exp();
    // sin(gamma) = sqrt(1 - exp(-2 * decay)) = sqrt(-exp_m1(-2 * decay)).
    let sin_gamma = (-(-2.0 * decay).exp_m1()).max(0.0).sqrt();
    (cos_gamma, sin_gamma)
}

/// Apply the exact spherical isokinetic velocity kick of duration `eps` on `S^{d-1}` (`d >= 2`)
/// given precomputed `force_sq = ||force||^2` and `dot_fu = <force, u>`.
///
/// For `delta <= 1.0` (the common path), avoids materializing `unit_force` completely and fuses
/// the velocity update with `||u'||^2` accumulation into a single 4-way SIMD pass.
///
/// Updates `u` in-place to unit vector `u'` and returns the exact spherical surface log-Jacobian:
/// `log |det D_{S^{d-1}} B_eps(u)| = -(d - 1) * log(cosh(delta) + <e, u> * sinh(delta))`,
/// where `e = force / ||force||` and `delta = eps * ||force|| / (d - 1)`.
///
/// Returns `f64::NAN` on non-finite inputs.
#[must_use]
#[allow(clippy::too_many_lines)]
pub(crate) fn isokinetic_kick_from_stats(
    u: &mut [f64],
    force: &[f64],
    unit_force: &mut [f64],
    force_sq: f64,
    dot_fu: f64,
    eps: f64,
) -> f64 {
    let dim = u.len();
    debug_assert!(dim >= 2);
    assert_eq!(force.len(), dim);
    assert_eq!(unit_force.len(), dim);
    let u = &mut u[..dim];
    let force = &force[..dim];
    let unit_force = &mut unit_force[..dim];

    let force_norm = force_sq.sqrt();
    if !force_norm.is_finite() {
        return f64::NAN;
    }
    if force_norm == 0.0 {
        return 0.0;
    }

    #[allow(clippy::cast_precision_loss)]
    let d_minus_1 = (dim - 1) as f64;
    let delta = (eps * force_norm) / d_minus_1;
    if !delta.is_finite() {
        return f64::NAN;
    }
    if delta == 0.0 {
        return 0.0;
    }

    let inv_fn = 1.0 / force_norm;
    if dim < 16 {
        for i in 0..dim {
            unit_force[i] = force[i] * inv_fn;
        }
        let cos_angle = simd::dot(unit_force, u).clamp(-1.0, 1.0);
        let log_denom = if delta <= 1.0 {
            let sinh_d = delta.sinh();
            let half_sinh = (0.5 * delta).sinh();
            let cosh_m1 = 2.0 * half_sinh * half_sinh;
            let denom = 1.0 + cosh_m1 + cos_angle * sinh_d;
            let coeff_e = sinh_d + cos_angle * cosh_m1;
            let inv_denom = 1.0 / denom;
            for i in 0..dim {
                u[i] = (u[i] + coeff_e * unit_force[i]) * inv_denom;
            }
            (cosh_m1 + cos_angle * sinh_d).ln_1p()
        } else {
            let mut sum_plus_sq = 0.0_f64;
            let mut sum_minus_sq = 0.0_f64;
            let mut perp_sq = 0.0_f64;
            for i in 0..dim {
                let sp = u[i] + unit_force[i];
                let sm = u[i] - unit_force[i];
                let pj = u[i] - cos_angle * unit_force[i];
                sum_plus_sq += sp * sp;
                sum_minus_sq += sm * sm;
                perp_sq += pj * pj;
            }
            let a_half = 0.25 * sum_plus_sq;
            let b_half = 0.25 * sum_minus_sq;
            let perp_norm = perp_sq.sqrt();
            if !a_half.is_finite() || !b_half.is_finite() || !perp_norm.is_finite() {
                return f64::NAN;
            }
            if a_half <= POLE_HALF_TOL || b_half <= POLE_HALF_TOL || perp_norm <= POLE_PERP_TOL {
                if cos_angle > 0.0 && is_ulp_pole(u, unit_force, 1.0) {
                    u.copy_from_slice(unit_force);
                    return -d_minus_1 * delta;
                }
                if cos_angle < 0.0 && is_ulp_pole(u, unit_force, -1.0) {
                    for (uj, &ej) in u.iter_mut().zip(unit_force.iter()) {
                        *uj = -ej;
                    }
                    return d_minus_1 * delta;
                }
                return f64::NAN;
            }
            let eta_start = 0.5 * (a_half / b_half).ln();
            let eta_prime = eta_start + delta;
            if !eta_start.is_finite()
                || !eta_prime.is_finite()
                || eta_start.abs() > MAX_KICK_RAPIDITY
                || eta_prime.abs() > MAX_KICK_RAPIDITY
            {
                return f64::NAN;
            }
            let log_d = log_add_exp(a_half.ln() + delta, b_half.ln() - delta);
            let c_prime = eta_prime.tanh();
            let s_prime = 1.0 / eta_prime.cosh();
            let scale_perp = s_prime / perp_norm;
            for i in 0..dim {
                u[i] = scale_perp * (u[i] - cos_angle * unit_force[i]) + c_prime * unit_force[i];
            }
            log_d
        };
        let u_norm = norm_sq_slice(u).sqrt();
        if !u_norm.is_finite() || u_norm == 0.0 {
            return f64::NAN;
        }
        let inv_u = 1.0 / u_norm;
        for uj in u.iter_mut() {
            *uj *= inv_u;
        }
        return -d_minus_1 * log_denom;
    }

    let cos_angle = (dot_fu * inv_fn).clamp(-1.0, 1.0);
    let (log_denom, u_sq) = if delta <= 1.0 {
        // Cancellation-free small/moderate delta branch (denom >= exp(-1) ~ 0.368):
        // fuse u_j <- (u_j + (coeff_e * inv_fn) * force_j) * inv_denom with ||u||^2 in one SIMD pass,
        // completely bypassing `unit_force`.
        let sinh_d = delta.sinh();
        let half_sinh = (0.5 * delta).sinh();
        let cosh_m1 = 2.0 * half_sinh * half_sinh;
        let denom = 1.0 + cosh_m1 + cos_angle * sinh_d;
        let coeff_f = (sinh_d + cos_angle * cosh_m1) * inv_fn;
        let inv_denom = 1.0 / denom;

        let mut s0 = 0.0_f64;
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        let mut s3 = 0.0_f64;
        let (u_c, u_r) = u.as_chunks_mut::<4>();
        let (f_c, f_r) = force.as_chunks::<4>();
        for (xu, xf) in u_c.iter_mut().zip(f_c) {
            let v0 = (xu[0] + coeff_f * xf[0]) * inv_denom;
            let v1 = (xu[1] + coeff_f * xf[1]) * inv_denom;
            let v2 = (xu[2] + coeff_f * xf[2]) * inv_denom;
            let v3 = (xu[3] + coeff_f * xf[3]) * inv_denom;
            xu[0] = v0;
            xu[1] = v1;
            xu[2] = v2;
            xu[3] = v3;
            s0 += v0 * v0;
            s1 += v1 * v1;
            s2 += v2 * v2;
            s3 += v3 * v3;
        }
        let mut st = 0.0_f64;
        for (uj, &fj) in u_r.iter_mut().zip(f_r) {
            let v = (*uj + coeff_f * fj) * inv_denom;
            *uj = v;
            st += v * v;
        }
        let u_sq = ((s0 + s1) + (s2 + s3)) + st;
        ((cosh_m1 + cos_angle * sinh_d).ln_1p(), u_sq)
    } else {
        // Overflow-free & cancellation-free hyperbolic-angle branch for delta > 1.0:
        // fuse unit_force = force * inv_fn with ||u+e||^2, ||u-e||^2, and ||u - c*e||^2 in 1 pass.
        let mut sp0 = 0.0_f64;
        let mut sp1 = 0.0_f64;
        let mut sp2 = 0.0_f64;
        let mut sp3 = 0.0_f64;
        let mut sm0 = 0.0_f64;
        let mut sm1 = 0.0_f64;
        let mut sm2 = 0.0_f64;
        let mut sm3 = 0.0_f64;
        let mut pp0 = 0.0_f64;
        let mut pp1 = 0.0_f64;
        let mut pp2 = 0.0_f64;
        let mut pp3 = 0.0_f64;
        let (u_c, u_r) = u.as_chunks::<4>();
        let (f_c, f_r) = force.as_chunks::<4>();
        let (e_c, e_r) = unit_force.as_chunks_mut::<4>();
        for ((xu, xf), xe) in u_c.iter().zip(f_c).zip(e_c.iter_mut()) {
            let e0 = xf[0] * inv_fn;
            let e1 = xf[1] * inv_fn;
            let e2 = xf[2] * inv_fn;
            let e3 = xf[3] * inv_fn;
            xe[0] = e0;
            xe[1] = e1;
            xe[2] = e2;
            xe[3] = e3;
            let p0 = xu[0] + e0;
            let p1 = xu[1] + e1;
            let p2 = xu[2] + e2;
            let p3 = xu[3] + e3;
            let m0 = xu[0] - e0;
            let m1 = xu[1] - e1;
            let m2 = xu[2] - e2;
            let m3 = xu[3] - e3;
            let q0 = xu[0] - cos_angle * e0;
            let q1 = xu[1] - cos_angle * e1;
            let q2 = xu[2] - cos_angle * e2;
            let q3 = xu[3] - cos_angle * e3;
            sp0 += p0 * p0;
            sp1 += p1 * p1;
            sp2 += p2 * p2;
            sp3 += p3 * p3;
            sm0 += m0 * m0;
            sm1 += m1 * m1;
            sm2 += m2 * m2;
            sm3 += m3 * m3;
            pp0 += q0 * q0;
            pp1 += q1 * q1;
            pp2 += q2 * q2;
            pp3 += q3 * q3;
        }
        let mut spt = 0.0_f64;
        let mut smt = 0.0_f64;
        let mut ppt = 0.0_f64;
        for ((&uj, &fj), e_slot) in u_r.iter().zip(f_r).zip(e_r.iter_mut()) {
            let ej = fj * inv_fn;
            *e_slot = ej;
            let sp = uj + ej;
            let sm = uj - ej;
            let pj = uj - cos_angle * ej;
            spt += sp * sp;
            smt += sm * sm;
            ppt += pj * pj;
        }
        let a_half = 0.25 * (((sp0 + sp1) + (sp2 + sp3)) + spt);
        let b_half = 0.25 * (((sm0 + sm1) + (sm2 + sm3)) + smt);
        let perp_norm = (((pp0 + pp1) + (pp2 + pp3)) + ppt).sqrt();

        if !a_half.is_finite() || !b_half.is_finite() || !perp_norm.is_finite() {
            return f64::NAN;
        }
        if a_half <= POLE_HALF_TOL || b_half <= POLE_HALF_TOL || perp_norm <= POLE_PERP_TOL {
            if cos_angle > 0.0 && is_ulp_pole(u, unit_force, 1.0) {
                u.copy_from_slice(unit_force);
                return -d_minus_1 * delta;
            }
            if cos_angle < 0.0 && is_ulp_pole(u, unit_force, -1.0) {
                for (uj, &ej) in u.iter_mut().zip(unit_force.iter()) {
                    *uj = -ej;
                }
                return d_minus_1 * delta;
            }
            return f64::NAN;
        }
        let eta_start = 0.5 * (a_half / b_half).ln();
        let eta_prime = eta_start + delta;
        if !eta_start.is_finite()
            || !eta_prime.is_finite()
            || eta_start.abs() > MAX_KICK_RAPIDITY
            || eta_prime.abs() > MAX_KICK_RAPIDITY
        {
            return f64::NAN;
        }
        let log_d = log_add_exp(a_half.ln() + delta, b_half.ln() - delta);
        let c_prime = eta_prime.tanh();
        let s_prime = 1.0 / eta_prime.cosh();
        let scale_perp = s_prime / perp_norm;
        let mut s0 = 0.0_f64;
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        let mut s3 = 0.0_f64;
        let (u_c, u_r) = u.as_chunks_mut::<4>();
        let (e_c, e_r) = unit_force.as_chunks::<4>();
        for (xu, xe) in u_c.iter_mut().zip(e_c) {
            let v0 = scale_perp * (xu[0] - cos_angle * xe[0]) + c_prime * xe[0];
            let v1 = scale_perp * (xu[1] - cos_angle * xe[1]) + c_prime * xe[1];
            let v2 = scale_perp * (xu[2] - cos_angle * xe[2]) + c_prime * xe[2];
            let v3 = scale_perp * (xu[3] - cos_angle * xe[3]) + c_prime * xe[3];
            xu[0] = v0;
            xu[1] = v1;
            xu[2] = v2;
            xu[3] = v3;
            s0 += v0 * v0;
            s1 += v1 * v1;
            s2 += v2 * v2;
            s3 += v3 * v3;
        }
        let mut st = 0.0_f64;
        for (uj, &ej) in u_r.iter_mut().zip(e_r) {
            let v = scale_perp * (*uj - cos_angle * ej) + c_prime * ej;
            *uj = v;
            st += v * v;
        }
        (log_d, ((s0 + s1) + (s2 + s3)) + st)
    };

    // Renormalize u onto S^{d-1} to suppress floating-point drift.
    let u_norm = u_sq.sqrt();
    if !u_norm.is_finite() || u_norm == 0.0 {
        return f64::NAN;
    }
    let inv_u = 1.0 / u_norm;
    for uj in u.iter_mut() {
        *uj *= inv_u;
    }

    -d_minus_1 * log_denom
}

/// Outcome of a single deterministic integrator trajectory.
#[derive(Clone, Copy, Debug)]
enum TrajectoryOutcome {
    /// Finite trajectory endpoint with target log-density `lp_prop` and accumulated
    /// log-Jacobian (or `-delta_K` for 1D leapfrog HMC).
    Valid {
        lp_prop: f64,
        log_jac: f64,
        has_grad_prop: bool,
    },
    /// Hit `EvalOutcome::OutsideSupport` — valid zero-density MH rejection (zero divergence).
    OutsideSupport,
    /// Numerical explosion, non-finite derivative, or recoverable domain error.
    Divergent,
}

/// Outcome of a single gradient evaluation + exact spherical isokinetic kick.
enum KickStep {
    Valid(f64),
    OutsideSupport,
    Divergent,
}

/// Evaluate the gradient at an already-prepared finite `ws.theta_prop` under `metric` and apply
/// one exact spherical isokinetic kick of duration `eps_grad` using fused force-pullback + stats.
#[inline]
fn eval_and_kick_prepared<E: GradEvaluator>(
    eval: &mut E,
    metric: &LowRankDiagMetric,
    eps_grad: f64,
    ws: &mut MamsWorkspace,
    eval_count: &mut u64,
) -> Result<KickStep, OracleError> {
    *eval_count += 1;
    match eval.log_density_grad(&ws.theta_prop, &mut ws.grad_prop) {
        Ok(EvalOutcome::Finite(lp_mid)) => {
            if !lp_mid.is_finite() {
                return Ok(KickStep::Divergent);
            }
        }
        Ok(EvalOutcome::OutsideSupport) => return Ok(KickStep::OutsideSupport),
        Err(OracleError::DomainError { .. } | OracleError::NonFiniteOutput { .. }) => {
            return Ok(KickStep::Divergent);
        }
        Err(fatal) => return Err(fatal),
    }

    let (grad_ok, force_sq, dot_fu) =
        metric.whiten_force_with_stats(&ws.grad_prop, &ws.u_prop, &mut ws.force_x);
    if !grad_ok {
        return Ok(KickStep::Divergent);
    }

    let step_log_jac = isokinetic_kick_from_stats(
        &mut ws.u_prop,
        &ws.force_x,
        &mut ws.unit_force,
        force_sq,
        dot_fu,
        eps_grad,
    );
    if !step_log_jac.is_finite() {
        return Ok(KickStep::Divergent);
    }
    Ok(KickStep::Valid(step_log_jac))
}

/// Evaluate the gradient at `ws.x_prop` under `metric` and apply one exact spherical
/// isokinetic kick of duration `eps_grad`.
#[inline]
#[cfg_attr(not(test), allow(dead_code))]
fn eval_and_kick<E: GradEvaluator>(
    eval: &mut E,
    metric: &LowRankDiagMetric,
    eps_grad: f64,
    ws: &mut MamsWorkspace,
    eval_count: &mut u64,
) -> Result<KickStep, OracleError> {
    metric.apply_whiten_forward(&ws.x_prop, &mut ws.theta_prop);
    if !all_finite(&ws.theta_prop) {
        return Ok(KickStep::Divergent);
    }
    eval_and_kick_prepared(eval, metric, eps_grad, ws, eval_count)
}

/// Integrate `m = ceil(max(n_leapfrog, 2) / 2)` palindromic Omelyan–Mryglod–Folk minimal-norm
/// 2nd-order (`MN2`) macro-steps (`d >= 2`) starting from `(ws.x_cur, ws.u_cur)` into
/// `(ws.x_prop, ws.u_prop)` under `metric` (`theta = S_lr x`, `force_x = S_lr^T grad_theta`).
///
/// Here `eps` is the step size per gradient evaluation (`eps_macro = 2 * eps`), so each
/// macro-step performs `D(lambda_c * eps_macro) - K(eps) - D((1 - 2*lambda_c) * eps_macro) - K(eps) - D(lambda_c * eps_macro)`
/// with adjacent boundary drifts merged cleanly into `2 * lambda_c * eps_macro`.
///
/// Zero heap allocations in the inner loop; fuses every drift with `apply_whiten_forward` and
/// finiteness checking, and automatically takes the zero-overhead diagonal fast path whenever
/// `metric.is_diagonal()`.
///
/// Uses exactly `2 * m` gradient evaluations during the trajectory plus 1 endpoint density
/// evaluation (or 1 endpoint gradient evaluation when `need_end_grad` is true during warmup
/// metric adaptation).
#[allow(clippy::too_many_arguments)]
fn integrate_isokinetic_trajectory<E: GradEvaluator>(
    eval: &mut E,
    metric: &LowRankDiagMetric,
    eps: f64,
    n_leapfrog: usize,
    need_end_grad: bool,
    ws: &mut MamsWorkspace,
    eval_count: &mut u64,
) -> Result<TrajectoryOutcome, OracleError> {
    let dim = metric.dim();
    debug_assert!(dim >= 2 && n_leapfrog >= 1);

    let m = mn2_macro_steps(n_leapfrog);
    let eps_macro = 2.0 * eps;
    let drift_edge = LAMBDA_MN2 * eps_macro;
    let drift_mid = MID_MN2 * eps_macro;
    let drift_merge = (2.0 * LAMBDA_MN2) * eps_macro;

    ws.u_prop.copy_from_slice(&ws.u_cur);

    // Leading drift fused with x_prop init, forward whitening theta_prop = S_lr x_prop, and finiteness check.
    if !metric.init_drift_and_whiten_forward(
        &ws.x_cur,
        &ws.u_prop,
        drift_edge,
        &mut ws.x_prop,
        &mut ws.theta_prop,
    ) {
        return Ok(TrajectoryOutcome::Divergent);
    }

    let mut log_jac = 0.0_f64;

    for step in 0..m {
        // Kick 1 with h = eps_grad = eps.
        match eval_and_kick_prepared(eval, metric, eps, ws, eval_count)? {
            KickStep::Valid(step_log_jac) => log_jac += step_log_jac,
            KickStep::OutsideSupport => return Ok(TrajectoryOutcome::OutsideSupport),
            KickStep::Divergent => return Ok(TrajectoryOutcome::Divergent),
        }

        // Mid drift fused with forward whitening & finiteness check.
        if !metric.drift_and_whiten_forward(
            &mut ws.x_prop,
            &ws.u_prop,
            drift_mid,
            &mut ws.theta_prop,
        ) {
            return Ok(TrajectoryOutcome::Divergent);
        }

        // Kick 2 with h = eps_grad = eps.
        match eval_and_kick_prepared(eval, metric, eps, ws, eval_count)? {
            KickStep::Valid(step_log_jac) => log_jac += step_log_jac,
            KickStep::OutsideSupport => return Ok(TrajectoryOutcome::OutsideSupport),
            KickStep::Divergent => return Ok(TrajectoryOutcome::Divergent),
        }

        // Merged boundary drift between macro-steps, or trailing edge drift after the last step,
        // fused with forward whitening & finiteness check for the next kick or endpoint eval.
        let drift = if step + 1 < m {
            drift_merge
        } else {
            drift_edge
        };
        if !metric.drift_and_whiten_forward(&mut ws.x_prop, &ws.u_prop, drift, &mut ws.theta_prop) {
            return Ok(TrajectoryOutcome::Divergent);
        }
    }

    // Evaluate endpoint target density at x_L (ws.theta_prop already computed & finite).
    *eval_count += 1;
    if need_end_grad {
        match eval.log_density_grad(&ws.theta_prop, &mut ws.grad_prop) {
            Ok(EvalOutcome::Finite(lp_prop)) => {
                if !lp_prop.is_finite() || !all_finite(&ws.grad_prop) {
                    return Ok(TrajectoryOutcome::Divergent);
                }
                Ok(TrajectoryOutcome::Valid {
                    lp_prop,
                    log_jac,
                    has_grad_prop: true,
                })
            }
            Ok(EvalOutcome::OutsideSupport) => Ok(TrajectoryOutcome::OutsideSupport),
            Err(OracleError::DomainError { .. } | OracleError::NonFiniteOutput { .. }) => {
                Ok(TrajectoryOutcome::Divergent)
            }
            Err(fatal) => Err(fatal),
        }
    } else {
        match eval.log_density(&ws.theta_prop) {
            Ok(EvalOutcome::Finite(lp_prop)) => {
                if !lp_prop.is_finite() {
                    return Ok(TrajectoryOutcome::Divergent);
                }
                Ok(TrajectoryOutcome::Valid {
                    lp_prop,
                    log_jac,
                    has_grad_prop: false,
                })
            }
            Ok(EvalOutcome::OutsideSupport) => Ok(TrajectoryOutcome::OutsideSupport),
            Err(OracleError::DomainError { .. } | OracleError::NonFiniteOutput { .. }) => {
                Ok(TrajectoryOutcome::Divergent)
            }
            Err(fatal) => Err(fatal),
        }
    }
}

/// 1D standard leapfrog HMC fallback (`dim == 1`) with Gaussian momentum stored in `ws.u_cur[0]`.
///
/// Uses exactly `n_leapfrog` gradient evaluations and returns `log_jac = -Delta K = 0.5*(p_0^2 - p_L^2)`
/// so the Metropolis log acceptance ratio has the unified form `(lp_prop - lp_cur) + log_jac`.
fn integrate_leapfrog_1d<E: GradEvaluator>(
    eval: &mut E,
    metric: &LowRankDiagMetric,
    eps: f64,
    n_leapfrog: usize,
    ws: &mut MamsWorkspace,
    eval_count: &mut u64,
) -> Result<TrajectoryOutcome, OracleError> {
    debug_assert!(metric.dim() == 1 && n_leapfrog >= 1);
    let scale = if metric.is_diagonal() {
        metric.diag_scales()[0]
    } else {
        let mut s = [0.0_f64; 1];
        metric.apply_whiten_forward(&[1.0], &mut s);
        s[0]
    };
    let p0 = ws.u_cur[0];
    let mut x = ws.x_cur[0];
    let mut p = p0 + 0.5 * eps * (scale * ws.grad_cur[0]);
    let mut lp_prop = f64::NEG_INFINITY;

    for step in 0..n_leapfrog {
        x += eps * p;
        let th = scale * x;
        if !th.is_finite() {
            return Ok(TrajectoryOutcome::Divergent);
        }
        ws.theta_prop[0] = th;
        *eval_count += 1;
        match eval.log_density_grad(&ws.theta_prop, &mut ws.grad_prop) {
            Ok(EvalOutcome::Finite(lp)) => {
                if !lp.is_finite() || !ws.grad_prop[0].is_finite() {
                    return Ok(TrajectoryOutcome::Divergent);
                }
                lp_prop = lp;
            }
            Ok(EvalOutcome::OutsideSupport) => return Ok(TrajectoryOutcome::OutsideSupport),
            Err(OracleError::DomainError { .. } | OracleError::NonFiniteOutput { .. }) => {
                return Ok(TrajectoryOutcome::Divergent);
            }
            Err(fatal) => return Err(fatal),
        }
        let kick = if step + 1 < n_leapfrog {
            eps
        } else {
            0.5 * eps
        };
        p += kick * (scale * ws.grad_prop[0]);
    }

    if !p.is_finite() {
        return Ok(TrajectoryOutcome::Divergent);
    }
    ws.x_prop[0] = x;
    ws.u_prop[0] = p;
    let neg_delta_k = 0.5 * (p0 * p0 - p * p);
    if !neg_delta_k.is_finite() {
        return Ok(TrajectoryOutcome::Divergent);
    }
    Ok(TrajectoryOutcome::Valid {
        lp_prop,
        log_jac: neg_delta_k,
        has_grad_prop: true,
    })
}

/// Dual-averaging step-size adapter (Hoffman & Gelman 2014).
#[derive(Clone, Debug)]
pub(crate) struct DualAveraging {
    mu: f64,
    gamma: f64,
    t0: f64,
    kappa: f64,
    target_accept: f64,
    log_eps: f64,
    log_eps_bar: f64,
    h_bar: f64,
    m: u64,
}

impl DualAveraging {
    pub(crate) fn new(initial_eps: f64, target_accept: f64) -> Self {
        let eps = initial_eps.clamp(1e-6, 50.0);
        // MN2 isokinetic splitting has a sharp stability edge; anchor `mu` at `2 * eps`
        // (rather than HMC's `10 * eps`) so dual averaging never slams past the stability radius.
        Self {
            mu: (2.0 * eps).ln(),
            gamma: 0.05,
            t0: 10.0,
            kappa: 0.75,
            target_accept,
            log_eps: eps.ln(),
            log_eps_bar: eps.ln(),
            h_bar: 0.0,
            m: 0,
        }
    }

    pub(crate) fn reset(&mut self, eps: f64) {
        let clamped = eps.clamp(1e-6, 50.0);
        self.mu = (2.0 * clamped).ln();
        self.log_eps = clamped.ln();
        self.log_eps_bar = clamped.ln();
        self.h_bar = 0.0;
        self.m = 0;
    }

    /// Softly shift dual-averaging center and step-size state by `scale_ratio` without
    /// wiping `h_bar` or `m` momentum (used on smooth `RefreshKeep` metric updates).
    pub(crate) fn shift_scale(&mut self, scale_ratio: f64) {
        if !scale_ratio.is_finite() || scale_ratio <= 0.0 {
            return;
        }
        let delta = scale_ratio.ln();
        self.mu = (self.mu + delta).clamp(-16.0, 6.0);
        self.log_eps = (self.log_eps + delta).clamp(-16.0, 5.0);
        self.log_eps_bar = (self.log_eps_bar + delta).clamp(-16.0, 5.0);
    }

    /// Softly recenter dual averaging around `eps` at a window boundary without the
    /// jarring `10x` jump of [`Self::reset`].
    pub(crate) fn soft_recenter(&mut self, eps: f64) {
        let clamped = eps.clamp(1e-6, 50.0);
        let log_e = clamped.ln();
        self.mu = log_e;
        self.log_eps = log_e;
        self.log_eps_bar = log_e;
        self.h_bar = 0.0;
        self.m = 0;
    }

    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn update(&mut self, accept_stat: f64) -> f64 {
        self.m += 1;
        let m_f = self.m as f64;
        let stat = if accept_stat.is_finite() {
            accept_stat.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let w = 1.0 / (m_f + self.t0);
        self.h_bar = (1.0 - w) * self.h_bar + w * (self.target_accept - stat);
        self.log_eps = (self.mu - (m_f.sqrt() / self.gamma) * self.h_bar).clamp(-16.0, 5.0);
        let eta = m_f.powf(-self.kappa);
        self.log_eps_bar = eta * self.log_eps + (1.0 - eta) * self.log_eps_bar;
        self.log_eps.exp()
    }

    pub(crate) fn final_step_size(&self) -> f64 {
        if self.m == 0 {
            self.log_eps.exp()
        } else {
            self.log_eps_bar.exp()
        }
    }
}

/// Compute `IQR(log ||force_x||_2)` from a slice of finite log-force norms.
fn iqr_from_log_norms(log_norms: &mut [f64]) -> f64 {
    if log_norms.len() < 4 {
        return f64::INFINITY;
    }
    log_norms.sort_unstable_by(f64::total_cmp);
    let q25 = stats::quantile_sorted(log_norms, 0.25);
    let q75 = stats::quantile_sorted(log_norms, 0.75);
    if q25.is_finite() && q75.is_finite() {
        (q75 - q25).max(0.0)
    } else {
        f64::INFINITY
    }
}

/// Compute `IQR(log ||S_lr^T grad_t||_2)` across retained slow-window gradients under `metric`.
fn compute_grad_log_spread(
    grad_hist: &[Vec<f64>],
    metric: &LowRankDiagMetric,
    force_buf: &mut [f64],
) -> f64 {
    let mut log_norms: Vec<f64> = Vec::with_capacity(grad_hist.len());
    for g in grad_hist {
        metric.apply_whiten_force(g, force_buf);
        let norm = l2_norm(force_buf);
        if norm.is_finite() && norm > 0.0 {
            log_norms.push(norm.ln());
        }
    }
    iqr_from_log_norms(&mut log_norms)
}

/// Compute empirical whitened RMS radius
/// `R_eff = sqrt((1 / d) * sum_j Var_win(x_j))` (clamped to `[0.5, 4.0]`)
/// from retained slow-window positions under `metric` (`x = S_lr^{-1} theta`)
/// with zero extra oracle evaluations.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn compute_whitened_rms_radius(
    pos_hist: &[Vec<f64>],
    metric: &LowRankDiagMetric,
    x_buf: &mut [f64],
) -> f64 {
    let dim = metric.dim();
    if dim == 0 || pos_hist.len() < 2 {
        return 1.0;
    }

    let mut mean = vec![0.0_f64; dim];
    let mut m2 = vec![0.0_f64; dim];
    let mut count = 0_usize;

    for theta in pos_hist {
        if theta.len() != dim {
            continue;
        }
        sync_whitened_position(x_buf, theta, metric);
        if !all_finite(x_buf) {
            continue;
        }
        count += 1;
        let inv_n = 1.0 / (count as f64);
        let xb = &x_buf[..dim];
        for j in 0..dim {
            let delta = xb[j] - mean[j];
            mean[j] += delta * inv_n;
            let delta2 = xb[j] - mean[j];
            m2[j] += delta * delta2;
        }
    }

    if count < 2 {
        return 1.0;
    }

    let denom = (count - 1) as f64;
    let avg_var: f64 = m2.iter().map(|&s| s / denom).sum::<f64>() / (dim as f64);
    if !avg_var.is_finite() || avg_var <= 0.0 {
        return 1.0;
    }
    avg_var.sqrt().clamp(0.5, 4.0)
}

/// Compute warmup-frozen adapted even step count `L` in `[4, 24]` targeting trajectory length
/// `T = r_eff * clamp(0.35 * d^{1/4}, 1.0, 2.5)` divided by `final_eps`.
#[inline]
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub(crate) fn adapt_n_leapfrog(r_eff: f64, dim: usize, final_eps: f64, fallback: usize) -> usize {
    let d_quarter = (dim.max(1) as f64).powf(0.25);
    let traj_target = r_eff * (0.35 * d_quarter).clamp(1.0, 2.5);
    let raw_steps = if final_eps.is_finite() && final_eps > 0.0 {
        traj_target / final_eps
    } else {
        fallback as f64
    };
    let half = (0.5 * raw_steps).round().clamp(2.0, 12.0) as usize;
    2 * half
}

/// Compute warmup-frozen adapted partial velocity refresh rate
/// `nu = clamp(1 / (r_eff * max(sqrt(d), 1)), 1e-3, 1.0)`.
#[inline]
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub(crate) fn adapt_refresh_rate(r_eff: f64, dim: usize) -> f64 {
    let scale = r_eff * (dim as f64).sqrt().max(1.0);
    (1.0 / scale).clamp(1e-3, 1.0)
}

/// Draw a deterministic state-independent jittered even step count `l_step = 2 * m`
/// uniformly from the even integers inside `[max(2, L - L/2), L + L/2]`.
#[inline]
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub(crate) fn jitter_even_steps(n_leapfrog: usize, rng: &mut Substream) -> usize {
    let half = n_leapfrog / 2;
    let lo_raw = n_leapfrog.saturating_sub(half).max(2);
    let hi_raw = n_leapfrog.saturating_add(half).max(2);
    let m_min = lo_raw.div_ceil(2).max(1);
    let m_max = (hi_raw / 2).max(m_min);
    let span = (m_max - m_min + 1) as u64;
    let offset = if span <= 1 {
        0
    } else {
        (rng.next_u64() % span) as usize
    };
    2 * (m_min + offset)
}

/// Schedule action at the end of a warmup transition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SlowWindowAction {
    None,
    RefreshKeep,
    InstallAndReset,
}

/// Build expanding-window diagonal scale adaptation schedule (25-50-100-200 draws, refreshing
/// every `<= 100` draws inside long windows, bounded by fast initial and terminal windows).
pub(crate) fn build_warmup_schedule(
    n_warmup: usize,
    adapt_scales: bool,
) -> (usize, usize, Vec<SlowWindowAction>) {
    let mut actions = vec![SlowWindowAction::None; n_warmup];
    if !adapt_scales || n_warmup < 40 {
        return (n_warmup, n_warmup, actions);
    }
    let init_fast = ((n_warmup * 15) / 100).clamp(15, 75);
    let term_fast = ((n_warmup * 15) / 100).clamp(15, 50);
    if init_fast + term_fast + 20 > n_warmup {
        let slow_start = (n_warmup * 15) / 100;
        let slow_end = (n_warmup * 85) / 100;
        if slow_end > slow_start + 10 {
            actions[slow_end - 1] = SlowWindowAction::InstallAndReset;
            return (slow_start, slow_end, actions);
        }
        return (n_warmup, n_warmup, actions);
    }

    let slow_start = init_fast;
    let slow_end = n_warmup - term_fast;
    let mut cursor = slow_start;
    let mut win_len = 25_usize;

    while cursor < slow_end {
        let remaining = slow_end - cursor;
        let actual_len = if remaining < win_len + 25 {
            remaining
        } else {
            win_len
        };
        let end = cursor + actual_len;
        let mut refresh = cursor + 100;
        while refresh < end {
            actions[refresh - 1] = SlowWindowAction::RefreshKeep;
            refresh += 100;
        }
        actions[end - 1] = SlowWindowAction::InstallAndReset;
        cursor = end;
        win_len = (win_len * 2).min(200);
    }

    (slow_start, slow_end, actions)
}

/// Find a reasonable initial step size via Hoffman–Gelman Algorithm 4 adapted for MAMS.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn find_reasonable_step_size<E: GradEvaluator>(
    eval: &mut E,
    lp_cur: f64,
    metric: &LowRankDiagMetric,
    n_leapfrog: usize,
    rng: &mut Substream,
    ws: &mut MamsWorkspace,
    eval_count: &mut u64,
) -> Result<f64, OracleError> {
    find_reasonable_step_size_with_abort(
        eval, lp_cur, metric, n_leapfrog, rng, ws, eval_count, None,
    )
}

/// Step-size heuristic with an optional mid-probe abort predicate (`should_abort`).
#[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
pub(crate) fn find_reasonable_step_size_with_abort<E: GradEvaluator>(
    eval: &mut E,
    lp_cur: f64,
    metric: &LowRankDiagMetric,
    n_leapfrog: usize,
    rng: &mut Substream,
    ws: &mut MamsWorkspace,
    eval_count: &mut u64,
    should_abort: Option<&(dyn Fn() -> bool + Sync)>,
) -> Result<f64, OracleError> {
    let dim = metric.dim();
    let d_f = dim.max(1) as f64;
    let mut eps = 0.5 * d_f.powf(0.25);

    if dim == 1 {
        ws.u_cur[0] = rng.normal_f64();
    } else {
        draw_unit_sphere(&mut ws.u_cur, rng);
    }

    let probe_log_alpha = |trial_eps: f64,
                           eval: &mut E,
                           ws: &mut MamsWorkspace,
                           eval_count: &mut u64|
     -> Result<f64, OracleError> {
        let outcome = if dim == 1 {
            integrate_leapfrog_1d(eval, metric, trial_eps, n_leapfrog, ws, eval_count)?
        } else {
            integrate_isokinetic_trajectory(
                eval, metric, trial_eps, n_leapfrog, false, ws, eval_count,
            )?
        };
        match outcome {
            TrajectoryOutcome::Valid {
                lp_prop, log_jac, ..
            } => {
                let la = (lp_prop - lp_cur) + log_jac;
                Ok(if la.is_finite() {
                    la
                } else {
                    f64::NEG_INFINITY
                })
            }
            TrajectoryOutcome::OutsideSupport | TrajectoryOutcome::Divergent => {
                Ok(f64::NEG_INFINITY)
            }
        }
    };

    if should_abort.is_some_and(|f| f()) {
        return Err(OracleError::DomainError {
            message: "budget exceeded during MAMS step-size probe".to_owned(),
        });
    }
    let log_target = 0.5_f64.ln();
    let initial_la = probe_log_alpha(eps, eval, ws, eval_count)?;
    let dir: f64 = if initial_la > log_target { 1.0 } else { -1.0 };

    for _ in 0..32 {
        if should_abort.is_some_and(|f| f()) {
            return Err(OracleError::DomainError {
                message: "budget exceeded during MAMS step-size probe".to_owned(),
            });
        }
        let next_eps = if dir > 0.0 { eps * 2.0 } else { eps * 0.5 };
        if !(1e-6..=50.0).contains(&next_eps) {
            break;
        }
        let la = probe_log_alpha(next_eps, eval, ws, eval_count)?;
        if dir > 0.0 {
            if la <= log_target {
                break;
            }
            eps = next_eps;
        } else {
            eps = next_eps;
            if la > log_target {
                break;
            }
        }
    }

    Ok(eps.clamp(1e-6, 50.0))
}

/// Execute a single MAMS transition (involutive microcanonical MH step with velocity flip on
/// reject, followed by partial spherical velocity refresh).
///
/// When `jitter_steps` is `true` (production sampling), draws a state-independent even step
/// count `l_step` uniformly from `[max(2, n_leapfrog - n_leapfrog/2), n_leapfrog + n_leapfrog/2]`
/// via `rng` before integrating, preserving exact target invariance while eliminating periodic
/// harmonic resonances.
///
/// Returns `(accept_prob, accepted, divergent)`.
#[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
fn mams_transition<E: GradEvaluator>(
    eval: &mut E,
    lp_cur: &mut f64,
    metric: &LowRankDiagMetric,
    eps: f64,
    n_leapfrog: usize,
    refresh_rate: f64,
    need_end_grad: bool,
    jitter_steps: bool,
    rng: &mut Substream,
    ws: &mut MamsWorkspace,
    eval_count: &mut u64,
) -> Result<(f64, bool, bool), OracleError> {
    let dim = metric.dim();
    let l_step = if jitter_steps {
        jitter_even_steps(n_leapfrog, rng)
    } else {
        n_leapfrog
    };
    let actual_steps = if dim == 1 {
        l_step.max(1)
    } else {
        2 * mn2_macro_steps(l_step)
    };

    let outcome = if dim == 1 {
        integrate_leapfrog_1d(eval, metric, eps, actual_steps, ws, eval_count)?
    } else {
        integrate_isokinetic_trajectory(
            eval,
            metric,
            eps,
            actual_steps,
            need_end_grad,
            ws,
            eval_count,
        )?
    };

    let (accept_prob, accepted, divergent) = match outcome {
        TrajectoryOutcome::Valid {
            lp_prop,
            log_jac,
            has_grad_prop,
        } => {
            let log_alpha = (lp_prop - *lp_cur) + log_jac;
            let delta_e = -log_alpha;
            // Symmetric divergence guard `|Delta H| <= B`
            // (`pudding@8c71b251` `V010MamsGuard.symGuardAccept_mams_detailed_balance`):
            // a one-sided `Delta H <= B` guard breaks detailed balance whenever `Delta H < -B`.
            if !log_alpha.is_finite() || delta_e.abs() > MAX_DELTA_E {
                (0.0, false, true)
            } else {
                let prob = if log_alpha >= 0.0 {
                    1.0
                } else {
                    log_alpha.exp().min(1.0)
                };
                let accept = rng.uniform_f64() < prob;
                if accept {
                    core::mem::swap(&mut ws.x_cur, &mut ws.x_prop);
                    core::mem::swap(&mut ws.u_cur, &mut ws.u_prop);
                    core::mem::swap(&mut ws.theta_cur, &mut ws.theta_prop);
                    if has_grad_prop {
                        core::mem::swap(&mut ws.grad_cur, &mut ws.grad_prop);
                    }
                    *lp_cur = lp_prop;
                }
                (prob, accept, false)
            }
        }
        TrajectoryOutcome::OutsideSupport => (0.0, false, false),
        TrajectoryOutcome::Divergent => (0.0, false, true),
    };

    // Preserve exact microcanonical detailed balance under partial refresh:
    // keep u on accept, flip u <- -u on reject, fused into the spherical refresh pass.
    let traj_len = eps * (actual_steps as f64);
    let (cos_gamma, sin_gamma) = refresh_trig(traj_len, refresh_rate);
    if dim == 1 {
        let u_signed = if accepted { ws.u_cur[0] } else { -ws.u_cur[0] };
        ws.u_cur[0] = cos_gamma * u_signed + sin_gamma * rng.normal_f64();
    } else {
        let signed_cos = if cos_gamma <= 0.0 {
            0.0
        } else if accepted {
            cos_gamma
        } else {
            -cos_gamma
        };
        partial_spherical_refresh_signed(&mut ws.u_cur, &mut ws.xi, signed_cos, sin_gamma, rng);
    }

    Ok((accept_prob, accepted, divergent))
}

/// Evaluate the initial state, falling back to jittered proposals around `initial_theta`
/// if `initial_theta` lies outside support or produces a non-finite evaluation.
pub(crate) fn initialize_state<E: GradEvaluator>(
    eval: &mut E,
    initial_theta: &[f64],
    rng: &mut Substream,
    ws: &mut MamsWorkspace,
    eval_count: &mut u64,
) -> Result<f64, OracleError> {
    if initial_theta.iter().all(|v| v.is_finite()) {
        ws.theta_cur.copy_from_slice(initial_theta);
        *eval_count += 1;
        match eval.log_density_grad(&ws.theta_cur, &mut ws.grad_cur) {
            Ok(EvalOutcome::Finite(lp))
                if lp.is_finite() && ws.grad_cur.iter().all(|g| g.is_finite()) =>
            {
                return Ok(lp);
            }
            Ok(EvalOutcome::OutsideSupport | EvalOutcome::Finite(_))
            | Err(OracleError::DomainError { .. } | OracleError::NonFiniteOutput { .. }) => {}
            Err(fatal) => return Err(fatal),
        }
    }

    for attempt in 0..32 {
        let jitter = if attempt < 16 { 0.25 } else { 0.5 };
        for (th_slot, &init_j) in ws.theta_cur.iter_mut().zip(initial_theta.iter()) {
            let base = if attempt < 16 && init_j.is_finite() {
                init_j
            } else {
                0.0
            };
            *th_slot = base + jitter * rng.normal_f64();
        }
        *eval_count += 1;
        match eval.log_density_grad(&ws.theta_cur, &mut ws.grad_cur) {
            Ok(EvalOutcome::Finite(lp))
                if lp.is_finite() && ws.grad_cur.iter().all(|g| g.is_finite()) =>
            {
                return Ok(lp);
            }
            Ok(EvalOutcome::OutsideSupport | EvalOutcome::Finite(_))
            | Err(OracleError::DomainError { .. } | OracleError::NonFiniteOutput { .. }) => {}
            Err(fatal) => return Err(fatal),
        }
    }

    Err(OracleError::DomainError {
        message: "failed to find finite initial point for MAMS chain".to_owned(),
    })
}

/// Refresh whitened coordinates `x = S_lr^{-1} theta` from `theta` and `metric`
/// with zero heap allocations (`apply_sqrt_mass_transpose` = `S_lr^{-1}`).
#[inline]
fn sync_whitened_position(x: &mut [f64], theta: &[f64], metric: &LowRankDiagMetric) {
    metric.apply_sqrt_mass_transpose(theta, x);
}

/// Warmed-up chain state and geometric smoothness diagnostics returned by [`run_mams_warmup`].
///
/// Enables zero-waste warmup-and-route handoff to either [`run_mams_chain_with_metric`]
/// (when [`Self::is_smooth_for_mams`] certifies smooth geometry) or
/// [`crate::nuts::run_nuts_chain_with_pretrained_metric`] (when geometry requires NUTS/WALNUTS).
#[derive(Clone, Debug, PartialEq)]
pub struct MamsWarmupState {
    /// Adapted diagonal-plus-low-rank metric `M^{-1} = S_lr S_lr^T`.
    pub metric: LowRankDiagMetric,
    /// Final warmed-up chain position `theta`.
    pub theta: Vec<f64>,
    /// Target log-density `log p(theta)` at the final warmed-up position.
    pub lp: f64,
    /// Target gradient `grad log p(theta)` at the final warmed-up position.
    pub grad: Vec<f64>,
    /// Adapted step size `eps`.
    pub step_size: f64,
    /// Warmup-frozen nominal number of symmetric isokinetic steps `L` per trajectory.
    pub n_leapfrog: usize,
    /// Warmup-frozen partial velocity refresh rate `nu = 1 / ell_refresh`.
    pub refresh_rate: f64,
    /// Divergence rate across the terminal diagnostic warmup window in `[0, 1]`.
    pub div_rate: f64,
    /// Mean Metropolis acceptance rate across the terminal diagnostic warmup window in `[0, 1]`.
    pub accept_rate: f64,
    /// Interquartile range `IQR(log ||force_x||_2)` of whitened forces across the final slow window.
    pub grad_log_spread: f64,
    /// Total oracle evaluations consumed during warmup.
    pub eval_count: u64,
}

impl MamsWarmupState {
    /// Self-certifying geometric invariant indicating whether the target is sufficiently
    /// smooth and well-conditioned for MAMS production sampling.
    #[must_use]
    pub fn is_smooth_for_mams(&self) -> bool {
        self.div_rate.is_finite()
            && self.grad_log_spread.is_finite()
            && self.accept_rate.is_finite()
            && self.div_rate <= 0.02
            && self.grad_log_spread <= 1.5
            && self.accept_rate >= 0.50
    }

    /// Build a production [`MamsConfig`] embedding this warmup state's frozen
    /// `n_leapfrog` and `refresh_rate` for zero-waste handoff to [`run_mams_chain_with_metric`].
    #[must_use]
    pub fn production_config(&self, base: &MamsConfig) -> MamsConfig {
        MamsConfig {
            n_warmup: 0,
            n_leapfrog_steps: self.n_leapfrog,
            refresh_rate: self.refresh_rate,
            ..base.clone()
        }
    }
}

/// Shared internal MAMS warmup driver returning both the diagnostic [`MamsWarmupState`] and
/// the live [`MamsWorkspace`] (preserving warmed-up spherical velocity for seamless continuation).
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
fn run_mams_warmup_internal<E: GradEvaluator>(
    eval: &mut E,
    initial_theta: &[f64],
    config: &MamsConfig,
    seed: u64,
    chain_id: u32,
    sync_final_grad: bool,
) -> Result<(MamsWarmupState, MamsWorkspace), OracleError> {
    let dim = eval.dim();
    if dim == 0 {
        return Err(OracleError::DomainError {
            message: "MAMS requires dim >= 1".to_owned(),
        });
    }
    if initial_theta.len() != dim {
        return Err(OracleError::DimensionMismatch {
            expected: dim,
            actual: initial_theta.len(),
        });
    }
    config.validate()?;

    let n_leapfrog = config.effective_n_leapfrog(dim);
    let mut refresh_rate = config.effective_refresh_rate(dim);

    let pilot_key = Philox4x32::derive_phase_key(seed, PhaseDomain::Pilot);
    let mut init_rng = Substream::from_phase_key(pilot_key, chain_id, 0);

    let mut ws = MamsWorkspace::new(dim);
    let mut eval_count = 0_u64;
    let mut inv_mass = vec![1.0_f64; dim];
    let mut metric = LowRankDiagMetric::diagonal(&inv_mass);

    let mut lp_cur =
        initialize_state(eval, initial_theta, &mut init_rng, &mut ws, &mut eval_count)?;
    sync_whitened_position(&mut ws.x_cur, &ws.theta_cur, &metric);

    let mut eps = find_reasonable_step_size(
        eval,
        lp_cur,
        &metric,
        n_leapfrog,
        &mut init_rng,
        &mut ws,
        &mut eval_count,
    )?;

    // Initialize velocity on S^{d-1} (or N(0, 1) for 1D fallback).
    if dim == 1 {
        ws.u_cur[0] = init_rng.normal_f64();
    } else {
        draw_unit_sphere(&mut ws.u_cur, &mut init_rng);
    }

    let mut diag_steps = 0_u64;
    let mut diag_divs = 0_u64;
    let mut diag_accept_sum = 0.0_f64;
    let mut grad_log_spread = 0.0_f64;
    let mut r_eff = 1.0_f64;
    let mut has_slow_spread = false;
    let mut fallback_log_norms: Vec<f64> = Vec::new();

    // Warmup phase: dual averaging + expanding-window MAD/Huber Fisher + LowRankDiagMetric adaptation.
    if config.n_warmup > 0 {
        let mut da = DualAveraging::new(eps, config.target_accept);
        let (slow_start, slow_end, schedule) =
            build_warmup_schedule(config.n_warmup, config.adapt_scales);
        let mut adapter = PairedMetricAdapter::new(dim);
        let diag_start = if slow_end < config.n_warmup {
            let term_len = config.n_warmup - slow_end;
            slow_end + (term_len / 2)
        } else {
            config.n_warmup / 2
        };

        for (step, &action) in schedule.iter().enumerate().take(config.n_warmup) {
            let mut step_rng = Substream::from_phase_key(pilot_key, chain_id, (step + 1) as u64);
            let in_slow_window = step >= slow_start && step < slow_end;

            // Ensure `ws.grad_cur` is synchronized with `ws.theta_cur` upon entering the slow
            // metric-adaptation phase (prior fast-window steps skip endpoint gradient evaluation).
            if step == slow_start && dim >= 2 {
                eval_count += 1;
                if let EvalOutcome::Finite(lp_sync) =
                    eval.log_density_grad(&ws.theta_cur, &mut ws.grad_prop)?
                    && lp_sync.is_finite()
                    && all_finite(&ws.grad_prop)
                {
                    lp_cur = lp_sync;
                    ws.grad_cur.copy_from_slice(&ws.grad_prop);
                }
            }

            let (accept_prob, _accepted, divergent) = mams_transition(
                eval,
                &mut lp_cur,
                &metric,
                eps,
                n_leapfrog,
                refresh_rate,
                in_slow_window,
                false,
                &mut step_rng,
                &mut ws,
                &mut eval_count,
            )?;

            if in_slow_window {
                adapter.push(&ws.theta_cur, &ws.grad_cur, divergent);
            }
            if step >= diag_start {
                diag_steps += 1;
                diag_accept_sum += accept_prob;
                if divergent {
                    diag_divs += 1;
                }
                if slow_start == slow_end && !divergent {
                    let norm = if dim == 1 {
                        metric.apply_whiten_force(&ws.grad_cur, &mut ws.force_x);
                        ws.force_x[0].abs()
                    } else {
                        l2_norm(&ws.force_x)
                    };
                    if norm.is_finite() && norm > 0.0 {
                        fallback_log_norms.push(norm.ln());
                    }
                }
            }

            if step < diag_start {
                eps = da.update(accept_prob);
                if step + 1 == diag_start {
                    eps = da.final_step_size();
                }
            }

            match action {
                SlowWindowAction::None => {}
                SlowWindowAction::RefreshKeep => {
                    let old_log_det = metric.log_det_inv_mass();
                    adapter.write_fisher_inv_mass(&mut inv_mass);
                    metric = LowRankDiagMetric::fit_from_history(
                        adapter.pos_hist(),
                        adapter.grad_hist(),
                        &inv_mass,
                    );
                    sync_whitened_position(&mut ws.x_cur, &ws.theta_cur, &metric);
                    let scale_ratio =
                        metric_scale_ratio(old_log_det, metric.log_det_inv_mass(), dim)
                            .clamp(0.5, 2.0);
                    eps = (eps * scale_ratio).clamp(1e-6, 50.0);
                    da.shift_scale(scale_ratio);
                }
                SlowWindowAction::InstallAndReset => {
                    let old_log_det = metric.log_det_inv_mass();
                    adapter.write_fisher_inv_mass(&mut inv_mass);
                    metric = LowRankDiagMetric::fit_from_history(
                        adapter.pos_hist(),
                        adapter.grad_hist(),
                        &inv_mass,
                    );
                    grad_log_spread =
                        compute_grad_log_spread(adapter.grad_hist(), &metric, &mut ws.force_x);
                    r_eff =
                        compute_whitened_rms_radius(adapter.pos_hist(), &metric, &mut ws.x_prop);
                    has_slow_spread = true;
                    if step + 1 == slow_end && config.refresh_rate == 0.0 {
                        refresh_rate = adapt_refresh_rate(r_eff, dim);
                    }
                    adapter.reset();
                    sync_whitened_position(&mut ws.x_cur, &ws.theta_cur, &metric);
                    let raw_ratio = metric_scale_ratio(old_log_det, metric.log_det_inv_mass(), dim);
                    if (0.4..=2.5).contains(&raw_ratio) {
                        eps = (eps * raw_ratio).clamp(1e-6, 50.0);
                        da.soft_recenter(eps);
                    } else {
                        let refreshed_eps = find_reasonable_step_size(
                            eval,
                            lp_cur,
                            &metric,
                            n_leapfrog,
                            &mut step_rng,
                            &mut ws,
                            &mut eval_count,
                        )?;
                        da.reset(refreshed_eps);
                        eps = refreshed_eps;
                    }
                    if dim == 1 {
                        ws.u_cur[0] = step_rng.normal_f64();
                    } else {
                        draw_unit_sphere(&mut ws.u_cur, &mut step_rng);
                    }
                }
            }
        }

        eps = da.final_step_size();
        if !has_slow_spread {
            grad_log_spread = iqr_from_log_norms(&mut fallback_log_norms);
        }
    }

    let adapted_n_leapfrog = if config.n_leapfrog_steps > 0 {
        config.n_leapfrog_steps
    } else if config.n_warmup > 0 && has_slow_spread {
        adapt_n_leapfrog(r_eff, dim, eps, n_leapfrog)
    } else {
        n_leapfrog
    };

    let adapted_refresh_rate = if config.refresh_rate > 0.0 {
        config.refresh_rate
    } else if config.n_warmup > 0 && has_slow_spread {
        adapt_refresh_rate(r_eff, dim)
    } else {
        refresh_rate
    };

    if sync_final_grad && dim >= 2 && config.n_warmup > 0 {
        eval_count += 1;
        if let EvalOutcome::Finite(lp_sync) =
            eval.log_density_grad(&ws.theta_cur, &mut ws.grad_prop)?
            && lp_sync.is_finite()
            && all_finite(&ws.grad_prop)
        {
            lp_cur = lp_sync;
            ws.grad_cur.copy_from_slice(&ws.grad_prop);
        }
    }

    let div_rate = if diag_steps > 0 {
        (diag_divs as f64) / (diag_steps as f64)
    } else {
        0.0
    };
    let accept_rate = if diag_steps > 0 {
        diag_accept_sum / (diag_steps as f64)
    } else {
        0.0
    };

    let state = MamsWarmupState {
        metric,
        theta: ws.theta_cur.clone(),
        lp: lp_cur,
        grad: ws.grad_cur.clone(),
        step_size: eps,
        n_leapfrog: adapted_n_leapfrog,
        refresh_rate: adapted_refresh_rate,
        div_rate,
        accept_rate,
        grad_log_spread,
        eval_count,
    };
    Ok((state, ws))
}

/// Run MAMS warmup adaptation and return the warmed-up [`MamsWarmupState`] containing the
/// fitted [`LowRankDiagMetric`], final `(theta, lp, grad)`, adapted `step_size`, and geometric
/// smoothness diagnostics (`div_rate`, `accept_rate`, `grad_log_spread`).
///
/// Call [`MamsWarmupState::is_smooth_for_mams`] to route directly to either
/// [`run_mams_chain_with_metric`] or [`crate::nuts::run_nuts_chain_with_pretrained_metric`]
/// with zero wasted warmup.
///
/// # Errors
/// Returns [`OracleError`] on invalid configuration, dimension mismatch, fatal evaluator
/// failure, or if no finite starting state is found.
pub fn run_mams_warmup<E: GradEvaluator>(
    eval: &mut E,
    initial_theta: &[f64],
    config: &MamsConfig,
    seed: u64,
    chain_id: u32,
) -> Result<MamsWarmupState, OracleError> {
    let (state, _ws) = run_mams_warmup_internal(eval, initial_theta, config, seed, chain_id, true)?;
    Ok(state)
}

/// Run a single Metropolis-Adjusted Microcanonical Sampler (MAMS) chain with automatic
/// dual-averaging step-size adaptation and expanding-window heavy-tail-proof Fisher +
/// [`LowRankDiagMetric`] adaptation.
///
/// Uses `PhaseDomain::Pilot` for initialization and warmup, and `PhaseDomain::Production` for
/// post-warmup sampling, with zero heap allocations inside transition loops.
///
/// # Errors
/// Returns [`OracleError`] on invalid configuration, dimension mismatch, fatal evaluator
/// failure, or if no finite starting state is found.
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
pub fn run_mams_chain<E: GradEvaluator>(
    eval: &mut E,
    initial_theta: &[f64],
    config: &MamsConfig,
    seed: u64,
    chain_id: u32,
) -> Result<MamsChainOutput, OracleError> {
    let (warmup, mut ws) =
        run_mams_warmup_internal(eval, initial_theta, config, seed, chain_id, false)?;

    let dim = eval.dim();
    let n_leapfrog = warmup.n_leapfrog;
    let refresh_rate = warmup.refresh_rate;
    let prod_key = Philox4x32::derive_phase_key(seed, PhaseDomain::Production);

    let metric = warmup.metric;
    let eps = warmup.step_size;
    let mut lp_cur = warmup.lp;
    let mut eval_count = warmup.eval_count;

    // Production phase: frozen step size, (L, nu), and LowRankDiagMetric (zero inner-loop allocations).
    let mut draws = vec![0.0_f64; config.n_draws * dim];
    let mut log_densities = vec![0.0_f64; config.n_draws];
    let mut n_accepted = 0_u64;
    let mut n_divergent = 0_u64;

    for draw_idx in 0..config.n_draws {
        let mut step_rng = Substream::from_phase_key(prod_key, chain_id, draw_idx as u64);
        let (_accept_prob, accepted, divergent) = mams_transition(
            eval,
            &mut lp_cur,
            &metric,
            eps,
            n_leapfrog,
            refresh_rate,
            false,
            true,
            &mut step_rng,
            &mut ws,
            &mut eval_count,
        )?;
        if accepted {
            n_accepted += 1;
        }
        if divergent {
            n_divergent += 1;
        }
        draws[draw_idx * dim..(draw_idx + 1) * dim].copy_from_slice(&ws.theta_cur);
        log_densities[draw_idx] = lp_cur;
    }

    let accept_rate = if config.n_draws > 0 {
        (n_accepted as f64) / (config.n_draws as f64)
    } else {
        0.0
    };

    Ok(MamsChainOutput {
        draws,
        log_densities,
        accept_rate,
        n_divergent,
        step_size: eps,
        scales: metric.diag_scales().to_vec(),
        eval_count,
        n_leapfrog,
    })
}

/// Run a single MAMS production chain with an explicitly supplied [`LowRankDiagMetric`] and
/// fixed `step_size` (skipping warmup adaptation; zero inner-loop heap allocations).
///
/// Designed for zero-waste handoff from [`run_mams_warmup`] or exact detailed-balance
/// verification with general diagonal-plus-low-rank whitening metrics.
///
/// # Errors
/// Returns [`OracleError`] on invalid parameters, dimension mismatch, fatal evaluator failure,
/// or if no finite starting state is found.
#[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
pub fn run_mams_chain_with_metric<E: GradEvaluator>(
    eval: &mut E,
    initial_theta: &[f64],
    metric: &LowRankDiagMetric,
    step_size: f64,
    config: &MamsConfig,
    seed: u64,
    chain_id: u32,
) -> Result<MamsChainOutput, OracleError> {
    run_mams_chain_with_metric_and_hook(
        eval,
        initial_theta,
        None,
        metric,
        step_size,
        config,
        seed,
        chain_id,
        |_, _, _, _, _, _| Ok(false),
    )
}

/// Run a single MAMS production chain with an externally supplied [`LowRankDiagMetric`],
/// optional pre-evaluated `(lp, grad)` from warmup, and an exact post-draw hook (e.g., global
/// `q_0` IMH or involutive mode teleportation) preserving velocity persistence and full
/// low-rank metric + `(L, refresh_rate)` across the entire production run.
///
/// The post-draw hook returns `Ok(true)` if it modified `theta_cur` / `lp_cur`, in which case
/// the whitened position `x_cur = S_lr^{-1} theta_cur` is resynchronized automatically.
///
/// # Errors
/// Returns [`OracleError`] on invalid parameters, dimension mismatch, fatal evaluator failure,
/// or if `initial_theta` is non-finite / outside support.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_precision_loss
)]
pub(crate) fn run_mams_chain_with_metric_and_hook<E, H>(
    eval: &mut E,
    initial_theta: &[f64],
    initial_lp_grad: Option<(f64, &[f64])>,
    metric: &LowRankDiagMetric,
    step_size: f64,
    config: &MamsConfig,
    seed: u64,
    chain_id: u32,
    mut on_post_draw: H,
) -> Result<MamsChainOutput, OracleError>
where
    E: GradEvaluator,
    H: FnMut(
        usize,
        &mut E,
        &mut [f64],
        &mut f64,
        &mut [f64],
        &mut Substream,
    ) -> Result<bool, OracleError>,
{
    let dim = eval.dim();
    if dim == 0 {
        return Err(OracleError::DomainError {
            message: "MAMS requires dim >= 1".to_owned(),
        });
    }
    if initial_theta.len() != dim {
        return Err(OracleError::DimensionMismatch {
            expected: dim,
            actual: initial_theta.len(),
        });
    }
    if metric.dim() != dim {
        return Err(OracleError::DimensionMismatch {
            expected: dim,
            actual: metric.dim(),
        });
    }
    if !step_size.is_finite() || step_size <= 0.0 {
        return Err(OracleError::DomainError {
            message: format!("MAMS step_size must be finite and > 0, got {step_size}"),
        });
    }
    config.validate()?;

    let n_leapfrog = config.effective_n_leapfrog(dim);
    let refresh_rate = config.effective_refresh_rate(dim);

    let prod_key = Philox4x32::derive_phase_key(seed, PhaseDomain::Production);
    // Draw initial production velocity from an independent Production counter (`u64::MAX`,
    // disjoint from draw indices `0..n_draws` and disjoint from all Pilot streams).
    let mut init_rng = Substream::from_phase_key(prod_key, chain_id, u64::MAX);

    let mut ws = MamsWorkspace::new(dim);
    let mut eval_count = 0_u64;

    let mut lp_cur = if !all_finite(initial_theta) {
        return Err(OracleError::DomainError {
            message: "MAMS production handoff received non-finite initial_theta".to_owned(),
        });
    } else if let Some((lp0, grad0)) = initial_lp_grad
        && grad0.len() == dim
        && lp0.is_finite()
        && all_finite(grad0)
    {
        ws.theta_cur.copy_from_slice(initial_theta);
        ws.grad_cur.copy_from_slice(grad0);
        lp0
    } else {
        ws.theta_cur.copy_from_slice(initial_theta);
        eval_count += 1;
        match eval.log_density_grad(&ws.theta_cur, &mut ws.grad_cur)? {
            EvalOutcome::Finite(lp0) if lp0.is_finite() && all_finite(&ws.grad_cur) => lp0,
            _ => {
                return Err(OracleError::DomainError {
                    message: "MAMS production handoff initial_theta has non-finite log-density or gradient"
                        .to_owned(),
                });
            }
        }
    };
    sync_whitened_position(&mut ws.x_cur, &ws.theta_cur, metric);

    if dim == 1 {
        ws.u_cur[0] = init_rng.normal_f64();
    } else {
        draw_unit_sphere(&mut ws.u_cur, &mut init_rng);
    }

    let mut draws = vec![0.0_f64; config.n_draws * dim];
    let mut log_densities = vec![0.0_f64; config.n_draws];
    let mut n_accepted = 0_u64;
    let mut n_divergent = 0_u64;

    for draw_idx in 0..config.n_draws {
        let mut step_rng = Substream::from_phase_key(prod_key, chain_id, draw_idx as u64);
        let (_accept_prob, accepted, divergent) = mams_transition(
            eval,
            &mut lp_cur,
            metric,
            step_size,
            n_leapfrog,
            refresh_rate,
            false,
            true,
            &mut step_rng,
            &mut ws,
            &mut eval_count,
        )?;
        if accepted {
            n_accepted += 1;
        }
        if divergent {
            n_divergent += 1;
        }
        let mut hook_rng =
            Substream::from_phase_key(prod_key, chain_id, (draw_idx as u64) | (1_u64 << 62));
        if on_post_draw(
            draw_idx,
            eval,
            &mut ws.theta_cur,
            &mut lp_cur,
            &mut ws.grad_cur,
            &mut hook_rng,
        )? {
            sync_whitened_position(&mut ws.x_cur, &ws.theta_cur, metric);
        }
        draws[draw_idx * dim..(draw_idx + 1) * dim].copy_from_slice(&ws.theta_cur);
        log_densities[draw_idx] = lp_cur;
    }

    let accept_rate = if config.n_draws > 0 {
        (n_accepted as f64) / (config.n_draws as f64)
    } else {
        0.0
    };

    Ok(MamsChainOutput {
        draws,
        log_densities,
        accept_rate,
        n_divergent,
        step_size,
        scales: metric.diag_scales().to_vec(),
        eval_count,
        n_leapfrog,
    })
}

/// Run a single MAMS production chain with explicitly fixed diagonal `scales` and `step_size`
/// (skipping warmup adaptation).
///
/// Useful when preconditioning and step size are supplied externally (e.g., from a pilot stage)
/// or for exact detailed-balance verification at prescribed step sizes.
///
/// # Errors
/// Returns [`OracleError`] on invalid parameters, dimension mismatch, fatal evaluator failure,
/// or if no finite starting state is found.
#[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
pub fn run_mams_chain_fixed<E: GradEvaluator>(
    eval: &mut E,
    initial_theta: &[f64],
    scales: &[f64],
    step_size: f64,
    config: &MamsConfig,
    seed: u64,
    chain_id: u32,
) -> Result<MamsChainOutput, OracleError> {
    let dim = eval.dim();
    if dim == 0 {
        return Err(OracleError::DomainError {
            message: "MAMS requires dim >= 1".to_owned(),
        });
    }
    if scales.len() != dim {
        return Err(OracleError::DimensionMismatch {
            expected: dim,
            actual: scales.len(),
        });
    }
    if !scales.iter().all(|&s| s.is_finite() && s > 0.0) {
        return Err(OracleError::DomainError {
            message: "MAMS scales must all be finite and > 0".to_owned(),
        });
    }
    let metric = LowRankDiagMetric::from_diag_scales(scales);
    let mut out = run_mams_chain_with_metric(
        eval,
        initial_theta,
        &metric,
        step_size,
        config,
        seed,
        chain_id,
    )?;
    out.scales = scales.to_vec();
    Ok(out)
}

/// Compute E-BFMI diagnostic from a per-draw energy trace `E_t = -log p(theta_t)`.
#[allow(clippy::cast_precision_loss)]
fn compute_e_bfmi(energies: &[f64]) -> f64 {
    if energies.len() < 2 {
        return f64::NAN;
    }
    let n = energies.len() as f64;
    let mean = energies.iter().sum::<f64>() / n;
    let denom: f64 = energies.iter().map(|&e| (e - mean) * (e - mean)).sum();
    if denom <= 0.0 || !denom.is_finite() {
        return f64::NAN;
    }
    let numer: f64 = energies
        .windows(2)
        .map(|w| {
            let d = w[1] - w[0];
            d * d
        })
        .sum();
    numer / denom
}

/// Assemble multi-chain [`MamsChainOutput`] results into a canonical [`InferenceResult`].
///
/// # Errors
/// Returns [`OracleError::BackendFailure`] if chain draw buffer dimensions are inconsistent.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub fn assemble_mams_result(
    desc: &OracleDescriptor,
    device: &ExecutionDevice,
    plan: &InferencePlan,
    chains: &[MamsChainOutput],
) -> Result<InferenceResult, OracleError> {
    let n_chains = chains.len();
    let n_draws = plan.n_draws;
    let n_params = desc.dim;

    for (c, ch) in chains.iter().enumerate() {
        if ch.draws.len() != n_draws * n_params {
            return Err(OracleError::BackendFailure {
                message: format!(
                    "MAMS chain {c} draw buffer mismatch: expected {}, got {}",
                    n_draws * n_params,
                    ch.draws.len()
                ),
            });
        }
    }

    // Pack into canonical column-major [n_draws, n_chains, n_params]:
    // idx = draw + chain * n_draws + param * n_draws * n_chains
    let total = n_draws * n_chains * n_params;
    let mut col_major = vec![0.0; total];
    for p in 0..n_params {
        let param_base = p * n_draws * n_chains;
        for (c, ch) in chains.iter().enumerate() {
            let dst_slice =
                &mut col_major[param_base + c * n_draws..param_base + (c + 1) * n_draws];
            for (d, dst_slot) in dst_slice.iter_mut().enumerate() {
                *dst_slot = ch.draws[d * n_params + p];
            }
        }
    }

    let param_stride = n_draws * n_chains;
    #[cfg(feature = "parallel")]
    let param_diags: Vec<_> = (0..n_params)
        .into_par_iter()
        .map_init(
            || DiagnosticWorkspace::new(n_chains, n_draws),
            |ws, p| {
                let param_base = p * param_stride;
                ws.compute_contiguous(
                    &col_major[param_base..param_base + param_stride],
                    n_chains,
                    n_draws,
                )
            },
        )
        .collect();
    #[cfg(not(feature = "parallel"))]
    let param_diags: Vec<_> = {
        let mut ws = DiagnosticWorkspace::new(n_chains, n_draws);
        (0..n_params)
            .map(|p| {
                let param_base = p * param_stride;
                ws.compute_contiguous(
                    &col_major[param_base..param_base + param_stride],
                    n_chains,
                    n_draws,
                )
            })
            .collect()
    };

    let mut split_rank_rhat = Vec::with_capacity(n_params);
    let mut rhat_status = Vec::with_capacity(n_params);
    let mut ess_bulk = Vec::with_capacity(n_params);
    let mut ess_tail = Vec::with_capacity(n_params);
    let mut mcse = Vec::with_capacity(n_params);

    for diag in param_diags {
        split_rank_rhat.push(diag.rhat.value);
        rhat_status.push(diag.rhat.status);
        ess_bulk.push(diag.ess_bulk);
        ess_tail.push(diag.ess_tail);
        mcse.push(diag.mcse);
    }

    let e_bfmi: Vec<f64> = chains
        .iter()
        .map(|c| {
            let energies: Vec<f64> = c.log_densities.iter().map(|&lp| -lp).collect();
            compute_e_bfmi(&energies)
        })
        .collect();
    let n_divergent: u64 = chains.iter().map(|c| c.n_divergent).sum();
    let total_evals: u64 = chains.iter().map(|c| c.eval_count).sum();
    let mean_accept = if n_chains > 0 {
        chains.iter().map(|c| c.accept_rate).sum::<f64>() / (n_chains as f64)
    } else {
        0.0
    };

    let archive = ChainDrawsArchive::new(
        n_draws,
        n_chains,
        n_params,
        desc.param_names.clone(),
        Arc::from(col_major),
        None,
    )
    .map_err(|e| OracleError::BackendFailure {
        message: e.to_string(),
    })?;

    let diagnostics = ChainDiagnostics {
        split_rank_rhat,
        rhat_status,
        ess_bulk,
        ess_tail,
        mcse,
        e_bfmi,
        n_divergent,
    };

    let notes = vec![
        format!("n_warmup={}", plan.n_warmup),
        format!("n_chains={n_chains}"),
        format!("eval_count={total_evals}"),
        format!("mean_accept_rate={mean_accept:.4}"),
        format!(
            "final_step_sizes={:?}",
            chains.iter().map(|c| c.step_size).collect::<Vec<_>>()
        ),
    ];
    let method_name = if plan.method_name.is_empty() || plan.method_name == "NUTS" {
        "MAMS"
    } else {
        &plan.method_name
    };
    let provenance = make_provenance(method_name, desc, device, plan, notes);

    InferenceResult::new(
        provenance,
        GuaranteeLevel::ExactReplay,
        ResultPayload::ChainDraws {
            data: archive,
            diagnostics,
        },
    )
    .map_err(|e| OracleError::BackendFailure {
        message: e.to_string(),
    })
}

/// Deterministic overdispersed starting point for chain `chain_id`.
fn default_chain_start(dim: usize, seed: u64, chain_id: u32) -> Vec<f64> {
    let mut init_rng = Substream::new(seed, PhaseDomain::Pilot, chain_id, u64::MAX - 1);
    let mut init = vec![0.0_f64; dim];
    init_rng.fill_normal_f64(&mut init);
    for v in &mut init {
        *v *= 0.5;
    }
    init
}

/// Run exact Metropolis-Adjusted Microcanonical Sampler (MAMS) chains sequentially on the
/// caller thread over a validated [`PreparedRun<'o, O, InferencePlan>`].
///
/// # Errors
/// Returns [`OracleError`] if evaluator acquisition, configuration validation, or chain execution fails.
#[allow(clippy::cast_possible_truncation, clippy::needless_pass_by_value)]
pub fn run_mams_local<'o, O>(
    run: PreparedRun<'o, O, InferencePlan>,
    config: &MamsConfig,
) -> Result<InferenceResult, OracleError>
where
    O: DensityOracle,
    O::Evaluator<'o>: GradEvaluator,
{
    let oracle = run.oracle();
    let desc = oracle.descriptor();
    let plan = run.method();
    let mut eval = oracle.acquire_evaluator()?;

    let chain_cfg = MamsConfig {
        n_warmup: plan.n_warmup,
        n_draws: plan.n_draws,
        ..config.clone()
    };

    let mut chains = Vec::with_capacity(plan.n_chains);
    for c in 0..plan.n_chains {
        let init = default_chain_start(desc.dim, plan.seed, c as u32);
        let out = run_mams_chain(&mut eval, &init, &chain_cfg, plan.seed, c as u32)?;
        chains.push(out);
    }

    assemble_mams_result(&desc, run.device(), plan, &chains)
}

/// Run exact Metropolis-Adjusted Microcanonical Sampler (MAMS) chains concurrently via `rayon`
/// (with deterministic sequential fallback when `feature = "parallel"` is disabled) over a
/// validated [`PreparedParallelRun<'_, O, InferencePlan>`].
///
/// Produces **bit-identical** outputs to [`run_mams_local`] regardless of thread count.
///
/// # Errors
/// Returns [`OracleError`] if spawning worker evaluators, configuration validation, or chain execution fails.
#[allow(clippy::cast_possible_truncation, clippy::needless_pass_by_value)]
pub fn run_mams_parallel<O>(
    run: PreparedParallelRun<'_, O, InferencePlan>,
    config: &MamsConfig,
) -> Result<InferenceResult, OracleError>
where
    O: SyncOracle,
    O::WorkerEvaluator: GradEvaluator,
{
    let oracle = run.oracle();
    let desc = oracle.descriptor();
    let plan = run.method();
    let dim = desc.dim;
    let n_chains = plan.n_chains;
    let seed = plan.seed;
    let chain_cfg = MamsConfig {
        n_warmup: plan.n_warmup,
        n_draws: plan.n_draws,
        ..config.clone()
    };

    #[cfg(feature = "parallel")]
    let chains: Vec<MamsChainOutput> = (0..n_chains)
        .into_par_iter()
        .map(|c| {
            let mut eval = oracle.spawn_worker_evaluator()?;
            let init = default_chain_start(dim, seed, c as u32);
            run_mams_chain(&mut eval, &init, &chain_cfg, seed, c as u32)
        })
        .collect::<Result<Vec<_>, OracleError>>()?;

    #[cfg(not(feature = "parallel"))]
    let chains: Vec<MamsChainOutput> = {
        let mut eval = oracle.spawn_worker_evaluator()?;
        let mut out = Vec::with_capacity(n_chains);
        for c in 0..n_chains {
            let init = default_chain_start(dim, seed, c as u32);
            out.push(run_mams_chain(
                &mut eval, &init, &chain_cfg, seed, c as u32,
            )?);
        }
        out
    };

    assemble_mams_result(&desc, run.device(), plan, &chains)
}

#[cfg(test)]
#[allow(clippy::cast_precision_loss, clippy::float_cmp)]
mod tests {
    use numenomics_core::oracle::{DensityEvaluator, EvalOutcome, GradEvaluator, OracleError};
    use numenomics_core::rng::{PhaseDomain, Substream};

    use super::*;

    /// Independent diagonal Gaussian target `N(means, stds^2)`.
    struct DiagGaussianEval {
        means: Vec<f64>,
        stds: Vec<f64>,
    }

    impl DensityEvaluator for DiagGaussianEval {
        fn dim(&self) -> usize {
            self.means.len()
        }

        fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
            let mut lp = 0.0_f64;
            for ((&x, &m), &s) in theta.iter().zip(&self.means).zip(&self.stds) {
                let z = (x - m) / s;
                lp -= 0.5 * z * z;
            }
            Ok(EvalOutcome::Finite(lp))
        }
    }

    impl GradEvaluator for DiagGaussianEval {
        fn log_density_grad(
            &mut self,
            theta: &[f64],
            grad_out: &mut [f64],
        ) -> Result<EvalOutcome<f64>, OracleError> {
            let mut lp = 0.0_f64;
            for (((&x, &m), &s), g) in theta
                .iter()
                .zip(&self.means)
                .zip(&self.stds)
                .zip(grad_out.iter_mut())
            {
                let inv_var = 1.0 / (s * s);
                let diff = x - m;
                lp -= 0.5 * diff * diff * inv_var;
                *g = -diff * inv_var;
            }
            Ok(EvalOutcome::Finite(lp))
        }
    }

    /// Skewed, anisotropic 10D target: product of smooth 2-component asymmetric Gaussian
    /// mixtures with distinct scales `s_j` and exact closed-form mean and variance.
    struct SkewedAnisotropicTarget {
        scales: Vec<f64>,
        w1: f64,
        w2: f64,
        mu1_unit: f64,
        sigma1_unit: f64,
        mu2_unit: f64,
        sigma2_unit: f64,
    }

    impl SkewedAnisotropicTarget {
        fn new_10d() -> Self {
            Self {
                scales: vec![0.25, 0.35, 0.45, 0.6, 0.75, 0.9, 1.1, 1.3, 1.6, 2.0],
                w1: 0.7,
                w2: 0.3,
                mu1_unit: -0.35,
                sigma1_unit: 0.65,
                mu2_unit: 0.95,
                sigma2_unit: 1.05,
            }
        }

        fn exact_mean(&self, j: usize) -> f64 {
            let s = self.scales[j];
            s * (self.w1 * self.mu1_unit + self.w2 * self.mu2_unit)
        }

        fn exact_variance(&self, j: usize) -> f64 {
            let s = self.scales[j];
            let m1 = s * self.mu1_unit;
            let m2 = s * self.mu2_unit;
            let sd1 = s * self.sigma1_unit;
            let sd2 = s * self.sigma2_unit;
            let mean = self.exact_mean(j);
            let e_x2 = self.w1 * (sd1 * sd1 + m1 * m1) + self.w2 * (sd2 * sd2 + m2 * m2);
            e_x2 - mean * mean
        }

        fn coord_lp_grad(&self, j: usize, x: f64) -> (f64, f64) {
            let s = self.scales[j];
            let m1 = s * self.mu1_unit;
            let m2 = s * self.mu2_unit;
            let sd1 = s * self.sigma1_unit;
            let sd2 = s * self.sigma2_unit;

            let z1 = (x - m1) / sd1;
            let z2 = (x - m2) / sd2;
            let log_t1 = self.w1.ln() - sd1.ln() - 0.5 * z1 * z1;
            let log_t2 = self.w2.ln() - sd2.ln() - 0.5 * z2 * z2;
            let lp = log_add_exp(log_t1, log_t2);

            let p1 = (log_t1 - lp).exp();
            let p2 = (log_t2 - lp).exp();
            let g1 = -(x - m1) / (sd1 * sd1);
            let g2 = -(x - m2) / (sd2 * sd2);
            (lp, p1 * g1 + p2 * g2)
        }
    }

    impl DensityEvaluator for SkewedAnisotropicTarget {
        fn dim(&self) -> usize {
            self.scales.len()
        }

        fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
            let mut lp = 0.0_f64;
            for (j, &x) in theta.iter().enumerate() {
                lp += self.coord_lp_grad(j, x).0;
            }
            Ok(EvalOutcome::Finite(lp))
        }
    }

    impl GradEvaluator for SkewedAnisotropicTarget {
        fn log_density_grad(
            &mut self,
            theta: &[f64],
            grad_out: &mut [f64],
        ) -> Result<EvalOutcome<f64>, OracleError> {
            let mut lp = 0.0_f64;
            for (j, &x) in theta.iter().enumerate() {
                let (lp_j, g_j) = self.coord_lp_grad(j, x);
                lp += lp_j;
                grad_out[j] = g_j;
            }
            Ok(EvalOutcome::Finite(lp))
        }
    }

    /// Truncated standard normal on `[-bound, bound]^d`, returning `EvalOutcome::OutsideSupport`
    /// outside the hypercube.
    struct TruncatedBoxGaussian {
        dim: usize,
        bound: f64,
    }

    impl DensityEvaluator for TruncatedBoxGaussian {
        fn dim(&self) -> usize {
            self.dim
        }

        fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
            if theta.iter().any(|&x| x.abs() > self.bound) {
                return Ok(EvalOutcome::OutsideSupport);
            }
            let lp = -0.5 * theta.iter().map(|&x| x * x).sum::<f64>();
            Ok(EvalOutcome::Finite(lp))
        }
    }

    impl GradEvaluator for TruncatedBoxGaussian {
        fn log_density_grad(
            &mut self,
            theta: &[f64],
            grad_out: &mut [f64],
        ) -> Result<EvalOutcome<f64>, OracleError> {
            if theta.iter().any(|&x| x.abs() > self.bound) {
                return Ok(EvalOutcome::OutsideSupport);
            }
            let mut lp = 0.0_f64;
            for (g, &x) in grad_out.iter_mut().zip(theta.iter()) {
                lp -= 0.5 * x * x;
                *g = -x;
            }
            Ok(EvalOutcome::Finite(lp))
        }
    }

    #[test]
    fn test_isokinetic_exact_time_reversibility_and_jacobian() {
        let mut target = SkewedAnisotropicTarget::new_10d();
        let dim = target.dim();
        let scales = vec![0.5, 0.7, 0.85, 1.0, 1.1, 1.25, 1.4, 1.6, 1.9, 2.3];
        let metric = LowRankDiagMetric::from_diag_scales(&scales);
        let mut rng = Substream::new(2026_0541, PhaseDomain::Pilot, 0, 0);

        // Test moderate step size, large step size (eps = 0.8), and delta > 1.0 hyperbolic branch.
        for &(eps, n_steps, init_radius) in &[
            (0.25, 7_usize, 1.0),
            (0.8, 6_usize, 1.2),
            (1.2, 5_usize, 3.0),
        ] {
            let mut ws = MamsWorkspace::new(dim);
            let mut x0 = vec![0.0; dim];
            let mut u0 = vec![0.0; dim];
            for xj in &mut x0 {
                *xj = rng.normal_f64() * init_radius;
            }
            draw_unit_sphere(&mut u0, &mut rng);

            ws.x_cur.copy_from_slice(&x0);
            ws.u_cur.copy_from_slice(&u0);
            let mut eval_count = 0_u64;

            let fwd = integrate_isokinetic_trajectory(
                &mut target,
                &metric,
                eps,
                n_steps,
                false,
                &mut ws,
                &mut eval_count,
            )
            .expect("forward integration must succeed");
            let expected_grad_evals = 2 * mn2_macro_steps(n_steps);
            assert_eq!(eval_count, (expected_grad_evals + 1) as u64);

            let (lp_end, fwd_log_jac) = match fwd {
                TrajectoryOutcome::Valid {
                    lp_prop, log_jac, ..
                } => (lp_prop, log_jac),
                other => panic!("expected Valid forward trajectory, got {other:?}"),
            };
            assert!(lp_end.is_finite());

            // Flip velocity u_L -> -u_L and run L steps back.
            let x_l = ws.x_prop.clone();
            let u_l_neg: Vec<f64> = ws.u_prop.iter().map(|&v| -v).collect();
            ws.x_cur.copy_from_slice(&x_l);
            ws.u_cur.copy_from_slice(&u_l_neg);

            let bwd = integrate_isokinetic_trajectory(
                &mut target,
                &metric,
                eps,
                n_steps,
                false,
                &mut ws,
                &mut eval_count,
            )
            .expect("backward integration must succeed");

            let rev_log_jac = match bwd {
                TrajectoryOutcome::Valid { log_jac, .. } => log_jac,
                other => panic!("expected Valid backward trajectory, got {other:?}"),
            };

            let pos_err = ws
                .x_prop
                .iter()
                .zip(&x0)
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let vel_err = ws
                .u_prop
                .iter()
                .zip(&u0)
                .map(|(&a, &b)| (a + b).abs())
                .fold(0.0_f64, f64::max);
            let jac_err = (fwd_log_jac + rev_log_jac).abs();

            assert!(
                pos_err < 1e-11,
                "eps={eps}: position reversibility error {pos_err:e} >= 1e-11"
            );
            assert!(
                vel_err < 1e-11,
                "eps={eps}: velocity reversibility error {vel_err:e} >= 1e-11"
            );
            assert!(
                jac_err < 1e-11,
                "eps={eps}: Jacobian reciprocity error {jac_err:e} >= 1e-11 (fwd={fwd_log_jac}, bwd={rev_log_jac})"
            );
        }
    }

    #[test]
    fn test_reversibility_2d_and_1d() {
        // 2D isokinetic reversibility.
        let mut target_2d = DiagGaussianEval {
            means: vec![0.3, -0.7],
            stds: vec![0.6, 1.9],
        };
        let scales_2d = vec![0.8, 1.4];
        let metric_2d = LowRankDiagMetric::from_diag_scales(&scales_2d);
        let mut ws2 = MamsWorkspace::new(2);
        ws2.x_cur.copy_from_slice(&[0.5, -0.9]);
        let u0_2d = [0.6, 0.8];
        ws2.u_cur.copy_from_slice(&u0_2d);
        let mut evals = 0_u64;
        let TrajectoryOutcome::Valid {
            log_jac: fwd_jac_2d,
            ..
        } = integrate_isokinetic_trajectory(
            &mut target_2d,
            &metric_2d,
            0.7,
            5,
            false,
            &mut ws2,
            &mut evals,
        )
        .expect("2D forward")
        else {
            panic!("expected valid 2D forward");
        };
        let x_l = ws2.x_prop.clone();
        let u_l_neg: Vec<f64> = ws2.u_prop.iter().map(|&v| -v).collect();
        ws2.x_cur.copy_from_slice(&x_l);
        ws2.u_cur.copy_from_slice(&u_l_neg);
        let TrajectoryOutcome::Valid {
            log_jac: rev_jac_2d,
            ..
        } = integrate_isokinetic_trajectory(
            &mut target_2d,
            &metric_2d,
            0.7,
            5,
            false,
            &mut ws2,
            &mut evals,
        )
        .expect("2D backward")
        else {
            panic!("expected valid 2D backward");
        };
        assert!((ws2.x_prop[0] - 0.5).abs() < 1e-11);
        assert!((ws2.x_prop[1] + 0.9).abs() < 1e-11);
        assert!((ws2.u_prop[0] + u0_2d[0]).abs() < 1e-11);
        assert!((ws2.u_prop[1] + u0_2d[1]).abs() < 1e-11);
        assert!((fwd_jac_2d + rev_jac_2d).abs() < 1e-11);

        // 1D leapfrog HMC fallback reversibility.
        let mut target_1d = DiagGaussianEval {
            means: vec![1.2],
            stds: vec![0.75],
        };
        let scales_1d = vec![0.9];
        let metric_1d = LowRankDiagMetric::from_diag_scales(&scales_1d);
        let mut ws1 = MamsWorkspace::new(1);
        ws1.x_cur[0] = -0.4;
        ws1.u_cur[0] = 1.3;
        ws1.theta_cur[0] = scales_1d[0] * ws1.x_cur[0];
        let _ = target_1d
            .log_density_grad(&ws1.theta_cur, &mut ws1.grad_cur)
            .expect("init 1D");
        let TrajectoryOutcome::Valid {
            log_jac: fwd_kin_1d,
            ..
        } = integrate_leapfrog_1d(&mut target_1d, &metric_1d, 0.4, 6, &mut ws1, &mut evals)
            .expect("1D forward")
        else {
            panic!("expected valid 1D forward");
        };
        ws1.x_cur[0] = ws1.x_prop[0];
        ws1.u_cur[0] = -ws1.u_prop[0];
        ws1.grad_cur[0] = ws1.grad_prop[0];
        let TrajectoryOutcome::Valid {
            log_jac: rev_kin_1d,
            ..
        } = integrate_leapfrog_1d(&mut target_1d, &metric_1d, 0.4, 6, &mut ws1, &mut evals)
            .expect("1D backward")
        else {
            panic!("expected valid 1D backward");
        };
        assert!((ws1.x_prop[0] + 0.4).abs() < 1e-11);
        assert!((ws1.u_prop[0] + 1.3).abs() < 1e-11);
        assert!((fwd_kin_1d + rev_kin_1d).abs() < 1e-11);
    }

    #[test]
    fn test_mams_exact_detailed_balance_large_step_size() {
        let mut target = SkewedAnisotropicTarget::new_10d();
        let dim = target.dim();
        // Deliberately unwhitened scales = 1.0 and large fixed step size eps = 0.8
        // where unadjusted MCLMC suffers severe discretization bias, proving MH cancels 100% of it.
        let scales = vec![1.0_f64; dim];
        let initial = vec![0.0_f64; dim];
        let config = MamsConfig {
            n_warmup: 0,
            n_draws: 30_000,
            target_accept: 0.75,
            n_leapfrog_steps: 4,
            refresh_rate: 0.0,
            adapt_scales: false,
        };

        let out = run_mams_chain_fixed(&mut target, &initial, &scales, 0.8, &config, 42_001, 0)
            .expect("fixed-step MAMS chain must succeed");

        assert_eq!(out.draws.len(), config.n_draws * dim);
        assert_eq!(out.log_densities.len(), config.n_draws);
        assert_eq!(out.n_divergent, 0);
        // Confirm nontrivial MH rejection at eps = 0.8 (i.e. discretization error is substantial).
        assert!(
            out.accept_rate > 0.20 && out.accept_rate < 0.95,
            "expected nontrivial acceptance rate at large eps=0.8, got {}",
            out.accept_rate
        );

        // Discard brief initial transient (500 draws) since warmup was skipped.
        let burn = 500_usize;
        let kept = (config.n_draws - burn) as f64;
        for j in 0..dim {
            let mut sum = 0.0_f64;
            for i in burn..config.n_draws {
                sum += out.draws[i * dim + j];
            }
            let est_mean = sum / kept;

            let mut m2 = 0.0_f64;
            for i in burn..config.n_draws {
                let d = out.draws[i * dim + j] - est_mean;
                m2 += d * d;
            }
            let est_var = m2 / (kept - 1.0);

            let true_mean = target.exact_mean(j);
            let true_var = target.exact_variance(j);
            let true_sd = true_var.sqrt();

            let mean_z_err = (est_mean - true_mean).abs() / true_sd;
            let var_rel_err = (est_var - true_var).abs() / true_var;

            assert!(
                mean_z_err < 0.06,
                "dim {j}: mean z-error {mean_z_err:.4} >= 0.06 (est={est_mean:.4}, true={true_mean:.4})"
            );
            assert!(
                var_rel_err < 0.075,
                "dim {j}: variance rel error {var_rel_err:.4} >= 0.075 (est={est_var:.4}, true={true_var:.4})"
            );
        }
    }

    #[test]
    fn test_mams_warmup_anisotropic_scale_adaptation() {
        let dim = 20_usize;
        let means: Vec<f64> = (0..dim).map(|j| (j as f64 - 9.5) * 0.25).collect();
        // Scales spanning two full orders of magnitude: [0.1, 10.0] (10,000x variance ratio).
        let stds: Vec<f64> = (0..dim)
            .map(|j| {
                let frac = (j as f64) / ((dim - 1) as f64);
                10.0_f64.powf(-1.0 + 2.0 * frac)
            })
            .collect();

        let mut target = DiagGaussianEval {
            means: means.clone(),
            stds: stds.clone(),
        };
        let initial = vec![0.0_f64; dim];
        let config = MamsConfig {
            n_warmup: 600,
            n_draws: 4000,
            target_accept: 0.75,
            n_leapfrog_steps: 0,
            refresh_rate: 0.0,
            adapt_scales: true,
        };

        let out = run_mams_chain(&mut target, &initial, &config, 77_777, 1)
            .expect("adaptive MAMS chain must succeed");

        assert_eq!(out.n_divergent, 0);
        assert!(
            (4..=24).contains(&out.n_leapfrog) && out.n_leapfrog.is_multiple_of(2),
            "adapted n_leapfrog must be even in [4, 24], got {}",
            out.n_leapfrog
        );
        assert!(
            out.accept_rate > 0.55 && out.accept_rate < 0.99,
            "adapted accept_rate {} outside (0.55, 0.99)",
            out.accept_rate
        );

        // Verify adapted diagonal scales track true stds closely across 2 orders of magnitude.
        for (j, (&adapted_s, &true_sd)) in out.scales.iter().zip(stds.iter()).enumerate() {
            let ratio = adapted_s / true_sd;
            assert!(
                ratio > 0.6 && ratio < 1.65,
                "dim {j}: adapted scale {adapted_s} far from true std {true_sd} (ratio={ratio:.3})"
            );
        }

        // Verify accurate posterior means and variances.
        let n_f = config.n_draws as f64;
        for j in 0..dim {
            let est_mean: f64 = (0..config.n_draws)
                .map(|i| out.draws[i * dim + j])
                .sum::<f64>()
                / n_f;
            let est_var: f64 = (0..config.n_draws)
                .map(|i| {
                    let d = out.draws[i * dim + j] - est_mean;
                    d * d
                })
                .sum::<f64>()
                / (n_f - 1.0);
            let mean_z = (est_mean - means[j]).abs() / stds[j];
            let var_ratio = est_var / (stds[j] * stds[j]);
            assert!(mean_z < 0.12, "dim {j}: mean z-error {mean_z:.4}");
            assert!(
                var_ratio > 0.75 && var_ratio < 1.3,
                "dim {j}: variance ratio {var_ratio:.4}"
            );
        }
    }

    #[test]
    fn test_mams_outside_support_clean_rejection() {
        let mut target = TruncatedBoxGaussian { dim: 4, bound: 1.5 };
        let initial = vec![0.0_f64; 4];
        let config = MamsConfig {
            n_warmup: 300,
            n_draws: 4000,
            target_accept: 0.70,
            n_leapfrog_steps: 4,
            refresh_rate: 0.0,
            adapt_scales: true,
        };

        let out = run_mams_chain(&mut target, &initial, &config, 9001, 0)
            .expect("truncated target must run cleanly");

        assert_eq!(
            out.n_divergent, 0,
            "OutsideSupport rejections must not increment n_divergent"
        );
        assert!(out.draws.iter().all(|&x| x.is_finite() && x.abs() <= 1.5));
        assert!(out.accept_rate > 0.25);

        // Mean of symmetric truncated N(0, 1) on [-1.5, 1.5] is 0.0.
        for j in 0..4 {
            let mean: f64 = (0..config.n_draws)
                .map(|i| out.draws[i * 4 + j])
                .sum::<f64>()
                / (config.n_draws as f64);
            assert!(mean.abs() < 0.1, "dim {j}: truncated mean {mean:.4}");
        }
    }

    #[test]
    fn test_mams_1d_fallback_exact_target() {
        let mut target = DiagGaussianEval {
            means: vec![2.5],
            stds: vec![1.4],
        };
        let config = MamsConfig {
            n_warmup: 400,
            n_draws: 4000,
            target_accept: 0.75,
            n_leapfrog_steps: 4,
            refresh_rate: 0.0,
            adapt_scales: true,
        };

        let out = run_mams_chain(&mut target, &[0.0], &config, 12_345, 0)
            .expect("1D fallback must succeed");

        assert_eq!(out.n_divergent, 0);
        let n_f = config.n_draws as f64;
        let mean: f64 = out.draws.iter().sum::<f64>() / n_f;
        let var: f64 = out
            .draws
            .iter()
            .map(|&x| (x - mean) * (x - mean))
            .sum::<f64>()
            / (n_f - 1.0);
        assert!((mean - 2.5).abs() / 1.4 < 0.08, "1D mean {mean:.4} vs 2.5");
        assert!((var - 1.96).abs() / 1.96 < 0.10, "1D var {var:.4} vs 1.96");
    }

    #[test]
    fn test_mams_determinism_and_chain_independence() {
        let config = MamsConfig {
            n_warmup: 100,
            n_draws: 150,
            ..MamsConfig::default()
        };
        let init = vec![0.1, -0.2, 0.3, -0.4];
        let mut t1 = DiagGaussianEval {
            means: vec![0.0; 4],
            stds: vec![0.5, 1.0, 2.0, 4.0],
        };
        let mut t2 = DiagGaussianEval {
            means: vec![0.0; 4],
            stds: vec![0.5, 1.0, 2.0, 4.0],
        };
        let mut t3 = DiagGaussianEval {
            means: vec![0.0; 4],
            stds: vec![0.5, 1.0, 2.0, 4.0],
        };

        let a = run_mams_chain(&mut t1, &init, &config, 999_111, 2).expect("chain a");
        let b = run_mams_chain(&mut t2, &init, &config, 999_111, 2).expect("chain b");
        let c = run_mams_chain(&mut t3, &init, &config, 999_111, 3).expect("chain c");

        assert_eq!(a.draws, b.draws);
        assert_eq!(a.log_densities, b.log_densities);
        assert_eq!(a.step_size, b.step_size);
        assert_eq!(a.scales, b.scales);
        assert_eq!(a.eval_count, b.eval_count);
        assert_ne!(a.draws, c.draws);
    }

    #[test]
    fn test_mams_config_auto_tuning_and_validation() {
        fn assert_serde<T: Serialize + for<'de> Deserialize<'de>>() {}

        let cfg = MamsConfig::default();
        assert_eq!(cfg.effective_n_leapfrog(1), 4);
        assert_eq!(cfg.effective_n_leapfrog(10), 4);
        assert_eq!(cfg.effective_n_leapfrog(100), 5);
        assert_eq!(cfg.effective_n_leapfrog(1000), 8);
        assert_eq!(cfg.effective_n_leapfrog(100_000), 24);
        assert!((cfg.effective_refresh_rate(16) - 0.25).abs() < 1e-15);

        // Compile-time Serialize + Deserialize check (no extra dev-dep needed).
        assert_serde::<MamsConfig>();
        assert_serde::<MamsChainOutput>();

        // Validation errors.
        let mut t = DiagGaussianEval {
            means: vec![0.0; 3],
            stds: vec![1.0; 3],
        };
        assert!(matches!(
            run_mams_chain(&mut t, &[0.0, 0.0], &cfg, 1, 0),
            Err(OracleError::DimensionMismatch {
                expected: 3,
                actual: 2
            })
        ));
        let bad_cfg = MamsConfig {
            target_accept: 1.0,
            ..MamsConfig::default()
        };
        assert!(matches!(
            run_mams_chain(&mut t, &[0.0, 0.0, 0.0], &bad_cfg, 1, 0),
            Err(OracleError::DomainError { .. })
        ));
    }

    /// Equicorrelated `d`-dimensional Gaussian `N(0, (1 - rho) I + rho 1 1^T)` with exact
    /// `O(d)` log-density and gradient.
    struct EquicorrelatedGaussianEval {
        dim: usize,
        rho: f64,
    }

    impl DensityEvaluator for EquicorrelatedGaussianEval {
        fn dim(&self) -> usize {
            self.dim
        }

        fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
            let d_f = self.dim as f64;
            let a = 1.0 / (1.0 - self.rho);
            let b = self.rho / ((1.0 - self.rho) * (1.0 + (d_f - 1.0) * self.rho));
            let sum: f64 = theta.iter().sum();
            let sum_sq: f64 = theta.iter().map(|&x| x * x).sum();
            Ok(EvalOutcome::Finite(-0.5 * (a * sum_sq - b * sum * sum)))
        }
    }

    impl GradEvaluator for EquicorrelatedGaussianEval {
        fn log_density_grad(
            &mut self,
            theta: &[f64],
            grad_out: &mut [f64],
        ) -> Result<EvalOutcome<f64>, OracleError> {
            let d_f = self.dim as f64;
            let a = 1.0 / (1.0 - self.rho);
            let b = self.rho / ((1.0 - self.rho) * (1.0 + (d_f - 1.0) * self.rho));
            let sum: f64 = theta.iter().sum();
            let mut sum_sq = 0.0;
            for (g, &x) in grad_out.iter_mut().zip(theta.iter()) {
                sum_sq += x * x;
                *g = -(a * x - b * sum);
            }
            Ok(EvalOutcome::Finite(-0.5 * (a * sum_sq - b * sum * sum)))
        }
    }

    /// Standard `d`-dimensional multivariate Cauchy (`nu = 1`, infinite variance).
    struct MultivariateCauchyEval {
        dim: usize,
    }

    impl DensityEvaluator for MultivariateCauchyEval {
        fn dim(&self) -> usize {
            self.dim
        }

        fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
            let r2: f64 = theta.iter().map(|&x| x * x).sum();
            Ok(EvalOutcome::Finite(
                -0.5 * ((self.dim + 1) as f64) * r2.ln_1p(),
            ))
        }
    }

    impl GradEvaluator for MultivariateCauchyEval {
        fn log_density_grad(
            &mut self,
            theta: &[f64],
            grad_out: &mut [f64],
        ) -> Result<EvalOutcome<f64>, OracleError> {
            let r2: f64 = theta.iter().map(|&x| x * x).sum();
            let coeff = ((self.dim + 1) as f64) / (1.0 + r2);
            for (g, &x) in grad_out.iter_mut().zip(theta.iter()) {
                *g = -coeff * x;
            }
            Ok(EvalOutcome::Finite(
                -0.5 * ((self.dim + 1) as f64) * r2.ln_1p(),
            ))
        }
    }

    /// Smooth `d`-dimensional Sinh-Arcsinh skewed target:
    /// `z_j = sinh(delta * asinh((theta_j - mu_j) / s_j) - skew)`, `z_j ~ N(0, 1)`.
    struct SinhArcsinhEval {
        scales: Vec<f64>,
        skew: f64,
        tail: f64,
    }

    impl SinhArcsinhEval {
        fn coord_lp_grad(&self, j: usize, x: f64) -> (f64, f64) {
            let s = self.scales[j];
            let y = x / s;
            let inv_r = 1.0 / (1.0 + y * y).sqrt();
            let arg = self.tail * y.asinh() - self.skew;
            let sh = arg.sinh();
            let ch = arg.cosh();
            // log p(y) = -0.5 * sh^2 + log(ch) + log(tail) - 0.5 * log(1 + y^2) - log(s)
            let lp = -0.5 * sh * sh + ch.ln() - 0.5 * (y * y).ln_1p();
            // d(arg)/dy = tail / sqrt(1 + y^2)
            // d(lp)/dy = (-sh * ch + sh / ch) * d(arg)/dy - y / (1 + y^2)
            let darg_dy = self.tail * inv_r;
            let dlp_dy = (-sh * ch + sh / ch) * darg_dy - y / (1.0 + y * y);
            (lp, dlp_dy / s)
        }
    }

    impl DensityEvaluator for SinhArcsinhEval {
        fn dim(&self) -> usize {
            self.scales.len()
        }

        fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
            let lp: f64 = theta
                .iter()
                .enumerate()
                .map(|(j, &x)| self.coord_lp_grad(j, x).0)
                .sum();
            Ok(EvalOutcome::Finite(lp))
        }
    }

    impl GradEvaluator for SinhArcsinhEval {
        fn log_density_grad(
            &mut self,
            theta: &[f64],
            grad_out: &mut [f64],
        ) -> Result<EvalOutcome<f64>, OracleError> {
            let mut lp = 0.0_f64;
            for (j, (&x, g)) in theta.iter().zip(grad_out.iter_mut()).enumerate() {
                let (lp_j, g_j) = self.coord_lp_grad(j, x);
                lp += lp_j;
                *g = g_j;
            }
            Ok(EvalOutcome::Finite(lp))
        }
    }

    #[test]
    fn test_low_rank_mams_reversibility_and_detailed_balance_20d_correlated_gaussian() {
        let dim = 20_usize;
        let rho = 0.90_f64;
        let mut target = EquicorrelatedGaussianEval { dim, rho };

        // Construct a genuinely non-diagonal LowRankDiagMetric matching the correlated 20D target
        // (plus a second orthogonal basis direction with heterogeneous diagonal D).
        let mut rng = Substream::new(2026_0801, PhaseDomain::Pilot, 0, 0);
        let u1 = vec![1.0 / (dim as f64).sqrt(); dim];
        let u2: Vec<f64> = (0..dim)
            .map(|j| if j % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let diag: Vec<f64> = (0..dim).map(|j| 0.1 * (1.0 + 0.05 * (j as f64))).collect();
        let metric = LowRankDiagMetric::from_parts(&diag, vec![u1, u2], &[15.0, -0.4]);
        assert!(!metric.is_diagonal());
        assert_eq!(metric.rank(), 2);

        // 1. Exact time reversibility & Jacobian reciprocity (< 1e-11) under non-diagonal LowRankDiagMetric.
        let mut ws = MamsWorkspace::new(dim);
        let mut x0 = vec![0.0; dim];
        let mut u0 = vec![0.0; dim];
        for xj in &mut x0 {
            *xj = rng.normal_f64();
        }
        draw_unit_sphere(&mut u0, &mut rng);
        ws.x_cur.copy_from_slice(&x0);
        ws.u_cur.copy_from_slice(&u0);
        let mut evals = 0_u64;

        let TrajectoryOutcome::Valid {
            log_jac: fwd_jac, ..
        } = integrate_isokinetic_trajectory(
            &mut target,
            &metric,
            0.65,
            6,
            false,
            &mut ws,
            &mut evals,
        )
        .expect("low-rank forward must succeed")
        else {
            panic!("expected Valid forward trajectory");
        };

        let x_l = ws.x_prop.clone();
        let u_l_neg: Vec<f64> = ws.u_prop.iter().map(|&v| -v).collect();
        ws.x_cur.copy_from_slice(&x_l);
        ws.u_cur.copy_from_slice(&u_l_neg);

        let TrajectoryOutcome::Valid {
            log_jac: rev_jac, ..
        } = integrate_isokinetic_trajectory(
            &mut target,
            &metric,
            0.65,
            6,
            false,
            &mut ws,
            &mut evals,
        )
        .expect("low-rank backward must succeed")
        else {
            panic!("expected Valid backward trajectory");
        };

        let pos_err = ws
            .x_prop
            .iter()
            .zip(&x0)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let vel_err = ws
            .u_prop
            .iter()
            .zip(&u0)
            .map(|(&a, &b)| (a + b).abs())
            .fold(0.0_f64, f64::max);
        let jac_err = (fwd_jac + rev_jac).abs();
        assert!(
            pos_err < 1e-11,
            "LowRank-MAMS pos reversibility err {pos_err:e}"
        );
        assert!(
            vel_err < 1e-11,
            "LowRank-MAMS vel reversibility err {vel_err:e}"
        );
        assert!(jac_err < 1e-11, "LowRank-MAMS Jacobian err {jac_err:e}");
    }

    #[test]
    fn test_low_rank_mams_detailed_balance_and_warmup_20d_correlated_gaussian() {
        let dim = 20_usize;
        let rho = 0.90_f64;
        let mut target = EquicorrelatedGaussianEval { dim, rho };
        let u1 = vec![1.0 / (dim as f64).sqrt(); dim];
        let u2: Vec<f64> = (0..dim)
            .map(|j| if j % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let diag: Vec<f64> = (0..dim).map(|j| 0.1 * (1.0 + 0.05 * (j as f64))).collect();
        let metric = LowRankDiagMetric::from_parts(&diag, vec![u1, u2], &[15.0, -0.4]);

        // 1. Exact detailed balance via `run_mams_chain_with_metric` at large step size eps = 1.8
        //    (large enough to force nontrivial MH rejections even with MN2's ~6x lower energy error)
        //    on the 20D rho = 0.90 equicorrelated Gaussian (true Var(theta_j) = 1.0,
        //    true Cov(theta_0, theta_1) = 0.90, true shared mode Var = 1 + 19*0.9 = 18.1).
        let cfg = MamsConfig {
            n_warmup: 0,
            n_draws: 12_000,
            target_accept: 0.75,
            n_leapfrog_steps: 6,
            refresh_rate: 0.0,
            adapt_scales: false,
        };
        let init = vec![0.0; dim];
        let out = run_mams_chain_with_metric(&mut target, &init, &metric, 1.8, &cfg, 2026_0802, 0)
            .expect("LowRank-MAMS chain must succeed");
        assert_eq!(out.n_divergent, 0);
        assert!(
            out.accept_rate > 0.25 && out.accept_rate < 0.98,
            "expected nontrivial MH acceptance, got {}",
            out.accept_rate
        );

        let burn = 500_usize;
        let kept = (cfg.n_draws - burn) as f64;
        let inv_sqrt_d = 1.0 / (dim as f64).sqrt();
        let mut mode_sum = 0.0_f64;
        let mut mode_sq = 0.0_f64;
        let mut sum0 = 0.0_f64;
        let mut sum1 = 0.0_f64;
        for i in burn..cfg.n_draws {
            let row = &out.draws[i * dim..(i + 1) * dim];
            let m = row.iter().sum::<f64>() * inv_sqrt_d;
            mode_sum += m;
            mode_sq += m * m;
            sum0 += row[0];
            sum1 += row[1];
        }
        let mode_mean = mode_sum / kept;
        let mode_var = (mode_sq - kept * mode_mean * mode_mean) / (kept - 1.0);
        let true_mode_var = 1.0 + ((dim - 1) as f64) * rho; // 18.1
        assert!(
            mode_mean.abs() < 0.45,
            "shared mode mean {mode_mean} far from 0"
        );
        assert!(
            (mode_var - true_mode_var).abs() / true_mode_var < 0.12,
            "shared mode var {mode_var} far from {true_mode_var}"
        );

        let mean0 = sum0 / kept;
        let mean1 = sum1 / kept;
        let mut cov01 = 0.0_f64;
        let mut var0 = 0.0_f64;
        for i in burn..cfg.n_draws {
            let d0 = out.draws[i * dim] - mean0;
            let d1 = out.draws[i * dim + 1] - mean1;
            var0 += d0 * d0;
            cov01 += d0 * d1;
        }
        var0 /= kept - 1.0;
        cov01 /= kept - 1.0;
        assert!((var0 - 1.0).abs() < 0.12, "var0 = {var0} vs 1.0");
        assert!((cov01 - rho).abs() < 0.12, "cov01 = {cov01} vs {rho}");

        // 3. Adaptive LowRank-MAMS warmup discovers the rank-1 spike automatically.
        let adapt_cfg = MamsConfig {
            n_warmup: 400,
            n_draws: 500,
            ..MamsConfig::default()
        };
        let warmup = run_mams_warmup(&mut target, &init, &adapt_cfg, 2026_0803, 0)
            .expect("adaptive LowRank-MAMS warmup must succeed");
        assert!(
            warmup.metric.rank() >= 1,
            "MAMS warmup should discover low-rank spike on rho=0.90 20D Gaussian, got rank {}",
            warmup.metric.rank()
        );
        assert!(
            warmup.is_smooth_for_mams(),
            "20D correlated Gaussian must be certified smooth: div={}, spread={}, acc={}",
            warmup.div_rate,
            warmup.grad_log_spread,
            warmup.accept_rate
        );
    }

    #[test]
    fn test_mams_mad_huber_warmup_robustness_10d_cauchy() {
        let dim = 10_usize;
        let mut target = MultivariateCauchyEval { dim };
        let init = vec![0.0_f64; dim];
        let cfg = MamsConfig {
            n_warmup: 400,
            n_draws: 0,
            target_accept: 0.75,
            n_leapfrog_steps: 4,
            refresh_rate: 0.0,
            adapt_scales: true,
        };

        let warmup = run_mams_warmup(&mut target, &init, &cfg, 2026_0804, 0)
            .expect("MAMS warmup on 10D multivariate Cauchy must succeed");

        let inv_mass = warmup.metric.inv_mass_diag();
        let min_im = inv_mass.iter().copied().fold(f64::INFINITY, f64::min);
        let max_im = inv_mass.iter().copied().fold(0.0_f64, f64::max);
        assert!(
            inv_mass
                .iter()
                .all(|&v| v.is_finite() && v > 0.05 && v < 250.0),
            "10D Cauchy MAMS inv_mass must remain finite, bounded, and not clamped to 1e3: {inv_mass:?}"
        );
        assert!(
            max_im / min_im < 25.0,
            "10D Cauchy MAMS inv_mass poorly conditioned (ratio={}): {inv_mass:?}",
            max_im / min_im
        );
        assert!(warmup.step_size.is_finite() && warmup.step_size > 0.0);
        assert!(warmup.lp.is_finite());
        assert!(warmup.grad.iter().all(|g| g.is_finite()));
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_mams_warmup_is_smooth_and_handoff_to_pretrained_nuts_50d() {
        let dim = 50_usize;
        let scales: Vec<f64> = (0..dim)
            .map(|j| 0.5 + 2.5 * (j as f64) / ((dim - 1) as f64))
            .collect();
        let init = vec![0.0_f64; dim];
        let mams_cfg = MamsConfig {
            n_warmup: 400,
            n_draws: 300,
            target_accept: 0.75,
            n_leapfrog_steps: 0,
            refresh_rate: 0.0,
            adapt_scales: true,
        };

        // Case A: 50D anisotropic Gaussian.
        let mut gauss = DiagGaussianEval {
            means: vec![0.0; dim],
            stds: scales.clone(),
        };
        let gauss_warmup = run_mams_warmup(&mut gauss, &init, &mams_cfg, 2026_0805, 0)
            .expect("50D Gaussian warmup must succeed");
        assert!(
            gauss_warmup.is_smooth_for_mams(),
            "50D Gaussian must certify is_smooth_for_mams(): div={}, spread={}, acc={}",
            gauss_warmup.div_rate,
            gauss_warmup.grad_log_spread,
            gauss_warmup.accept_rate
        );
        assert!(gauss_warmup.eval_count > 0);
        assert_eq!(gauss_warmup.theta.len(), dim);
        assert_eq!(gauss_warmup.grad.len(), dim);

        // Zero-waste handoff to `run_nuts_chain_with_pretrained_metric`.
        let nuts_cfg = crate::nuts::NutsConfig {
            enable_walnuts_microstep: true,
            ..crate::nuts::NutsConfig::default()
        };
        let mut retune_seen = 0_usize;
        let mut prod_seen = 0_usize;
        let nuts_out = crate::nuts::run_nuts_chain_with_pretrained_metric(
            &mut gauss,
            &gauss_warmup.theta,
            gauss_warmup.metric.clone(),
            gauss_warmup.step_size,
            30,
            200,
            &nuts_cfg,
            2026_0806,
            0,
            |is_draw, _div| {
                if is_draw {
                    prod_seen += 1;
                } else {
                    retune_seen += 1;
                }
            },
        )
        .expect("pretrained NUTS handoff on 50D Gaussian must succeed");
        assert_eq!(retune_seen, 30);
        assert_eq!(prod_seen, 200);
        assert_eq!(nuts_out.n_divergent, 0);
        assert_eq!(nuts_out.draws.len(), 200 * dim);

        // Zero-waste handoff to `run_mams_chain_with_metric` using warmup-frozen (L, nu).
        assert!(
            (4..=24).contains(&gauss_warmup.n_leapfrog)
                && gauss_warmup.n_leapfrog.is_multiple_of(2),
            "expected warmup-frozen even n_leapfrog in [4, 24], got {}",
            gauss_warmup.n_leapfrog
        );
        assert!(
            (1e-3..=1.0).contains(&gauss_warmup.refresh_rate),
            "expected warmup-frozen refresh_rate in [1e-3, 1.0], got {}",
            gauss_warmup.refresh_rate
        );
        let prod_cfg = gauss_warmup.production_config(&mams_cfg);
        let mams_out = run_mams_chain_with_metric(
            &mut gauss,
            &gauss_warmup.theta,
            &gauss_warmup.metric,
            gauss_warmup.step_size,
            &prod_cfg,
            2026_0807,
            0,
        )
        .expect("MAMS handoff on 50D Gaussian must succeed");
        assert_eq!(mams_out.n_divergent, 0);
        assert_eq!(mams_out.n_leapfrog, gauss_warmup.n_leapfrog);
        assert!(
            mams_out.accept_rate >= 0.50 && mams_out.accept_rate < 0.99,
            "unexpected MAMS handoff accept_rate {}",
            mams_out.accept_rate
        );

        // Case B: 50D smooth Sinh-Arcsinh skewed target.
        let mut sas = SinhArcsinhEval {
            scales,
            skew: 0.45,
            tail: 1.05,
        };
        let sas_warmup = run_mams_warmup(&mut sas, &init, &mams_cfg, 2026_0808, 0)
            .expect("50D Sinh-Arcsinh warmup must succeed");
        assert!(
            sas_warmup.is_smooth_for_mams(),
            "50D Sinh-Arcsinh must certify is_smooth_for_mams(): div={}, spread={}, acc={}",
            sas_warmup.div_rate,
            sas_warmup.grad_log_spread,
            sas_warmup.accept_rate
        );

        let sas_nuts = crate::nuts::run_nuts_chain_with_pretrained_metric(
            &mut sas,
            &sas_warmup.theta,
            sas_warmup.metric,
            sas_warmup.step_size,
            30,
            150,
            &nuts_cfg,
            2026_0809,
            0,
            |_, _| {},
        )
        .expect("pretrained NUTS handoff on 50D Sinh-Arcsinh must succeed");
        assert_eq!(sas_nuts.n_divergent, 0);
        assert_eq!(sas_nuts.draws.len(), 150 * dim);
    }

    /// Reference `DKD` (`Drift(eps/2) - Kick(eps) - Drift(eps/2)`) isokinetic trajectory used
    /// strictly inside tests to benchmark `MN2`'s leading `O(eps^3)` energy-error reduction at
    /// matched gradient-evaluation count.
    fn reference_dkd_trajectory<E: GradEvaluator>(
        eval: &mut E,
        metric: &LowRankDiagMetric,
        eps: f64,
        n_steps: usize,
        ws: &mut MamsWorkspace,
        eval_count: &mut u64,
    ) -> Result<(f64, f64), OracleError> {
        let dim = metric.dim();
        ws.x_prop.copy_from_slice(&ws.x_cur);
        ws.u_prop.copy_from_slice(&ws.u_cur);

        let half_eps = 0.5 * eps;
        for j in 0..dim {
            ws.x_prop[j] += half_eps * ws.u_prop[j];
        }

        let mut log_jac = 0.0_f64;
        for step in 0..n_steps {
            match eval_and_kick(eval, metric, eps, ws, eval_count)? {
                KickStep::Valid(lj) => log_jac += lj,
                other => panic!(
                    "unexpected DKD kick outcome: {:?}",
                    matches!(other, KickStep::Valid(_))
                ),
            }
            let drift = if step + 1 < n_steps { eps } else { half_eps };
            for j in 0..dim {
                ws.x_prop[j] += drift * ws.u_prop[j];
            }
        }

        metric.apply_whiten_forward(&ws.x_prop, &mut ws.theta_prop);
        *eval_count += 1;
        let EvalOutcome::Finite(lp_prop) = eval.log_density(&ws.theta_prop)? else {
            panic!("expected finite DKD endpoint density");
        };
        Ok((lp_prop, log_jac))
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_mn2_cuts_energy_error_vs_dkd_and_reverses_exactly() {
        let dim = 50_usize;
        let scales: Vec<f64> = (0..dim)
            .map(|j| 0.4 + 2.2 * (j as f64) / ((dim - 1) as f64))
            .collect();
        let metric = LowRankDiagMetric::from_diag_scales(&scales);
        let mut target = SinhArcsinhEval {
            scales,
            skew: 0.45,
            tail: 1.05,
        };

        let mut rng = Substream::new(2026_0901, PhaseDomain::Pilot, 0, 0);
        let eps = 0.35_f64;
        let n_grad_steps = 8_usize; // 4 MN2 macro-steps == 8 DKD steps (matched grad cost).
        let n_trials = 64_usize;

        let mut ws = MamsWorkspace::new(dim);
        let mut x0 = vec![0.0_f64; dim];
        let mut u0 = vec![0.0_f64; dim];
        let mut sum_de_mn2 = 0.0_f64;
        let mut sum_de_dkd = 0.0_f64;

        for _ in 0..n_trials {
            rng.fill_normal_f64(&mut x0);
            draw_unit_sphere(&mut u0, &mut rng);

            metric.apply_whiten_forward(&x0, &mut ws.theta_cur);
            let EvalOutcome::Finite(lp0) = target
                .log_density(&ws.theta_cur)
                .expect("start density must be finite")
            else {
                panic!("expected finite start density");
            };

            // 1. Forward MN2 trajectory.
            ws.x_cur.copy_from_slice(&x0);
            ws.u_cur.copy_from_slice(&u0);
            let mut mn2_evals = 0_u64;
            let TrajectoryOutcome::Valid {
                lp_prop: lp_mn2,
                log_jac: jac_mn2,
                ..
            } = integrate_isokinetic_trajectory(
                &mut target,
                &metric,
                eps,
                n_grad_steps,
                false,
                &mut ws,
                &mut mn2_evals,
            )
            .expect("MN2 forward must succeed")
            else {
                panic!("expected Valid MN2 forward trajectory");
            };
            assert_eq!(mn2_evals, (n_grad_steps + 1) as u64);

            let de_mn2 = ((lp_mn2 - lp0) + jac_mn2).abs();
            sum_de_mn2 += de_mn2;

            // 2. Exact time-reversibility & Jacobian reciprocity (< 1e-11) for MN2.
            let x_end = ws.x_prop.clone();
            let u_end_neg: Vec<f64> = ws.u_prop.iter().map(|&v| -v).collect();
            ws.x_cur.copy_from_slice(&x_end);
            ws.u_cur.copy_from_slice(&u_end_neg);
            let mut rev_evals = 0_u64;
            let TrajectoryOutcome::Valid {
                log_jac: jac_rev, ..
            } = integrate_isokinetic_trajectory(
                &mut target,
                &metric,
                eps,
                n_grad_steps,
                false,
                &mut ws,
                &mut rev_evals,
            )
            .expect("MN2 backward must succeed")
            else {
                panic!("expected Valid MN2 backward trajectory");
            };

            let pos_err = ws
                .x_prop
                .iter()
                .zip(&x0)
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let vel_err = ws
                .u_prop
                .iter()
                .zip(&u0)
                .map(|(&a, &b)| (a + b).abs())
                .fold(0.0_f64, f64::max);
            let jac_err = (jac_mn2 + jac_rev).abs();
            assert!(pos_err < 1e-11, "MN2 pos reversibility error {pos_err:e}");
            assert!(vel_err < 1e-11, "MN2 vel reversibility error {vel_err:e}");
            assert!(
                jac_err < 1e-11,
                "MN2 Jacobian reciprocity error {jac_err:e}"
            );

            // 3. Reference DKD trajectory from identical (x0, u0) at identical grad cost.
            ws.x_cur.copy_from_slice(&x0);
            ws.u_cur.copy_from_slice(&u0);
            let mut dkd_evals = 0_u64;
            let (lp_dkd, jac_dkd) = reference_dkd_trajectory(
                &mut target,
                &metric,
                eps,
                n_grad_steps,
                &mut ws,
                &mut dkd_evals,
            )
            .expect("DKD reference must succeed");
            assert_eq!(dkd_evals, mn2_evals);

            let de_dkd = ((lp_dkd - lp0) + jac_dkd).abs();
            sum_de_dkd += de_dkd;
        }

        let mean_de_mn2 = sum_de_mn2 / (n_trials as f64);
        let mean_de_dkd = sum_de_dkd / (n_trials as f64);
        assert!(
            mean_de_mn2 < 0.35 * mean_de_dkd,
            "MN2 must cut |Delta E| sharply vs DKD on 50D skewed target: mean_mn2={mean_de_mn2:.6}, mean_dkd={mean_de_dkd:.6}, ratio={:.3}",
            mean_de_mn2 / mean_de_dkd
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_mams_l_jittering_kills_harmonic_resonance() {
        // Isotropic 4D harmonic target N(0, I_4): circular microcanonical orbits in the typical
        // set have period T_osc = 2 * pi * sqrt(d - 1) = 2 * pi * sqrt(3) ~= 10.8828.
        // At fixed L = 12 and resonant eps = T_osc / 12 ~= 0.9069 with low refresh rate,
        // non-jittered trajectories land near x_0 on every step (harmonic resonance), whereas
        // state-independent per-transition L-jittering destroys the resonance while remaining
        // strictly pi-invariant.
        let dim = 4_usize;
        let resonant_period = 2.0 * std::f64::consts::PI * ((dim - 1) as f64).sqrt();
        let nominal_l = 12_usize;
        let eps = resonant_period / (nominal_l as f64);
        let refresh_rate = 0.03_f64;
        let n_draws = 4_000_usize;
        let burn = 400_usize;

        let scales = vec![1.0_f64; dim];
        let metric = LowRankDiagMetric::from_diag_scales(&scales);

        let run_mode = |jitter_steps: bool, seed: u64| -> (Vec<f64>, u64) {
            let mut target = DiagGaussianEval {
                means: vec![0.0; dim],
                stds: scales.clone(),
            };
            let mut ws = MamsWorkspace::new(dim);
            let mut eval_count = 0_u64;
            let pilot_key = Philox4x32::derive_phase_key(seed, PhaseDomain::Pilot);
            let prod_key = Philox4x32::derive_phase_key(seed, PhaseDomain::Production);
            let mut init_rng = Substream::from_phase_key(pilot_key, 0, 0);
            let init = vec![1.0, -0.5, 0.5, -1.0];
            let mut lp_cur =
                initialize_state(&mut target, &init, &mut init_rng, &mut ws, &mut eval_count)
                    .expect("init must succeed");
            sync_whitened_position(&mut ws.x_cur, &ws.theta_cur, &metric);
            draw_unit_sphere(&mut ws.u_cur, &mut init_rng);

            let mut draws = vec![0.0_f64; n_draws * dim];
            let mut n_div = 0_u64;
            for i in 0..n_draws {
                let mut step_rng = Substream::from_phase_key(prod_key, 0, i as u64);
                let (_ap, _acc, div) = mams_transition(
                    &mut target,
                    &mut lp_cur,
                    &metric,
                    eps,
                    nominal_l,
                    refresh_rate,
                    false,
                    jitter_steps,
                    &mut step_rng,
                    &mut ws,
                    &mut eval_count,
                )
                .expect("transition must succeed");
                if div {
                    n_div += 1;
                }
                draws[i * dim..(i + 1) * dim].copy_from_slice(&ws.theta_cur);
            }
            (draws, n_div)
        };

        let (draws_fixed, div_fixed) = run_mode(false, 2026_0902);
        let (draws_jitter, div_jitter) = run_mode(true, 2026_0902);
        assert_eq!(div_fixed, 0);
        assert_eq!(div_jitter, 0);

        let min_bulk_ess = |draws: &[f64]| -> f64 {
            let mut min_ess = f64::INFINITY;
            for j in 0..dim {
                let col: Vec<f64> = (burn..n_draws).map(|i| draws[i * dim + j]).collect();
                let ess = bulk_tail_ess(&[col.as_slice()]).ess_bulk;
                min_ess = min_ess.min(ess);
            }
            min_ess
        };

        let ess_fixed = min_bulk_ess(&draws_fixed);
        let ess_jitter = min_bulk_ess(&draws_jitter);
        assert!(
            ess_jitter > 500.0 && ess_jitter > 2.0 * ess_fixed,
            "L-jittering must break harmonic resonance: ess_jitter={ess_jitter:.1}, ess_fixed={ess_fixed:.1}"
        );

        // Verify exact detailed balance via public `run_mams_chain_fixed` on an anisotropic
        // harmonic target with L-jittering enabled in production.
        let aniso_stds = vec![0.4, 1.0, 2.5, 5.0];
        let mut aniso_target = DiagGaussianEval {
            means: vec![0.2, -0.5, 1.0, -1.5],
            stds: aniso_stds.clone(),
        };
        let cfg = MamsConfig {
            n_warmup: 0,
            n_draws: 12_000,
            target_accept: 0.75,
            n_leapfrog_steps: nominal_l,
            refresh_rate,
            adapt_scales: false,
        };
        let out = run_mams_chain_fixed(
            &mut aniso_target,
            &[0.0; 4],
            &aniso_stds,
            eps,
            &cfg,
            2026_0903,
            0,
        )
        .expect("jittered production MAMS chain must succeed");
        assert_eq!(out.n_divergent, 0);

        let kept = (cfg.n_draws - burn) as f64;
        for (j, &true_sd) in aniso_stds.iter().enumerate() {
            let col: Vec<f64> = (burn..cfg.n_draws)
                .map(|i| out.draws[i * dim + j])
                .collect();
            let mean: f64 = col.iter().sum::<f64>() / kept;
            let var: f64 = col.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / (kept - 1.0);
            let true_mean = aniso_target.means[j];
            let true_var = true_sd * true_sd;
            let mean_z = (mean - true_mean).abs() / true_sd;
            let var_rel = (var - true_var).abs() / true_var;
            let ess = bulk_tail_ess(&[col.as_slice()]).ess_bulk;

            assert!(mean_z < 0.06, "dim {j}: mean z-err {mean_z:.4}");
            assert!(var_rel < 0.08, "dim {j}: var rel err {var_rel:.4}");
            assert!(
                ess > 1000.0,
                "dim {j}: expected high ESS with L-jittering, got {ess:.1}"
            );
        }
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn test_high_dim_tiled_reversibility_301d() {
        // Prime dim = 301 > LR_TILE (256) verifies exact MN2 reversibility & Jacobian reciprocity
        // across multi-tile fused drift/whiten/kick kernels and non-multiple-of-4/8 tails.
        let dim = 301_usize;
        let mut rng = Substream::new(2026_0910, PhaseDomain::Pilot, 0, 0);
        let means: Vec<f64> = (0..dim).map(|j| ((j % 7) as f64 - 3.0) * 0.2).collect();
        let stds: Vec<f64> = (0..dim).map(|j| 0.4 + ((j % 13) as f64) * 0.15).collect();
        let mut target = DiagGaussianEval {
            means,
            stds: stds.clone(),
        };
        let diag_metric = LowRankDiagMetric::from_diag_scales(&stds);
        let raw_basis: Vec<Vec<f64>> = (0..6)
            .map(|_| (0..dim).map(|_| rng.normal_f64()).collect())
            .collect();
        let diag_var: Vec<f64> = stds.iter().map(|&s| s * s).collect();
        let lr_metric = LowRankDiagMetric::from_parts(
            &diag_var,
            raw_basis,
            &[6.0, -0.6, 3.5, -0.45, 2.0, -0.3],
        );

        for metric in [&diag_metric, &lr_metric] {
            let mut ws = MamsWorkspace::new(dim);
            let mut x0 = vec![0.0; dim];
            let mut u0 = vec![0.0; dim];
            for xj in &mut x0 {
                *xj = rng.normal_f64();
            }
            draw_unit_sphere(&mut u0, &mut rng);
            ws.x_cur.copy_from_slice(&x0);
            ws.u_cur.copy_from_slice(&u0);
            let mut evals = 0_u64;

            let TrajectoryOutcome::Valid {
                log_jac: fwd_jac, ..
            } = integrate_isokinetic_trajectory(
                &mut target,
                metric,
                0.35,
                6,
                false,
                &mut ws,
                &mut evals,
            )
            .expect("301D forward")
            else {
                panic!("expected Valid 301D forward");
            };

            let x_l = ws.x_prop.clone();
            let u_l_neg: Vec<f64> = ws.u_prop.iter().map(|&v| -v).collect();
            ws.x_cur.copy_from_slice(&x_l);
            ws.u_cur.copy_from_slice(&u_l_neg);

            let TrajectoryOutcome::Valid {
                log_jac: rev_jac, ..
            } = integrate_isokinetic_trajectory(
                &mut target,
                metric,
                0.35,
                6,
                false,
                &mut ws,
                &mut evals,
            )
            .expect("301D backward")
            else {
                panic!("expected Valid 301D backward");
            };

            let pos_err = ws
                .x_prop
                .iter()
                .zip(&x0)
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let vel_err = ws
                .u_prop
                .iter()
                .zip(&u0)
                .map(|(&a, &b)| (a + b).abs())
                .fold(0.0_f64, f64::max);
            let jac_err = (fwd_jac + rev_jac).abs();

            assert!(pos_err < 1e-11, "301D pos_err={pos_err:e}");
            assert!(vel_err < 1e-11, "301D vel_err={vel_err:e}");
            assert!(jac_err < 1e-11, "301D jac_err={jac_err:e}");
        }
    }

    #[test]
    fn test_large_kick_pole_collapse_is_reversibly_rejected() {
        // Exact audit counterexample: d = 2, e = (0.6, 0.8), u = (-0.8, 0.6), delta = 50.
        // Without the symmetric rapidity guard, u rounds onto +e in binary64, erasing
        // the perpendicular velocity needed for exact time reversal.
        let force = [0.6_f64, 0.8];
        let mut u = [-0.8_f64, 0.6];
        let mut unit_force = [0.0_f64; 2];
        let log_j = isokinetic_kick_from_stats(&mut u, &force, &mut unit_force, 1.0, 0.0, 50.0);
        assert!(
            log_j.is_nan(),
            "delta=50 kick that would collapse u onto +/-e must return NaN (divergent), got {log_j}"
        );

        // Same check on the vectorized d >= 16 branch (d = 20).
        let mut force20 = vec![0.0_f64; 20];
        let mut u20 = vec![0.0_f64; 20];
        let mut unit20 = vec![0.0_f64; 20];
        force20[0] = 0.6;
        force20[1] = 0.8;
        u20[0] = -0.8;
        u20[1] = 0.6;
        let log_j20 =
            isokinetic_kick_from_stats(&mut u20, &force20, &mut unit20, 1.0, 0.0, 50.0 * 19.0);
        assert!(
            log_j20.is_nan(),
            "vectorized delta=50 kick must also return NaN (divergent), got {log_j20}"
        );
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn test_collinear_pole_kick_smooth_limit_for_delta_gt_one() {
        let delta = 5.0_f64;
        for dim in [4_usize, 20_usize] {
            let d_minus_1 = (dim - 1) as f64;
            let expected_pos = -d_minus_1 * delta;
            let expected_neg = d_minus_1 * delta;
            let mut unit_force = vec![0.0; dim];

            // Test both axis-aligned (2, 0, ...) and diagonal (1, 1, 0, ...) forces
            // (for the latter, dot(e, e) rounds below 1.0 in f64).
            let mut axis_force = vec![0.0_f64; dim];
            axis_force[0] = 2.0;
            let mut diag_force = vec![0.0_f64; dim];
            diag_force[0] = 1.0;
            diag_force[1] = 1.0;

            for force in [&axis_force, &diag_force] {
                let force_sq = norm_sq_slice(force);
                let force_norm = force_sq.sqrt();
                let inv_fn = 1.0 / force_norm;
                let e: Vec<f64> = force.iter().map(|&v| v * inv_fn).collect();
                let eps = (delta * d_minus_1) / force_norm;

                for (sign, expected) in [(1.0_f64, expected_pos), (-1.0_f64, expected_neg)] {
                    let mut u: Vec<f64> = e.iter().map(|&v| sign * v).collect();
                    for kick_idx in 0..2 {
                        let dot_fu = simd::dot(force, &u);
                        let log_j = isokinetic_kick_from_stats(
                            &mut u,
                            force,
                            &mut unit_force,
                            force_sq,
                            dot_fu,
                            eps,
                        );
                        assert!(
                            (log_j - expected).abs() < 1e-12,
                            "dim={dim} sign={sign} kick={kick_idx}: expected {expected}, got {log_j}"
                        );
                        for (i, (&got, &want)) in u.iter().zip(e.iter()).enumerate() {
                            assert!(
                                got - sign * want == 0.0,
                                "dim={dim} sign={sign} kick={kick_idx} coord {i}: expected {}, got {got}",
                                sign * want
                            );
                        }
                    }
                }
            }

            // Near-antiparallel non-collinear velocity u = (-1, 5e-16, 0, ...) with delta = 36
            // must NOT snap to the pole; it must hit the rapidity guard and return NaN.
            let mut u_near = vec![0.0_f64; dim];
            u_near[0] = -1.0;
            u_near[1] = 5e-16;
            let force_sq = norm_sq_slice(&axis_force);
            let eps_big = (36.0 * d_minus_1) / force_sq.sqrt();
            let dot_near = simd::dot(&axis_force, &u_near);
            let log_j_near = isokinetic_kick_from_stats(
                &mut u_near,
                &axis_force,
                &mut unit_force,
                force_sq,
                dot_near,
                eps_big,
            );
            assert!(
                log_j_near.is_nan(),
                "dim={dim} near-antiparallel delta=36 kick must return NaN, got {log_j_near}"
            );
        }
    }

    /// Verify symmetric `|Delta H| <= MAX_DELTA_E` divergence guard
    /// (`pudding@8c71b251` `V010MamsGuard.symGuardAccept_mams_detailed_balance`):
    /// on an exact time-reversed pair `(x0, u0) <-> (x1, -u1)` with `|Delta H| > MAX_DELTA_E`,
    /// BOTH `Delta H < -MAX_DELTA_E` and `Delta H > +MAX_DELTA_E` must be rejected as divergent.
    #[test]
    fn symmetric_divergence_guard_rejects_both_signs_of_large_delta_e() {
        let mut target = DiagGaussianEval {
            means: vec![0.0],
            stds: vec![1.0],
        };
        let metric = LowRankDiagMetric::diagonal(&[1.0]);
        let mut ws = MamsWorkspace::new(1);
        let mut eval_count = 0_u64;

        // Exact 1-step leapfrog pair on N(0, 1) with eps = 1.0 from (x0 = 200, u0 = 0):
        // p_half = -100, x1 = 100, p1 = -150 -> lp1 - lp0 = +15000, log_jac = -11250
        // => delta_e_fwd = -3750 < -MAX_DELTA_E; exact time-reverse (x1 = 100, u1_rev = +150)
        // maps back to (x0 = 200, u0 = 0) with delta_e_rev = +3750 > +MAX_DELTA_E.
        let x0 = [200.0_f64];
        let u0 = [0.0_f64];
        let lp0 = -20_000.0_f64;
        ws.theta_cur.copy_from_slice(&x0);
        ws.x_cur.copy_from_slice(&x0);
        ws.grad_cur.copy_from_slice(&[-200.0]);
        ws.u_cur.copy_from_slice(&u0);
        let outcome = integrate_leapfrog_1d(&mut target, &metric, 1.0, 1, &mut ws, &mut eval_count)
            .expect("1D trajectory integrates");
        let (lp1, log_jac_fwd) = match outcome {
            TrajectoryOutcome::Valid {
                lp_prop, log_jac, ..
            } => (lp_prop, log_jac),
            other => panic!("expected Valid trajectory, got {other:?}"),
        };
        let delta_e_fwd = -((lp1 - lp0) + log_jac_fwd);
        assert!(
            delta_e_fwd < -MAX_DELTA_E,
            "expected large negative forward delta_e < -{MAX_DELTA_E}, got {delta_e_fwd}"
        );
        let x1 = ws.theta_prop.clone();
        let g1 = ws.grad_prop.clone();
        let u1_rev: Vec<f64> = ws.u_prop.iter().map(|&v| -v).collect();

        // Forward direction (`delta_e < -MAX_DELTA_E`): must reject as divergent.
        let mut rng = Substream::new(2026_0901, PhaseDomain::Production, 0, 0);
        ws.theta_cur.copy_from_slice(&x0);
        ws.x_cur.copy_from_slice(&x0);
        ws.grad_cur.copy_from_slice(&[-200.0]);
        ws.u_cur.copy_from_slice(&u0);
        let mut lp_cur_fwd = lp0;
        let (prob_neg, acc_neg, div_neg) = mams_transition(
            &mut target,
            &mut lp_cur_fwd,
            &metric,
            1.0,
            1,
            0.0,
            false,
            false,
            &mut rng,
            &mut ws,
            &mut eval_count,
        )
        .expect("mams_transition forward succeeds");
        assert!(
            div_neg && !acc_neg && prob_neg == 0.0,
            "symmetric guard must reject negative delta_e={delta_e_fwd} (prob={prob_neg}, acc={acc_neg}, div={div_neg})"
        );
        assert_eq!(ws.theta_cur, x0);

        // Reverse direction (`delta_e = -delta_e_fwd > +MAX_DELTA_E`): must also reject as divergent.
        ws.theta_cur.copy_from_slice(&x1);
        ws.x_cur.copy_from_slice(&x1);
        ws.grad_cur.copy_from_slice(&g1);
        ws.u_cur.copy_from_slice(&u1_rev);
        let mut lp_cur_rev = lp1;
        let (prob_pos, acc_pos, div_pos) = mams_transition(
            &mut target,
            &mut lp_cur_rev,
            &metric,
            1.0,
            1,
            0.0,
            false,
            false,
            &mut rng,
            &mut ws,
            &mut eval_count,
        )
        .expect("mams_transition reverse succeeds");
        assert!(
            div_pos && !acc_pos && prob_pos == 0.0,
            "symmetric guard must reject positive delta_e={} (prob={prob_pos}, acc={acc_pos}, div={div_pos})",
            -delta_e_fwd
        );
        assert_eq!(ws.theta_cur, x1);
    }
}
