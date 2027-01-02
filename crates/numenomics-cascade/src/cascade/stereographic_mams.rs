//! **PR 1 — `StereographicConformalMamsHook` (`H2b`):** Opt-in exact `Spin+(D, 1)` stereographic
//! conformal Metropolis-Adjusted Microcanonical Sampler on the unit sphere `S^D`.
//!
//! Matches `pudding/lean/src/NumenomicsPPL/V011ConformalMobius.lean` 1-for-1:
//! * Inverse / forward stereographic bijection [`stereo_inv_into`] / [`stereo_fwd_into`] between
//!   `R^D` and `S^D \ {N}` (`stereoFwd_stereoInv`, `stereoInv_stereoFwd`), with exact pushforward
//!   log-density `log pi_S(s) = log pi(Pi(s)) + D ln R - D ln(1 - s_last)`
//!   (`stereoPushforwardLogDensity_eq`).
//! * Exact great-circle geodesic drift [`geodesic_drift_inplace`] preserving `T_1 S^D`
//!   (`geodesicDrift_onUnitTangentSphere`, `geodesicDrift_reversible`).
//! * Exact rational `Spin+(D, 1)` spherical Möbius kick [`sphere_mobius_kick_inplace`] with
//!   rapidity-capped ball parameter `p(f, c) = (tanh(min(||f||, c) / 2) / ||f||) f` and exact
//!   conformal log-Jacobian `(D - 1) ln((1 - ||p||^2) / (1 + 2 <p, u> + ||p||^2))`
//!   (`sphereMobiusKick_unit_norm`, `sphereMobiusKick_reversible`, `sphereMobiusLogJac_rev_flip`).
//! * Palindromic 5-stage Omelyan–Mryglod–Folk `MN2` geodesic rollout (`sphereMn2Step`,
//!   `sphereMn2Rollout`) with exact FSAL gradient reuse across shared stage endpoints (zero
//!   mathematical divergence from `sphereMn2Rollout`) and symmetric `symGuardAccept` Metropolis
//!   acceptance (`sphereMn2Rollout_symGuard_detailed_balance`).
//! * Strictly opt-in execution plus a **converged-chain** tail-index diagnostic helper
//!   ([`diagnose_converged_tail_index`]) — intentionally NOT a blind un-converged pilot router
//!   (Phase 3 showed 32-step un-converged pilots mis-route `nu=3` vs `nu=40`).
//!
//! 100% pure Rust (`#![forbid(unsafe_code)]`), WASM-clean (`std` only, zero OS threads, zero
//! `std::time`), deterministic `Philox-4x32-10` substreams, and zero steady-state heap allocations.

#![forbid(unsafe_code)]

use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::simd;
use numenomics_diag::DiagnosticWorkspace;
use serde::{Deserialize, Serialize};

use crate::cascade::heavy_tail_probe::{HeavyTailProbeResult, MAX_ELLIPTICAL_IMH_NU};
use crate::error::VNextError;
use crate::par::par_map;
use crate::sampling::{self, StreamTag};
use crate::target::{LocalTargetEval, Target};

/// Omelyan–Mryglod–Folk minimal-norm 2nd-order (`MN2`) palindromic splitting coefficient.
pub const MN2_LAMBDA: f64 = 0.193_183_327_503_783_6;

/// Default rapidity cap `c` in `rapidityBallParam(f, c)` (`||p|| <= tanh(c / 2) < 1`).
pub const DEFAULT_RAPIDITY_CAP: f64 = 8.0;

/// Maximum permitted rapidity cap `c` ensuring `1 - ||p||^2 = sech^2(c / 2) >= 3.3e-6` in fp64.
pub const MAX_RAPIDITY_CAP: f64 = 14.0;

/// Symmetric energy-error guard `B` in `symGuardAccept(B, delta_h)`.
///
/// Since time reversal maps `delta_h -> -delta_h`, rejecting `|delta_h| > MAX_DELTA_E` is
/// strictly symmetric (`sphereMn2Rollout_symGuard_detailed_balance`).
pub const MAX_DELTA_E: f64 = 1000.0;

/// Symmetric North-Pole cap guard: any trajectory visiting `1 - s_last <= NORTH_POLE_EPS` is
/// rejected symmetrically.
pub const NORTH_POLE_EPS: f64 = 1e-12;

/// Symmetric unit-tangent-bundle drift guard (`| ||s||^2 - 1 |`, `| ||v||^2 - 1 |`, `|<s, v>|`).
///
/// Trajectories are NEVER silently re-orthonormalized mid-rollout; exceeding this bound triggers
/// a clean rejection.
pub const MANIFOLD_DRIFT_TOL: f64 = 1e-10;

/// Small-angle threshold below which `tanh(x / 2) / x` uses its exact Taylor expansion
/// `0.5 - x^2 / 24 + x^4 / 240` to eliminate `0 / 0` cancellation.
const SMALL_RAPIDITY_THRESHOLD: f64 = 1e-6;

/// Stereographic chart `Pi_{mu, scale, R}: S^D \ {N} <-> R^D` (`V011ConformalMobius.lean`),
/// with optional frozen diagonal pre-whitening `y_i = (x_i - center_i) / scale_i` before
/// stereographic projection onto `S^D`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StereoChart {
    /// Center `mu in R^D`.
    pub center: Vec<f64>,
    /// Positive frozen diagonal pre-whitening scale `sigma in R_+^D` (unit vector by default).
    pub scale: Vec<f64>,
    /// Stereographic projection radius `R > 0`.
    pub radius: f64,
}

impl StereoChart {
    /// Construct and validate a unit-scale stereographic chart (`dim >= 2`, `radius > 0`).
    ///
    /// # Errors
    /// Returns [`VNextError::InvalidInput`] if `center.len() < 2`, `radius <= 0`, or any entry is
    /// non-finite.
    pub fn new(center: Vec<f64>, radius: f64) -> Result<Self, VNextError> {
        let dim = center.len();
        Self::with_scale(center, vec![1.0; dim], radius)
    }

    /// Construct and validate a pre-whitened stereographic chart (`y_i = (x_i - center_i) / scale_i`).
    ///
    /// # Errors
    /// Returns [`VNextError::InvalidInput`] if dimensions mismatch, `dim < 2`, `radius <= 0`,
    /// any scale is non-positive, or any coordinate is non-finite.
    pub fn with_scale(center: Vec<f64>, scale: Vec<f64>, radius: f64) -> Result<Self, VNextError> {
        if center.len() < 2 {
            return Err(VNextError::InvalidInput(format!(
                "StereoChart requires dim >= 2 (got {})",
                center.len()
            )));
        }
        if scale.len() != center.len() {
            return Err(VNextError::InvalidInput(format!(
                "StereoChart scale len {} does not match center len {}",
                scale.len(),
                center.len()
            )));
        }
        if !radius.is_finite() || radius <= 0.0 {
            return Err(VNextError::InvalidInput(format!(
                "StereoChart requires finite radius > 0 (got {radius})"
            )));
        }
        if !center.iter().all(|v| v.is_finite()) {
            return Err(VNextError::InvalidInput(
                "StereoChart center contains non-finite coordinate".to_owned(),
            ));
        }
        if !scale.iter().all(|&s| s.is_finite() && s > 0.0) {
            return Err(VNextError::InvalidInput(
                "StereoChart scale entries must all be finite and > 0".to_owned(),
            ));
        }
        Ok(Self {
            center,
            scale,
            radius,
        })
    }

    /// Standard centered unit-scale chart `mu = 0`, `scale = 1`, `R = sqrt(D)`.
    ///
    /// # Errors
    /// Returns [`VNextError::InvalidInput`] if `dim < 2`.
    pub fn isotropic(dim: usize) -> Result<Self, VNextError> {
        Self::new(vec![0.0; dim], (dim as f64).sqrt().max(1.0))
    }

    /// Ambient Euclidean dimension `D`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.center.len()
    }

    /// Exact log-determinant `sum_i ln(scale_i)` of the frozen diagonal pre-whitening transform
    /// `x = center + scale * y`.
    #[inline]
    pub fn log_scale_det(&self) -> f64 {
        self.scale.iter().map(|&s| s.ln()).sum()
    }

    /// Exact stereographic pushforward log-density for this chart (including `sum_i ln(scale_i)`):
    /// `log pi_S(s) = log pi(Pi(s)) + sum_i ln(scale_i) + D ln R - D ln(1 - s_last)`.
    #[inline]
    pub fn pushforward_log_density(&self, log_pi_x: f64, s_last: f64) -> f64 {
        let one_m_last = 1.0 - s_last;
        if !log_pi_x.is_finite() || !one_m_last.is_finite() || one_m_last <= NORTH_POLE_EPS {
            return f64::NEG_INFINITY;
        }
        log_pi_x + self.log_scale_det() + (self.dim() as f64) * (self.radius.ln() - one_m_last.ln())
    }
}

/// Configuration for [`StereographicConformalMamsHook`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StereographicMamsConfig {
    /// Number of warmup transitions (dual-averaging step-size adaptation; frozen before draws).
    pub n_warmup: usize,
    /// Number of stationary production draws per chain.
    pub n_draws: usize,
    /// Number of `MN2` geodesic integration steps `L` per transition.
    pub n_leapfrog: usize,
    /// Initial geodesic step size `h > 0`.
    pub init_step_size: f64,
    /// Target Metropolis acceptance rate during warmup dual averaging (default `0.80`).
    pub target_accept: f64,
    /// Partial tangent velocity refresh angle `gamma in (0, pi/2]` (`pi/2` = full refresh).
    pub refresh_angle: f64,
    /// Rapidity cap `c > 0` for `rapidityBallParam` (default [`DEFAULT_RAPIDITY_CAP`]).
    pub rapidity_cap: f64,
    /// Symmetric energy guard `B > 0` in `symGuardAccept` (default [`MAX_DELTA_E`]).
    pub max_delta_e: f64,
    /// Optional fixed [`StereoChart`]; if `None`, estimated once from warmup initial states
    /// and frozen before production sampling.
    pub chart: Option<StereoChart>,
    /// Deterministic Philox root seed.
    pub seed: u64,
}

impl Default for StereographicMamsConfig {
    fn default() -> Self {
        Self {
            n_warmup: 200,
            n_draws: 500,
            n_leapfrog: 4,
            init_step_size: 0.25,
            target_accept: 0.80,
            refresh_angle: 0.45,
            rapidity_cap: DEFAULT_RAPIDITY_CAP,
            max_delta_e: MAX_DELTA_E,
            chart: None,
            seed: 42,
        }
    }
}

impl StereographicMamsConfig {
    /// Validate configuration invariants.
    ///
    /// # Errors
    /// Returns [`VNextError::InvalidInput`] if `dim < 2`, counts are zero, hyperparameters are out
    /// of range, or the optional [`StereoChart`] does not match `dim`.
    pub fn validate(&self, dim: usize) -> Result<(), VNextError> {
        if dim < 2 {
            return Err(VNextError::InvalidInput(format!(
                "StereographicConformalMamsHook requires dim >= 2 (got {dim})"
            )));
        }
        if self.n_draws == 0 {
            return Err(VNextError::InvalidInput(
                "StereographicMamsConfig::n_draws must be >= 1".to_owned(),
            ));
        }
        if self.n_leapfrog == 0 {
            return Err(VNextError::InvalidInput(
                "StereographicMamsConfig::n_leapfrog must be >= 1".to_owned(),
            ));
        }
        if !self.init_step_size.is_finite() || self.init_step_size <= 0.0 {
            return Err(VNextError::InvalidInput(format!(
                "init_step_size must be finite and > 0 (got {})",
                self.init_step_size
            )));
        }
        if !self.target_accept.is_finite() || self.target_accept <= 0.0 || self.target_accept >= 1.0
        {
            return Err(VNextError::InvalidInput(format!(
                "target_accept must lie in (0, 1) (got {})",
                self.target_accept
            )));
        }
        if !self.refresh_angle.is_finite()
            || self.refresh_angle <= 0.0
            || self.refresh_angle > core::f64::consts::FRAC_PI_2 + 1e-12
        {
            return Err(VNextError::InvalidInput(format!(
                "refresh_angle must lie in (0, pi/2] (got {})",
                self.refresh_angle
            )));
        }
        if !self.rapidity_cap.is_finite()
            || self.rapidity_cap <= 0.0
            || self.rapidity_cap > MAX_RAPIDITY_CAP
        {
            return Err(VNextError::InvalidInput(format!(
                "rapidity_cap must lie in (0, {MAX_RAPIDITY_CAP}] (got {})",
                self.rapidity_cap
            )));
        }
        if !self.max_delta_e.is_finite() || self.max_delta_e <= 0.0 {
            return Err(VNextError::InvalidInput(format!(
                "max_delta_e must be finite and > 0 (got {})",
                self.max_delta_e
            )));
        }
        if let Some(ref chart) = self.chart {
            if chart.dim() != dim {
                return Err(VNextError::InvalidInput(format!(
                    "StereoChart dim {} does not match target dim {dim}",
                    chart.dim()
                )));
            }
            if !chart.center.iter().all(|v| v.is_finite()) {
                return Err(VNextError::InvalidInput(
                    "StereoChart center contains non-finite coordinate".to_owned(),
                ));
            }
            if chart.scale.len() != dim || !chart.scale.iter().all(|&s| s.is_finite() && s > 0.0) {
                return Err(VNextError::InvalidInput(
                    "StereoChart scale must have length dim with finite positive entries"
                        .to_owned(),
                ));
            }
            if !chart.radius.is_finite() || chart.radius <= 0.0 {
                return Err(VNextError::InvalidInput(format!(
                    "StereoChart radius must be finite and > 0 (got {})",
                    chart.radius
                )));
            }
        }
        Ok(())
    }
}

/// Per-chain diagnostics emitted by [`StereographicConformalMamsHook`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StereographicMamsChainStats {
    /// Frozen step size used during stationary production sampling.
    pub frozen_step_size: f64,
    /// Empirical Metropolis acceptance rate across stationary draws.
    pub accept_rate: f64,
    /// Number of transitions rejected due to `|delta_h| > max_delta_e`, non-finite density, or
    /// polar cap `1 - s_last <= NORTH_POLE_EPS`.
    pub n_divergences: usize,
    /// Total target gradient evaluations performed by this chain (warmup + draws).
    pub grad_evals: u64,
}

/// Output of [`StereographicConformalMamsHook::sample`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StereographicMamsOutput {
    /// Parameter dimension `D`.
    pub dim: usize,
    /// Number of chains `C`.
    pub n_chains: usize,
    /// Number of draws per chain `N`.
    pub n_draws: usize,
    /// Row-major stationary draws `[chain][draw][coord]` flattened to `C * N * D`.
    pub draws: Vec<f64>,
    /// Frozen stereographic chart used for stationary sampling.
    pub frozen_chart: StereoChart,
    /// Per-chain statistics.
    pub chain_stats: Vec<StereographicMamsChainStats>,
    /// Mean acceptance rate across all chains.
    pub mean_accept_rate: f64,
    /// Total gradient evaluations across all chains.
    pub total_grad_evals: u64,
}

impl StereographicMamsOutput {
    /// Borrow draw `draw_idx` of chain `chain_idx` (`len == self.dim`).
    #[inline]
    pub fn draw(&self, chain_idx: usize, draw_idx: usize) -> &[f64] {
        let base = (chain_idx * self.n_draws + draw_idx) * self.dim;
        &self.draws[base..base + self.dim]
    }
}

/// Pre-allocated per-chain workspace guaranteeing **zero heap allocations** inside the
/// stereographic `MN2` sampling loop.
#[derive(Clone, Debug)]
pub struct StereoMamsWorkspace {
    dim: usize,
    /// Current state on `S^D` (`len = D + 1`).
    pub s_cur: Vec<f64>,
    /// Current unit tangent velocity in `T_{s_cur}^1 S^D` (`len = D + 1`).
    pub v_cur: Vec<f64>,
    /// Cached scaled tangential force `F(s_cur) = grad_S log pi_S(s_cur) / (D - 1)` (`len = D + 1`).
    pub force_cur: Vec<f64>,
    /// Proposal state on `S^D` (`len = D + 1`).
    pub s_prop: Vec<f64>,
    /// Proposal unit tangent velocity (`len = D + 1`).
    pub v_prop: Vec<f64>,
    /// Proposal scaled tangential force (`len = D + 1`).
    pub force_prop: Vec<f64>,
    /// Scratch Euclidean coordinate buffer (`len = D`).
    pub x_buf: Vec<f64>,
    /// Scratch Euclidean gradient buffer (`len = D`).
    pub grad_x_buf: Vec<f64>,
    /// Scratch ball parameter buffer `p` (`len = D + 1`).
    pub p_buf: Vec<f64>,
    /// Scratch normal draw buffer `xi` for tangent velocity refresh (`len = D + 1`).
    pub xi_buf: Vec<f64>,
}

impl StereoMamsWorkspace {
    /// Allocate a reusable workspace for Euclidean dimension `dim >= 2`.
    pub fn new(dim: usize) -> Self {
        let n = dim + 1;
        Self {
            dim,
            s_cur: vec![0.0; n],
            v_cur: vec![0.0; n],
            force_cur: vec![0.0; n],
            s_prop: vec![0.0; n],
            v_prop: vec![0.0; n],
            force_prop: vec![0.0; n],
            x_buf: vec![0.0; dim],
            grad_x_buf: vec![0.0; dim],
            p_buf: vec![0.0; n],
            xi_buf: vec![0.0; n],
        }
    }

    /// Ambient Euclidean dimension `D`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }
}

/// Exact inverse stereographic projection `Pi^{-1}_{mu, scale, R}: R^D -> S^D \ {N}` (`stereoInv`).
///
/// Writes `(s_head, s_last)` into `s_out` (`len == D + 1`) with zero allocations.
#[inline]
pub fn stereo_inv_into(chart: &StereoChart, x: &[f64], s_out: &mut [f64]) {
    let d = chart.dim();
    debug_assert_eq!(x.len(), d);
    debug_assert_eq!(s_out.len(), d + 1);
    let inv_r = 1.0 / chart.radius;
    let mut z_sq = 0.0_f64;
    for i in 0..d {
        let zi = (x[i] - chart.center[i]) / chart.scale[i] * inv_r;
        s_out[i] = zi;
        z_sq += zi * zi;
    }
    let denom = 1.0 + z_sq;
    let scale = 2.0 / denom;
    for si in &mut s_out[..d] {
        *si *= scale;
    }
    s_out[d] = (z_sq - 1.0) / denom;
}

/// Exact forward stereographic projection `Pi_{mu, scale, R}: S^D \ {N} -> R^D` (`stereoFwd`).
///
/// Returns `false` if `1 - s_last <= NORTH_POLE_EPS` (inside the forbidden North-Pole cap).
#[inline]
pub fn stereo_fwd_into(chart: &StereoChart, s: &[f64], x_out: &mut [f64]) -> bool {
    let d = chart.dim();
    debug_assert_eq!(s.len(), d + 1);
    debug_assert_eq!(x_out.len(), d);
    let one_m_last = 1.0 - s[d];
    if !one_m_last.is_finite() || one_m_last <= NORTH_POLE_EPS {
        return false;
    }
    let r_over_1ms = chart.radius / one_m_last;
    for i in 0..d {
        let xi = chart.center[i] + chart.scale[i] * r_over_1ms * s[i];
        if !xi.is_finite() {
            return false;
        }
        x_out[i] = xi;
    }
    true
}

/// Exact unit-scale stereographic pushforward log-density (`stereoPushforwardLogDensity_eq`):
/// `log pi_S(s) = log pi(Pi(s)) + D ln R - D ln(1 - s_last)`.
///
/// For charts with non-unit diagonal pre-whitening `scale`, use
/// [`StereoChart::pushforward_log_density`] (which adds `sum_i ln(scale_i)`).
#[inline]
pub fn stereo_pushforward_log_density(log_pi_x: f64, dim: usize, radius: f64, s_last: f64) -> f64 {
    let one_m_last = 1.0 - s_last;
    if !log_pi_x.is_finite() || !one_m_last.is_finite() || one_m_last <= NORTH_POLE_EPS {
        return f64::NEG_INFINITY;
    }
    log_pi_x + (dim as f64) * (radius.ln() - one_m_last.ln())
}

/// Evaluate exact stereographic pushforward log-density `log pi_S(s)` (including
/// `chart.log_scale_det()` for pre-whitened charts) AND scaled tangential Riemannian force
/// `F(s) = grad_{S^D} log pi_S(s) / (D - 1)` in-place with zero allocations.
///
/// Returns `f64::NEG_INFINITY` if `s` enters the North-Pole cap or the target returns a
/// non-finite density or gradient.
#[inline]
pub fn eval_sphere_log_density_and_force<E: LocalTargetEval + ?Sized>(
    chart: &StereoChart,
    eval: &mut E,
    s: &[f64],
    x_buf: &mut [f64],
    grad_x_buf: &mut [f64],
    force_s_out: &mut [f64],
    grad_evals: &mut u64,
) -> f64 {
    let d = chart.dim();
    debug_assert_eq!(s.len(), d + 1);
    debug_assert_eq!(force_s_out.len(), d + 1);
    if !stereo_fwd_into(chart, s, x_buf) {
        return f64::NEG_INFINITY;
    }
    *grad_evals += 1;
    let lp_x = eval.log_density_grad(x_buf, grad_x_buf);
    if !lp_x.is_finite() || !grad_x_buf.iter().all(|g| g.is_finite()) {
        return f64::NEG_INFINITY;
    }
    let one_m_last = 1.0 - s[d];
    let lp_s = chart.pushforward_log_density(lp_x, s[d]);
    if !lp_s.is_finite() {
        return f64::NEG_INFINITY;
    }

    // Exact Euclidean gradient of log pi_S(s) wrt s in R^{D+1}, with pre-whitened y_i = (x_i - mu_i)/scale_i
    // and g_y[i] = scale_i * grad_x[i]:
    //   d(log pi_S)/d(s_i)    = (R / (1 - s_last)) * g_y[i]
    //   d(log pi_S)/d(s_last) = (1 / (1 - s_last)) * (sum_i y_i g_y[i] + D)
    //                         = (1 / (1 - s_last)) * (sum_i (x_i - mu_i) grad_x[i] + D)
    let inv_1ms = 1.0 / one_m_last;
    let r_inv_1ms = chart.radius * inv_1ms;
    let mut x_minus_mu_dot_g = 0.0_f64;
    for i in 0..d {
        let gi = grad_x_buf[i];
        force_s_out[i] = r_inv_1ms * chart.scale[i] * gi;
        x_minus_mu_dot_g += (x_buf[i] - chart.center[i]) * gi;
    }
    force_s_out[d] = inv_1ms * (x_minus_mu_dot_g + d as f64);

    // Tangential projection onto T_s S^D + exact 1 / (D - 1) microcanonical scaling:
    let dot_sg = simd::dot(s, force_s_out);
    let inv_dm1 = 1.0 / ((d - 1) as f64);
    for j in 0..=d {
        let val = (force_s_out[j] - dot_sg * s[j]) * inv_dm1;
        if !val.is_finite() {
            return f64::NEG_INFINITY;
        }
        force_s_out[j] = val;
    }
    lp_s
}

/// Exact great-circle geodesic drift `D_h(s, v)` on `T_1 S^D` (`geodesicDrift`).
#[inline]
pub fn geodesic_drift_inplace(h: f64, s: &mut [f64], v: &mut [f64]) {
    debug_assert_eq!(s.len(), v.len());
    let (sin_h, cos_h) = h.sin_cos();
    for (si, vi) in s.iter_mut().zip(v.iter_mut()) {
        let s0 = *si;
        let v0 = *vi;
        *si = cos_h * s0 + sin_h * v0;
        *vi = -sin_h * s0 + cos_h * v0;
    }
}

/// Exact rational `Spin+(D, 1)` spherical Möbius kick `B_{p}(v)` with rapidity-capped ball
/// parameter `p = rapidityBallParam(delta * force, c_cap)` (`sphereKick`, `sphereMobiusLogJac`).
///
/// Updates `v` in-place and returns the exact conformal log-Jacobian
/// `(D - 1) ln((1 - ||p||^2) / (1 + 2 <p, v> + ||p||^2))`, or `f64::NAN` on overflow.
#[inline]
pub fn sphere_mobius_kick_inplace(
    dim: usize,
    force: &[f64],
    c_cap: f64,
    delta: f64,
    v: &mut [f64],
    p_buf: &mut [f64],
) -> f64 {
    debug_assert_eq!(force.len(), dim + 1);
    debug_assert_eq!(v.len(), dim + 1);
    debug_assert_eq!(p_buf.len(), dim + 1);

    if !c_cap.is_finite() || c_cap <= 0.0 || !delta.is_finite() {
        return f64::NAN;
    }
    let f_sq = simd::dot(force, force);
    if !f_sq.is_finite() {
        return f64::NAN;
    }
    let f_norm = f_sq.sqrt();
    if f_norm == 0.0 || delta == 0.0 {
        return 0.0;
    }

    // Exact rapidityBallParam(delta * force, c_cap), overflow-safe even if |delta| * ||f|| -> +inf:
    //   - Small-angle Taylor branch is ONLY taken when scaled_norm <= c_cap (never bypasses cap!)
    //   - Otherwise compute unit direction force / f_norm scaled by sign(delta) * tanh(min/2).
    let scaled_norm = delta.abs() * f_norm;
    if scaled_norm < SMALL_RAPIDITY_THRESHOLD && scaled_norm <= c_cap {
        let x2 = scaled_norm * scaled_norm;
        let coeff = delta * (0.5 - x2 / 24.0 + (x2 * x2) / 240.0);
        for (pj, &fj) in p_buf.iter_mut().zip(force.iter()) {
            *pj = coeff * fj;
        }
    } else {
        let eta = 0.5 * scaled_norm.min(c_cap);
        let r_p = eta.tanh();
        let dir_scale = delta.signum() * (r_p / f_norm);
        for (pj, &fj) in p_buf.iter_mut().zip(force.iter()) {
            *pj = dir_scale * fj;
        }
    }

    let p_sq = simd::dot(p_buf, p_buf);
    let one_m_p_sq = 1.0 - p_sq;
    if !(one_m_p_sq > 0.0 && one_m_p_sq.is_finite()) {
        return f64::NAN;
    }
    let p_dot_v = simd::dot(p_buf, v);
    // Cancellation-free non-negative denominator ||p + v||^2 == 1 + 2 <p, v> + ||p||^2 for ||v|| = 1:
    let mut denom = 0.0_f64;
    for (&pj, &vj) in p_buf.iter().zip(v.iter()) {
        let s = pj + vj;
        denom += s * s;
    }
    if !(denom > 0.0 && denom.is_finite()) {
        return f64::NAN;
    }
    let inv_denom = 1.0 / denom;
    let c_p = 2.0 * (1.0 + p_dot_v) * inv_denom;
    let c_v = one_m_p_sq * inv_denom;
    for (vj, &pj) in v.iter_mut().zip(p_buf.iter()) {
        *vj = c_v * *vj + c_p * pj;
    }
    ((dim - 1) as f64) * (one_m_p_sq * inv_denom).ln()
}

/// Check whether `(s, v)` lies on the unit tangent bundle `T_1 S^D` within `tol` and outside
/// the North-Pole cap (`1 - s_last > NORTH_POLE_EPS`).
#[inline]
pub fn is_valid_tangent_state(s: &[f64], v: &[f64], tol: f64) -> bool {
    let dim = s.len().saturating_sub(1);
    if dim < 2 || v.len() != dim + 1 {
        return false;
    }
    if !(1.0 - s[dim] > NORTH_POLE_EPS) {
        return false;
    }
    let s_norm_err = (simd::dot(s, s) - 1.0).abs();
    let v_norm_err = (simd::dot(v, v) - 1.0).abs();
    let sv_dot_err = simd::dot(s, v).abs();
    s_norm_err <= tol && v_norm_err <= tol && sv_dot_err <= tol
}

/// Exact symmetric acceptance probability `symGuardAccept(B, delta_h)`
/// (`sphereMn2Rollout_symGuard_detailed_balance`).
#[inline]
pub fn sym_guard_accept(max_delta_e: f64, delta_h: f64) -> f64 {
    if !delta_h.is_finite() || delta_h.abs() > max_delta_e {
        0.0
    } else if delta_h <= 0.0 {
        1.0
    } else {
        (-delta_h).exp()
    }
}

/// Execute an exact `n_leapfrog`-step palindromic 5-stage `MN2` geodesic rollout
/// (`sphereMn2Rollout`) with exact FSAL gradient reuse across shared step boundaries.
///
/// Expects `(ws.s_prop, ws.v_prop, ws.force_prop)` initialized to the starting state
/// `(s_0, v_0, F(s_0))` and `lp_s_start = log pi_S(s_0)`.
///
/// Returns `Some((lp_s_end, total_log_jac, delta_h))` on a valid finite trajectory, or `None` if
/// any intermediate or terminal state violates the symmetric polar-cap or finiteness guard.
pub fn sphere_mn2_rollout<E: LocalTargetEval + ?Sized>(
    chart: &StereoChart,
    eval: &mut E,
    step_size: f64,
    n_leapfrog: usize,
    rapidity_cap: f64,
    lp_s_start: f64,
    ws: &mut StereoMamsWorkspace,
    grad_evals: &mut u64,
) -> Option<(f64, f64, f64)> {
    let dim = chart.dim();
    let lam_h = MN2_LAMBDA * step_size;
    let mid_h = (1.0 - 2.0 * MN2_LAMBDA) * step_size;
    let half_h = 0.5 * step_size;

    // Path-wide symmetric guard: verify initial (s_0, v_0) AND every stage state so the
    // predicate is strictly invariant under palindromic time reversal (s_0, v_0) <-> (s_L, -v_L).
    if !is_valid_tangent_state(&ws.s_prop, &ws.v_prop, MANIFOLD_DRIFT_TOL) {
        return None;
    }

    let mut total_log_jac = 0.0_f64;
    let mut lp_s = lp_s_start;

    for _ in 0..n_leapfrog {
        // Stage 1: B(lam * h) using cached force at current s (FSAL-identical to sphereMn2Step!)
        let lj1 = sphere_mobius_kick_inplace(
            dim,
            &ws.force_prop,
            rapidity_cap,
            lam_h,
            &mut ws.v_prop,
            &mut ws.p_buf,
        );
        if !lj1.is_finite() || !is_valid_tangent_state(&ws.s_prop, &ws.v_prop, MANIFOLD_DRIFT_TOL) {
            return None;
        }
        total_log_jac += lj1;

        // Stage 2: D(h / 2)
        geodesic_drift_inplace(half_h, &mut ws.s_prop, &mut ws.v_prop);
        if !is_valid_tangent_state(&ws.s_prop, &ws.v_prop, MANIFOLD_DRIFT_TOL) {
            return None;
        }

        // Stage 3: B((1 - 2 lam) * h) at midpoint s
        let lp_mid = eval_sphere_log_density_and_force(
            chart,
            eval,
            &ws.s_prop,
            &mut ws.x_buf,
            &mut ws.grad_x_buf,
            &mut ws.force_prop,
            grad_evals,
        );
        if !lp_mid.is_finite() {
            return None;
        }
        let lj2 = sphere_mobius_kick_inplace(
            dim,
            &ws.force_prop,
            rapidity_cap,
            mid_h,
            &mut ws.v_prop,
            &mut ws.p_buf,
        );
        if !lj2.is_finite() || !is_valid_tangent_state(&ws.s_prop, &ws.v_prop, MANIFOLD_DRIFT_TOL) {
            return None;
        }
        total_log_jac += lj2;

        // Stage 4: D(h / 2)
        geodesic_drift_inplace(half_h, &mut ws.s_prop, &mut ws.v_prop);
        if !is_valid_tangent_state(&ws.s_prop, &ws.v_prop, MANIFOLD_DRIFT_TOL) {
            return None;
        }

        // Stage 5: B(lam * h) at step endpoint s (and cache force_prop for FSAL reuse!)
        lp_s = eval_sphere_log_density_and_force(
            chart,
            eval,
            &ws.s_prop,
            &mut ws.x_buf,
            &mut ws.grad_x_buf,
            &mut ws.force_prop,
            grad_evals,
        );
        if !lp_s.is_finite() {
            return None;
        }
        let lj3 = sphere_mobius_kick_inplace(
            dim,
            &ws.force_prop,
            rapidity_cap,
            lam_h,
            &mut ws.v_prop,
            &mut ws.p_buf,
        );
        if !lj3.is_finite() || !is_valid_tangent_state(&ws.s_prop, &ws.v_prop, MANIFOLD_DRIFT_TOL) {
            return None;
        }
        total_log_jac += lj3;
    }

    // Exact sphereMn2RolloutDeltaH: U(s') - U(s) - logJac = (lp_s_start - lp_s_end) - total_log_jac
    let delta_h = (lp_s_start - lp_s) - total_log_jac;
    if !delta_h.is_finite() {
        return None;
    }
    Some((lp_s, total_log_jac, delta_h))
}

/// Draw a uniform unit tangent vector `v in T_s^1 S^D` (`||v|| = 1, <s, v> = 0`) with zero
/// heap allocations.
pub fn draw_unit_tangent_vector(s: &[f64], v_out: &mut [f64], rng: &mut Substream) {
    let n = s.len();
    debug_assert_eq!(v_out.len(), n);
    for _ in 0..16 {
        rng.fill_normal_f64(v_out);
        let dot_sv = simd::dot(s, v_out);
        let mut norm_sq = 0.0_f64;
        for j in 0..n {
            let val = v_out[j] - dot_sv * s[j];
            v_out[j] = val;
            norm_sq += val * val;
        }
        if norm_sq > 1e-24 && norm_sq.is_finite() {
            let inv_norm = norm_sq.sqrt().recip();
            for vj in v_out.iter_mut() {
                *vj *= inv_norm;
            }
            return;
        }
    }
    // Deterministic orthonormal fallback if 16 normal draws were degenerate.
    let min_idx = s
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .map_or(0, |(i, _)| i);
    v_out.fill(0.0);
    v_out[min_idx] = 1.0;
    let dot_sv = s[min_idx];
    let mut norm_sq = 0.0_f64;
    for j in 0..n {
        v_out[j] -= dot_sv * s[j];
        norm_sq += v_out[j] * v_out[j];
    }
    let inv_norm = norm_sq.sqrt().recip();
    for vj in v_out.iter_mut() {
        *vj *= inv_norm;
    }
}

/// Exact `Unif(T_s^1 S^D)`-invariant partial geodesic velocity refresh inside `T_s S^D` with
/// optional sign flip (`signed_cos = +/- cos(gamma)`). Zero heap allocations.
pub fn partial_tangent_refresh(
    s: &[f64],
    v: &mut [f64],
    xi_buf: &mut [f64],
    signed_cos: f64,
    sin_gamma: f64,
    rng: &mut Substream,
) {
    let n = s.len();
    debug_assert_eq!(v.len(), n);
    debug_assert_eq!(xi_buf.len(), n);
    if signed_cos.abs() <= 1e-15 {
        draw_unit_tangent_vector(s, v, rng);
        return;
    }
    if sin_gamma <= 0.0 {
        if signed_cos < 0.0 {
            for vj in v.iter_mut() {
                *vj = -*vj;
            }
        }
        return;
    }

    for _ in 0..16 {
        rng.fill_normal_f64(xi_buf);
        // Project xi orthogonal to s and to v (inside T_s S^D \cap v^perp):
        let dot_s = simd::dot(s, xi_buf);
        for j in 0..n {
            xi_buf[j] -= dot_s * s[j];
        }
        let dot_v = simd::dot(v, xi_buf);
        let mut perp_sq = 0.0_f64;
        for j in 0..n {
            let val = xi_buf[j] - dot_v * v[j];
            xi_buf[j] = val;
            perp_sq += val * val;
        }
        if perp_sq > 1e-24 && perp_sq.is_finite() {
            let scale_perp = sin_gamma / perp_sq.sqrt();
            for j in 0..n {
                v[j] = signed_cos * v[j] + scale_perp * xi_buf[j];
            }
            // Re-orthogonalize v against s and re-normalize to 1.0 to eliminate drift across steps.
            let rem_s = simd::dot(s, v);
            let mut v_sq = 0.0_f64;
            for j in 0..n {
                let val = v[j] - rem_s * s[j];
                v[j] = val;
                v_sq += val * val;
            }
            let inv_v = v_sq.sqrt().recip();
            for vj in v.iter_mut() {
                *vj *= inv_v;
            }
            return;
        }
    }
    draw_unit_tangent_vector(s, v, rng);
}

/// Adapter letting any `&dyn Target` be used via `LocalTargetEval` when `spawn_local_eval()` is
/// `None`.
struct DirectTargetEval<'a>(&'a dyn Target);

impl LocalTargetEval for DirectTargetEval<'_> {
    #[inline]
    fn dim(&self) -> usize {
        self.0.dim()
    }
    #[inline]
    fn log_density(&mut self, x: &[f64]) -> f64 {
        self.0.log_density(x)
    }
    #[inline]
    fn log_density_grad(&mut self, x: &[f64], grad: &mut [f64]) -> f64 {
        self.0.log_density_grad(x, grad)
    }
}

/// Minimal Hoffman–Gelman dual-averaging step-size adapter (strictly warmup-only).
struct DualAveraging {
    mu: f64,
    log_step_bar: f64,
    h_bar: f64,
    gamma: f64,
    t0: f64,
    kappa: f64,
    step_count: usize,
    target_accept: f64,
}

impl DualAveraging {
    fn new(init_step_size: f64, target_accept: f64) -> Self {
        let log_eps = init_step_size.ln();
        Self {
            mu: (10.0 * init_step_size).ln(),
            log_step_bar: log_eps,
            h_bar: 0.0,
            gamma: 0.05,
            t0: 10.0,
            kappa: 0.75,
            step_count: 0,
            target_accept,
        }
    }

    fn update(&mut self, accept_prob: f64) -> f64 {
        self.step_count += 1;
        let m = self.step_count as f64;
        let w = 1.0 / (m + self.t0);
        let a = if accept_prob.is_finite() {
            accept_prob.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.h_bar = (1.0 - w) * self.h_bar + w * (self.target_accept - a);
        let log_eps = (self.mu - (m.sqrt() / self.gamma) * self.h_bar).clamp(-8.0, 2.0);
        let m_k = m.powf(-self.kappa);
        self.log_step_bar = m_k * log_eps + (1.0 - m_k) * self.log_step_bar;
        log_eps.exp()
    }

    fn frozen_step_size(&self) -> f64 {
        if self.step_count == 0 {
            self.log_step_bar.exp()
        } else {
            self.log_step_bar.clamp(-8.0, 2.0).exp()
        }
    }
}

/// Estimate an initial stereographic chart `(mu, R)` from initial chain states (frozen before
/// production sampling).
fn estimate_initial_chart(init_states: &[Vec<f64>], dim: usize) -> Result<StereoChart, VNextError> {
    let n = init_states.len();
    if n == 0 {
        return StereoChart::isotropic(dim);
    }
    let mut center = vec![0.0; dim];
    for st in init_states {
        for (c, &v) in center.iter_mut().zip(st.iter()) {
            *c += v;
        }
    }
    let inv_n = 1.0 / (n as f64);
    for c in &mut center {
        *c *= inv_n;
    }
    let mut rms_sq = 0.0_f64;
    for st in init_states {
        for i in 0..dim {
            let diff = st[i] - center[i];
            rms_sq += diff * diff;
        }
    }
    let rms = (rms_sq * inv_n).sqrt();
    let default_r = (dim as f64).sqrt();
    let radius = if rms.is_finite() && rms > 0.25 {
        rms.clamp(0.5, 1e4)
    } else {
        default_r.max(1.0)
    };
    StereoChart::new(center, radius)
}

/// Opt-in `Spin+(D, 1)` stereographic conformal MAMS hook (`H2b`).
#[derive(Clone, Copy, Debug, Default)]
pub struct StereographicConformalMamsHook;

impl StereographicConformalMamsHook {
    /// Run `init_states.len()` independent deterministic chains of stereographic conformal MAMS.
    ///
    /// * Warmup performs dual-averaging step-size adaptation only, then **freezes** `(step_size,
    ///   chart)` before the first stationary draw.
    /// * Serial (`--no-default-features`, WASM) and parallel (`--features parallel`) executions
    ///   are bit-identical via counter-based `Philox-4x32-10` substreams.
    ///
    /// # Errors
    /// Returns [`VNextError::InvalidInput`] on invalid configuration/initial states, or
    /// [`VNextError::NoFinitePoint`] if any chain starts at a non-finite stereographic density.
    pub fn sample(
        target: &dyn Target,
        config: &StereographicMamsConfig,
        init_states: &[Vec<f64>],
    ) -> Result<StereographicMamsOutput, VNextError> {
        let dim = target.dim();
        config.validate(dim)?;
        if init_states.is_empty() {
            return Err(VNextError::InvalidInput(
                "StereographicConformalMamsHook::sample requires at least 1 initial chain state"
                    .to_owned(),
            ));
        }
        for (c, st) in init_states.iter().enumerate() {
            if st.len() != dim || !st.iter().all(|v| v.is_finite()) {
                return Err(VNextError::InvalidInput(format!(
                    "init_states[{c}] must have length {dim} with finite entries"
                )));
            }
        }

        let chart = match &config.chart {
            Some(c) => c.clone(),
            None => estimate_initial_chart(init_states, dim)?,
        };
        let n_chains = init_states.len();
        let (sin_gamma, cos_gamma) = config.refresh_angle.sin_cos();

        let per_chain: Vec<Result<(Vec<f64>, StereographicMamsChainStats), VNextError>> =
            par_map(n_chains, |chain_idx| {
                let mut boxed_local = target.spawn_local_eval();
                let mut direct = DirectTargetEval(target);
                let eval: &mut dyn LocalTargetEval = match boxed_local.as_deref_mut() {
                    Some(e) => e,
                    None => &mut direct,
                };

                let mut ws = StereoMamsWorkspace::new(dim);
                let mut grad_evals = 0_u64;

                stereo_inv_into(&chart, &init_states[chain_idx], &mut ws.s_cur);
                let mut lp_cur = eval_sphere_log_density_and_force(
                    &chart,
                    eval,
                    &ws.s_cur,
                    &mut ws.x_buf,
                    &mut ws.grad_x_buf,
                    &mut ws.force_cur,
                    &mut grad_evals,
                );
                if !lp_cur.is_finite() {
                    return Err(VNextError::NoFinitePoint(format!(
                        "chain {chain_idx} initial state has non-finite stereographic log-density"
                    )));
                }

                let mut init_rng = sampling::stream(
                    config.seed,
                    PhaseDomain::Pilot,
                    chain_idx as u64,
                    StreamTag::StereographicMams,
                    0,
                );
                draw_unit_tangent_vector(&ws.s_cur, &mut ws.v_cur, &mut init_rng);

                // Phase 1: Warmup (dual-averaging step-size adaptation, then hard freeze).
                let mut da = DualAveraging::new(config.init_step_size, config.target_accept);
                let mut step_size = config.init_step_size;
                for step in 0..config.n_warmup {
                    let mut rng = sampling::stream(
                        config.seed,
                        PhaseDomain::Pilot,
                        chain_idx as u64,
                        StreamTag::StereographicMams,
                        (step + 1) as u64,
                    );
                    let (_accepted, alpha, _divergent) = run_one_transition(
                        &chart,
                        eval,
                        step_size,
                        config.n_leapfrog,
                        config.rapidity_cap,
                        config.max_delta_e,
                        cos_gamma,
                        sin_gamma,
                        &mut lp_cur,
                        &mut ws,
                        &mut grad_evals,
                        &mut rng,
                    );
                    step_size = da.update(alpha);
                }

                // Freeze step size before stationary draws (zero post-warmup adaptation!).
                let frozen_step_size = if config.n_warmup > 0 {
                    da.frozen_step_size()
                } else {
                    config.init_step_size
                };

                // Phase 2: Stationary production sampling (zero heap allocations inside loop).
                let mut chain_draws = vec![0.0_f64; config.n_draws * dim];
                let mut n_accept = 0_usize;
                let mut n_divergences = 0_usize;
                for draw in 0..config.n_draws {
                    let mut rng = sampling::stream(
                        config.seed,
                        PhaseDomain::Production,
                        chain_idx as u64,
                        StreamTag::StereographicMams,
                        draw as u64,
                    );
                    let (accepted, _alpha, divergent) = run_one_transition(
                        &chart,
                        eval,
                        frozen_step_size,
                        config.n_leapfrog,
                        config.rapidity_cap,
                        config.max_delta_e,
                        cos_gamma,
                        sin_gamma,
                        &mut lp_cur,
                        &mut ws,
                        &mut grad_evals,
                        &mut rng,
                    );
                    if accepted {
                        n_accept += 1;
                    }
                    if divergent {
                        n_divergences += 1;
                    }
                    let dst = &mut chain_draws[draw * dim..(draw + 1) * dim];
                    let ok = stereo_fwd_into(&chart, &ws.s_cur, dst);
                    debug_assert!(ok, "accepted/initial stereographic state must remain off N");
                }

                let stats = StereographicMamsChainStats {
                    frozen_step_size,
                    accept_rate: (n_accept as f64) / (config.n_draws as f64),
                    n_divergences,
                    grad_evals,
                };
                Ok((chain_draws, stats))
            });

        let mut draws = Vec::with_capacity(n_chains * config.n_draws * dim);
        let mut chain_stats = Vec::with_capacity(n_chains);
        let mut total_grad_evals = 0_u64;
        let mut sum_acc = 0.0_f64;
        for res in per_chain {
            let (cd, st) = res?;
            total_grad_evals += st.grad_evals;
            sum_acc += st.accept_rate;
            draws.extend_from_slice(&cd);
            chain_stats.push(st);
        }

        Ok(StereographicMamsOutput {
            dim,
            n_chains,
            n_draws: config.n_draws,
            draws,
            frozen_chart: chart,
            chain_stats,
            mean_accept_rate: sum_acc / (n_chains as f64),
            total_grad_evals,
        })
    }
}

/// Run a single exact stereographic `MN2` transition + persistent partial tangent refresh.
///
/// Zero heap allocations. Returns `(accepted, alpha_prob, divergent)` where `divergent` is true
/// strictly for invalid/polar-cap/drift-violating rollouts or `|delta_h| > max_delta_e` (never
/// for normal exponential underflow of `exp(-delta_h)` inside the valid guard).
#[inline]
#[allow(clippy::too_many_arguments)]
fn run_one_transition<E: LocalTargetEval + ?Sized>(
    chart: &StereoChart,
    eval: &mut E,
    step_size: f64,
    n_leapfrog: usize,
    rapidity_cap: f64,
    max_delta_e: f64,
    cos_gamma: f64,
    sin_gamma: f64,
    lp_cur: &mut f64,
    ws: &mut StereoMamsWorkspace,
    grad_evals: &mut u64,
    rng: &mut Substream,
) -> (bool, f64, bool) {
    ws.s_prop.copy_from_slice(&ws.s_cur);
    ws.v_prop.copy_from_slice(&ws.v_cur);
    ws.force_prop.copy_from_slice(&ws.force_cur);

    let rollout = sphere_mn2_rollout(
        chart,
        eval,
        step_size,
        n_leapfrog,
        rapidity_cap,
        *lp_cur,
        ws,
        grad_evals,
    );

    let (accepted, alpha, divergent) = match rollout {
        Some((lp_prop, _log_jac, delta_h)) => {
            let is_div = !delta_h.is_finite() || delta_h.abs() > max_delta_e;
            let alpha = sym_guard_accept(max_delta_e, delta_h);
            let u = rng.uniform_f64();
            if !is_div && alpha > 0.0 && (alpha >= 1.0 || u < alpha) {
                ws.s_cur.copy_from_slice(&ws.s_prop);
                ws.v_cur.copy_from_slice(&ws.v_prop);
                ws.force_cur.copy_from_slice(&ws.force_prop);
                *lp_cur = lp_prop;
                (true, alpha, false)
            } else {
                (false, alpha, is_div)
            }
        }
        None => (false, 0.0, true),
    };

    // Post-transition unit-sphere normalization (strictly outside the reversible rollout!) so
    // ultra-long chains (10^5-10^6 draws) never accumulate IEEE-754 drift into permanent lockup.
    // Triggers only when drift exceeds 1e-12, refreshing (lp_cur, force_cur) for exact consistency.
    if accepted {
        let s_norm = simd::dot(&ws.s_cur, &ws.s_cur).sqrt();
        if s_norm.is_finite() && s_norm > 0.0 && (s_norm - 1.0).abs() > 1e-12 {
            let inv_s = s_norm.recip();
            for sj in &mut ws.s_cur {
                *sj *= inv_s;
            }
            let refreshed_lp = eval_sphere_log_density_and_force(
                chart,
                eval,
                &ws.s_cur,
                &mut ws.x_buf,
                &mut ws.grad_x_buf,
                &mut ws.force_cur,
                grad_evals,
            );
            if refreshed_lp.is_finite() {
                *lp_cur = refreshed_lp;
            }
        }
    }

    // Persistent non-reversible partial tangent refresh: keep v on accept, flip v -> -v on reject.
    let signed_cos = if accepted { cos_gamma } else { -cos_gamma };
    partial_tangent_refresh(
        &ws.s_cur,
        &mut ws.v_cur,
        &mut ws.xi_buf,
        signed_cos,
        sin_gamma,
        rng,
    );
    (accepted, alpha, divergent)
}

/// Converged-chain suitability verdict for opt-in stereographic compactification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum StereographicSuitability {
    /// Chains failed convergence checks (`max_rhat > threshold` or `min_ess < threshold`); do NOT
    /// trust tail-index estimates from un-converged chains.
    UnconvergedChains,
    /// Estimated tail index satisfies `nu_hat >= D` (compactified North-Pole density stays bounded)
    /// with detectable heavy tails (`median_excess_kurtosis > 0.08`).
    Recommended,
    /// Estimated tail index satisfies `nu_hat < D` (North-Pole density diverges; Euclidean or
    /// radial-bridge sampling is safer for tail variance).
    SubThresholdHeavyTail,
    /// Chains look light-tailed / near-Gaussian (`median_excess_kurtosis <= 0.08`); standard
    /// Euclidean HMC/MAMS is already optimal.
    NearGaussian,
}

/// Converged-chain tail-index diagnostic report returned by [`diagnose_converged_tail_index`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConvergedTailDiagnostic {
    /// Maximum rank-normalized split-`Rhat` across all `D` coordinates.
    pub max_rhat: f64,
    /// Minimum rank-normalized bulk ESS across all `D` coordinates.
    pub min_bulk_ess: f64,
    /// Coordinate-median excess kurtosis `median_j (m4_j / m2_j^2 - 3)`.
    pub median_excess_kurtosis: f64,
    /// Kurtosis-implied Student-t degrees of freedom `4 + 6 / median_excess_kurtosis` (`None` when
    /// `median_excess_kurtosis <= 0`).
    pub estimated_nu: Option<f64>,
    /// Suitability recommendation respecting the Yang et al. `nu >= D` threshold and strict
    /// convergence gating.
    pub suitability: StereographicSuitability,
}

/// Diagnose stereographic suitability strictly from **converged** chains (`max_rhat <= max_rhat_gate`
/// and `min_bulk_ess >= min_ess_gate`).
///
/// Expects `draws` laid out as `[chain][draw][coord]` (`len == n_chains * n_draws * dim`).
/// Explicitly refuses to recommend stereographic compactification on un-converged pilot chains.
///
/// # Errors
/// Returns [`VNextError::InvalidInput`] if `n_chains < 2`, `n_draws < 16`, `dim < 2`, or
/// `draws.len() != n_chains * n_draws * dim`.
pub fn diagnose_converged_tail_index(
    draws: &[f64],
    n_chains: usize,
    n_draws: usize,
    dim: usize,
    max_rhat_gate: f64,
    min_ess_gate: f64,
) -> Result<ConvergedTailDiagnostic, VNextError> {
    if n_chains < 2 || n_draws < 16 || dim < 2 || draws.len() != n_chains * n_draws * dim {
        return Err(VNextError::InvalidInput(format!(
            "diagnose_converged_tail_index expects n_chains >= 2, n_draws >= 16, dim >= 2, and len == C*N*D (got C={n_chains}, N={n_draws}, D={dim}, len={})",
            draws.len()
        )));
    }

    let mut ws = DiagnosticWorkspace::default();
    let mut param_buf = vec![0.0_f64; n_chains * n_draws];
    let mut max_rhat = 0.0_f64;
    let mut min_bulk_ess = f64::INFINITY;
    let mut excess_kurts = Vec::with_capacity(dim);
    let mut any_nonfinite_kurt = false;

    for j in 0..dim {
        for c in 0..n_chains {
            for t in 0..n_draws {
                param_buf[c * n_draws + t] = draws[(c * n_draws + t) * dim + j];
            }
        }
        let diag = ws.compute_contiguous(&param_buf, n_chains, n_draws);
        let rhat_val = diag.rhat.value;
        if !rhat_val.is_finite() {
            max_rhat = f64::INFINITY;
        } else if rhat_val > max_rhat {
            max_rhat = rhat_val;
        }
        if diag.ess_bulk < min_bulk_ess {
            min_bulk_ess = diag.ess_bulk;
        }

        // Scale-invariant, overflow-safe sample excess kurtosis for coordinate j:
        let n_tot = param_buf.len() as f64;
        let mean = param_buf.iter().sum::<f64>() / n_tot;
        if !mean.is_finite() {
            any_nonfinite_kurt = true;
            excess_kurts.push(0.0);
            continue;
        }
        let max_dev = param_buf
            .iter()
            .map(|&v| (v - mean).abs())
            .fold(0.0_f64, f64::max);
        let k_ex = if max_dev.is_finite() && max_dev > 0.0 {
            let inv_scale = max_dev.recip();
            let mut m2 = 0.0_f64;
            let mut m4 = 0.0_f64;
            for &v in &param_buf {
                let z = (v - mean) * inv_scale;
                let z2 = z * z;
                m2 += z2;
                m4 += z2 * z2;
            }
            m2 /= n_tot;
            m4 /= n_tot;
            let val = if m2 > 1e-24 {
                (m4 / (m2 * m2)) - 3.0
            } else {
                0.0
            };
            if val.is_finite() {
                val
            } else {
                any_nonfinite_kurt = true;
                0.0
            }
        } else {
            if !max_dev.is_finite() {
                any_nonfinite_kurt = true;
            }
            0.0
        };
        excess_kurts.push(k_ex);
    }

    excess_kurts.sort_unstable_by(f64::total_cmp);
    let median_excess_kurtosis = if dim % 2 == 1 {
        excess_kurts[dim / 2]
    } else {
        0.5 * (excess_kurts[dim / 2 - 1] + excess_kurts[dim / 2])
    };
    let estimated_nu = if !any_nonfinite_kurt && median_excess_kurtosis > 1e-9 {
        Some(4.0 + 6.0 / median_excess_kurtosis)
    } else {
        None
    };

    let converged = !any_nonfinite_kurt
        && max_rhat.is_finite()
        && max_rhat <= max_rhat_gate
        && min_bulk_ess.is_finite()
        && min_bulk_ess >= min_ess_gate;

    let suitability = if !converged {
        StereographicSuitability::UnconvergedChains
    } else if median_excess_kurtosis <= 0.08 {
        StereographicSuitability::NearGaussian
    } else {
        match estimated_nu {
            Some(nu) if nu >= (dim as f64) => StereographicSuitability::Recommended,
            Some(_) => StereographicSuitability::SubThresholdHeavyTail,
            None => StereographicSuitability::NearGaussian,
        }
    };

    Ok(ConvergedTailDiagnostic {
        max_rhat,
        min_bulk_ess,
        median_excess_kurtosis,
        estimated_nu,
        suitability,
    })
}

/// Classify stereographic suitability from an analytical two-radius radial score probe
/// ([`crate::cascade::heavy_tail_probe::probe_affine_radial_score`]).
///
/// Respects Cascade's existing `FrozenStudentImh` niche (`is_elliptical_student_t && nu <= 12`):
/// recommends stereographic compactification specifically for moderate-to-heavy polynomial tails
/// `nu in [D / 2, 4.5 * D]` above [`MAX_ELLIPTICAL_IMH_NU`], or non-elliptical heavy tails
/// (`is_heavy_tailed && !is_elliptical_student_t`) with `nu >= D / 2`. Returns
/// [`StereographicSuitability::NearGaussian`] for `dim < 2` (stereographic `S^D` requires `D >= 2`).
pub fn stereographic_suitability_from_probe(
    probe: &HeavyTailProbeResult,
    dim: usize,
) -> StereographicSuitability {
    if dim < 2 || !probe.is_heavy_tailed {
        return StereographicSuitability::NearGaussian;
    }
    let Some(nu) = probe.nu_hat.filter(|v| v.is_finite() && *v > 0.0) else {
        return StereographicSuitability::SubThresholdHeavyTail;
    };
    let d_f = dim as f64;
    if probe.is_elliptical_student_t && nu <= MAX_ELLIPTICAL_IMH_NU {
        return if nu < d_f {
            StereographicSuitability::SubThresholdHeavyTail
        } else {
            StereographicSuitability::Recommended
        };
    }
    if nu >= 0.5 * d_f && nu <= 4.5 * d_f {
        StereographicSuitability::Recommended
    } else if nu < 0.5 * d_f {
        StereographicSuitability::SubThresholdHeavyTail
    } else {
        StereographicSuitability::NearGaussian
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::target::{FnTarget, TargetEvaluator};
    use numenomics_algo::mams::{MamsConfig, run_mams_chain};

    /// Correlated multivariate Student-t target:
    ///   Sigma_ij = rho^|i - j|,  log pi(x) = -((nu + D)/2) * log(1 + (x^T Sigma^{-1} x) / nu)
    /// Using the exact tridiagonal precision of an AR(1) correlation matrix:
    ///   (Sigma^{-1})_{0,0} = (Sigma^{-1})_{D-1,D-1} = 1 / (1 - rho^2)
    ///   (Sigma^{-1})_{i,i} = (1 + rho^2) / (1 - rho^2) for 0 < i < D-1
    ///   (Sigma^{-1})_{i,i+1} = -rho / (1 - rho^2)
    #[derive(Clone, Debug)]
    struct CorrelatedStudentTTarget {
        dim: usize,
        nu: f64,
        rho: f64,
    }

    impl CorrelatedStudentTTarget {
        fn quad_and_prec_mul(&self, x: &[f64], p_x: &mut [f64]) -> f64 {
            let d = self.dim;
            let inv_omr2 = 1.0 / (1.0 - self.rho * self.rho);
            let diag_mid = (1.0 + self.rho * self.rho) * inv_omr2;
            let off = -self.rho * inv_omr2;
            let mut q = 0.0_f64;
            for i in 0..d {
                let mut val = if i == 0 || i + 1 == d {
                    inv_omr2 * x[i]
                } else {
                    diag_mid * x[i]
                };
                if i > 0 {
                    val += off * x[i - 1];
                }
                if i + 1 < d {
                    val += off * x[i + 1];
                }
                p_x[i] = val;
                q += x[i] * val;
            }
            q
        }

        fn true_marginal_variance(&self) -> f64 {
            self.nu / (self.nu - 2.0)
        }
    }

    impl Target for CorrelatedStudentTTarget {
        fn dim(&self) -> usize {
            self.dim
        }

        fn log_density(&self, x: &[f64]) -> f64 {
            let mut px = vec![0.0; self.dim];
            let q = self.quad_and_prec_mul(x, &mut px);
            -0.5 * (self.nu + self.dim as f64) * (1.0 + q / self.nu).ln()
        }

        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let q = self.quad_and_prec_mul(x, grad);
            let denom = self.nu + q;
            let factor = -(self.nu + self.dim as f64) / denom;
            for g in grad.iter_mut() {
                *g *= factor;
            }
            -0.5 * (self.nu + self.dim as f64) * (1.0 + q / self.nu).ln()
        }
    }

    #[test]
    fn test_stereographic_bijection_roundtrip_and_unit_sphere_fp64() {
        for dim in [2, 8, 32] {
            let center: Vec<f64> = (0..dim).map(|i| 0.3 * (i as f64) - 1.0).collect();
            let scale: Vec<f64> = (0..dim).map(|i| 0.5 + 0.25 * ((i % 5) as f64)).collect();
            let chart = StereoChart::with_scale(center, scale, 2.75).unwrap();
            let x: Vec<f64> = (0..dim)
                .map(|i| ((i as f64) * 1.37).sin() * 4.2 + 0.5)
                .collect();
            let mut s = vec![0.0; dim + 1];
            let mut x_rt = vec![0.0; dim];

            stereo_inv_into(&chart, &x, &mut s);
            let s_norm_sq = simd::dot(&s, &s);
            assert!(
                (s_norm_sq - 1.0).abs() < 1e-14,
                "dim={dim}: ||s||^2 = {s_norm_sq}"
            );
            assert!(s[dim] < 1.0);
            assert!(stereo_fwd_into(&chart, &s, &mut x_rt));

            let max_err = x
                .iter()
                .zip(x_rt.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(max_err < 1e-12, "dim={dim}: roundtrip err = {max_err}");
        }
    }

    #[test]
    fn test_sphere_pushforward_force_matches_finite_difference_on_tangent_space() {
        let target = CorrelatedStudentTTarget {
            dim: 8,
            nu: 12.0,
            rho: 0.6,
        };
        let chart = StereoChart::with_scale(
            vec![0.2; 8],
            vec![0.7, 1.3, 2.1, 0.5, 1.8, 0.9, 1.4, 2.5],
            3.1,
        )
        .unwrap();
        let x = vec![0.5, -1.2, 0.8, 0.1, -0.7, 1.4, -0.3, 0.9];
        let mut s = vec![0.0; 9];
        stereo_inv_into(&chart, &x, &mut s);

        let mut eval = DirectTargetEval(&target);
        let mut x_buf = vec![0.0; 8];
        let mut g_buf = vec![0.0; 8];
        let mut force = vec![0.0; 9];
        let mut evals = 0_u64;
        let _lp0 = eval_sphere_log_density_and_force(
            &chart, &mut eval, &s, &mut x_buf, &mut g_buf, &mut force, &mut evals,
        );
        assert!(
            simd::dot(&s, &force).abs() < 1e-13,
            "force must be tangent to S^D"
        );

        // Verify directional derivative along random tangent directions v in T_s^1 S^D:
        //   d/dt log pi_S(cos(t) s + sin(t) v)|_{t=0} == (D - 1) * <force, v>
        let mut rng = sampling::stream(
            77,
            PhaseDomain::Production,
            0,
            StreamTag::StereographicMams,
            0,
        );
        let mut v = vec![0.0; 9];
        let eps = 1e-6;
        for _ in 0..8 {
            draw_unit_tangent_vector(&s, &mut v, &mut rng);
            let mut sp = s.clone();
            let mut vp = v.clone();
            geodesic_drift_inplace(eps, &mut sp, &mut vp);
            let mut xp = vec![0.0; 8];
            assert!(stereo_fwd_into(&chart, &sp, &mut xp));
            let lp_p =
                stereo_pushforward_log_density(target.log_density(&xp), 8, chart.radius, sp[8]);

            let mut sm = s.clone();
            let mut vm = v.clone();
            geodesic_drift_inplace(-eps, &mut sm, &mut vm);
            let mut xm = vec![0.0; 8];
            assert!(stereo_fwd_into(&chart, &sm, &mut xm));
            let lp_m =
                stereo_pushforward_log_density(target.log_density(&xm), 8, chart.radius, sm[8]);

            let fd = (lp_p - lp_m) / (2.0 * eps);
            let analytic = 7.0 * simd::dot(&force, &v);
            assert!(
                (fd - analytic).abs() < 1e-7,
                "directional deriv mismatch: fd={fd}, analytic={analytic}"
            );
        }
    }

    #[test]
    fn test_sphere_mn2_rollout_exact_reversibility_and_detailed_balance_fp64() {
        let dim = 10;
        let target = CorrelatedStudentTTarget {
            dim,
            nu: 16.0,
            rho: 0.6,
        };
        let chart = StereoChart::with_scale(
            vec![0.1; dim],
            (0..dim).map(|i| 0.6 + 0.15 * (i as f64)).collect(),
            3.2,
        )
        .unwrap();
        let x0: Vec<f64> = (0..dim).map(|i| 0.4 * ((i as f64) - 4.5)).collect();

        let mut ws_fwd = StereoMamsWorkspace::new(dim);
        let mut eval = DirectTargetEval(&target);
        let mut grad_evals = 0_u64;

        stereo_inv_into(&chart, &x0, &mut ws_fwd.s_prop);
        let mut rng = sampling::stream(
            101,
            PhaseDomain::Production,
            0,
            StreamTag::StereographicMams,
            0,
        );
        draw_unit_tangent_vector(&ws_fwd.s_prop, &mut ws_fwd.v_prop, &mut rng);

        let s0 = ws_fwd.s_prop.clone();
        let v0 = ws_fwd.v_prop.clone();
        let lp0 = eval_sphere_log_density_and_force(
            &chart,
            &mut eval,
            &ws_fwd.s_prop,
            &mut ws_fwd.x_buf,
            &mut ws_fwd.grad_x_buf,
            &mut ws_fwd.force_prop,
            &mut grad_evals,
        );

        let h = 0.28;
        let n_leapfrog = 5;
        let (lp1, log_j_fwd, dh_fwd) = sphere_mn2_rollout(
            &chart,
            &mut eval,
            h,
            n_leapfrog,
            DEFAULT_RAPIDITY_CAP,
            lp0,
            &mut ws_fwd,
            &mut grad_evals,
        )
        .expect("forward rollout finite");

        // Verify exact T_1 S^D preservation
        assert!((simd::dot(&ws_fwd.s_prop, &ws_fwd.s_prop) - 1.0).abs() < 1e-12);
        assert!((simd::dot(&ws_fwd.v_prop, &ws_fwd.v_prop) - 1.0).abs() < 1e-12);
        assert!(simd::dot(&ws_fwd.s_prop, &ws_fwd.v_prop).abs() < 1e-12);

        // Time-reverse: (s_1, -v_1) -> rollout -> flip velocity -> must recover (s_0, v_0)
        let mut ws_rev = StereoMamsWorkspace::new(dim);
        ws_rev.s_prop.copy_from_slice(&ws_fwd.s_prop);
        for (dst, &src) in ws_rev.v_prop.iter_mut().zip(ws_fwd.v_prop.iter()) {
            *dst = -src;
        }
        ws_rev.force_prop.copy_from_slice(&ws_fwd.force_prop);

        let (_lp_back, log_j_rev, dh_rev) = sphere_mn2_rollout(
            &chart,
            &mut eval,
            h,
            n_leapfrog,
            DEFAULT_RAPIDITY_CAP,
            lp1,
            &mut ws_rev,
            &mut grad_evals,
        )
        .expect("reverse rollout finite");

        let s_inv_err = s0
            .iter()
            .zip(ws_rev.s_prop.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let v_inv_err = v0
            .iter()
            .zip(ws_rev.v_prop.iter())
            .map(|(a, b)| (a + b).abs())
            .fold(0.0_f64, f64::max);
        assert!(s_inv_err < 1e-11, "s involution err = {s_inv_err}");
        assert!(v_inv_err < 1e-11, "v involution err = {v_inv_err}");
        assert!(
            (log_j_fwd + log_j_rev).abs() < 1e-11,
            "logJ antisymmetry err = {}",
            (log_j_fwd + log_j_rev).abs()
        );
        assert!(
            (dh_fwd + dh_rev).abs() < 1e-11,
            "deltaH antisymmetry err = {}",
            (dh_fwd + dh_rev).abs()
        );

        // Exact detailed balance identity (`sphereMn2Rollout_symGuard_detailed_balance`):
        let lhs = lp0.exp() * sym_guard_accept(MAX_DELTA_E, dh_fwd);
        let rhs = lp1.exp() * log_j_fwd.exp() * sym_guard_accept(MAX_DELTA_E, dh_rev);
        let rel_err = (lhs - rhs).abs() / lhs.abs().max(1e-30);
        assert!(rel_err < 1e-11, "detailed balance rel err = {rel_err}");
    }

    #[test]
    fn test_second_order_mn2_energy_scaling_o_h3() {
        let dim = 8;
        let target = CorrelatedStudentTTarget {
            dim,
            nu: 20.0,
            rho: 0.5,
        };
        let chart = StereoChart::isotropic(dim).unwrap();
        let x0 = vec![0.3, -0.5, 0.7, -0.2, 0.4, -0.6, 0.1, 0.8];

        let run_dh = |h: f64| -> f64 {
            let mut ws = StereoMamsWorkspace::new(dim);
            let mut eval = DirectTargetEval(&target);
            let mut grad_evals = 0_u64;
            stereo_inv_into(&chart, &x0, &mut ws.s_prop);
            let mut rng = sampling::stream(
                333,
                PhaseDomain::Production,
                0,
                StreamTag::StereographicMams,
                0,
            );
            draw_unit_tangent_vector(&ws.s_prop, &mut ws.v_prop, &mut rng);
            let lp0 = eval_sphere_log_density_and_force(
                &chart,
                &mut eval,
                &ws.s_prop,
                &mut ws.x_buf,
                &mut ws.grad_x_buf,
                &mut ws.force_prop,
                &mut grad_evals,
            );
            let (_, _, dh) = sphere_mn2_rollout(
                &chart,
                &mut eval,
                h,
                1,
                DEFAULT_RAPIDITY_CAP,
                lp0,
                &mut ws,
                &mut grad_evals,
            )
            .unwrap();
            dh.abs()
        };

        let dh_coarse = run_dh(0.10);
        let dh_fine = run_dh(0.05);
        // Palindromic MN2 has local energy error at most O(h^3) (ratio >= 8x when halving h;
        // on smooth radial densities the leading h^3 term nearly cancels, yielding up to ~32x).
        let ratio = dh_coarse / dh_fine.max(1e-16);
        assert!(
            ratio >= 7.0 && dh_fine < 1e-6,
            "expected >= O(h^3) local MN2 scaling (ratio >= 7, fine < 1e-6), got ratio={ratio} (coarse={dh_coarse}, fine={dh_fine})"
        );
    }

    #[test]
    fn test_stereographic_suitability_from_probe_niches() {
        let mut p_gauss = HeavyTailProbeResult::none();
        assert_eq!(
            stereographic_suitability_from_probe(&p_gauss, 32),
            StereographicSuitability::NearGaussian
        );

        p_gauss.is_heavy_tailed = true;
        p_gauss.is_elliptical_student_t = true;
        p_gauss.nu_hat = Some(4.0);
        assert_eq!(
            stereographic_suitability_from_probe(&p_gauss, 32),
            StereographicSuitability::SubThresholdHeavyTail
        );

        let mut p_mod = HeavyTailProbeResult::none();
        p_mod.is_heavy_tailed = true;
        p_mod.is_elliptical_student_t = false;
        p_mod.nu_hat = Some(24.0);
        assert_eq!(
            stereographic_suitability_from_probe(&p_mod, 32),
            StereographicSuitability::Recommended
        );
    }

    #[test]
    fn test_student_t_32d_nu_sweep_and_converged_tail_diagnostic() {
        // Verify exact convergence across all 4 Phase 3 Student-t 32D regimes (nu = 3, 16, 32, 40)
        // AND verify ConvergedTailDiagnostic classifies converged vs un-converged chains cleanly.
        let dim = 32;
        for (nu, expected_suit) in [
            (3.0, StereographicSuitability::SubThresholdHeavyTail),
            (16.0, StereographicSuitability::SubThresholdHeavyTail),
            (32.0, StereographicSuitability::Recommended),
            (40.0, StereographicSuitability::Recommended),
        ] {
            let target = CorrelatedStudentTTarget { dim, nu, rho: 0.6 };
            let init_states: Vec<Vec<f64>> = (0..4)
                .map(|c| {
                    let mut rng = sampling::stream(
                        500 + nu as u64,
                        PhaseDomain::Pilot,
                        c,
                        StreamTag::Proposal,
                        0,
                    );
                    (0..dim).map(|_| rng.normal_f64() * 0.5).collect()
                })
                .collect();
            let cfg = StereographicMamsConfig {
                n_warmup: 150,
                n_draws: 400,
                n_leapfrog: 4,
                init_step_size: 0.25,
                target_accept: 0.80,
                refresh_angle: 0.45,
                chart: Some(StereoChart::isotropic(dim).unwrap()),
                seed: 2027 + nu as u64,
                ..StereographicMamsConfig::default()
            };
            let out = StereographicConformalMamsHook::sample(&target, &cfg, &init_states).unwrap();
            assert!(
                out.mean_accept_rate > 0.45 && out.mean_accept_rate < 0.98,
                "nu={nu}: accept_rate={}",
                out.mean_accept_rate
            );

            let diag = diagnose_converged_tail_index(&out.draws, 4, 400, dim, 1.05, 80.0).unwrap();
            assert!(
                diag.max_rhat <= 1.05,
                "nu={nu}: expected Rhat <= 1.05, got {}",
                diag.max_rhat
            );
            assert!(
                diag.min_bulk_ess >= 150.0,
                "nu={nu}: expected min_bulk_ess >= 150, got {}",
                diag.min_bulk_ess
            );
            // At nu >= 32, check marginal variance accuracy against exact nu / (nu - 2)
            if nu >= 32.0 {
                let true_var = target.true_marginal_variance();
                let mut mean_var = 0.0;
                for j in 0..dim {
                    let mut s1 = 0.0;
                    let mut s2 = 0.0;
                    for c in 0..4 {
                        for t in 0..400 {
                            let v = out.draw(c, t)[j];
                            s1 += v;
                            s2 += v * v;
                        }
                    }
                    let n = 1600.0;
                    let m = s1 / n;
                    mean_var += (s2 / n) - m * m;
                }
                mean_var /= dim as f64;
                assert!(
                    (mean_var - true_var).abs() < 0.15,
                    "nu={nu}: mean_var={mean_var:.3} vs true={true_var:.3}"
                );
            }
            // Verify diagnostic never claims Recommended on nu=3 (sub-threshold heavy tail)
            if nu == 3.0 {
                assert_eq!(diag.suitability, expected_suit);
            }
        }

        // Verify un-converged synthetic chains strictly return UnconvergedChains (never auto-route!)
        let mut bad_draws = vec![0.0; 2 * 32 * 4];
        for t in 0..32 {
            for j in 0..4 {
                bad_draws[t * 4 + j] = -10.0 + 0.01 * (t as f64);
                bad_draws[(32 + t) * 4 + j] = 10.0 + 0.01 * (t as f64);
            }
        }
        let bad_diag = diagnose_converged_tail_index(&bad_draws, 2, 32, 4, 1.05, 50.0).unwrap();
        assert_eq!(
            bad_diag.suitability,
            StereographicSuitability::UnconvergedChains
        );
    }

    #[test]
    fn test_pure_rust_comparison_vs_euclidean_mams_on_student_t_32d_nu40() {
        // Fair pure-Rust comparison: StereographicConformalMamsHook vs numenomics-algo Euclidean MAMS
        // on correlated Student-t 32D (nu = 40 >= D = 32, rho = 0.6).
        let dim = 32;
        let target = CorrelatedStudentTTarget {
            dim,
            nu: 40.0,
            rho: 0.6,
        };
        let init_states: Vec<Vec<f64>> = (0..4)
            .map(|c| {
                let mut rng = sampling::stream(9001, PhaseDomain::Pilot, c, StreamTag::Proposal, 0);
                (0..dim).map(|_| rng.normal_f64() * 0.5).collect()
            })
            .collect();

        let stereo_cfg = StereographicMamsConfig {
            n_warmup: 150,
            n_draws: 400,
            n_leapfrog: 4,
            init_step_size: 0.25,
            target_accept: 0.80,
            refresh_angle: 0.45,
            chart: Some(StereoChart::isotropic(dim).unwrap()),
            seed: 9001,
            ..StereographicMamsConfig::default()
        };
        let t0 = std::time::Instant::now();
        let stereo_out =
            StereographicConformalMamsHook::sample(&target, &stereo_cfg, &init_states).unwrap();
        let stereo_ms = t0.elapsed().as_secs_f64() * 1e3;
        let stereo_diag =
            diagnose_converged_tail_index(&stereo_out.draws, 4, 400, dim, 1.05, 100.0).unwrap();

        let mams_cfg = MamsConfig {
            n_warmup: 150,
            n_draws: 400,
            ..MamsConfig::default()
        };
        let mut euc_flat = vec![0.0_f64; 4 * 400 * dim];
        let t1 = std::time::Instant::now();
        for c in 0..4 {
            let mut eval = TargetEvaluator::new(&target);
            let out =
                run_mams_chain(&mut eval, &init_states[c], &mams_cfg, 9001, c as u32).unwrap();
            for t in 0..400 {
                for j in 0..dim {
                    euc_flat[(c * 400 + t) * dim + j] = out.draws[t * dim + j];
                }
            }
        }
        let euc_ms = t1.elapsed().as_secs_f64() * 1e3;
        let euc_diag = diagnose_converged_tail_index(&euc_flat, 4, 400, dim, 1.05, 100.0).unwrap();

        eprintln!(
            "[student_t_32d_nu40 pure-Rust] StereoMAMS: Rhat={:.4} minESS={:.1} acc={:.3} evals={} time={:.2}ms | EucMAMS: Rhat={:.4} minESS={:.1} time={:.2}ms",
            stereo_diag.max_rhat,
            stereo_diag.min_bulk_ess,
            stereo_out.mean_accept_rate,
            stereo_out.total_grad_evals,
            stereo_ms,
            euc_diag.max_rhat,
            euc_diag.min_bulk_ess,
            euc_ms
        );

        assert!(
            stereo_diag.max_rhat <= 1.03 && stereo_diag.min_bulk_ess >= 300.0,
            "stereographic MAMS should converge cleanly on student_t_32d_nu40: {stereo_diag:?} (grad_evals={})",
            stereo_out.total_grad_evals
        );
        assert!(
            euc_diag.max_rhat.is_finite() && euc_diag.min_bulk_ess > 0.0,
            "euclidean MAMS baseline should produce valid diagnostics: {euc_diag:?}"
        );
    }

    #[test]
    fn test_deterministic_seed_reproducibility_and_rejects_1d() {
        let target_1d = FnTarget::new(
            1,
            |x| -0.5 * x[0] * x[0],
            |x, g| {
                g[0] = -x[0];
                -0.5 * x[0] * x[0]
            },
        );
        assert!(
            StereographicConformalMamsHook::sample(
                &target_1d,
                &StereographicMamsConfig::default(),
                &[vec![0.0]],
            )
            .is_err()
        );

        let target_4d = FnTarget::new(
            4,
            |x| -0.5 * x.iter().map(|v| v * v).sum::<f64>(),
            |x, g| {
                let mut lp = 0.0;
                for i in 0..4 {
                    g[i] = -x[i];
                    lp -= 0.5 * x[i] * x[i];
                }
                lp
            },
        );
        let cfg = StereographicMamsConfig {
            n_warmup: 20,
            n_draws: 30,
            seed: 12345,
            ..StereographicMamsConfig::default()
        };
        let init = vec![vec![0.1, -0.2, 0.3, -0.4], vec![-0.3, 0.2, -0.1, 0.5]];
        let a = StereographicConformalMamsHook::sample(&target_4d, &cfg, &init).unwrap();
        let b = StereographicConformalMamsHook::sample(&target_4d, &cfg, &init).unwrap();
        assert_eq!(a.draws, b.draws, "Philox determinism must be bit-identical");
    }

    #[test]
    fn test_p2_guards_scale_logdet_small_cap_overflow_and_diagnostics_edges() {
        // 1. Exact non-unit-scale pushforward log-density includes sum_i ln(scale_i)
        let target = CorrelatedStudentTTarget {
            dim: 4,
            nu: 12.0,
            rho: 0.4,
        };
        let scale = vec![0.5, 2.0, 3.0, 1.5];
        let chart =
            StereoChart::with_scale(vec![0.1, -0.2, 0.3, -0.4], scale.clone(), 2.5).unwrap();
        let x = vec![0.4, -0.7, 1.1, 0.2];
        let mut s = vec![0.0; 5];
        stereo_inv_into(&chart, &x, &mut s);
        let mut eval = DirectTargetEval(&target);
        let mut x_buf = vec![0.0; 4];
        let mut g_buf = vec![0.0; 4];
        let mut f_buf = vec![0.0; 5];
        let mut evals = 0_u64;
        let lp_s = eval_sphere_log_density_and_force(
            &chart, &mut eval, &s, &mut x_buf, &mut g_buf, &mut f_buf, &mut evals,
        );
        let expected_lp_s = target.log_density(&x)
            + scale.iter().map(|v| v.ln()).sum::<f64>()
            + 4.0 * (2.5_f64.ln() - (1.0 - s[4]).ln());
        assert!(
            (lp_s - expected_lp_s).abs() < 1e-12,
            "non-unit scale logdet mismatch: got {lp_s}, expected {expected_lp_s}"
        );

        // 2. Small rapidity_cap < SMALL_RAPIDITY_THRESHOLD must still cap the kick!
        let force = vec![1.0, 0.0, 0.0, 0.0, 0.0];
        let mut v = vec![0.0, 1.0, 0.0, 0.0, 0.0];
        let mut p_buf = vec![0.0; 5];
        let lj = sphere_mobius_kick_inplace(4, &force, 1e-8, 5e-7, &mut v, &mut p_buf);
        assert!(lj.is_finite());
        let expected_p0 = (0.5 * 1e-8_f64).tanh();
        assert!(
            (p_buf[0] - expected_p0).abs() < 1e-15,
            "small cap bypassed: p0={}, expected={expected_p0}",
            p_buf[0]
        );

        // 3. Overflow in |delta| * ||f|| -> +inf must apply capped rapidity, NOT identity!
        let mut v_ov = vec![0.0, 1.0, 0.0, 0.0, 0.0];
        let lj_ov = sphere_mobius_kick_inplace(4, &force, 4.0, 1e308, &mut v_ov, &mut p_buf);
        assert!(lj_ov.is_finite());
        assert!(
            (p_buf[0] - 2.0_f64.tanh()).abs() < 1e-14,
            "overflow kick fell back to identity: p0={}",
            p_buf[0]
        );

        // 4. Symmetric start-state drift guard: invalid start state must be rejected before loop
        let mut ws = StereoMamsWorkspace::new(4);
        ws.s_prop.copy_from_slice(&s);
        ws.s_prop[0] += 1e-6; // violates MANIFOLD_DRIFT_TOL = 1e-10
        ws.v_prop.copy_from_slice(&[0.0, 1.0, 0.0, 0.0, 0.0]);
        assert!(
            sphere_mn2_rollout(&chart, &mut eval, 0.1, 2, 8.0, lp_s, &mut ws, &mut evals).is_none(),
            "rollout must reject out-of-tolerance starting state symmetrically"
        );

        // 5. Diagnostics edge cases: dim==1 rejected, extreme 1e150 draws don't overflow kurtosis,
        //    malformed nu_hat=NaN/Inf handled cleanly, non-finite center & cap > MAX rejected.
        assert!(diagnose_converged_tail_index(&vec![0.0; 64], 2, 32, 1, 1.05, 10.0).is_err());
        let mut extreme = vec![0.0; 2 * 32 * 2];
        let mut rng = sampling::stream(88, PhaseDomain::Production, 0, StreamTag::Proposal, 0);
        for v in &mut extreme {
            *v = rng.normal_f64() * 1e150;
        }
        let ex_diag = diagnose_converged_tail_index(&extreme, 2, 32, 2, 1.5, 1.0).unwrap();
        assert!(ex_diag.median_excess_kurtosis.is_finite());

        let mut p_nan = HeavyTailProbeResult::none();
        p_nan.is_heavy_tailed = true;
        p_nan.nu_hat = Some(f64::NAN);
        assert_eq!(
            stereographic_suitability_from_probe(&p_nan, 8),
            StereographicSuitability::SubThresholdHeavyTail
        );
        assert_eq!(
            stereographic_suitability_from_probe(&p_nan, 1),
            StereographicSuitability::NearGaussian
        );

        let mut bad_cfg = StereographicMamsConfig::default();
        bad_cfg.chart = Some(StereoChart {
            center: vec![f64::NAN, 0.0],
            scale: vec![1.0, 1.0],
            radius: 1.0,
        });
        assert!(bad_cfg.validate(2).is_err());
        let bad_cap = StereographicMamsConfig {
            rapidity_cap: MAX_RAPIDITY_CAP + 1.0,
            ..StereographicMamsConfig::default()
        };
        assert!(bad_cap.validate(2).is_err());
    }
}
