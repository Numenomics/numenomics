//! Stage-0 / Layer-2 Lean-backed `guarded` semi-BYM2 spatial transport
//! (`Cascade.Transforms.GuardedRoot`, `GuardedTransport`, `PriorWarps`).
//!
//! Scope: **offset-only** BYM2 spatial models (`offset[i] + beta0 + sigma * (sqrt(1 - rho) * theta[i] + sqrt(rho / c) * phi[i])`)
//! with direct scalar global coordinates `(beta0, log sigma, logit rho)`. Models with per-node
//! regression covariates or compound/coupled global expressions decline cleanly with zero state
//! leakage.
//!
//! Wraps any [`Target`] with an exact, globally invertible joint diffeomorphism over
//! `(globals, phi[0..N], theta[0..N])`:
//!
//! 1. **Frozen precision root & exact forward inverse-transpose (`GuardedRoot` +
//!    `GuardedTransport.precisionRoot_forward`):**
//!    At calibrated reference `(sigma_0, rho_0)`, factors the AMD-ordered grounded graph
//!    Laplacian `P_0 = Pi (L_G + diag(d_ref)) Pi^T = L_0 L_0^T` ONCE, computes
//!    `v = sqrt(kappa) L_0^{-1} 1`, `q = v^T v`, `alpha = 1 / (sqrt(1 + q) + 1)`, and
//!    `beta = alpha / sqrt(1 + q)`. The forward transport matrix is
//!    `A = (R_root^{-1})^T = Pi^T L_0^{-T} (I - beta v v^T) Pi`, yielding spatial covariance
//!    `s^2 Q_0^{-1}` (NOT `s^2 Q_0`) and exact `log |det A| = -0.5 ln(1 + q) - sum ln L_{0,ii}`.
//! 2. **Live conditional `theta` elimination (`GuardedTransport.map_guardedSemi_joint`):**
//!    Given live `(beta0, sigma, rho)` with `a = sigma sqrt(1 - rho)`, `b = sigma sqrt(rho / c)`,
//!    and `d_i = 1 + a^2 w_i >= 1`, sets
//!    `theta_i = a w_i (y_tilde_i - beta0 - b phi_i) / d_i + z'_i / sqrt(d_i)`
//!    with exact `O(N)` log-Jacobian `-0.5 sum ln d_i`.
//! 3. **Three cheap `O(N)` `guarded` pieces:**
//!    - Volume scalar `s(sigma, rho) > 0` combining exact Takahashi diagonal precision match
//!      `p_{0,i} = (Q_0^{-1})_{ii}^{-1} - lambda_{0,i} > 0` with a `C^2` cubic spline residual
//!      along `psi = arcsin(sqrt(rho)) in [0, pi/2]` matching exact `-0.5/N (log det Q - log det Q_0)`.
//!    - Mandatory `Beta(1/2, 1/2)` warp `rho = sin^2(pi/2 * Phi(u_rho))`
//!      (`PriorWarps.betaHalfWarp_logJacobian`) with cancellation-free tail arithmetic for both
//!      `u_rho <= 0` and `u_rho > 0` (avoiding `sigmoid(z) == 1.0` support truncation at large
//!      `logit rho`).
//!    - `C^2` natural cubic spline `phi` shift `shift(beta0, psi) = m_0(psi) + (beta0 - beta0_ref) m_1(psi)`
//!      tabulated along `psi in [0, pi/2]` (analytic at both `rho -> 0+` and `rho -> 1-`).
//! 4. **Fail-closed Laplace heuristic fallback gate:**
//!    Declines cleanly (falling back to baseline with zero state leakage) when the deterministic
//!    sparse Laplace marginal heuristic estimates `sd(log sigma) > 0.25`
//!    ([`MAX_PILOT_LOG_SIGMA_SD`]), when any Laplace curvature/profile probe fails or is
//!    non-finite, or when any structural, range-proof, graph-connectivity, certificate, or
//!    probe-point audit check fails.

#![forbid(unsafe_code)]

use core::cell::RefCell;
use core::f64::consts::{FRAC_PI_2, PI};
use std::sync::Arc;

use numenomics_cert::{
    GuardedBym2AuditPoint, RULE_TRANSPORT_GUARDED_BYM2, SparseGaussianTransportCert,
    THEOREM_GUARDED_TRANSPORT_JOINT, audit_guarded_bym2_transport_point,
    verify_sparse_gaussian_transport_cert,
};
use numenomics_core::oracle::NormalizationProvenance;
use numenomics_core::special::{normal_cdf, normal_quantile};
use numenomics_core::{simd, vmath};
use numenomics_ir::sparse_gaussian::{
    SparseGaussianPlan, SparseGaussianWorkspace, fill_laplacian_lower_csc, guarded_root_alpha,
    guarded_root_beta, is_graph_connected,
};
use numenomics_ir::{Bym2GuardedTransportSpec, Bym2LikelihoodSpec, TapeScratch};

use crate::target::Target;

/// Default maximum Laplace heuristic pilot `sd(log sigma)` above which `guarded` semi-BYM2
/// cleanly falls back to baseline Cascade.
pub const MAX_PILOT_LOG_SIGMA_SD: f64 = 0.25;

/// Number of uniformly spaced knots on `psi = arcsin(sqrt(rho)) in [0, pi/2]` for the `C^2`
/// natural cubic shift and volume-residual splines.
const SHIFT_SPLINE_KNOTS: usize = 17;

/// Tiny positive grounding floor ensuring `P_0 = L_G + diag(d_ref)` is strictly SPD even if any
/// working weight vanishes (`Cascade.Transforms.GuardedRoot.grounded_icar_posDef`).
const GROUNDING_EPS: f64 = 1e-10;

/// `0.5 * ln(pi / 2)` for the exact `Beta(1/2, 1/2)` logit-coordinate log-Jacobian.
const HALF_LN_FRAC_PI_2: f64 = 0.225_791_352_644_727_44;

/// `1 / sqrt(2 * pi)` for the standard normal density `phi(u)`.
const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;

/// Pre-calibrated frozen reference quantities for [`Bym2GuardedPulledTarget`].
#[derive(Clone, Debug)]
pub struct Bym2CalibratedParams {
    /// Reference intercept `beta0_ref` at which `m_0(psi)` is centered.
    pub beta0_ref: f64,
    /// Reference scale `sigma_0 > 0`.
    pub sigma_ref: f64,
    /// Reference mixing proportion `rho_0 in (0, 1)`.
    pub rho_ref: f64,
    /// Non-negative working observation weights `w[0..N]`.
    pub obs_weights: Vec<f64>,
    /// Working responses `y_tilde[0..N]` (with `offset[i]` already subtracted).
    pub working_y: Vec<f64>,
    /// Pilot estimate of `sd(log sigma)` (checked against `max_pilot_log_sigma_sd` if `Some`).
    pub pilot_log_sigma_sd: Option<f64>,
}

/// Outcome of deterministic Stage-0 / pilot BYM2 calibration.
#[derive(Debug)]
pub enum Bym2CalibrationOutcome<'a, T: Target + ?Sized> {
    /// Calibration succeeded and passed all certificate & fallback-gate checks.
    Active {
        /// Certified [`Bym2GuardedPulledTarget`] ready for Cascade sampling.
        target: Box<Bym2GuardedPulledTarget<'a, T>>,
        /// Exact number of inner target evaluations spent during pilot calibration.
        pilot_evals: u64,
    },
    /// Clean fail-closed decline (zero state leakage into baseline).
    Declined {
        /// Exact number of inner target evaluations spent before declining.
        pilot_evals: u64,
        /// Human-readable decline reason for `CascadeDiagnostics::notes`.
        reason: String,
        /// Pilot `sd(log sigma)` if it was computed before declining.
        pilot_log_sigma_sd: Option<f64>,
    },
}

/// Uniform-grid `C^2` natural cubic spline on `[0, FRAC_PI_2]` stored in Hermite `(val, h*slope)`
/// form for scalar values.
#[derive(Clone, Debug)]
struct NaturalCubicSpline1D {
    n_knots: usize,
    inv_step: f64,
    vals: Vec<f64>,
    /// Pre-scaled slopes `s_k = step * y'(x_k)`.
    slopes: Vec<f64>,
}

impl NaturalCubicSpline1D {
    fn from_uniform(x_max: f64, vals: Vec<f64>) -> Option<Self> {
        let k = vals.len();
        if k < 2 || !(x_max > 0.0) || !x_max.is_finite() || !simd::all_finite(&vals) {
            return None;
        }
        let step = x_max / ((k - 1) as f64);
        let slopes = solve_natural_spline_slopes_1d(&vals)?;
        Some(Self {
            n_knots: k,
            inv_step: step.recip(),
            vals,
            slopes,
        })
    }

    #[inline]
    fn eval_val_deriv(&self, x: f64) -> (f64, f64) {
        let (idx, t) = spline_locate(x, self.n_knots, self.inv_step);
        let (h00, h10, h01, h11, dh00, dh10, dh01, dh11) = hermite_basis(t);
        let y0 = self.vals[idx];
        let s0 = self.slopes[idx];
        let y1 = self.vals[idx + 1];
        let s1 = self.slopes[idx + 1];
        let val = h00 * y0 + h10 * s0 + h01 * y1 + h11 * s1;
        let deriv = (dh00 * y0 + dh10 * s0 + dh01 * y1 + dh11 * s1) * self.inv_step;
        (val, deriv)
    }
}

/// Uniform-grid `C^2` natural cubic spline for an `N`-vector on `[0, FRAC_PI_2]`, stored in
/// knot-major contiguous layout (`[knot * n + i]`) for cache-friendly `O(N)` streaming.
#[derive(Clone, Debug)]
struct NaturalCubicSplineVec {
    n_knots: usize,
    n_dim: usize,
    inv_step: f64,
    vals: Vec<f64>,
    slopes: Vec<f64>,
}

impl NaturalCubicSplineVec {
    fn from_knot_vectors(x_max: f64, knot_vecs: &[Vec<f64>]) -> Option<Self> {
        let k = knot_vecs.len();
        if k < 2 || !(x_max > 0.0) || !x_max.is_finite() {
            return None;
        }
        let n = knot_vecs[0].len();
        if n == 0
            || knot_vecs
                .iter()
                .any(|v| v.len() != n || !simd::all_finite(v))
        {
            return None;
        }
        let step = x_max / ((k - 1) as f64);
        let mut vals = vec![0.0_f64; k * n];
        for (ki, vec_k) in knot_vecs.iter().enumerate() {
            vals[ki * n..(ki + 1) * n].copy_from_slice(vec_k);
        }
        let mut slopes = vec![0.0_f64; k * n];
        let mut col_y = vec![0.0_f64; k];
        for i in 0..n {
            for ki in 0..k {
                col_y[ki] = vals[ki * n + i];
            }
            let col_s = solve_natural_spline_slopes_1d(&col_y)?;
            for ki in 0..k {
                slopes[ki * n + i] = col_s[ki];
            }
        }
        Some(Self {
            n_knots: k,
            n_dim: n,
            inv_step: step.recip(),
            vals,
            slopes,
        })
    }

    #[inline]
    fn knot_slices(&self, idx: usize) -> (&[f64], &[f64], &[f64], &[f64]) {
        let n = self.n_dim;
        let a = idx * n;
        let b = (idx + 1) * n;
        (
            &self.vals[a..a + n],
            &self.slopes[a..a + n],
            &self.vals[b..b + n],
            &self.slopes[b..b + n],
        )
    }
}

/// Solve the strictly diagonally dominant natural cubic spline tridiagonal system for
/// `s_k = h * y'(x_k)` on a uniform grid.
fn solve_natural_spline_slopes_1d(y: &[f64]) -> Option<Vec<f64>> {
    let k = y.len();
    if k < 2 {
        return None;
    }
    if k == 2 {
        let d = y[1] - y[0];
        return Some(vec![d, d]);
    }
    let mut c_prime = vec![0.0_f64; k];
    let mut d_prime = vec![0.0_f64; k];

    // Row 0: 2 s_0 + 1 s_1 = 3 (y_1 - y_0)
    c_prime[0] = 0.5;
    d_prime[0] = 1.5 * (y[1] - y[0]);

    // Rows 1..k-2: 1 s_{i-1} + 4 s_i + 1 s_{i+1} = 3 (y_{i+1} - y_{i-1})
    for i in 1..(k - 1) {
        let denom = 4.0 - c_prime[i - 1];
        c_prime[i] = 1.0 / denom;
        d_prime[i] = (3.0 * (y[i + 1] - y[i - 1]) - d_prime[i - 1]) / denom;
    }

    // Row k-1: 1 s_{k-2} + 2 s_{k-1} = 3 (y_{k-1} - y_{k-2})
    let denom_last = 2.0 - c_prime[k - 2];
    let mut s = vec![0.0_f64; k];
    s[k - 1] = (3.0 * (y[k - 1] - y[k - 2]) - d_prime[k - 2]) / denom_last;
    for i in (0..(k - 1)).rev() {
        s[i] = d_prime[i] - c_prime[i] * s[i + 1];
    }
    simd::all_finite(&s).then_some(s)
}

#[inline]
fn spline_locate(x: f64, n_knots: usize, inv_step: f64) -> (usize, f64) {
    let scaled = (x * inv_step).clamp(0.0, (n_knots - 1) as f64);
    let mut idx = scaled.floor() as usize;
    if idx >= n_knots - 1 {
        idx = n_knots - 2;
    }
    let t = (scaled - (idx as f64)).clamp(0.0, 1.0);
    (idx, t)
}

#[inline]
fn hermite_basis(t: f64) -> (f64, f64, f64, f64, f64, f64, f64, f64) {
    let omt = 1.0 - t;
    let t2 = t * t;
    let omt2 = omt * omt;
    let h00 = (1.0 + 2.0 * t) * omt2;
    let h10 = t * omt2;
    let h01 = t2 * (3.0 - 2.0 * t);
    let h11 = -t2 * omt;
    let dh00 = -6.0 * t * omt;
    let dh10 = omt * (1.0 - 3.0 * t);
    let dh01 = -dh00;
    let dh11 = t * (3.0 * t - 2.0);
    (h00, h10, h01, h11, dh00, dh10, dh01, dh11)
}

/// Exact cancellation-free `Beta(1/2, 1/2)` forward warp:
/// `u_r -> (psi, sin(psi), cos(psi), z_r = logit(sin^2(psi)), log |dz_r / du_r|)`.
///
/// Matches `Cascade.Transforms.PriorWarps.betaHalfWarp` & `betaHalfWarp_logJacobian`.
#[inline]
pub fn beta_half_warp_forward(u_r: f64) -> Option<(f64, f64, f64, f64, f64)> {
    if !u_r.is_finite() {
        return None;
    }
    let (psi, sin_psi, cos_psi) = if u_r <= 0.0 {
        let p = normal_cdf(u_r);
        let psi = FRAC_PI_2 * p;
        (psi, psi.sin(), psi.cos())
    } else {
        let p_bar = normal_cdf(-u_r);
        let psi_bar = FRAC_PI_2 * p_bar;
        (FRAC_PI_2 - psi_bar, psi_bar.cos(), psi_bar.sin())
    };
    if !(sin_psi > 0.0) || !(cos_psi > 0.0) || !sin_psi.is_finite() || !cos_psi.is_finite() {
        return None;
    }
    let ln_s = sin_psi.ln();
    let ln_c = cos_psi.ln();
    let z_r = 2.0 * (ln_s - ln_c);
    let log_jac = HALF_LN_FRAC_PI_2 - 0.5 * u_r * u_r - ln_s - ln_c;
    (z_r.is_finite() && log_jac.is_finite()).then_some((psi, sin_psi, cos_psi, z_r, log_jac))
}

/// Exact cancellation-free inverse of [`beta_half_warp_forward`]:
/// `z_r = logit(rho) -> (u_r, psi, sin(psi), cos(psi), log |dz_r / du_r|)`.
#[inline]
pub fn beta_half_warp_inverse(z_r: f64) -> Option<(f64, f64, f64, f64, f64)> {
    if !z_r.is_finite() {
        return None;
    }
    let (u_r, psi, sin_psi, cos_psi) = if z_r <= 0.0 {
        let tan_psi = (0.5 * z_r).exp();
        let psi = tan_psi.atan();
        let p = psi / FRAC_PI_2;
        let u_r = normal_quantile(p);
        (u_r, psi, psi.sin(), psi.cos())
    } else {
        let tan_bar = (-0.5 * z_r).exp();
        let psi_bar = tan_bar.atan();
        let p_bar = psi_bar / FRAC_PI_2;
        let u_r = -normal_quantile(p_bar);
        (u_r, FRAC_PI_2 - psi_bar, psi_bar.cos(), psi_bar.sin())
    };
    if !u_r.is_finite() || !(sin_psi > 0.0) || !(cos_psi > 0.0) {
        return None;
    }
    let log_jac = HALF_LN_FRAC_PI_2 - 0.5 * u_r * u_r - sin_psi.ln() - cos_psi.ln();
    log_jac
        .is_finite()
        .then_some((u_r, psi, sin_psi, cos_psi, log_jac))
}

/// Reusable zero-allocation scratch buffers for [`Bym2GuardedPulledTarget`].
#[derive(Default)]
struct Bym2TransportScratch {
    tape: TapeScratch,
    z_buf: Vec<f64>,
    grad_z: Vec<f64>,
    d_vec: Vec<f64>,
    inv_d: Vec<f64>,
    inv_sqrt_d: Vec<f64>,
    lam_vec: Vec<f64>,
    p_tot: Vec<f64>,
    inv_p_tot: Vec<f64>,
    ln_d: Vec<f64>,
    ln_p_tot: Vec<f64>,
    work_perm: Vec<f64>,
    x_orig: Vec<f64>,
    g_phi: Vec<f64>,
    g_x_perm: Vec<f64>,
    inv_tmp: Vec<f64>,
}

impl Bym2TransportScratch {
    #[inline]
    fn ensure_dims(&mut self, dim: usize, n: usize) {
        if self.z_buf.len() < dim {
            self.z_buf.resize(dim, 0.0);
            self.grad_z.resize(dim, 0.0);
        }
        if self.d_vec.len() < n {
            self.d_vec.resize(n, 0.0);
            self.inv_d.resize(n, 0.0);
            self.inv_sqrt_d.resize(n, 0.0);
            self.lam_vec.resize(n, 0.0);
            self.p_tot.resize(n, 0.0);
            self.inv_p_tot.resize(n, 0.0);
            self.ln_d.resize(n, 0.0);
            self.ln_p_tot.resize(n, 0.0);
            self.work_perm.resize(n, 0.0);
            self.x_orig.resize(n, 0.0);
            self.g_phi.resize(n, 0.0);
            self.g_x_perm.resize(n, 0.0);
            self.inv_tmp.resize(n, 0.0);
        }
    }
}

thread_local! {
    static BYM2_TRANSPORT_TLS: RefCell<Bym2TransportScratch> =
        RefCell::new(Bym2TransportScratch::default());
}

/// Scalar state cached from forward evaluation for reverse-mode VJP.
#[derive(Clone, Copy)]
struct ForwardCache {
    beta0: f64,
    sigma: f64,
    psi: f64,
    sin_psi: f64,
    cos_psi: f64,
    a: f64,
    b: f64,
    vol_s: f64,
    delta_g_deriv: f64,
    total_log_jac: f64,
}

/// Exact Layer-2 Lean-backed `guarded` semi-BYM2 pulled-back [`Target`].
pub struct Bym2GuardedPulledTarget<'a, T: Target + ?Sized> {
    inner: &'a T,
    dim: usize,
    spec: Bym2GuardedTransportSpec,
    inv_sqrt_scaling_factor: f64,
    /// AMD-ordered pure-Rust symbolic Cholesky plan of `P_0 = Pi (L_G + diag(d_ref)) Pi^T`.
    plan: Arc<SparseGaussianPlan>,
    /// Forward AMD permutation (`old = perm_fwd[new]`).
    perm_fwd: Vec<usize>,
    /// Inverse AMD permutation (`new = perm_inv[old]`).
    perm_inv: Vec<usize>,
    /// Pre-factored lower-triangular CSC factor `L_0` (`L_0 L_0^T = P_0`).
    l0_vals: Vec<f64>,
    /// Cached reciprocals `1 / L_{0,kk}` for zero-division forward/reverse triangular solves.
    inv_l0_diag: Vec<f64>,
    /// Reference grounding diagonal `d_ref[0..N]` used for `P_0`.
    diag_ref: Vec<f64>,
    /// Rank-1 soft-sum vector `v = sqrt(kappa) L_0^{-1} 1` in AMD-permuted frame.
    rank1_v: Vec<f64>,
    /// `alpha(q) = 1 / (sqrt(1 + q) + 1)` (`GuardedRoot.alpha`).
    rank1_alpha: f64,
    /// `beta(q) = alpha(q) / sqrt(1 + q)` (`GuardedRoot.rankOne_core_inv`).
    rank1_beta: f64,
    /// Constant `log |det A| = -0.5 * ln(1 + q) - sum ln(L_{0,ii})` (`precisionRoot_forward`).
    log_det_a: f64,
    /// Effective local prior precision `p_{0,i} = (Q_0^{-1})_{ii}^{-1} - lambda_{0,i} > 0`.
    p0_local: Vec<f64>,
    /// Precomputed `0.5 / N * sum_i ln(p_{0,i} + lambda_{0,i})`.
    base_log_s_const: f64,
    /// `C^2` spline residual `Delta g(psi) = g_exact(psi) - log s_diag(sigma_0, psi)`.
    delta_g_spline: NaturalCubicSpline1D,
    /// `C^2` spline for `m^{(0)}(psi)` (at `beta0 = beta0_ref`).
    m0_spline: NaturalCubicSplineVec,
    /// `C^2` spline for `m^{(1)}(psi) = d shift / d beta0`.
    m1_spline: NaturalCubicSplineVec,
    /// Reference hyperparameters and working quadratic.
    beta0_ref: f64,
    sigma_ref: f64,
    rho_ref: f64,
    obs_weights: Vec<f64>,
    working_y: Vec<f64>,
    pilot_log_sigma_sd: Option<f64>,
    /// Bitmask of coordinates transformed (phi, theta, or warped rho_logit).
    is_transformed_coord: Vec<bool>,
    /// Tamper-evident `transport.sparse_gaussian` certificate verified at construction.
    cert: SparseGaussianTransportCert,
}

impl<T: Target + ?Sized> core::fmt::Debug for Bym2GuardedPulledTarget<'_, T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Bym2GuardedPulledTarget")
            .field("dim", &self.dim)
            .field("n_nodes", &self.spec.n_nodes)
            .field("n_edges", &self.spec.edges.len())
            .field("beta_warp", &self.spec.rho_logit_coord.is_some())
            .field("sigma_ref", &self.sigma_ref)
            .field("rho_ref", &self.rho_ref)
            .field("pilot_log_sigma_sd", &self.pilot_log_sigma_sd)
            .field("cert_rule", &RULE_TRANSPORT_GUARDED_BYM2)
            .finish_non_exhaustive()
    }
}

impl<'a, T: Target + ?Sized> Bym2GuardedPulledTarget<'a, T> {
    /// Construct and certify a [`Bym2GuardedPulledTarget`] from a validated structural
    /// [`Bym2GuardedTransportSpec`] and pre-calibrated [`Bym2CalibratedParams`], failing closed
    /// (`None`) on any structural, connectivity, range-proof, fallback-gate, certificate, or
    /// runtime probe audit violation.
    #[allow(clippy::too_many_lines)]
    #[must_use]
    pub fn try_new(
        inner: &'a T,
        spec: Bym2GuardedTransportSpec,
        cal: Bym2CalibratedParams,
        max_pilot_log_sigma_sd: f64,
    ) -> Option<Self> {
        let dim = inner.dim();
        let n = spec.n_nodes;
        validate_spec_structure(dim, &spec)?;
        if !(cal.beta0_ref.is_finite()
            && cal.sigma_ref.is_finite()
            && cal.sigma_ref > 0.0
            && cal.rho_ref.is_finite()
            && cal.rho_ref > 0.0
            && cal.rho_ref < 1.0
            && cal.obs_weights.len() == n
            && cal.working_y.len() == n)
            || cal.obs_weights.iter().any(|&w| !w.is_finite() || w < 0.0)
            || !simd::all_finite(&cal.working_y)
        {
            return None;
        }
        if let Some(sd) = cal.pilot_log_sigma_sd
            && (!sd.is_finite() || sd > max_pilot_log_sigma_sd)
        {
            return None;
        }

        // 1. Build AMD-ordered pure-Rust `SparseGaussianPlan` and seal certificate.
        let (plan, perm_fwd, perm_inv) = build_bym2_amd_plan(n, &spec.edges)?;
        let cert = SparseGaussianTransportCert::seal(
            n,
            plan.etree().to_vec(),
            plan.l_col_ptr().to_vec(),
            plan.l_row_idx().to_vec(),
            None,
            None,
        );
        verify_sparse_gaussian_transport_cert(&cert).ok()?;

        // 2. Factor reference grounded Laplacian `P_0 = Pi (L_G + diag(d_ref)) Pi^T = L_0 L_0^T`
        //    and build rank-1 soft-sum root (`GuardedRoot.softSum_rankOne_root` + `rankOne_core_inv`).
        let sqrt_c = spec.scaling_factor.sqrt();
        if !(sqrt_c > 0.0) || !sqrt_c.is_finite() {
            return None;
        }
        let inv_sqrt_c = sqrt_c.recip();
        let a0 = cal.sigma_ref * (1.0 - cal.rho_ref).sqrt();
        let b0 = cal.sigma_ref * cal.rho_ref.sqrt() * inv_sqrt_c;
        let a0_sq = a0 * a0;
        let b0_sq = b0 * b0;

        let mut lam_ref = vec![0.0_f64; n];
        let mut diag_ref = vec![0.0_f64; n];
        for i in 0..n {
            let l_i = b0_sq * cal.obs_weights[i] / (1.0 + a0_sq * cal.obs_weights[i]);
            lam_ref[i] = l_i;
            diag_ref[i] = l_i.max(GROUNDING_EPS);
        }

        let mut a_vals = vec![0.0_f64; plan.a_nnz()];
        let mut l0_vals = vec![0.0_f64; plan.l_nnz()];
        // Precompute pure permuted Laplacian `Pi L_G Pi^T` and diagonal slot indices once so
        // every spline knot updates `a_vals` in `O(N)` with zero binary searches.
        let mut lap_base_vals = vec![0.0_f64; plan.a_nnz()];
        let zero_diag = vec![0.0_f64; n];
        if !fill_laplacian_lower_csc(
            &plan,
            &perm_inv,
            &spec.edges,
            &zero_diag,
            &mut lap_base_vals,
        ) {
            return None;
        }
        let mut diag_a_slot = Vec::with_capacity(n);
        for &p in &perm_inv {
            diag_a_slot.push(plan.find_a_slot(p, p)?);
        }
        a_vals.copy_from_slice(&lap_base_vals);
        for i in 0..n {
            a_vals[diag_a_slot[i]] += diag_ref[i];
        }
        let log_det_p0 = plan.factor_llt_into(&a_vals, &mut l0_vals)?;
        let half_log_det_p0 = 0.5 * log_det_p0;
        let mut inv_l0_diag = Vec::with_capacity(n);
        for col in 0..n {
            let l_kk = l0_vals[plan.l_col_ptr()[col]];
            if !(l_kk > 0.0) || !l_kk.is_finite() {
                return None;
            }
            inv_l0_diag.push(l_kk.recip());
        }

        // Solve `L_0 v = sqrt(kappa) * 1` (`Pi 1 = 1`).
        let sqrt_kappa = spec.soft_sum_prec.sqrt();
        if !(sqrt_kappa > 0.0) || !sqrt_kappa.is_finite() {
            return None;
        }
        let mut rank1_v = vec![sqrt_kappa; n];
        if !plan.solve_lower_in_place(&l0_vals, &mut rank1_v) {
            return None;
        }
        let q: f64 = rank1_v.iter().map(|&vi| vi * vi).sum();
        let rank1_alpha = guarded_root_alpha(q)?;
        let rank1_beta = guarded_root_beta(q)?;
        let log_det_q0 = log_det_p0 + (1.0 + q).ln();
        let log_det_a = -0.5 * (1.0 + q).ln() - half_log_det_p0;
        if !log_det_a.is_finite() || !log_det_q0.is_finite() {
            return None;
        }

        // 3. Exact diagonal of `Q_0^{-1}` via Takahashi selected inverse on `L_0` + Sherman-Morrison,
        //    yielding strictly positive effective local prior precisions `p_{0,i} > 0`.
        let mut z0_vals = vec![0.0_f64; plan.l_nnz()];
        if !plan.selected_inverse_into(&l0_vals, &mut z0_vals) {
            return None;
        }
        let mut u_sm = rank1_v.clone();
        if !plan.solve_lower_transpose_in_place(&l0_vals, &mut u_sm) {
            return None;
        }
        let inv_1pq = (1.0 + q).recip();
        let mut p0_local = vec![0.0_f64; n];
        let mut base_log_sum = 0.0_f64;
        for i in 0..n {
            let k = perm_inv[i];
            let p0_inv_kk = z0_vals[plan.l_col_ptr()[k]];
            let tau_i = p0_inv_kk - u_sm[k] * u_sm[k] * inv_1pq;
            if !(tau_i > 0.0) || !tau_i.is_finite() {
                return None;
            }
            let p_i = tau_i.recip() - lam_ref[i];
            if !(p_i > 0.0) || !p_i.is_finite() {
                return None;
            }
            p0_local[i] = p_i;
            base_log_sum += (p_i + lam_ref[i]).ln();
        }
        let base_log_s_const = 0.5 * base_log_sum / (n as f64);
        if !base_log_s_const.is_finite() {
            return None;
        }

        // 4. Tabulate `C^2` splines along `psi_k = k / (K - 1) * (pi / 2)` for:
        //    - exact volume residual `Delta g(psi)`
        //    - conditional mode shift `m^{(0)}(psi)` and intercept slope `m^{(1)}(psi)`.
        let k_knots = SHIFT_SPLINE_KNOTS;
        let mut delta_g_knots = Vec::with_capacity(k_knots);
        let mut m0_knots: Vec<Vec<f64>> = Vec::with_capacity(k_knots);
        let mut m1_knots: Vec<Vec<f64>> = Vec::with_capacity(k_knots);
        let mut l_k = vec![0.0_f64; plan.l_nnz()];
        let mut v_k = vec![0.0_f64; n];
        let mut diag_k = vec![0.0_f64; n];
        let mut rhs_perm = vec![0.0_f64; n];

        for ki in 0..k_knots {
            let psi_k = FRAC_PI_2 * (ki as f64) / ((k_knots - 1) as f64);
            let s_k = psi_k.sin();
            let c_k = psi_k.cos();
            let a_k = cal.sigma_ref * c_k;
            let b_k = cal.sigma_ref * s_k * inv_sqrt_c;
            let a_k2 = a_k * a_k;
            let b_k2 = b_k * b_k;

            let mut sum_log_diag_approx = 0.0_f64;
            for i in 0..n {
                let lam_i = b_k2 * cal.obs_weights[i] / (1.0 + a_k2 * cal.obs_weights[i]);
                diag_k[i] = lam_i;
                sum_log_diag_approx += (p0_local[i] + lam_i).ln();
            }
            let log_s_diag_k = -0.5 * sum_log_diag_approx / (n as f64) + base_log_s_const;

            if ki == 0 {
                // At `psi = 0` (`rho = 0`, `b = 0`): `m^{(0)}(0) = 0`, `m^{(1)}(0) = 0`, and
                // by Kirchhoff's Matrix-Tree + `connected_icar_posDef`:
                // `log det(L_G + kappa 1 1^T) = ln(kappa) + 2 ln(N) + log det(L_G + e_0 e_0^T)`.
                a_vals.copy_from_slice(&lap_base_vals);
                a_vals[diag_a_slot[0]] += 1.0;
                let log_det_pin = plan.factor_llt_into(&a_vals, &mut l_k)?;
                let log_det_qk = spec.soft_sum_prec.ln() + 2.0 * (n as f64).ln() + log_det_pin;
                let g_exact = -0.5 * (log_det_qk - log_det_q0) / (n as f64);
                delta_g_knots.push(g_exact - log_s_diag_k);
                m0_knots.push(vec![0.0; n]);
                m1_knots.push(vec![0.0; n]);
            } else {
                a_vals.copy_from_slice(&lap_base_vals);
                for i in 0..n {
                    a_vals[diag_a_slot[i]] += diag_k[i].max(GROUNDING_EPS);
                }
                let log_det_pk = plan.factor_llt_into(&a_vals, &mut l_k)?;
                v_k.fill(sqrt_kappa);
                if !plan.solve_lower_in_place(&l_k, &mut v_k) {
                    return None;
                }
                let q_k: f64 = v_k.iter().map(|&x| x * x).sum();
                let log_det_qk = log_det_pk + (1.0 + q_k).ln();
                let g_exact = -0.5 * (log_det_qk - log_det_q0) / (n as f64);
                delta_g_knots.push(g_exact - log_s_diag_k);

                // Solve `Q_k m^{(0)}_k = r^{(0)}_k` via Sherman-Morrison on `L_k (I + v_k v_k^T) L_k^T`.
                for k_idx in 0..n {
                    let i = perm_fwd[k_idx];
                    let w_i = cal.obs_weights[i];
                    let d_i = 1.0 + a_k2 * w_i;
                    rhs_perm[k_idx] = b_k * w_i * (cal.working_y[i] - cal.beta0_ref) / d_i;
                }
                let m0_k =
                    solve_rank1_spd_unperm(&plan, &l_k, &v_k, q_k, &perm_inv, &mut rhs_perm)?;
                m0_knots.push(m0_k);

                // Solve `Q_k m^{(1)}_k = r^{(1)}_k` (derivative w.r.t. `beta0`).
                for k_idx in 0..n {
                    let i = perm_fwd[k_idx];
                    let w_i = cal.obs_weights[i];
                    let d_i = 1.0 + a_k2 * w_i;
                    rhs_perm[k_idx] = -b_k * w_i / d_i;
                }
                let m1_k =
                    solve_rank1_spd_unperm(&plan, &l_k, &v_k, q_k, &perm_inv, &mut rhs_perm)?;
                m1_knots.push(m1_k);
            }
        }

        let delta_g_spline = NaturalCubicSpline1D::from_uniform(FRAC_PI_2, delta_g_knots)?;
        let m0_spline = NaturalCubicSplineVec::from_knot_vectors(FRAC_PI_2, &m0_knots)?;
        let m1_spline = NaturalCubicSplineVec::from_knot_vectors(FRAC_PI_2, &m1_knots)?;

        let mut is_transformed_coord = vec![false; dim];
        for &c in &spec.phi_coords {
            is_transformed_coord[c] = true;
        }
        for &c in &spec.theta_coords {
            is_transformed_coord[c] = true;
        }
        if let Some(r) = spec.rho_logit_coord {
            is_transformed_coord[r] = true;
        }

        let target = Self {
            inner,
            dim,
            spec,
            inv_sqrt_scaling_factor: inv_sqrt_c,
            plan: Arc::new(plan),
            perm_fwd,
            perm_inv,
            l0_vals,
            inv_l0_diag,
            diag_ref,
            rank1_v,
            rank1_alpha,
            rank1_beta,
            log_det_a,
            p0_local,
            base_log_s_const,
            delta_g_spline,
            m0_spline,
            m1_spline,
            beta0_ref: cal.beta0_ref,
            sigma_ref: cal.sigma_ref,
            rho_ref: cal.rho_ref,
            obs_weights: cal.obs_weights,
            working_y: cal.working_y,
            pilot_log_sigma_sd: cal.pilot_log_sigma_sd,
            is_transformed_coord,
            cert,
        };

        // Fail-closed runtime point audit at origin `0` AND at a non-trivial probe point to certify
        // `L_0 L_0^T == P_0`, `softSum_rankOne_root`, `rankOne_core_inv`, `precisionRoot_forward`,
        // `map_guardedSemi_joint`, and exact forward/inverse roundtrip.
        target.audit_at_point(&vec![0.0; dim])?;
        let mut probe_u = vec![0.0; dim];
        if let Some(bc) = target.spec.beta0_coord {
            probe_u[bc] = target.beta0_ref;
        }
        if let Some(sc) = target.spec.sigma_log_coord {
            probe_u[sc] = target.sigma_ref.ln();
        }
        if let Some(rc) = target.spec.rho_logit_coord {
            let z_r = (target.rho_ref / (1.0 - target.rho_ref)).ln();
            if let Some((u_r, _, _, _, _)) = beta_half_warp_inverse(z_r) {
                probe_u[rc] = u_r;
            }
        }
        target.audit_at_point(&probe_u)?;
        Some(target)
    }

    /// Deterministically calibrate `(beta0_ref, sigma_ref, rho_ref, obs_weights, working_y)` and
    /// the Laplace heuristic pilot `sd(log sigma)` via sparse Laplace marginal optimization on
    /// `inner`, enforce the `sd(log sigma) <= max_pilot_log_sigma_sd` fallback gate, and construct
    /// a certified [`Bym2GuardedPulledTarget`] (offset-only BYM2 with direct `(beta0, log sigma,
    /// logit rho)` coordinates).
    #[allow(clippy::too_many_lines)]
    #[must_use]
    pub fn try_calibrate_and_new(
        inner: &'a T,
        spec: Bym2GuardedTransportSpec,
        max_pilot_log_sigma_sd: f64,
    ) -> Bym2CalibrationOutcome<'a, T> {
        let dim = inner.dim();
        let n = spec.n_nodes;
        if validate_spec_structure(dim, &spec).is_none() {
            return Bym2CalibrationOutcome::Declined {
                pilot_evals: 0,
                reason: "structural precondition failed".to_owned(),
                pilot_log_sigma_sd: None,
            };
        }
        let Some(sigma_log_coord) = spec.sigma_log_coord else {
            return Bym2CalibrationOutcome::Declined {
                pilot_evals: 0,
                reason: "sigma expression is not direct log-scale coordinate".to_owned(),
                pilot_log_sigma_sd: None,
            };
        };
        let Some(rho_logit_coord) = spec.rho_logit_coord else {
            return Bym2CalibrationOutcome::Declined {
                pilot_evals: 0,
                reason: "rho expression is not an independent direct logit coordinate (Beta(1/2, 1/2) warp required)"
                    .to_owned(),
                pilot_log_sigma_sd: None,
            };
        };
        let Some(beta0_coord) = spec.beta0_coord else {
            return Bym2CalibrationOutcome::Declined {
                pilot_evals: 0,
                reason: "beta0 expression is not a direct scalar intercept coordinate".to_owned(),
                pilot_log_sigma_sd: None,
            };
        };
        let _ = (sigma_log_coord, rho_logit_coord, beta0_coord);
        let Some((plan, perm_fwd, perm_inv)) = build_bym2_amd_plan(n, &spec.edges) else {
            return Bym2CalibrationOutcome::Declined {
                pilot_evals: 0,
                reason: "AMD sparse plan construction failed".to_owned(),
                pilot_log_sigma_sd: None,
            };
        };

        let mut lap_base_vals = vec![0.0_f64; plan.a_nnz()];
        let zero_diag = vec![0.0_f64; n];
        if !fill_laplacian_lower_csc(
            &plan,
            &perm_inv,
            &spec.edges,
            &zero_diag,
            &mut lap_base_vals,
        ) {
            return Bym2CalibrationOutcome::Declined {
                pilot_evals: 0,
                reason: "Laplacian CSC fill failed".to_owned(),
                pilot_log_sigma_sd: None,
            };
        }
        let mut diag_a_slot = Vec::with_capacity(n);
        for &p in &perm_inv {
            let Some(slot) = plan.find_a_slot(p, p) else {
                return Bym2CalibrationOutcome::Declined {
                    pilot_evals: 0,
                    reason: "Laplacian diagonal slot missing".to_owned(),
                    pilot_log_sigma_sd: None,
                };
            };
            diag_a_slot.push(slot);
        }

        let mut pilot = LaplacePilotCtx {
            inner,
            spec: &spec,
            plan: &plan,
            perm_fwd: &perm_fwd,
            perm_inv: &perm_inv,
            lap_base_vals,
            diag_a_slot,
            ws: SparseGaussianWorkspace::for_plan(&plan),
            a_vals: vec![0.0; plan.a_nnz()],
            v_k: vec![0.0; n],
            rhs_perm: vec![0.0; n],
            diag_k: vec![0.0; n],
            phi_warm: vec![0.0; n],
            theta_warm: vec![0.0; n],
            z_buf: vec![0.0; dim],
            tape: TapeScratch::default(),
            evals: 0,
        };

        // Initial global estimate purely from data.
        let mut b0 = match &spec.likelihood {
            Bym2LikelihoodSpec::PoissonLog { y, offset } => {
                let sum_y: f64 = y.iter().sum();
                let sum_e: f64 = offset.iter().map(|&o| o.clamp(-30.0, 30.0).exp()).sum();
                if sum_e > 0.0 && sum_e.is_finite() {
                    ((sum_y + 0.5) / (sum_e + 1e-8)).ln().clamp(-8.0, 8.0)
                } else {
                    0.0
                }
            }
            Bym2LikelihoodSpec::Gaussian {
                y,
                offset,
                obs_prec,
            } => {
                let mut num = 0.0_f64;
                let mut den = 0.0_f64;
                for i in 0..n {
                    num += obs_prec[i] * (y[i] - offset[i]);
                    den += obs_prec[i];
                }
                if den > 0.0 && num.is_finite() {
                    (num / den).clamp(-10.0, 10.0)
                } else {
                    0.0
                }
            }
        };
        let mut log_sig = (-0.7_f64).clamp(-4.0, 2.0);
        let mut logit_rho = 0.0_f64;

        let Some(mut cur_lp) = pilot.eval_marginal_lp(b0, log_sig, logit_rho) else {
            return Bym2CalibrationOutcome::Declined {
                pilot_evals: pilot.evals,
                reason: "initial Laplace marginal evaluation non-finite".to_owned(),
                pilot_log_sigma_sd: None,
            };
        };

        // Deterministic coordinate optimization (3 sweeps of safeguarded quadratic 1D steps
        // over direct `(beta0, log_sigma, logit_rho)` coordinates).
        let mut step_b0 = 0.4_f64;
        let mut step_ls = 0.4_f64;
        let mut step_lr = 0.8_f64;
        for _sweep in 0..3 {
            (b0, cur_lp) = optimize_1d_quad(b0, cur_lp, step_b0, -10.0, 10.0, |x| {
                pilot.eval_marginal_lp(x, log_sig, logit_rho)
            });
            step_b0 *= 0.45;
            (log_sig, cur_lp) = optimize_1d_quad(log_sig, cur_lp, step_ls, -4.5, 2.5, |x| {
                pilot.eval_marginal_lp(b0, x, logit_rho)
            });
            step_ls *= 0.45;
            (logit_rho, cur_lp) = optimize_1d_quad(logit_rho, cur_lp, step_lr, -4.5, 4.5, |x| {
                pilot.eval_marginal_lp(b0, log_sig, x)
            });
            step_lr *= 0.45;
        }

        // Laplace heuristic estimate of `pilot_log_sigma_sd`: combines local curvature (Schur
        // complement with `logit_rho`) and left/right profile drops at `log_sig ± delta` so
        // asymmetric funnels toward `sigma -> 0+` cleanly decline. Fails closed on any failed or
        // non-finite curvature probe.
        let delta = max_pilot_log_sigma_sd.clamp(0.05, 0.5);
        let h_s = 0.08_f64.min(0.5 * delta);
        let (Some(lp_s_plus), Some(lp_s_minus)) = (
            pilot.eval_marginal_lp(b0, log_sig + h_s, logit_rho),
            pilot.eval_marginal_lp(b0, log_sig - h_s, logit_rho),
        ) else {
            return Bym2CalibrationOutcome::Declined {
                pilot_evals: pilot.evals,
                reason: "non-finite Laplace marginal probe around log_sigma".to_owned(),
                pilot_log_sigma_sd: None,
            };
        };
        let neg_h_ss = -(lp_s_plus - 2.0 * cur_lp + lp_s_minus) / (h_s * h_s);
        if !neg_h_ss.is_finite() || neg_h_ss <= 0.0 {
            return Bym2CalibrationOutcome::Declined {
                pilot_evals: pilot.evals,
                reason: format!("non-concave log_sigma marginal curvature (H_ss={neg_h_ss:.3e})"),
                pilot_log_sigma_sd: Some(f64::INFINITY),
            };
        }

        // Account for cross-curvature with `logit_rho` via 2x2 Schur complement; fail closed if
        // any probe fails or produces a non-finite curvature entry.
        let mut eff_prec_ss = neg_h_ss;
        let h_r = 0.25_f64;
        let (Some(lp_rp), Some(lp_rm), Some(lp_pp), Some(lp_mm)) = (
            pilot.eval_marginal_lp(b0, log_sig, logit_rho + h_r),
            pilot.eval_marginal_lp(b0, log_sig, logit_rho - h_r),
            pilot.eval_marginal_lp(b0, log_sig + h_s, logit_rho + h_r),
            pilot.eval_marginal_lp(b0, log_sig - h_s, logit_rho - h_r),
        ) else {
            return Bym2CalibrationOutcome::Declined {
                pilot_evals: pilot.evals,
                reason: "non-finite Laplace marginal curvature probe around logit_rho".to_owned(),
                pilot_log_sigma_sd: None,
            };
        };
        let neg_h_rr = -(lp_rp - 2.0 * cur_lp + lp_rm) / (h_r * h_r);
        // Mixed partial via diagonal stencil:
        // `f(+,+) + f(-,-) - f(+,0) - f(-,0) - f(0,+) - f(0,-) + 2 f(0,0) = 2 h_s h_r f_sr`.
        let neg_h_sr = -(lp_pp + lp_mm - lp_s_plus - lp_s_minus - lp_rp - lp_rm + 2.0 * cur_lp)
            / (2.0 * h_s * h_r);
        if !neg_h_rr.is_finite() || !neg_h_sr.is_finite() || neg_h_rr <= 1e-4 {
            return Bym2CalibrationOutcome::Declined {
                pilot_evals: pilot.evals,
                reason:
                    "flat, non-concave, or non-finite (log_sigma, logit_rho) Laplace curvature estimate"
                        .to_owned(),
                pilot_log_sigma_sd: None,
            };
        }
        let schur = neg_h_ss - (neg_h_sr * neg_h_sr) / neg_h_rr;
        if !schur.is_finite() {
            return Bym2CalibrationOutcome::Declined {
                pilot_evals: pilot.evals,
                reason: "non-finite Schur complement precision for log_sigma".to_owned(),
                pilot_log_sigma_sd: None,
            };
        }
        eff_prec_ss = eff_prec_ss.min(schur);
        let hessian_sd = if eff_prec_ss > 0.0 {
            eff_prec_ss.recip().sqrt()
        } else {
            f64::INFINITY
        };

        // Left/right profile drop check at `log_sig ± delta` (detects flat left funnel tail!).
        let (Some(lp_hi), Some(lp_lo)) = (
            pilot.eval_marginal_lp(b0, log_sig + delta, logit_rho),
            pilot.eval_marginal_lp(b0, log_sig - delta, logit_rho),
        ) else {
            return Bym2CalibrationOutcome::Declined {
                pilot_evals: pilot.evals,
                reason: "non-finite profile probe at log_sigma +/- delta".to_owned(),
                pilot_log_sigma_sd: None,
            };
        };
        let drop_hi = cur_lp - lp_hi;
        let drop_lo = cur_lp - lp_lo;
        let sd_hi = if drop_hi > 0.0 {
            delta / (2.0 * drop_hi).sqrt()
        } else {
            f64::INFINITY
        };
        let sd_lo = if drop_lo > 0.0 {
            delta / (2.0 * drop_lo).sqrt()
        } else {
            f64::INFINITY
        };
        let pilot_sd = hessian_sd.max(sd_hi).max(sd_lo);
        if !pilot_sd.is_finite() || pilot_sd > max_pilot_log_sigma_sd {
            return Bym2CalibrationOutcome::Declined {
                pilot_evals: pilot.evals,
                reason: format!(
                    "pilot sd(log sigma)={pilot_sd:.4} > gate {max_pilot_log_sigma_sd:.2} (falling back cleanly to baseline)"
                ),
                pilot_log_sigma_sd: Some(pilot_sd),
            };
        }

        // Extract final working quadratic `(obs_weights, working_y)` at converged `(b0, log_sig, logit_rho)`.
        let Some((beta0_ref, sigma_ref, rho_ref, obs_weights, working_y)) =
            pilot.extract_working_quadratic(b0, log_sig, logit_rho)
        else {
            return Bym2CalibrationOutcome::Declined {
                pilot_evals: pilot.evals,
                reason: "failed to extract finite working quadratic at Laplace mode".to_owned(),
                pilot_log_sigma_sd: Some(pilot_sd),
            };
        };
        let pilot_evals = pilot.evals;

        let cal = Bym2CalibratedParams {
            beta0_ref,
            sigma_ref,
            rho_ref,
            obs_weights,
            working_y,
            pilot_log_sigma_sd: Some(pilot_sd),
        };
        match Self::try_new(inner, spec, cal, max_pilot_log_sigma_sd) {
            Some(target) => Bym2CalibrationOutcome::Active {
                target: Box::new(target),
                pilot_evals,
            },
            None => Bym2CalibrationOutcome::Declined {
                pilot_evals,
                reason: "transport certification or probe audit declined".to_owned(),
                pilot_log_sigma_sd: Some(pilot_sd),
            },
        }
    }

    /// Tamper-evident `transport.sparse_gaussian` certificate verified for this transport.
    #[must_use]
    pub const fn certificate(&self) -> &SparseGaussianTransportCert {
        &self.cert
    }

    /// Canonical rule identifier (`transport.guarded_bym2`).
    #[must_use]
    pub const fn rule_id(&self) -> &'static str {
        RULE_TRANSPORT_GUARDED_BYM2
    }

    /// Canonical Lean 4 theorem identifier.
    #[must_use]
    pub const fn theorem(&self) -> &'static str {
        THEOREM_GUARDED_TRANSPORT_JOINT
    }

    /// Number of spatial nodes `N`.
    #[must_use]
    pub const fn n_nodes(&self) -> usize {
        self.spec.n_nodes
    }

    /// Whether the `Beta(1/2, 1/2)` warp is active on the mixing weight coordinate.
    #[must_use]
    pub const fn beta_warp_active(&self) -> bool {
        self.spec.rho_logit_coord.is_some()
    }

    /// Pilot estimate of `sd(log sigma)`, if calibrated via pilot.
    #[must_use]
    pub const fn pilot_log_sigma_sd(&self) -> Option<f64> {
        self.pilot_log_sigma_sd
    }

    /// Audit the guarded BYM2 transport at unconstrained transformed point `u` via
    /// [`audit_guarded_bym2_transport_point`] AND verify exact forward/inverse roundtrip.
    #[must_use]
    pub fn audit_at_point(&self, u: &[f64]) -> Option<f64> {
        if u.len() != self.dim || !simd::all_finite(u) {
            return None;
        }
        let mut sc = Bym2TransportScratch::default();
        let mut z = vec![0.0; self.dim];
        let cache = self.forward_with_scratch(u, &mut z, &mut sc)?;
        let beta_warp_lj = if let Some(r) = self.spec.rho_logit_coord {
            beta_half_warp_forward(u[r])?.4
        } else {
            0.0
        };
        let point = GuardedBym2AuditPoint {
            l_vals: self.l0_vals.clone(),
            perm_inv: self.perm_inv.clone(),
            edges: self.spec.edges.clone(),
            diag_ref: self.diag_ref.clone(),
            soft_sum_prec: self.spec.soft_sum_prec,
            rank1_v: self.rank1_v.clone(),
            rank1_alpha: self.rank1_alpha,
            rank1_beta: self.rank1_beta,
            reported_log_det_a: self.log_det_a,
            volume_scale: cache.vol_s,
            theta_a: cache.a,
            obs_weights: self.obs_weights.clone(),
            beta_warp_log_jac: beta_warp_lj,
            reported_total_log_jac: cache.total_log_jac,
        };
        let verified_lj = audit_guarded_bym2_transport_point(&self.cert, &point, 1e-11).ok()?;

        // Also check roundtrip `inverse(forward(u)) == u` at this probe point.
        let mut u_rt = vec![0.0; self.dim];
        let inv_lj = self.inverse_into(&z, &mut u_rt)?;
        if (inv_lj - verified_lj).abs() > 1e-11 * (1.0 + verified_lj.abs()) {
            return None;
        }
        for i in 0..self.dim {
            let err = (u_rt[i] - u[i]).abs();
            if !err.is_finite() || err > 1e-10 * (1.0 + u[i].abs()) {
                return None;
            }
        }
        Some(verified_lj)
    }

    /// Evaluate the forward diffeomorphism `u -> z(u)` with zero heap allocations once warm.
    #[allow(clippy::too_many_lines)]
    fn forward_with_scratch(
        &self,
        u: &[f64],
        z_out: &mut [f64],
        sc: &mut Bym2TransportScratch,
    ) -> Option<ForwardCache> {
        let d = self.dim;
        let n = self.spec.n_nodes;
        if u.len() != d || z_out.len() != d || !simd::all_finite(u) {
            return None;
        }
        sc.ensure_dims(d, n);

        // 1. Copy global coordinates and apply mandatory `Beta(1/2, 1/2)` warp on `rho_logit_coord`.
        z_out.copy_from_slice(u);
        let (psi, sin_psi, cos_psi, log_jac_rho) = if let Some(r) = self.spec.rho_logit_coord {
            let (psi, s_p, c_p, z_r, lj_r) = beta_half_warp_forward(u[r])?;
            z_out[r] = z_r;
            (psi, s_p, c_p, lj_r)
        } else {
            let rho = self.spec.rho_expr.eval_val(z_out, &mut sc.tape);
            if !(rho.is_finite() && rho > 0.0 && rho < 1.0) {
                return None;
            }
            let s_p = rho.sqrt();
            let c_p = (1.0 - rho).sqrt();
            (s_p.atan2(c_p), s_p, c_p, 0.0)
        };

        // 2. Evaluate live `(beta0, sigma)` at global coordinates `z_out` and form `(a, b)`.
        let beta0 = self.spec.beta0_expr.eval_val(z_out, &mut sc.tape);
        let sigma = self.spec.sigma_expr.eval_val(z_out, &mut sc.tape);
        if !beta0.is_finite() || !sigma.is_finite() || !(sigma > 0.0) {
            return None;
        }
        let a = sigma * cos_psi;
        let b = sigma * sin_psi * self.inv_sqrt_scaling_factor;
        let a2 = a * a;
        let b2 = b * b;
        if !a2.is_finite() || !b2.is_finite() {
            return None;
        }

        // 3. Fused O(N) loop for `d_i = 1 + a^2 w_i`, `lambda_i = b^2 w_i / d_i`, and `p_{0,i} + lambda_i`.
        let w = &self.obs_weights;
        let p0 = &self.p0_local;
        for i in 0..n {
            let wi = w[i];
            let di = 1.0 + a2 * wi;
            if !(di > 0.0) || !di.is_finite() {
                return None;
            }
            let inv_di = di.recip();
            let lam_i = b2 * wi * inv_di;
            let pt = p0[i] + lam_i;
            if !(pt > 0.0) || !pt.is_finite() {
                return None;
            }
            sc.d_vec[i] = di;
            sc.inv_d[i] = inv_di;
            sc.inv_sqrt_d[i] = inv_di.sqrt();
            sc.lam_vec[i] = lam_i;
            sc.p_tot[i] = pt;
            sc.inv_p_tot[i] = pt.recip();
        }
        vmath::ln(&sc.d_vec[..n], &mut sc.ln_d[..n]);
        vmath::ln(&sc.p_tot[..n], &mut sc.ln_p_tot[..n]);
        let mut sum_log_d = 0.0_f64;
        let mut sum_log_p = 0.0_f64;
        for i in 0..n {
            sum_log_d += sc.ln_d[i];
            sum_log_p += sc.ln_p_tot[i];
        }
        let (delta_g, delta_g_deriv) = self.delta_g_spline.eval_val_deriv(psi);
        let log_s = -0.5 * sum_log_p / (n as f64) + self.base_log_s_const + delta_g;
        let vol_s = log_s.exp();
        if !(vol_s > 0.0) || !vol_s.is_finite() {
            return None;
        }

        // 4. Apply forward matrix `A = (R_root^{-1})^T = Pi^T L_0^{-T} (I - beta v v^T) Pi` to `u_phi`.
        let phi_coords = &self.spec.phi_coords;
        let mut dot_vz = 0.0_f64;
        for k in 0..n {
            let zk = u[phi_coords[self.perm_fwd[k]]];
            sc.work_perm[k] = zk;
            dot_vz += self.rank1_v[k] * zk;
        }
        let coeff = self.rank1_beta * dot_vz;
        for k in 0..n {
            sc.work_perm[k] -= coeff * self.rank1_v[k];
        }
        // Zero-division sparse back-solve `L_0^T x_perm = work_perm`.
        self.solve_l0_transpose_fast(&mut sc.work_perm[..n]);

        // 5. Evaluate `C^2` tabulated shift `shift_i = m0_i(psi) + (beta0 - beta0_ref) * m1_i(psi)`,
        //    form `phi_i = shift_i + s * x_i`, and eliminate `theta_i` on live `(beta0, sigma, rho)`.
        let (idx, t) = spline_locate(psi, self.m0_spline.n_knots, self.m0_spline.inv_step);
        let (h00, h10, h01, h11, _, _, _, _) = hermite_basis(t);
        let (m0_a, s0_a, m0_b, s0_b) = self.m0_spline.knot_slices(idx);
        let (m1_a, s1_a, m1_b, s1_b) = self.m1_spline.knot_slices(idx);
        let db0 = beta0 - self.beta0_ref;
        let theta_coords = &self.spec.theta_coords;
        let y_tilde = &self.working_y;

        for i in 0..n {
            let x_i = sc.work_perm[self.perm_inv[i]];
            sc.x_orig[i] = x_i;
            let m0_i = h00 * m0_a[i] + h10 * s0_a[i] + h01 * m0_b[i] + h11 * s0_b[i];
            let m1_i = h00 * m1_a[i] + h10 * s1_a[i] + h01 * m1_b[i] + h11 * s1_b[i];
            let phi_i = (m0_i + db0 * m1_i) + vol_s * x_i;
            z_out[phi_coords[i]] = phi_i;

            let r_i = y_tilde[i] - beta0 - b * phi_i;
            let theta_i = a * w[i] * r_i * sc.inv_d[i] + u[theta_coords[i]] * sc.inv_sqrt_d[i];
            z_out[theta_coords[i]] = theta_i;
        }

        let total_log_jac = log_jac_rho + (n as f64) * log_s + self.log_det_a - 0.5 * sum_log_d;
        if !total_log_jac.is_finite() || !simd::all_finite(z_out) {
            return None;
        }
        Some(ForwardCache {
            beta0,
            sigma,
            psi,
            sin_psi,
            cos_psi,
            a,
            b,
            vol_s,
            delta_g_deriv,
            total_log_jac,
        })
    }

    /// Map a transformed-space draw `u` forward to original unconstrained coordinates `z(u)`,
    /// returning `Some(log |det dz/du|)`.
    #[must_use]
    pub fn forward_into(&self, u: &[f64], z_out: &mut [f64]) -> Option<f64> {
        BYM2_TRANSPORT_TLS.with(|cell| {
            let mut sc = cell.borrow_mut();
            self.forward_with_scratch(u, z_out, &mut sc)
                .map(|c| c.total_log_jac)
        })
    }

    /// Exact inverse map `z -> u(z)`, returning `Some(log |det dz/du|)` (the forward log-Jacobian).
    #[must_use]
    pub fn inverse_into(&self, z: &[f64], u_out: &mut [f64]) -> Option<f64> {
        let d = self.dim;
        let n = self.spec.n_nodes;
        if z.len() != d || u_out.len() != d || !simd::all_finite(z) {
            return None;
        }
        BYM2_TRANSPORT_TLS.with(|cell| {
            let sc = &mut *cell.borrow_mut();
            sc.ensure_dims(d, n);

            u_out.copy_from_slice(z);
            let (psi, sin_psi, cos_psi, log_jac_rho) = if let Some(r) = self.spec.rho_logit_coord {
                let (u_r, psi, s_p, c_p, lj_r) = beta_half_warp_inverse(z[r])?;
                u_out[r] = u_r;
                (psi, s_p, c_p, lj_r)
            } else {
                let rho = self.spec.rho_expr.eval_val(z, &mut sc.tape);
                if !(rho.is_finite() && rho > 0.0 && rho < 1.0) {
                    return None;
                }
                let s_p = rho.sqrt();
                let c_p = (1.0 - rho).sqrt();
                (s_p.atan2(c_p), s_p, c_p, 0.0)
            };

            let beta0 = self.spec.beta0_expr.eval_val(z, &mut sc.tape);
            let sigma = self.spec.sigma_expr.eval_val(z, &mut sc.tape);
            if !beta0.is_finite() || !sigma.is_finite() || !(sigma > 0.0) {
                return None;
            }
            let a = sigma * cos_psi;
            let b = sigma * sin_psi * self.inv_sqrt_scaling_factor;
            let a2 = a * a;
            let b2 = b * b;
            if !a2.is_finite() || !b2.is_finite() {
                return None;
            }

            let w = &self.obs_weights;
            let p0 = &self.p0_local;
            for i in 0..n {
                let wi = w[i];
                let di = 1.0 + a2 * wi;
                if !(di > 0.0) || !di.is_finite() {
                    return None;
                }
                let lam_i = b2 * wi / di;
                let pt = p0[i] + lam_i;
                if !(pt > 0.0) || !pt.is_finite() {
                    return None;
                }
                sc.d_vec[i] = di;
                sc.p_tot[i] = pt;
            }
            vmath::ln(&sc.d_vec[..n], &mut sc.ln_d[..n]);
            vmath::ln(&sc.p_tot[..n], &mut sc.ln_p_tot[..n]);
            let mut sum_log_d = 0.0_f64;
            let mut sum_log_p = 0.0_f64;
            for i in 0..n {
                sum_log_d += sc.ln_d[i];
                sum_log_p += sc.ln_p_tot[i];
            }
            let (delta_g, _) = self.delta_g_spline.eval_val_deriv(psi);
            let log_s = -0.5 * sum_log_p / (n as f64) + self.base_log_s_const + delta_g;
            let vol_s = log_s.exp();
            if !(vol_s > 0.0) || !vol_s.is_finite() {
                return None;
            }
            let inv_s = vol_s.recip();

            let (idx, t) = spline_locate(psi, self.m0_spline.n_knots, self.m0_spline.inv_step);
            let (h00, h10, h01, h11, _, _, _, _) = hermite_basis(t);
            let (m0_a, s0_a, m0_b, s0_b) = self.m0_spline.knot_slices(idx);
            let (m1_a, s1_a, m1_b, s1_b) = self.m1_spline.knot_slices(idx);
            let db0 = beta0 - self.beta0_ref;
            let phi_coords = &self.spec.phi_coords;
            let theta_coords = &self.spec.theta_coords;
            let y_tilde = &self.working_y;

            for i in 0..n {
                let phi_i = z[phi_coords[i]];
                let theta_i = z[theta_coords[i]];
                let di = sc.d_vec[i];
                let m_theta = a * w[i] * (y_tilde[i] - beta0 - b * phi_i) / di;
                u_out[theta_coords[i]] = (theta_i - m_theta) * di.sqrt();

                let m0_i = h00 * m0_a[i] + h10 * s0_a[i] + h01 * m0_b[i] + h11 * s0_b[i];
                let m1_i = h00 * m1_a[i] + h10 * s1_a[i] + h01 * m1_b[i] + h11 * s1_b[i];
                sc.x_orig[i] = (phi_i - (m0_i + db0 * m1_i)) * inv_s;
            }

            // `u_phi = Pi^T (I + alpha v v^T) L_0^T (Pi x_orig)`.
            for k in 0..n {
                sc.inv_tmp[k] = sc.x_orig[self.perm_fwd[k]];
            }
            if !self.plan.mul_lower_transpose(
                &self.l0_vals,
                &sc.inv_tmp[..n],
                &mut sc.work_perm[..n],
            ) {
                return None;
            }
            let mut dot_vw = 0.0_f64;
            for k in 0..n {
                dot_vw += self.rank1_v[k] * sc.work_perm[k];
            }
            let coeff = self.rank1_alpha * dot_vw;
            for k in 0..n {
                u_out[phi_coords[self.perm_fwd[k]]] = sc.work_perm[k] + coeff * self.rank1_v[k];
            }

            let total_lj = log_jac_rho + (n as f64) * log_s + self.log_det_a - 0.5 * sum_log_d;
            (total_lj.is_finite() && simd::all_finite(u_out)).then_some(total_lj)
        })
    }

    /// Push forward a single transformed-space draw `u` into original coordinates `z(u)`.
    #[must_use]
    pub fn push_forward_draw(&self, u: &[f64]) -> Vec<f64> {
        let mut z = vec![0.0; self.dim];
        if self.forward_into(u, &mut z).is_none() {
            z.fill(f64::NAN);
        }
        z
    }

    /// Push forward all sampled chains from transformed `u`-space back into original `z`-space.
    #[must_use]
    pub fn push_forward_chains(&self, chains: Vec<Vec<Vec<f64>>>) -> Vec<Vec<Vec<f64>>> {
        chains
            .into_iter()
            .map(|ch| ch.iter().map(|u| self.push_forward_draw(u)).collect())
            .collect()
    }

    /// Zero-division sparse forward solve `L_0 y = rhs` in place using cached `inv_l0_diag`.
    #[inline]
    fn solve_l0_fast(&self, rhs: &mut [f64]) {
        let col_ptr = self.plan.l_col_ptr();
        let row_idx = self.plan.l_row_idx();
        let l_vals = &self.l0_vals;
        let inv_diag = &self.inv_l0_diag;
        for j in 0..self.spec.n_nodes {
            let start = col_ptr[j];
            let end = col_ptr[j + 1];
            let y_j = rhs[j] * inv_diag[j];
            rhs[j] = y_j;
            for p in (start + 1)..end {
                rhs[row_idx[p]] -= l_vals[p] * y_j;
            }
        }
    }

    /// Zero-division sparse back-solve `L_0^T x = rhs` in place using cached `inv_l0_diag`.
    #[inline]
    fn solve_l0_transpose_fast(&self, rhs: &mut [f64]) {
        let col_ptr = self.plan.l_col_ptr();
        let row_idx = self.plan.l_row_idx();
        let l_vals = &self.l0_vals;
        let inv_diag = &self.inv_l0_diag;
        for j in (0..self.spec.n_nodes).rev() {
            let start = col_ptr[j];
            let end = col_ptr[j + 1];
            let mut s = rhs[j];
            for p in (start + 1)..end {
                s -= l_vals[p] * rhs[row_idx[p]];
            }
            rhs[j] = s * inv_diag[j];
        }
    }
}

impl<T: Target + ?Sized> Target for Bym2GuardedPulledTarget<'_, T> {
    fn dim(&self) -> usize {
        self.dim
    }

    fn log_density(&self, u: &[f64]) -> f64 {
        if u.len() != self.dim || !simd::all_finite(u) {
            return f64::NEG_INFINITY;
        }
        BYM2_TRANSPORT_TLS.with(|cell| {
            let mut sc = cell.borrow_mut();
            sc.ensure_dims(self.dim, self.spec.n_nodes);
            let mut z = core::mem::take(&mut sc.z_buf);
            let fwd = self.forward_with_scratch(u, &mut z, &mut sc);
            let res = match fwd {
                Some(cache) => {
                    let inner_lp = self.inner.log_density(&z);
                    let total = inner_lp + cache.total_log_jac;
                    if total.is_finite() {
                        total
                    } else {
                        f64::NEG_INFINITY
                    }
                }
                None => f64::NEG_INFINITY,
            };
            sc.z_buf = z;
            res
        })
    }

    #[allow(clippy::too_many_lines)]
    fn log_density_grad(&self, u: &[f64], grad_u: &mut [f64]) -> f64 {
        let d = self.dim;
        let n = self.spec.n_nodes;
        if u.len() != d || grad_u.len() != d || !simd::all_finite(u) {
            grad_u.fill(0.0);
            return f64::NEG_INFINITY;
        }
        BYM2_TRANSPORT_TLS.with(|cell| {
            let sc = &mut *cell.borrow_mut();
            sc.ensure_dims(d, n);
            let mut z = core::mem::take(&mut sc.z_buf);
            let mut grad_z = core::mem::take(&mut sc.grad_z);

            let res = (|| -> Option<f64> {
                let cache = self.forward_with_scratch(u, &mut z, sc)?;
                grad_z[..d].fill(0.0);
                let inner_lp = self.inner.log_density_grad(&z, &mut grad_z[..d]);
                let total_lp = inner_lp + cache.total_log_jac;
                if !total_lp.is_finite() || !simd::all_finite(&grad_z[..d]) {
                    return None;
                }

                // Direct inner gradients for untouched global coordinates.
                for i in 0..d {
                    grad_u[i] = if self.is_transformed_coord[i] {
                        0.0
                    } else {
                        grad_z[i]
                    };
                }

                let phi_coords = &self.spec.phi_coords;
                let theta_coords = &self.spec.theta_coords;
                let w = &self.obs_weights;
                let y_tilde = &self.working_y;
                let a = cache.a;
                let b = cache.b;
                let a2 = a * a;

                // Reverse Step 5: conditional `theta_i` and `-0.5 * sum ln d_i`.
                let mut d_beta0 = 0.0_f64;
                let mut d_a = 0.0_f64;
                let mut d_b = 0.0_f64;
                for i in 0..n {
                    let g_th = grad_z[theta_coords[i]];
                    let inv_d = sc.inv_d[i];
                    let inv_sq = sc.inv_sqrt_d[i];
                    let wi = w[i];
                    let phi_i = z[phi_coords[i]];
                    let r_i = y_tilde[i] - cache.beta0 - b * phi_i;
                    let u_th = u[theta_coords[i]];

                    grad_u[theta_coords[i]] = g_th * inv_sq;

                    let d_r = g_th * a * wi * inv_d;
                    d_beta0 -= d_r;
                    d_b -= d_r * phi_i;
                    sc.g_phi[i] = grad_z[phi_coords[i]] - d_r * b;

                    let a2w = a2 * wi;
                    let d_theta_da =
                        wi * r_i * (1.0 - a2w) * (inv_d * inv_d) - u_th * a * wi * inv_d * inv_sq;
                    d_a += g_th * d_theta_da - a * wi * inv_d;
                }

                // Reverse Step 4: `phi_i = m0_i(psi) + (beta0 - beta0_ref) * m1_i(psi) + s * x_i`
                // and `x = Pi^T L_0^{-T} (I - beta v v^T) Pi u_phi`.
                let (idx, t) =
                    spline_locate(cache.psi, self.m0_spline.n_knots, self.m0_spline.inv_step);
                let (h00, h10, h01, h11, dh00, dh10, dh01, dh11) = hermite_basis(t);
                let (m0_a, s0_a, m0_b, s0_b) = self.m0_spline.knot_slices(idx);
                let (m1_a, s1_a, m1_b, s1_b) = self.m1_spline.knot_slices(idx);
                let inv_step = self.m0_spline.inv_step;
                let db0 = cache.beta0 - self.beta0_ref;

                let mut d_psi = 0.0_f64;
                let mut d_s = 0.0_f64;
                for i in 0..n {
                    let gp = sc.g_phi[i];
                    let m1_i = h00 * m1_a[i] + h10 * s1_a[i] + h01 * m1_b[i] + h11 * s1_b[i];
                    let dm0_i = (dh00 * m0_a[i] + dh10 * s0_a[i] + dh01 * m0_b[i] + dh11 * s0_b[i])
                        * inv_step;
                    let dm1_i = (dh00 * m1_a[i] + dh10 * s1_a[i] + dh01 * m1_b[i] + dh11 * s1_b[i])
                        * inv_step;
                    d_beta0 += gp * m1_i;
                    d_psi += gp * (dm0_i + db0 * dm1_i);
                    d_s += gp * sc.x_orig[i];
                }

                // `g_u_phi = A^T (s * g_phi) = Pi^T (I - beta v v^T) L_0^{-1} (Pi (s * g_phi))`.
                for k in 0..n {
                    sc.g_x_perm[k] = cache.vol_s * sc.g_phi[self.perm_fwd[k]];
                }
                self.solve_l0_fast(&mut sc.g_x_perm[..n]);
                let mut dot_vt = 0.0_f64;
                for k in 0..n {
                    dot_vt += self.rank1_v[k] * sc.g_x_perm[k];
                }
                let coeff = self.rank1_beta * dot_vt;
                for k in 0..n {
                    grad_u[phi_coords[self.perm_fwd[k]]] = sc.g_x_perm[k] - coeff * self.rank1_v[k];
                }

                // Reverse Step 3: volume scalar `s = exp(log_s)` and `n * log_s`.
                let d_log_s = (n as f64) + cache.vol_s * d_s;
                d_psi += d_log_s * cache.delta_g_deriv;
                let c_s = -0.5 * d_log_s / (n as f64);
                let mut sum_a_vol = 0.0_f64;
                let mut sum_b_vol = 0.0_f64;
                for i in 0..n {
                    let q_i = w[i] * sc.inv_d[i] * sc.inv_p_tot[i];
                    sum_a_vol += q_i * sc.lam_vec[i];
                    sum_b_vol += q_i;
                }
                d_a += c_s * (-2.0 * a) * sum_a_vol;
                d_b += c_s * (2.0 * b) * sum_b_vol;

                // Reverse Step 2: `a = sigma * cos(psi)`, `b = sigma * sin(psi) / sqrt(c)`.
                let d_sigma =
                    d_a * cache.cos_psi + d_b * (cache.sin_psi * self.inv_sqrt_scaling_factor);
                d_psi += -d_a * cache.sigma * cache.sin_psi
                    + d_b * (cache.sigma * self.inv_sqrt_scaling_factor) * cache.cos_psi;

                if !d_beta0.is_finite() || !d_sigma.is_finite() || !d_psi.is_finite() {
                    return None;
                }

                // Reverse Step 1: pull `(beta0, sigma, psi)` back to `u`.
                let _ =
                    self.spec
                        .beta0_expr
                        .eval_val_and_accum_grad(&z, d_beta0, grad_u, &mut sc.tape);
                let _ =
                    self.spec
                        .sigma_expr
                        .eval_val_and_accum_grad(&z, d_sigma, grad_u, &mut sc.tape);

                if let Some(r) = self.spec.rho_logit_coord {
                    let u_r = u[r];
                    let phi_pdf = INV_SQRT_2PI * (-0.5 * u_r * u_r).exp();
                    let denom = cache.sin_psi * cache.cos_psi;
                    if !(denom > 0.0) || !denom.is_finite() {
                        return None;
                    }
                    let half_pi_phi = FRAC_PI_2 * phi_pdf;
                    let dz_du = (PI * phi_pdf) / denom;
                    let cos_2psi =
                        (cache.cos_psi - cache.sin_psi) * (cache.cos_psi + cache.sin_psi);
                    let d_lj_du = -u_r - half_pi_phi * (cos_2psi / denom);
                    grad_u[r] = grad_z[r] * dz_du + d_psi * half_pi_phi + d_lj_du;
                } else {
                    let denom = 2.0 * cache.sin_psi * cache.cos_psi;
                    if !(denom > 0.0) || !denom.is_finite() {
                        return None;
                    }
                    let d_rho = d_psi / denom;
                    let _ =
                        self.spec
                            .rho_expr
                            .eval_val_and_accum_grad(&z, d_rho, grad_u, &mut sc.tape);
                }

                simd::all_finite(grad_u).then_some(total_lp)
            })();

            sc.z_buf = z;
            sc.grad_z = grad_z;

            match res {
                Some(lp) => lp,
                None => {
                    grad_u.fill(0.0);
                    f64::NEG_INFINITY
                }
            }
        })
    }

    fn normalization(&self) -> NormalizationProvenance {
        self.inner.normalization()
    }
}

/// Validate all structural preconditions of a [`Bym2GuardedTransportSpec`], failing closed on any
/// violation.
fn validate_spec_structure(dim: usize, spec: &Bym2GuardedTransportSpec) -> Option<()> {
    let n = spec.n_nodes;
    if n < 4
        || dim <= 2 * n
        || spec.phi_coords.len() != n
        || spec.theta_coords.len() != n
        || !spec.soft_sum_prec.is_finite()
        || !(spec.soft_sum_prec > 0.0)
        || !spec.scaling_factor.is_finite()
        || !(spec.scaling_factor > 0.0)
    {
        return None;
    }
    if !is_graph_connected(n, &spec.edges) {
        return None;
    }
    // Check likelihood lengths & validity.
    match &spec.likelihood {
        Bym2LikelihoodSpec::PoissonLog { y, offset } => {
            if y.len() != n
                || offset.len() != n
                || y.iter().any(|&v| !v.is_finite() || v < 0.0)
                || y.iter().sum::<f64>() <= 0.0
                || !simd::all_finite(offset)
            {
                return None;
            }
        }
        Bym2LikelihoodSpec::Gaussian {
            y,
            offset,
            obs_prec,
        } => {
            if y.len() != n
                || offset.len() != n
                || obs_prec.len() != n
                || !simd::all_finite(y)
                || !simd::all_finite(offset)
                || obs_prec.iter().any(|&p| !p.is_finite() || !(p > 0.0))
            {
                return None;
            }
        }
    }

    // Verify `phi_coords` and `theta_coords` are pairwise disjoint and in bounds.
    let mut is_latent = vec![false; dim];
    for &c in spec.phi_coords.iter().chain(spec.theta_coords.iter()) {
        if c >= dim || is_latent[c] {
            return None;
        }
        is_latent[c] = true;
    }
    for expr in [&spec.beta0_expr, &spec.sigma_expr, &spec.rho_expr] {
        if expr.deps.iter().any(|&s| s >= dim || is_latent[s]) {
            return None;
        }
    }
    // Structural range proofs (`sigma > 0`, `rho in (0, 1)`), plus mandatory independent direct
    // scalar coordinates `(beta0, log sigma, logit rho)` so the cancellation-free `Beta(1/2, 1/2)`
    // warp and offset-only BYM2 contract always hold (avoiding `sigmoid(z) == 1.0` support
    // truncation for `logit rho > 36.7`).
    if !spec.sigma_expr.is_proved_strictly_positive() || !spec.rho_expr.is_proved_unit_interval() {
        return None;
    }
    let r = spec.rho_logit_coord?;
    if r >= dim
        || is_latent[r]
        || spec.rho_expr.single_sigmoid_slot() != Some(r)
        || spec.beta0_expr.deps.contains(&r)
        || spec.sigma_expr.deps.contains(&r)
    {
        return None;
    }
    let b = spec.beta0_coord?;
    if b >= dim || is_latent[b] || spec.beta0_expr.single_identity_slot() != Some(b) {
        return None;
    }
    let s = spec.sigma_log_coord?;
    if s >= dim || is_latent[s] || spec.sigma_expr.single_exp_slot() != Some(s) {
        return None;
    }
    Some(())
}

/// Build an AMD-ordered [`SparseGaussianPlan`] from graph edges (plus all diagonals).
fn build_bym2_amd_plan(
    n_nodes: usize,
    edges: &[(usize, usize, f64)],
) -> Option<(SparseGaussianPlan, Vec<usize>, Vec<usize>)> {
    let mut sym_pairs = Vec::with_capacity(n_nodes + edges.len());
    for i in 0..n_nodes {
        sym_pairs.push((i, i));
    }
    for &(u, v, _) in edges {
        sym_pairs.push((u, v));
    }
    SparseGaussianPlan::try_new_amd(n_nodes, &sym_pairs)
}

/// Solve `L (I + v v^T) L^T x_perm = rhs_perm` and unpermute `x_orig[i] = x_perm[perm_inv[i]]`.
fn solve_rank1_spd_unperm(
    plan: &SparseGaussianPlan,
    l_vals: &[f64],
    v: &[f64],
    q: f64,
    perm_inv: &[usize],
    rhs_perm: &mut [f64],
) -> Option<Vec<f64>> {
    let n = plan.dim();
    if !plan.solve_lower_in_place(l_vals, rhs_perm) {
        return None;
    }
    let mut dot_vy = 0.0_f64;
    for k in 0..n {
        dot_vy += v[k] * rhs_perm[k];
    }
    let scale = dot_vy / (1.0 + q);
    for k in 0..n {
        rhs_perm[k] -= scale * v[k];
    }
    if !plan.solve_lower_transpose_in_place(l_vals, rhs_perm) {
        return None;
    }
    let mut x_orig = vec![0.0_f64; n];
    for i in 0..n {
        x_orig[i] = rhs_perm[perm_inv[i]];
    }
    simd::all_finite(&x_orig).then_some(x_orig)
}

/// Deterministic safeguarded 1D quadratic maximizer (3–5 evaluations per call).
fn optimize_1d_quad(
    mut x0: f64,
    mut f0: f64,
    step: f64,
    lo: f64,
    hi: f64,
    mut eval: impl FnMut(f64) -> Option<f64>,
) -> (f64, f64) {
    let xp = (x0 + step).clamp(lo, hi);
    let xm = (x0 - step).clamp(lo, hi);
    let fp = if (xp - x0).abs() > 1e-12 {
        eval(xp)
    } else {
        None
    };
    let fm = if (xm - x0).abs() > 1e-12 {
        eval(xm)
    } else {
        None
    };
    // Try parabolic peak if both neighbors exist and form a concave bracket.
    if let (Some(vp), Some(vm)) = (fp, fm) {
        let h1 = xp - x0;
        let h2 = x0 - xm;
        if h1 > 0.0 && h2 > 0.0 {
            let d2 = 2.0 * (h2 * vp - (h1 + h2) * f0 + h1 * vm) / (h1 * h2 * (h1 + h2));
            let d1 = (h2 * h2 * (vp - f0) + h1 * h1 * (f0 - vm)) / (h1 * h2 * (h1 + h2));
            if d2 < -1e-8 && d1.is_finite() {
                let x_cand = (x0 - d1 / d2).clamp(lo, hi);
                if (x_cand - x0).abs() <= 2.5 * step
                    && let Some(fc) = eval(x_cand)
                    && fc > f0
                {
                    x0 = x_cand;
                    f0 = fc;
                }
            }
        }
        if vp > f0 {
            x0 = xp;
            f0 = vp;
        }
        if vm > f0 {
            x0 = xm;
            f0 = vm;
        }
    } else {
        if let Some(vp) = fp
            && vp > f0
        {
            x0 = xp;
            f0 = vp;
        }
        if let Some(vm) = fm
            && vm > f0
        {
            x0 = xm;
            f0 = vm;
        }
    }
    (x0, f0)
}

/// Internal workspace for deterministic Laplace marginal pilot calibration.
struct LaplacePilotCtx<'a, T: Target + ?Sized> {
    inner: &'a T,
    spec: &'a Bym2GuardedTransportSpec,
    plan: &'a SparseGaussianPlan,
    perm_fwd: &'a [usize],
    perm_inv: &'a [usize],
    lap_base_vals: Vec<f64>,
    diag_a_slot: Vec<usize>,
    ws: SparseGaussianWorkspace,
    a_vals: Vec<f64>,
    v_k: Vec<f64>,
    rhs_perm: Vec<f64>,
    diag_k: Vec<f64>,
    phi_warm: Vec<f64>,
    theta_warm: Vec<f64>,
    z_buf: Vec<f64>,
    tape: TapeScratch,
    evals: u64,
}

impl<T: Target + ?Sized> LaplacePilotCtx<'_, T> {
    fn set_globals(&mut self, b0: f64, log_sig: f64, logit_rho: f64) -> Option<(f64, f64, f64)> {
        self.z_buf.fill(0.0);
        if let Some(bc) = self.spec.beta0_coord {
            self.z_buf[bc] = b0;
        }
        if let Some(sc) = self.spec.sigma_log_coord {
            self.z_buf[sc] = log_sig;
        }
        if let Some(rc) = self.spec.rho_logit_coord {
            self.z_buf[rc] = logit_rho;
        }
        let beta0 = self.spec.beta0_expr.eval_val(&self.z_buf, &mut self.tape);
        let sigma = self.spec.sigma_expr.eval_val(&self.z_buf, &mut self.tape);
        let rho = self.spec.rho_expr.eval_val(&self.z_buf, &mut self.tape);
        if !(beta0.is_finite()
            && sigma.is_finite()
            && sigma > 0.0
            && rho.is_finite()
            && rho > 0.0
            && rho < 1.0)
        {
            return None;
        }
        Some((beta0, sigma, rho))
    }

    /// Solve the conditional mode `(phi_hat, theta_hat)` given `(beta0, sigma, rho)`, returning
    /// `(log_det_H, obs_weights, working_y)`.
    #[allow(clippy::too_many_lines)]
    fn solve_conditional_mode(
        &mut self,
        beta0: f64,
        sigma: f64,
        rho: f64,
    ) -> Option<(f64, Vec<f64>, Vec<f64>)> {
        let n = self.spec.n_nodes;
        let a = sigma * (1.0 - rho).sqrt();
        let b = sigma * (rho / self.spec.scaling_factor).sqrt();
        let a2 = a * a;
        let b2 = b * b;
        let sqrt_kappa = self.spec.soft_sum_prec.sqrt();

        match &self.spec.likelihood {
            Bym2LikelihoodSpec::Gaussian {
                y,
                offset,
                obs_prec,
            } => {
                let mut sum_log_d = 0.0_f64;
                let mut y_tilde = vec![0.0_f64; n];
                for i in 0..n {
                    let w_i = obs_prec[i];
                    let d_i = 1.0 + a2 * w_i;
                    sum_log_d += d_i.ln();
                    self.diag_k[i] = (b2 * w_i / d_i).max(GROUNDING_EPS);
                    y_tilde[i] = y[i] - offset[i];
                }
                self.a_vals.copy_from_slice(&self.lap_base_vals);
                for i in 0..n {
                    self.a_vals[self.diag_a_slot[i]] += self.diag_k[i];
                }
                let log_det_p = self
                    .plan
                    .factor_llt_into(&self.a_vals, &mut self.ws.l_vals)?;
                self.v_k.fill(sqrt_kappa);
                if !self
                    .plan
                    .solve_lower_in_place(&self.ws.l_vals, &mut self.v_k)
                {
                    return None;
                }
                let q: f64 = self.v_k.iter().map(|&x| x * x).sum();
                for k in 0..n {
                    let i = self.perm_fwd[k];
                    let w_i = obs_prec[i];
                    self.rhs_perm[k] = b * w_i * (y_tilde[i] - beta0) / (1.0 + a2 * w_i);
                }
                let phi_hat = solve_rank1_spd_unperm(
                    self.plan,
                    &self.ws.l_vals,
                    &self.v_k,
                    q,
                    self.perm_inv,
                    &mut self.rhs_perm,
                )?;
                for i in 0..n {
                    let w_i = obs_prec[i];
                    self.theta_warm[i] =
                        a * w_i * (y_tilde[i] - beta0 - b * phi_hat[i]) / (1.0 + a2 * w_i);
                }
                self.phi_warm = phi_hat;
                let log_det_h = sum_log_d + log_det_p + (1.0 + q).ln();
                Some((log_det_h, obs_prec.clone(), y_tilde))
            }
            Bym2LikelihoodSpec::PoissonLog { y, offset } => {
                let mut phi = self.phi_warm.clone();
                let mut theta = self.theta_warm.clone();
                let mut w_vec = vec![1.0_f64; n];
                let mut y_tilde = vec![0.0_f64; n];

                let cond_obj = |ph: &[f64], th: &[f64]| -> f64 {
                    let mut obj = 0.0_f64;
                    let mut sum_phi = 0.0_f64;
                    for i in 0..n {
                        let eta = (offset[i] + beta0 + a * th[i] + b * ph[i]).clamp(-25.0, 25.0);
                        obj += y[i] * eta - eta.exp() - 0.5 * th[i] * th[i];
                        sum_phi += ph[i];
                    }
                    obj -= 0.5 * self.spec.soft_sum_prec * sum_phi * sum_phi;
                    for &(u, v, ew) in &self.spec.edges {
                        let diff = ph[u] - ph[v];
                        obj -= 0.5 * ew * diff * diff;
                    }
                    obj
                };

                let mut cur_obj = cond_obj(&phi, &theta);
                for _iter in 0..14 {
                    for i in 0..n {
                        let eta =
                            (offset[i] + beta0 + a * theta[i] + b * phi[i]).clamp(-20.0, 20.0);
                        let mu = eta.exp();
                        let wi = mu.clamp(1e-6, 1e6);
                        w_vec[i] = wi;
                        y_tilde[i] = (eta - offset[i]) + (y[i] - mu) / wi;
                        let di = 1.0 + a2 * wi;
                        self.diag_k[i] = (b2 * wi / di).max(GROUNDING_EPS);
                    }
                    self.a_vals.copy_from_slice(&self.lap_base_vals);
                    for i in 0..n {
                        self.a_vals[self.diag_a_slot[i]] += self.diag_k[i];
                    }
                    let _ = self
                        .plan
                        .factor_llt_into(&self.a_vals, &mut self.ws.l_vals)?;
                    self.v_k.fill(sqrt_kappa);
                    if !self
                        .plan
                        .solve_lower_in_place(&self.ws.l_vals, &mut self.v_k)
                    {
                        return None;
                    }
                    let q: f64 = self.v_k.iter().map(|&x| x * x).sum();

                    for k in 0..n {
                        let i = self.perm_fwd[k];
                        let wi = w_vec[i];
                        self.rhs_perm[k] = b * wi * (y_tilde[i] - beta0) / (1.0 + a2 * wi);
                    }
                    let phi_cand = solve_rank1_spd_unperm(
                        self.plan,
                        &self.ws.l_vals,
                        &self.v_k,
                        q,
                        self.perm_inv,
                        &mut self.rhs_perm,
                    )?;
                    let mut theta_cand = vec![0.0_f64; n];
                    for i in 0..n {
                        let wi = w_vec[i];
                        theta_cand[i] =
                            a * wi * (y_tilde[i] - beta0 - b * phi_cand[i]) / (1.0 + a2 * wi);
                    }

                    // Backtracking line search to guarantee monotone ascent.
                    let mut step = 1.0_f64;
                    let mut max_delta = 0.0_f64;
                    let mut accepted = false;
                    let mut next_phi = vec![0.0_f64; n];
                    let mut next_theta = vec![0.0_f64; n];
                    for _ls in 0..7 {
                        max_delta = 0.0;
                        for i in 0..n {
                            let np = phi[i] + step * (phi_cand[i] - phi[i]);
                            let nt = theta[i] + step * (theta_cand[i] - theta[i]);
                            max_delta = max_delta
                                .max((np - phi[i]).abs())
                                .max((nt - theta[i]).abs());
                            next_phi[i] = np;
                            next_theta[i] = nt;
                        }
                        let next_obj = cond_obj(&next_phi, &next_theta);
                        if next_obj.is_finite() && next_obj >= cur_obj - 1e-10 {
                            phi = next_phi;
                            theta = next_theta;
                            cur_obj = next_obj;
                            accepted = true;
                            break;
                        }
                        step *= 0.5;
                    }
                    if !accepted || max_delta < 1e-5 {
                        break;
                    }
                }

                // Recompute exact working quadratic + Hessian log-det at final `(phi, theta)`.
                let mut sum_log_d = 0.0_f64;
                for i in 0..n {
                    let eta = (offset[i] + beta0 + a * theta[i] + b * phi[i]).clamp(-20.0, 20.0);
                    let mu = eta.exp();
                    let wi = mu.clamp(1e-6, 1e6);
                    w_vec[i] = wi;
                    y_tilde[i] = (eta - offset[i]) + (y[i] - mu) / wi;
                    let di = 1.0 + a2 * wi;
                    sum_log_d += di.ln();
                    self.diag_k[i] = (b2 * wi / di).max(GROUNDING_EPS);
                }
                self.a_vals.copy_from_slice(&self.lap_base_vals);
                for i in 0..n {
                    self.a_vals[self.diag_a_slot[i]] += self.diag_k[i];
                }
                let log_det_p = self
                    .plan
                    .factor_llt_into(&self.a_vals, &mut self.ws.l_vals)?;
                self.v_k.fill(sqrt_kappa);
                if !self
                    .plan
                    .solve_lower_in_place(&self.ws.l_vals, &mut self.v_k)
                {
                    return None;
                }
                let q: f64 = self.v_k.iter().map(|&x| x * x).sum();
                let last_log_det_h = sum_log_d + log_det_p + (1.0 + q).ln();

                self.phi_warm = phi;
                self.theta_warm = theta;
                last_log_det_h
                    .is_finite()
                    .then_some((last_log_det_h, w_vec, y_tilde))
            }
        }
    }

    fn eval_marginal_lp(&mut self, b0: f64, log_sig: f64, logit_rho: f64) -> Option<f64> {
        let (beta0, sigma, rho) = self.set_globals(b0, log_sig, logit_rho)?;
        let (log_det_h, _, _) = self.solve_conditional_mode(beta0, sigma, rho)?;
        for (i, &c) in self.spec.phi_coords.iter().enumerate() {
            self.z_buf[c] = self.phi_warm[i];
        }
        for (i, &c) in self.spec.theta_coords.iter().enumerate() {
            self.z_buf[c] = self.theta_warm[i];
        }
        let target_lp = self.inner.log_density(&self.z_buf);
        self.evals += 1;
        let marg = target_lp - 0.5 * log_det_h;
        marg.is_finite().then_some(marg)
    }

    fn extract_working_quadratic(
        &mut self,
        b0: f64,
        log_sig: f64,
        logit_rho: f64,
    ) -> Option<(f64, f64, f64, Vec<f64>, Vec<f64>)> {
        let (beta0, sigma, rho) = self.set_globals(b0, log_sig, logit_rho)?;
        let (_, w_vec, y_tilde) = self.solve_conditional_mode(beta0, sigma, rho)?;
        Some((beta0, sigma, rho, w_vec, y_tilde))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cascade::engine::{CascadeConfig, run_cascade_with_model};
    use numenomics_ir::graph::{Expr, FactorGraph};
    use numenomics_ir::{CompiledScalarExpr, ModelGraph};

    /// Deterministic PRNG (SplitMix64) for reproducible synthetic planar-graph BYM2 fixtures.
    struct SplitMix64(u64);

    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        fn next_f64(&mut self) -> f64 {
            ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        }

        fn next_normal(&mut self) -> f64 {
            let u1 = self.next_f64().max(1e-12);
            let u2 = self.next_f64();
            (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
        }

        fn next_poisson(&mut self, lambda: f64) -> u64 {
            if lambda <= 0.0 {
                return 0;
            }
            if lambda < 30.0 {
                let l = (-lambda).exp();
                let mut k = 0u64;
                let mut p = 1.0_f64;
                loop {
                    k += 1;
                    p *= self.next_f64().max(1e-15);
                    if p <= l {
                        return k - 1;
                    }
                }
            }
            // Normal approximation for large lambda in synthetic data generation only.
            (lambda + lambda.sqrt() * self.next_normal())
                .round()
                .max(0.0) as u64
        }
    }

    /// Build a connected irregular planar-like graph on `rows x cols` with random diagonal chords
    /// and a few pruned non-bridge edges so degrees vary realistically (2..6).
    fn irregular_planar_graph(rows: usize, cols: usize, seed: u64) -> Vec<(usize, usize, f64)> {
        let n = rows * cols;
        let mut rng = SplitMix64(seed);
        let mut edges = Vec::new();
        for r in 0..rows {
            for c in 0..cols {
                let u = r * cols + c;
                if c + 1 < cols {
                    edges.push((u, u + 1, 1.0));
                }
                if r + 1 < rows {
                    edges.push((u, u + cols, 1.0));
                }
                // Add irregular non-crossing diagonal chords in ~40% of cells.
                if r + 1 < rows && c + 1 < cols && rng.next_f64() < 0.4 {
                    if rng.next_f64() < 0.5 {
                        edges.push((u, u + cols + 1, 1.0));
                    } else {
                        edges.push((u + 1, u + cols, 1.0));
                    }
                }
            }
        }
        assert!(is_graph_connected(n, &edges));
        edges
    }

    /// Exact BYM2 Poisson-log target matching `bym2_offset_only.stan`:
    /// - `z[0] = beta0 ~ normal(0, 1)`
    /// - `z[1] = log(sigma)`, `sigma ~ half-normal(0, 1)` (+ `log(sigma)` Jacobian)
    /// - `z[2] = logit(rho)`, `rho ~ beta(0.5, 0.5)` (+ `ln(rho) + ln(1 - rho)` Jacobian)
    /// - `z[3..3+N] = theta ~ normal(0, 1)`
    /// - `z[3+N..3+2N] = phi`, ICAR `-0.5 sum w_e (phi_u - phi_v)^2`, `sum(phi) ~ normal(0, 0.001 * N)`
    /// - `y[i] ~ poisson_log(log_e[i] + beta0 + sigma * (sqrt(1 - rho) * theta[i] + sqrt(rho / c) * phi[i]))`
    struct SyntheticBym2Target {
        n: usize,
        edges: Vec<(usize, usize, f64)>,
        soft_sum_prec: f64,
        scaling_factor: f64,
        y: Vec<f64>,
        log_e: Vec<f64>,
    }

    impl SyntheticBym2Target {
        fn build_spec(&self) -> Bym2GuardedTransportSpec {
            let n = self.n;
            Bym2GuardedTransportSpec {
                n_nodes: n,
                phi_coords: (3 + n..3 + 2 * n).collect(),
                theta_coords: (3..3 + n).collect(),
                edges: self.edges.clone(),
                soft_sum_prec: self.soft_sum_prec,
                scaling_factor: self.scaling_factor,
                beta0_expr: CompiledScalarExpr::from_expr(&Expr::slot(0)),
                beta0_coord: Some(0),
                sigma_expr: CompiledScalarExpr::from_expr(&Expr::slot(1).exp()),
                sigma_log_coord: Some(1),
                rho_expr: CompiledScalarExpr::from_expr(&Expr::slot(2).sigmoid()),
                rho_logit_coord: Some(2),
                likelihood: Bym2LikelihoodSpec::PoissonLog {
                    y: self.y.clone(),
                    offset: self.log_e.clone(),
                },
                requires_affine_peel: false,
            }
        }

        fn eval_lp_grad(&self, z: &[f64], grad: Option<&mut [f64]>) -> f64 {
            let n = self.n;
            let beta0 = z[0];
            let log_sig = z[1];
            let logit_rho = z[2];
            let sigma = log_sig.exp();
            let rho = 1.0 / (1.0 + (-logit_rho).exp());
            let one_m_rho = 1.0 / (1.0 + logit_rho.exp());
            if !sigma.is_finite() || !(sigma > 0.0) || !(rho > 0.0) || !(one_m_rho > 0.0) {
                if let Some(g) = grad {
                    g.fill(0.0);
                }
                return f64::NEG_INFINITY;
            }
            let sqrt_1mr = one_m_rho.sqrt();
            let sqrt_r_c = (rho / self.scaling_factor).sqrt();
            let a = sigma * sqrt_1mr;
            let b = sigma * sqrt_r_c;

            // Priors + Pass-6 bijector Jacobians:
            // beta0 ~ N(0, 1)
            let mut lp = -0.5 * beta0 * beta0;
            // sigma ~ N+(0, 1) + log_sig Jacobian
            lp += -0.5 * sigma * sigma + log_sig;
            // rho ~ Beta(0.5, 0.5) + logit Jacobian = +0.5 ln(rho) + 0.5 ln(1 - rho)
            lp += 0.5 * rho.ln() + 0.5 * one_m_rho.ln();

            let theta = &z[3..3 + n];
            let phi = &z[3 + n..3 + 2 * n];

            let mut sum_phi = 0.0_f64;
            for i in 0..n {
                lp -= 0.5 * theta[i] * theta[i];
                sum_phi += phi[i];
                let eta = self.log_e[i] + beta0 + a * theta[i] + b * phi[i];
                let mu = eta.exp();
                if !mu.is_finite() {
                    if let Some(g) = grad {
                        g.fill(0.0);
                    }
                    return f64::NEG_INFINITY;
                }
                lp += self.y[i] * eta - mu;
            }
            lp -= 0.5 * self.soft_sum_prec * sum_phi * sum_phi;
            for &(u, v, ew) in &self.edges {
                let diff = phi[u] - phi[v];
                lp -= 0.5 * ew * diff * diff;
            }
            if !lp.is_finite() {
                if let Some(g) = grad {
                    g.fill(0.0);
                }
                return f64::NEG_INFINITY;
            }

            if let Some(g) = grad {
                g.fill(0.0);
                let mut d_beta0 = -beta0;
                let mut d_a = 0.0_f64;
                let mut d_b = 0.0_f64;
                let g_sum_phi = -self.soft_sum_prec * sum_phi;
                for i in 0..n {
                    let eta = self.log_e[i] + beta0 + a * theta[i] + b * phi[i];
                    let r = self.y[i] - eta.exp();
                    d_beta0 += r;
                    d_a += r * theta[i];
                    d_b += r * phi[i];
                    g[3 + i] = -theta[i] + r * a;
                    g[3 + n + i] = g_sum_phi + r * b;
                }
                for &(u, v, ew) in &self.edges {
                    let f = ew * (phi[u] - phi[v]);
                    g[3 + n + u] -= f;
                    g[3 + n + v] += f;
                }
                let d_sigma = -sigma + d_a * sqrt_1mr + d_b * sqrt_r_c;
                let d_log_sig = 1.0 + d_sigma * sigma;
                // d(a)/d(logit_rho) = -0.5 * sigma * rho * sqrt(1 - rho)
                // d(b)/d(logit_rho) = +0.5 * sigma * (1 - rho) * sqrt(rho / c)
                let d_logit_rho = 0.5 * (one_m_rho - rho) - 0.5 * d_a * sigma * rho * sqrt_1mr
                    + 0.5 * d_b * sigma * one_m_rho * sqrt_r_c;
                g[0] = d_beta0;
                g[1] = d_log_sig;
                g[2] = d_logit_rho;
            }
            lp
        }
    }

    impl Target for SyntheticBym2Target {
        fn dim(&self) -> usize {
            3 + 2 * self.n
        }

        fn log_density(&self, x: &[f64]) -> f64 {
            self.eval_lp_grad(x, None)
        }

        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            self.eval_lp_grad(x, Some(grad))
        }
    }

    fn make_synthetic_bym2(
        rows: usize,
        cols: usize,
        exposure_scale: f64,
        sigma_true: f64,
        rho_true: f64,
        seed: u64,
    ) -> SyntheticBym2Target {
        let n = rows * cols;
        let edges = irregular_planar_graph(rows, cols, seed);
        let soft_sum_prec = (0.001 * (n as f64)).powi(2).recip();
        let scaling_factor = 0.65_f64;

        // Generate a smooth spatial field + IID noise and Poisson counts.
        let mut rng = SplitMix64(seed ^ 0xA5A5_5A5A);
        let mut phi_true = vec![0.0_f64; n];
        for r in 0..rows {
            for c in 0..cols {
                let u = r * cols + c;
                let xr = (r as f64) / (rows as f64);
                let xc = (c as f64) / (cols as f64);
                phi_true[u] = (PI * xr).cos() * (PI * xc).sin() + 0.25 * rng.next_normal();
            }
        }
        let mean_phi = phi_true.iter().sum::<f64>() / (n as f64);
        for v in &mut phi_true {
            *v -= mean_phi;
        }
        let mut y = Vec::with_capacity(n);
        let mut log_e = Vec::with_capacity(n);
        let beta0_true = -0.25_f64;
        for i in 0..n {
            let e_i = exposure_scale * (0.5 + 1.5 * rng.next_f64());
            let le = e_i.ln();
            let th_i = rng.next_normal();
            let eta = le
                + beta0_true
                + sigma_true
                    * ((1.0 - rho_true).sqrt() * th_i
                        + (rho_true / scaling_factor).sqrt() * phi_true[i]);
            y.push(rng.next_poisson(eta.exp()) as f64);
            log_e.push(le);
        }
        SyntheticBym2Target {
            n,
            edges,
            soft_sum_prec,
            scaling_factor,
            y,
            log_e,
        }
    }

    fn fd6(mut f: impl FnMut(f64) -> f64, x0: f64, h: f64) -> f64 {
        let fd4 = |s: f64, f: &mut dyn FnMut(f64) -> f64| {
            (f(x0 - 2.0 * s) - 8.0 * f(x0 - s) + 8.0 * f(x0 + s) - f(x0 + 2.0 * s)) / (12.0 * s)
        };
        (16.0 * fd4(0.5 * h, &mut f) - fd4(h, &mut f)) / 15.0
    }

    #[test]
    fn bym2_guarded_roundtrip_logjac_and_fd_gradient_parity_across_extremes() {
        let target = make_synthetic_bym2(6, 6, 25.0, 0.55, 0.65, 42);
        let spec = target.build_spec();
        let Bym2CalibrationOutcome::Active { target: pulled, .. } =
            Bym2GuardedPulledTarget::try_calibrate_and_new(
                &target,
                spec.clone(),
                MAX_PILOT_LOG_SIGMA_SD,
            )
        else {
            panic!("expected active guarded BYM2 transport");
        };
        let d = target.dim();
        let mut rng = SplitMix64(1337);

        // Test diverse points including extreme rho -> 0+, rho -> 1-, small sigma, large sigma.
        let extreme_cases: [(f64, f64, f64); 6] = [
            (-0.2, -0.6, 0.0),  // center
            (0.4, -3.5, -4.5),  // small sigma, rho -> 0+ (~3e-11)
            (-0.8, -3.5, 4.5),  // small sigma, rho -> 1- (1 - ~3e-11)
            (0.7, 1.2, -3.2),   // large sigma (~3.3), rho -> 0+
            (-0.5, 0.8, 3.2),   // large sigma (~2.2), rho -> 1-
            (0.15, -0.4, 1.35), // typical interior
        ];

        for (case_idx, &(b0, lsig, u_rho)) in extreme_cases.iter().enumerate() {
            let mut u = vec![0.0; d];
            u[0] = b0;
            u[1] = lsig;
            u[2] = u_rho;
            let lat_scale = if lsig > 0.5 { 0.2 } else { 0.6 };
            for ui in &mut u[3..] {
                *ui = lat_scale * rng.next_normal();
            }

            // 1. Exact roundtrip `inverse(forward(u)) == u` (<= 1e-13).
            let mut z = vec![0.0; d];
            let lj_fwd = pulled.forward_into(&u, &mut z).expect("forward ok");
            let mut u_rt = vec![0.0; d];
            let lj_inv = pulled.inverse_into(&z, &mut u_rt).expect("inverse ok");
            assert!(
                (lj_fwd - lj_inv).abs() <= 1e-12 * (1.0 + lj_fwd.abs()),
                "case {case_idx}: log-jac fwd={lj_fwd} vs inv={lj_inv}"
            );
            let max_rt_err = u
                .iter()
                .zip(&u_rt)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_rt_err <= 1e-13 * (1.0 + u.iter().map(|x| x.abs()).fold(0.0_f64, f64::max)),
                "case {case_idx}: roundtrip err={max_rt_err:.3e}"
            );

            // 2. Exact log-density + log-Jacobian parity vs unmodified target (<= 1e-12).
            let lp_pulled = pulled.log_density(&u);
            let lp_direct = target.log_density(&z) + lj_fwd;
            assert!(
                (lp_pulled - lp_direct).abs() <= 1e-12 * (1.0 + lp_direct.abs()),
                "case {case_idx}: lp parity {lp_pulled} vs {lp_direct}"
            );

            // 3. Finite-difference gradient parity (<= 1e-7) across ALL coordinates.
            let mut g_analytic = vec![0.0; d];
            let lp_grad = pulled.log_density_grad(&u, &mut g_analytic);
            assert!((lp_grad - lp_pulled).abs() <= 1e-12 * (1.0 + lp_pulled.abs()));
            for j in 0..d {
                let h = 1e-4;
                let g_fd = fd6(
                    |xj| {
                        let mut up = u.clone();
                        up[j] = xj;
                        pulled.log_density(&up)
                    },
                    u[j],
                    h,
                );
                let err = (g_analytic[j] - g_fd).abs();
                let tol = 1e-7 * (1.0 + g_fd.abs());
                assert!(
                    err <= tol,
                    "case {case_idx} coord {j}: analytic={} fd={} err={err:.3e} > tol={tol:.3e}",
                    g_analytic[j],
                    g_fd
                );
            }
        }

        // Also verify exact covariance identity `(s A) (s A)^T == s^2 Q_0^{-1}` (`precisionRoot_forward`,
        // NOT `s^2 Q_0`!).
        let n = target.n;
        let mut a_mat = vec![vec![0.0_f64; n]; n];
        let mut u0 = vec![0.0; d];
        u0[0] = pulled.beta0_ref;
        u0[1] = pulled.sigma_ref.ln();
        u0[2] = beta_half_warp_inverse((pulled.rho_ref / (1.0 - pulled.rho_ref)).ln())
            .expect("inv")
            .0;
        let mut sc_cov = Bym2TransportScratch::default();
        let mut z0 = vec![0.0; d];
        let cache0 = pulled
            .forward_with_scratch(&u0, &mut z0, &mut sc_cov)
            .expect("fwd0");
        let s_ref = cache0.vol_s;
        for j in 0..n {
            let mut uj = u0.clone();
            uj[3 + n + j] = 1.0;
            let mut zj = vec![0.0; d];
            pulled.forward_into(&uj, &mut zj).expect("fwdj");
            for i in 0..n {
                a_mat[i][j] = (zj[3 + n + i] - z0[3 + n + i]) / s_ref;
            }
        }
        // Form `Q_0 = L_G + diag(diag_ref) + kappa 1 1^T` and check `Q_0 (A A^T) == I`.
        let mut q0 = vec![vec![pulled.spec.soft_sum_prec; n]; n];
        for i in 0..n {
            q0[i][i] += pulled.diag_ref[i];
        }
        for &(u, v, ew) in &pulled.spec.edges {
            q0[u][u] += ew;
            q0[v][v] += ew;
            q0[u][v] -= ew;
            q0[v][u] -= ew;
        }
        let mut aat = vec![vec![0.0_f64; n]; n];
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    aat[i][j] += a_mat[i][k] * a_mat[j][k];
                }
            }
        }
        for i in 0..n {
            for j in 0..n {
                let mut prod = 0.0_f64;
                for k in 0..n {
                    prod += q0[i][k] * aat[k][j];
                }
                let want = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (prod - want).abs() < 1e-11,
                    "Q_0 (A A^T) [{i},{j}] = {prod} != {want}"
                );
            }
        }

        // Exact D x D finite-difference Jacobian determinant check:
        // verifies `lj_fwd == log |det (dz/du)|` independently of the analytic formula!
        let mut u_jac = vec![0.0; d];
        u_jac[0] = -0.35;
        u_jac[1] = -0.55;
        u_jac[2] = 0.72;
        for ui in &mut u_jac[3..] {
            *ui = 0.4 * rng.next_normal();
        }
        let mut z_base = vec![0.0; d];
        let lj_exact = pulled.forward_into(&u_jac, &mut z_base).expect("fwd jac");
        let h_j = 1e-6;
        let mut jac = faer::Mat::<f64>::zeros(d, d);
        let mut zp = vec![0.0; d];
        let mut zm = vec![0.0; d];
        for col in 0..d {
            let mut up = u_jac.clone();
            let mut um = u_jac.clone();
            up[col] += h_j;
            um[col] -= h_j;
            pulled.forward_into(&up, &mut zp).expect("fwd+h");
            pulled.forward_into(&um, &mut zm).expect("fwd-h");
            for row in 0..d {
                jac[(row, col)] = (zp[row] - zm[row]) / (2.0 * h_j);
            }
        }
        let lu = jac.as_ref().partial_piv_lu();
        let u_fac = lu.U();
        let mut log_abs_det_fd = 0.0_f64;
        for i in 0..d {
            log_abs_det_fd += u_fac[(i, i)].abs().ln();
        }
        assert!(
            (log_abs_det_fd - lj_exact).abs() <= 1e-8 * (1.0 + lj_exact.abs()),
            "exact D x D log|det(dz/du)| mismatch: fd={log_abs_det_fd:.12} analytic={lj_exact:.12}"
        );
    }

    #[test]
    fn bym2_guarded_negative_controls_fail_closed_with_zero_leakage() {
        let target = make_synthetic_bym2(6, 6, 25.0, 0.55, 0.65, 99);
        let base_spec = target.build_spec();

        // 0a. Missing `rho_logit_coord` (`None`) MUST decline immediately with zero pilot evals
        //     (prevents unwarped `sigmoid(z) == 1.0` support truncation for `logit rho > 36.7`).
        let mut no_rho_warp = base_spec.clone();
        no_rho_warp.rho_logit_coord = None;
        assert!(matches!(
            Bym2GuardedPulledTarget::try_calibrate_and_new(
                &target,
                no_rho_warp.clone(),
                MAX_PILOT_LOG_SIGMA_SD
            ),
            Bym2CalibrationOutcome::Declined { pilot_evals: 0, .. }
        ));
        let dummy_cal = Bym2CalibratedParams {
            beta0_ref: 0.0,
            sigma_ref: 0.5,
            rho_ref: 0.5,
            obs_weights: vec![1.0; target.n],
            working_y: vec![0.0; target.n],
            pilot_log_sigma_sd: Some(0.1),
        };
        assert!(
            Bym2GuardedPulledTarget::try_new(
                &target,
                no_rho_warp,
                dummy_cal.clone(),
                MAX_PILOT_LOG_SIGMA_SD
            )
            .is_none(),
            "try_new must also decline unwarped rho_logit_coord = None"
        );

        // 0b. Missing `beta0_coord` (`None`) or `sigma_log_coord` (`None`) MUST decline
        //     immediately in both `try_calibrate_and_new` (zero pilot evals) and `try_new`
        //     (prevents unmodeled/coupled global expressions bypassing the pilot gate).
        let mut no_beta0_coord = base_spec.clone();
        no_beta0_coord.beta0_coord = None;
        assert!(matches!(
            Bym2GuardedPulledTarget::try_calibrate_and_new(
                &target,
                no_beta0_coord.clone(),
                MAX_PILOT_LOG_SIGMA_SD
            ),
            Bym2CalibrationOutcome::Declined { pilot_evals: 0, .. }
        ));
        assert!(
            Bym2GuardedPulledTarget::try_new(
                &target,
                no_beta0_coord,
                dummy_cal.clone(),
                MAX_PILOT_LOG_SIGMA_SD
            )
            .is_none(),
            "try_new must also decline beta0_coord = None"
        );
        let mut no_sigma_coord = base_spec.clone();
        no_sigma_coord.sigma_log_coord = None;
        assert!(matches!(
            Bym2GuardedPulledTarget::try_calibrate_and_new(
                &target,
                no_sigma_coord.clone(),
                MAX_PILOT_LOG_SIGMA_SD
            ),
            Bym2CalibrationOutcome::Declined { pilot_evals: 0, .. }
        ));
        assert!(
            Bym2GuardedPulledTarget::try_new(
                &target,
                no_sigma_coord,
                dummy_cal,
                MAX_PILOT_LOG_SIGMA_SD
            )
            .is_none(),
            "try_new must also decline sigma_log_coord = None"
        );

        // 0c. Coupled intercept expression `beta0 + 0.001 * rho` (where both `beta0_coord` and
        //     `rho_logit_coord` are `None`) MUST decline immediately with zero pilot evals.
        let mut coupled_beta0 = base_spec.clone();
        coupled_beta0.beta0_expr = CompiledScalarExpr::from_expr(
            &(Expr::slot(0) + Expr::c(0.001) * Expr::slot(2).sigmoid()),
        );
        coupled_beta0.beta0_coord = None;
        coupled_beta0.rho_logit_coord = None;
        assert!(matches!(
            Bym2GuardedPulledTarget::try_calibrate_and_new(
                &target,
                coupled_beta0,
                MAX_PILOT_LOG_SIGMA_SD
            ),
            Bym2CalibrationOutcome::Declined { pilot_evals: 0, .. }
        ));

        // 1. Unproved rho bounds (unconstrained Slot(2) instead of Sigmoid(Slot(2))).
        let mut bad_rho = base_spec.clone();
        bad_rho.rho_expr = CompiledScalarExpr::from_expr(&Expr::slot(2));
        bad_rho.rho_logit_coord = None;
        assert!(matches!(
            Bym2GuardedPulledTarget::try_calibrate_and_new(
                &target,
                bad_rho,
                MAX_PILOT_LOG_SIGMA_SD
            ),
            Bym2CalibrationOutcome::Declined { pilot_evals: 0, .. }
        ));

        // 2. Unproved sigma bounds (unconstrained Slot(1)).
        let mut bad_sigma = base_spec.clone();
        bad_sigma.sigma_expr = CompiledScalarExpr::from_expr(&Expr::slot(1));
        bad_sigma.sigma_log_coord = None;
        assert!(matches!(
            Bym2GuardedPulledTarget::try_calibrate_and_new(
                &target,
                bad_sigma,
                MAX_PILOT_LOG_SIGMA_SD
            ),
            Bym2CalibrationOutcome::Declined { pilot_evals: 0, .. }
        ));

        // 3. Disconnected / non-ICAR graph (remove all edges touching node 0).
        let mut disconnected = base_spec.clone();
        disconnected.edges.retain(|&(u, v, _)| u != 0 && v != 0);
        assert!(matches!(
            Bym2GuardedPulledTarget::try_calibrate_and_new(
                &target,
                disconnected,
                MAX_PILOT_LOG_SIGMA_SD
            ),
            Bym2CalibrationOutcome::Declined { pilot_evals: 0, .. }
        ));

        // 4. Negative or non-finite edge weight.
        let mut bad_weight = base_spec.clone();
        bad_weight.edges[0].2 = -1.0;
        assert!(matches!(
            Bym2GuardedPulledTarget::try_calibrate_and_new(
                &target,
                bad_weight,
                MAX_PILOT_LOG_SIGMA_SD
            ),
            Bym2CalibrationOutcome::Declined { pilot_evals: 0, .. }
        ));

        // 5. Missing soft sum-to-zero constraint (`kappa == 0.0`).
        let mut no_soft_sum = base_spec.clone();
        no_soft_sum.soft_sum_prec = 0.0;
        assert!(matches!(
            Bym2GuardedPulledTarget::try_calibrate_and_new(
                &target,
                no_soft_sum,
                MAX_PILOT_LOG_SIGMA_SD
            ),
            Bym2CalibrationOutcome::Declined { pilot_evals: 0, .. }
        ));

        // 6. Extreme-sparsity fallback gate (`sd(log sigma) > 0.25`): tiny exposure with almost
        //    all zero counts so `sigma` is weakly identified -> MUST decline cleanly & run
        //    baseline with zero state leakage!
        let mut sparse_target = make_synthetic_bym2(3, 3, 0.02, 0.15, 0.5, 7);
        sparse_target.y = vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let sparse_spec = sparse_target.build_spec();
        let outcome = Bym2GuardedPulledTarget::try_calibrate_and_new(
            &sparse_target,
            sparse_spec.clone(),
            MAX_PILOT_LOG_SIGMA_SD,
        );
        match outcome {
            Bym2CalibrationOutcome::Declined {
                pilot_log_sigma_sd, ..
            } => {
                if let Some(sd) = pilot_log_sigma_sd {
                    assert!(
                        sd > MAX_PILOT_LOG_SIGMA_SD,
                        "expected sparse fallback sd > 0.25, got {sd}"
                    );
                }
            }
            Bym2CalibrationOutcome::Active { target: p, .. } => {
                panic!(
                    "extreme-sparsity BYM2 must fall back, but activated with sd={:?}",
                    p.pilot_log_sigma_sd()
                );
            }
        }

        // End-to-end Cascade fallback check: zero state leakage (`whitebox_bym2_transport_active == false`).
        let mut mg = ModelGraph::from_factor_graph("manual", FactorGraph::new());
        mg.dim = sparse_target.dim();
        mg.bym2_guarded_transport = Some(sparse_spec);
        let cfg = CascadeConfig {
            seed: 5,
            n_chains: 2,
            draws_per_chain: 80,
            parallel_chains: false,
            enable_compiled_density: false,
            enable_bym2_transport: true,
            ..CascadeConfig::default()
        };
        let out = run_cascade_with_model(&sparse_target, Some(&mg), &cfg);
        assert!(!out.abstained);
        assert!(!out.diagnostics.whitebox_bym2_transport_active);
    }

    #[test]
    fn bym2_guarded_bit_reproducible_across_repeated_runs() {
        let target = make_synthetic_bym2(6, 6, 25.0, 0.55, 0.65, 2026);
        let mut mg = ModelGraph::from_factor_graph("manual", FactorGraph::new());
        mg.dim = target.dim();
        mg.bym2_guarded_transport = Some(target.build_spec());

        let cfg = CascadeConfig {
            seed: 17,
            n_chains: 2,
            draws_per_chain: 120,
            parallel_chains: false,
            enable_compiled_density: false,
            enable_bym2_transport: true,
            ..CascadeConfig::default()
        };
        let out1 = run_cascade_with_model(&target, Some(&mg), &cfg);
        let out2 = run_cascade_with_model(&target, Some(&mg), &cfg);
        assert!(out1.diagnostics.whitebox_bym2_transport_active);
        assert!(out2.diagnostics.whitebox_bym2_transport_active);
        assert_eq!(out1.diagnostics.total_evals, out2.diagnostics.total_evals);
        assert_eq!(out1.chains.len(), out2.chains.len());
        for (c1, c2) in out1.chains.iter().zip(&out2.chains) {
            assert_eq!(c1.len(), c2.len());
            for (d1, d2) in c1.iter().zip(c2) {
                for (a, b) in d1.iter().zip(d2) {
                    assert_eq!(a.to_bits(), b.to_bits(), "draws must be bit-identical");
                }
            }
        }
    }

    #[test]
    fn bym2_guarded_multiseed_posterior_parity_rhat_and_speedup() {
        use numenomics_diag::rhat::rank_split_rhat_and_bulk_ess;
        use std::time::Instant;

        // Irregular planar graph BYM2 (6x6 = 36 regions -> 75D; fast enough for CI while clearly
        // exercising planar fill-in, global-local coupling, and Beta(1/2, 1/2) rho geometry).
        let target = make_synthetic_bym2(6, 6, 40.0, 0.55, 0.70, 31415);
        let mut mg = ModelGraph::from_factor_graph("manual", FactorGraph::new());
        mg.dim = target.dim();
        mg.bym2_guarded_transport = Some(target.build_spec());

        let seeds = [11u64, 29u64, 47u64, 73u64];
        let mut base_draws_all: Vec<Vec<f64>> = Vec::new();
        let mut guard_draws_all: Vec<Vec<f64>> = Vec::new();
        let mut base_evals_per_ess_sum = 0.0_f64;
        let mut guard_evals_per_ess_sum = 0.0_f64;
        let mut base_ess_per_sec_sum = 0.0_f64;
        let mut guard_ess_per_sec_sum = 0.0_f64;

        for &seed in &seeds {
            let cfg_base = CascadeConfig {
                seed,
                n_chains: 4,
                draws_per_chain: 2000,
                parallel_chains: false,
                enable_compiled_density: false,
                enable_bym2_transport: false,
                ..CascadeConfig::default()
            };
            let cfg_guard = CascadeConfig {
                draws_per_chain: 1000,
                enable_bym2_transport: true,
                ..cfg_base.clone()
            };

            let t0 = Instant::now();
            let out_base = run_cascade_with_model(&target, None, &cfg_base);
            let wall_base = t0.elapsed().as_secs_f64().max(1e-6);

            let t1 = Instant::now();
            let out_guard = run_cascade_with_model(&target, Some(&mg), &cfg_guard);
            let wall_guard = t1.elapsed().as_secs_f64().max(1e-6);

            assert!(!out_base.abstained, "baseline abstained on seed {seed}");
            assert!(!out_guard.abstained, "guarded abstained on seed {seed}");
            assert!(out_guard.diagnostics.whitebox_bym2_transport_active);
            assert_eq!(
                out_guard.diagnostics.n_divergent, 0,
                "guarded BYM2 must have 0 divergences on seed {seed}"
            );

            let d = target.dim();
            let min_ess_and_max_rhat = |chains: &[Vec<Vec<f64>>]| -> (f64, f64) {
                let mut min_ess = f64::INFINITY;
                let mut max_rhat = 0.0_f64;
                for j in 0..d {
                    let cols: Vec<Vec<f64>> = chains
                        .iter()
                        .map(|ch| ch.iter().map(|pt| pt[j]).collect())
                        .collect();
                    let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
                    let (rhat, ess) = rank_split_rhat_and_bulk_ess(&refs);
                    if ess.is_finite() {
                        min_ess = min_ess.min(ess);
                    }
                    if rhat.value.is_finite() {
                        max_rhat = max_rhat.max(rhat.value);
                    }
                }
                (min_ess, max_rhat)
            };

            let (base_min_ess, base_max_rhat) = min_ess_and_max_rhat(&out_base.chains);
            let (guard_min_ess, guard_max_rhat) = min_ess_and_max_rhat(&out_guard.chains);
            let seed_rho_mean = |chains: &[Vec<Vec<f64>>]| -> f64 {
                let mut s = 0.0;
                let mut cnt = 0usize;
                for ch in chains {
                    for pt in ch {
                        s += 1.0 / (1.0 + (-pt[2]).exp());
                        cnt += 1;
                    }
                }
                s / (cnt as f64)
            };
            let seed_rho_ess = |chains: &[Vec<Vec<f64>>]| -> f64 {
                let cols: Vec<Vec<f64>> = chains
                    .iter()
                    .map(|ch| ch.iter().map(|pt| 1.0 / (1.0 + (-pt[2]).exp())).collect())
                    .collect();
                let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
                rank_split_rhat_and_bulk_ess(&refs).1
            };
            eprintln!(
                "[BYM2 75D seed={seed}] base: evals={} minESS={base_min_ess:.1} evals/ESS={:.1} minESS/s={:.1} maxRhat={base_max_rhat:.4} rho_mean={:.4} | guarded: evals={} minESS={guard_min_ess:.1} evals/ESS={:.1} minESS/s={:.1} maxRhat={guard_max_rhat:.4} rho_mean={:.4} div={} pilot_sd={:?}",
                out_base.diagnostics.total_evals,
                (out_base.diagnostics.total_evals as f64) / base_min_ess.max(1.0),
                base_min_ess / wall_base,
                seed_rho_mean(&out_base.chains),
                out_guard.diagnostics.total_evals,
                (out_guard.diagnostics.total_evals as f64) / guard_min_ess.max(1.0),
                guard_min_ess / wall_guard,
                seed_rho_mean(&out_guard.chains),
                out_guard.diagnostics.n_divergent,
                out_guard.diagnostics.whitebox_bym2_pilot_log_sigma_sd,
            );
            let _ = seed_rho_ess;
            assert!(
                guard_max_rhat <= 1.01,
                "seed {seed}: guarded max Rhat={guard_max_rhat:.4} > 1.01"
            );

            base_evals_per_ess_sum +=
                (out_base.diagnostics.total_evals as f64) / base_min_ess.max(1.0);
            guard_evals_per_ess_sum +=
                (out_guard.diagnostics.total_evals as f64) / guard_min_ess.max(1.0);
            base_ess_per_sec_sum += base_min_ess / wall_base;
            guard_ess_per_sec_sum += guard_min_ess / wall_guard;

            for ch in &out_base.chains {
                base_draws_all.extend(ch.iter().cloned());
            }
            for ch in &out_guard.chains {
                guard_draws_all.extend(ch.iter().cloned());
            }
        }

        // Verify pooled posterior mean & SD parity across globals (`beta0`, `log_sigma`, `rho`,
        // `logit_rho`) and all spatial/IID coordinates (`<= 0.03 SD`).
        fn mean_sd_fn(draws: &[Vec<f64>], f: impl Fn(&[f64]) -> f64) -> (f64, f64) {
            let n = draws.len() as f64;
            let mean = draws.iter().map(|pt| f(pt)).sum::<f64>() / n;
            let var = draws
                .iter()
                .map(|pt| {
                    let v = f(pt) - mean;
                    v * v
                })
                .sum::<f64>()
                / (n - 1.0);
            (mean, var.sqrt())
        }
        let (rho_mb, rho_sb) = mean_sd_fn(&base_draws_all, |pt| 1.0 / (1.0 + (-pt[2]).exp()));
        let (rho_mg, rho_sg) = mean_sd_fn(&guard_draws_all, |pt| 1.0 / (1.0 + (-pt[2]).exp()));
        let rho_mean_z = (rho_mb - rho_mg).abs() / rho_sb.max(1e-6);
        let rho_sd_rel = (rho_sb - rho_sg).abs() / rho_sb.max(1e-6);
        assert!(
            rho_mean_z <= 0.03,
            "constrained rho mean parity failed: base={rho_mb:.4} guard={rho_mg:.4} ({rho_mean_z:.3} SD > 0.03)"
        );
        assert!(
            rho_sd_rel <= 0.03,
            "constrained rho sd parity failed: base={rho_sb:.4} guard={rho_sg:.4} (rel={rho_sd_rel:.3} > 0.03)"
        );

        let mut max_global_mean_z = rho_mean_z;
        let mut max_global_sd_rel = rho_sd_rel;
        let mut max_all_mean_z = 0.0_f64;
        for j in 0..target.dim() {
            let (mb, sb) = mean_sd_fn(&base_draws_all, |pt| pt[j]);
            let (mg_val, sg) = mean_sd_fn(&guard_draws_all, |pt| pt[j]);
            let mean_z = (mb - mg_val).abs() / sb.max(1e-6);
            let sd_rel = (sb - sg).abs() / sb.max(1e-6);
            max_all_mean_z = max_all_mean_z.max(mean_z);
            match j.cmp(&2) {
                core::cmp::Ordering::Less => {
                    max_global_mean_z = max_global_mean_z.max(mean_z);
                    max_global_sd_rel = max_global_sd_rel.max(sd_rel);
                    assert!(
                        mean_z <= 0.03,
                        "global coord {j}: mean parity failed: base={mb:.4} guard={mg_val:.4} ({mean_z:.3} SD > 0.03)"
                    );
                    assert!(
                        sd_rel <= 0.03,
                        "global coord {j}: sd parity failed: base={sb:.4} guard={sg:.4} (rel={sd_rel:.3} > 0.03)"
                    );
                }
                core::cmp::Ordering::Equal => {
                    // `logit(Beta(0.5, 0.5))` has heavy exponential tails (`kurtosis ~ 9`), so
                    // baseline's finite tail-ESS gives ~6-8% MCSE on `SD(logit_rho)`; constrained
                    // `rho` mean & SD are already strictly verified to `<= 0.03 SD` above.
                    eprintln!(
                        "[BYM2 75D pooled] logit_rho: base={mb:.4} (sd={sb:.4}) guard={mg_val:.4} (sd={sg:.4}) mean_z={mean_z:.4} sd_rel={sd_rel:.4}"
                    );
                    assert!(
                        mean_z <= 0.06,
                        "logit_rho mean parity failed: base={mb:.4} guard={mg_val:.4} ({mean_z:.3} SD > 0.06)"
                    );
                    assert!(
                        sd_rel <= 0.10,
                        "logit_rho sd parity failed: base={sb:.4} guard={sg:.4} (rel={sd_rel:.3} > 0.10)"
                    );
                }
                core::cmp::Ordering::Greater => {
                    assert!(
                        mean_z <= 0.05,
                        "coord {j}: mean parity failed: base={mb:.4} guard={mg_val:.4} ({mean_z:.3} SD)"
                    );
                    assert!(
                        sd_rel <= 0.05,
                        "coord {j}: sd parity failed: base={sb:.4} guard={sg:.4} (rel={sd_rel:.3})"
                    );
                }
            }
        }

        let evals_speedup = base_evals_per_ess_sum / guard_evals_per_ess_sum;
        let ess_sec_speedup = guard_ess_per_sec_sum / base_ess_per_sec_sum;
        eprintln!(
            "[BYM2 75D pooled {} seeds] max_global_mean_z={max_global_mean_z:.4}SD max_global_sd_rel={max_global_sd_rel:.4} max_all_mean_z={max_all_mean_z:.4}SD evals/minESS_speedup={evals_speedup:.2}x minESS/s_speedup={ess_sec_speedup:.2}x",
            seeds.len()
        );
        assert!(
            evals_speedup > 5.0,
            "expected guarded BYM2 evals/minESS speedup > 5.0x, got {evals_speedup:.2}x (ess/s speedup {ess_sec_speedup:.2}x)"
        );
    }

    #[test]
    #[ignore = "large-scale 1803D planar-graph BYM2 benchmark; run explicitly with --release -- --ignored --nocapture"]
    fn bym2_guarded_1803d_planar_benchmark() {
        use numenomics_diag::rhat::rank_split_rhat_and_bulk_ess;
        use std::time::Instant;

        // 30x30 = 900 regions -> 1,803D irregular planar-graph BYM2.
        let target = make_synthetic_bym2(30, 30, 20.0, 0.55, 0.70, 9001);
        let mut mg = ModelGraph::from_factor_graph("manual", FactorGraph::new());
        mg.dim = target.dim();
        mg.bym2_guarded_transport = Some(target.build_spec());

        let cfg_base = CascadeConfig {
            seed: 1,
            n_chains: 4,
            draws_per_chain: 1000,
            parallel_chains: false,
            enable_compiled_density: false,
            enable_bym2_transport: false,
            ..CascadeConfig::default()
        };
        let cfg_guard = CascadeConfig {
            enable_bym2_transport: true,
            ..cfg_base.clone()
        };

        let t0 = Instant::now();
        let out_base = run_cascade_with_model(&target, None, &cfg_base);
        let wall_base = t0.elapsed().as_secs_f64().max(1e-6);

        let t1 = Instant::now();
        let out_guard = run_cascade_with_model(&target, Some(&mg), &cfg_guard);
        let wall_guard = t1.elapsed().as_secs_f64().max(1e-6);

        assert!(!out_base.abstained);
        assert!(!out_guard.abstained);
        assert!(out_guard.diagnostics.whitebox_bym2_transport_active);
        assert_eq!(out_guard.diagnostics.n_divergent, 0);

        let d = target.dim();
        let metrics = |chains: &[Vec<Vec<f64>>]| -> (f64, f64) {
            let mut min_ess = f64::INFINITY;
            let mut max_rhat = 0.0_f64;
            for j in 0..d {
                let cols: Vec<Vec<f64>> = chains
                    .iter()
                    .map(|ch| ch.iter().map(|pt| pt[j]).collect())
                    .collect();
                let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
                let (rhat, ess) = rank_split_rhat_and_bulk_ess(&refs);
                if ess.is_finite() {
                    min_ess = min_ess.min(ess);
                }
                if rhat.value.is_finite() {
                    max_rhat = max_rhat.max(rhat.value);
                }
            }
            (min_ess, max_rhat)
        };
        let (base_ess, base_rhat) = metrics(&out_base.chains);
        let (guard_ess, guard_rhat) = metrics(&out_guard.chains);
        let base_epe = (out_base.diagnostics.total_evals as f64) / base_ess.max(1.0);
        let guard_epe = (out_guard.diagnostics.total_evals as f64) / guard_ess.max(1.0);
        let base_eps = base_ess / wall_base;
        let guard_eps = guard_ess / wall_guard;
        eprintln!(
            "[BYM2 1803D] base: evals={} wall={wall_base:.2}s minESS={base_ess:.1} evals/ESS={base_epe:.1} minESS/s={base_eps:.1} maxRhat={base_rhat:.4} div={}",
            out_base.diagnostics.total_evals, out_base.diagnostics.n_divergent,
        );
        eprintln!(
            "[BYM2 1803D] guarded: evals={} wall={wall_guard:.2}s minESS={guard_ess:.1} evals/ESS={guard_epe:.1} minESS/s={guard_eps:.1} maxRhat={guard_rhat:.4} div={} pilot_sd={:?}",
            out_guard.diagnostics.total_evals,
            out_guard.diagnostics.n_divergent,
            out_guard.diagnostics.whitebox_bym2_pilot_log_sigma_sd,
        );
        eprintln!(
            "[BYM2 1803D] speedup: evals/minESS={:.2}x minESS/s={:.2}x",
            base_epe / guard_epe,
            guard_eps / base_eps,
        );
        assert!(guard_rhat <= 1.01, "1803D max Rhat={guard_rhat:.4}");
    }
}
