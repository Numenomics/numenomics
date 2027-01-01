//! **M3** — `C^2` radial tail map [`RadialF2`] and the multi-chart latent residual bridge
//! [`MultiChartResidualBridge`], matching `pudding/lean/src/Cascade/Bridges/MultiChartTailBridge.lean`
//! (`SF-SOTA-1`).
//!
//! * [`RadialF2`] is the Johnson–Geyer radial map `y -> (f(|y|) / |y|) y` with
//!   `f(r) = r` for `r <= R` and `f(r) = r + G(b (r - R)) / b^2` beyond, where
//!   `G(t) = e^t - 1 - t - t^2 / 2`. Subtracting the quadratic Taylor term makes `f` genuinely
//!   `C^2` (`radialF_contDiff_two`: `f(R) = R`, `f'(R) = 1`, `f''(R) = 0`); omitting it leaves a
//!   jump in `f''` (`radialFNaiveC1Deriv_not_differentiableAt_R`).
//! * [`MultiChartResidualBridge`] holds one broad defensive chart (index `0`, weight floored at
//!   `1 / (2 (B + 1))` — a zero-weight chart receives zero flux, `modeJump_zero_weight_flux_zero`)
//!   and `B` mode charts `T_j(z) = c_j + L_j F_j(z)`. With `q = sum_j w_j q_j` and the residual
//!   `R = log pi - log q`, the joint `Pi_beta(j, z) ∝ w_j phi(z) exp(beta R(T_j z))` has
//!   `x`-marginal exactly `pi` at `beta = 1` and is sampled exactly at `beta = 0`. Moves:
//!   fixed-`z` chart jumps (`modeJump_detailed_balance`), within-chart [`RowMhmcSampler`], and
//!   deterministic even/odd (DEO) adjacent swaps across `0 = beta_0 < ... < beta_M = 1`.

use std::borrow::Cow;
use std::cell::RefCell;

use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::simd::dot;
use numenomics_kernels::heavy_tail::tail_geometry_is_laplace;

use crate::cascade::engine::scout::DiscoveredBasin;
use crate::cascade::harmonic_window::{
    RowIntegrator, RowMhmcConfig, RowMhmcSampler, RowState, RowWorkspace,
};
use crate::error::VNextError;
use crate::linalg;
use crate::sampling::{self, StreamTag};
use crate::target::Target;
use crate::tce::pathfinder::MultipathReference;
use numenomics_core::special::{HALF_LN_2PI, lgamma, log_sum_exp};

/// Stack scratch capacity before falling back to thread-local reusable buffers.
const STACK_SCRATCH_CAP: usize = 128;

/// Log-responsibility threshold below which mixture components contribute `< 2.9e-20 < f64::EPSILON`
/// and are pruned before running `solve_upper_t` (`DiagonalChartAndRqmc.lean`).
const LOG_RESP_PRUNE_THRESHOLD: f64 = -45.0;

thread_local! {
    /// Leaf-level scratch (`StudentTComponent`, `BridgeChart`).
    static SCRATCH_A: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
    /// Mixture / bridge log-weight term scratch (`StudentTMixture`, `MultiChartResidualBridge`).
    static SCRATCH_B: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
    /// Mixture / bridge packed whitened-state scratch (`n_components * d`).
    static SCRATCH_C: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
    /// Single-component gradient scratch (`d`) for Pass 2 of pruned mixture score evaluation.
    static SCRATCH_D: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

#[inline]
fn with_scratch<R>(
    tls: &'static std::thread::LocalKey<RefCell<Vec<f64>>>,
    n: usize,
    f: impl FnOnce(&mut [f64]) -> R,
) -> R {
    if n <= STACK_SCRATCH_CAP {
        let mut buf = [0.0_f64; STACK_SCRATCH_CAP];
        f(&mut buf[..n])
    } else {
        tls.with(|cell| {
            let mut buf = cell.borrow_mut();
            if buf.len() < n {
                buf.resize(n, 0.0);
            }
            f(&mut buf[..n])
        })
    }
}

/// Below this `t = b (r - R)` the Taylor series replace `G` and `G'`.
const SERIES_T: f64 = 1e-3;

/// `C^2` radial tail-expanding map (identity inside the ball of radius `R`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RadialF2 {
    /// Threshold radius `R`.
    pub radius_r: f64,
    /// Exponential rate `b`.
    pub rate_b: f64,
}

/// `(f(r), f'(r), f''(r))` of [`RadialF2`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RadialProfile {
    /// `f(r)`.
    pub f: f64,
    /// `f'(r) >= 1`.
    pub df: f64,
    /// `f''(r) >= 0`.
    pub d2f: f64,
}

impl RadialF2 {
    /// Map with threshold `radius_r` and rate `rate_b`.
    pub const fn new(radius_r: f64, rate_b: f64) -> Self {
        Self { radius_r, rate_b }
    }

    /// `true` when the map is the identity everywhere (`b <= 0` or non-finite `R`).
    pub fn is_identity(&self) -> bool {
        !(self.rate_b > 0.0) || !self.radius_r.is_finite()
    }

    /// Radial profile at `r >= 0`.
    pub fn profile(&self, r: f64) -> RadialProfile {
        if self.is_identity() || r <= self.radius_r {
            return RadialProfile {
                f: r,
                df: 1.0,
                d2f: 0.0,
            };
        }
        let b = self.rate_b;
        let t = b * (r - self.radius_r);
        let (g, dg, d2f) = if t < SERIES_T {
            let t2 = t * t;
            let t3 = t2 * t;
            let dg = t2 / 2.0 + t3 / 6.0 + t3 * t / 24.0 + t3 * t2 / 120.0;
            (
                t3 / 6.0 + t3 * t / 24.0 + t3 * t2 / 120.0 + t3 * t3 / 720.0,
                dg,
                t + dg,
            )
        } else {
            let em1 = t.exp_m1();
            (em1 - t - 0.5 * t * t, em1 - t, em1)
        };
        RadialProfile {
            f: r + g / (b * b),
            df: 1.0 + dg / b,
            d2f,
        }
    }

    /// Forward map `y -> (z, log|det dz/dy|)`.
    pub fn forward(&self, y: &[f64]) -> (Vec<f64>, f64) {
        let mut out = vec![0.0_f64; y.len()];
        let lad = self.forward_into(y, &mut out);
        (out, lad)
    }

    /// Forward map into `out`, returning `log|det dz/dy|` with zero allocations.
    fn forward_into(&self, y: &[f64], out: &mut [f64]) -> f64 {
        let r = norm(y);
        if self.is_identity() || r <= self.radius_r {
            out.copy_from_slice(y);
            return 0.0;
        }
        let p = self.profile(r);
        let scale = p.f / r;
        let d = y.len() as f64;
        for (o, &v) in out.iter_mut().zip(y) {
            *o = scale * v;
        }
        p.df.ln() + (d - 1.0) * (p.f.ln() - r.ln())
    }

    /// `log|det dz/dy|` at `y`.
    pub fn log_abs_det(&self, y: &[f64]) -> f64 {
        let r = norm(y);
        if self.is_identity() || r <= self.radius_r {
            return 0.0;
        }
        let p = self.profile(r);
        p.df.ln() + (y.len() as f64 - 1.0) * (p.f.ln() - r.ln())
    }

    /// `psi'(r)` with `psi(r) = log|det|`; zero inside the ball.
    fn dpsi(&self, r: f64, d: usize) -> f64 {
        if self.is_identity() || r <= self.radius_r {
            return 0.0;
        }
        let p = self.profile(r);
        p.d2f / p.df + (d as f64 - 1.0) * (p.df / p.f - 1.0 / r)
    }

    /// `J(y)^T g` (the Jacobian `J = (f/r) I + (f' - f/r) y y^T / r^2` is symmetric).
    pub fn jac_t_vec(&self, y: &[f64], g: &[f64]) -> Vec<f64> {
        let mut out = g.to_vec();
        self.jac_t_vec_in_place(y, &mut out);
        out
    }

    /// In-place `g <- J(y)^T g` with zero allocations.
    fn jac_t_vec_in_place(&self, y: &[f64], g: &mut [f64]) {
        let r = norm(y);
        if self.is_identity() || r <= self.radius_r {
            return;
        }
        let p = self.profile(r);
        let a = p.f / r;
        let c = (p.df - a) * dot(y, g) / (r * r);
        for (gi, &yi) in g.iter_mut().zip(y) {
            *gi = a * *gi + c * yi;
        }
    }

    /// Compute `log|det dz/dy|` and write `J(z)^{-T} (-z - grad_log_abs_det(z))` into `out`
    /// with zero allocations.
    fn log_q_grad_terms_into(&self, z: &[f64], out: &mut [f64]) -> f64 {
        let r = norm(z);
        if self.is_identity() || r <= self.radius_r {
            for (o, &zi) in out.iter_mut().zip(z) {
                *o = -zi;
            }
            return 0.0;
        }
        let p = self.profile(r);
        let d = z.len();
        let lad = p.df.ln() + (d as f64 - 1.0) * (p.f.ln() - r.ln());
        let dpsi = p.d2f / p.df + (d as f64 - 1.0) * (p.df / p.f - 1.0 / r);
        let s = dpsi / r;
        for (o, &zi) in out.iter_mut().zip(z) {
            *o = -zi - s * zi;
        }
        let a = r / p.f;
        let c = (1.0 / p.df - a) * dot(z, out) / (r * r);
        for (oi, &zi) in out.iter_mut().zip(z) {
            *oi = a * *oi + c * zi;
        }
        lad
    }

    /// `J(y)^{-T} v` with `J^{-1} = (r/f) I + (1/f' - r/f) y y^T / r^2`.
    pub fn inv_jac_t_vec(&self, y: &[f64], v: &[f64]) -> Vec<f64> {
        let r = norm(y);
        if self.is_identity() || r <= self.radius_r {
            return v.to_vec();
        }
        let p = self.profile(r);
        let a = r / p.f;
        let c = (1.0 / p.df - a) * dot(y, v) / (r * r);
        y.iter().zip(v).map(|(yi, vi)| a * vi + c * yi).collect()
    }

    /// `grad_y log|det dz/dy| = psi'(r) y / r`.
    pub fn grad_log_abs_det(&self, y: &[f64]) -> Vec<f64> {
        let r = norm(y);
        if self.is_identity() || r <= self.radius_r {
            return vec![0.0; y.len()];
        }
        let s = self.dpsi(r, y.len()) / r;
        y.iter().map(|v| s * v).collect()
    }

    /// Pulled-back gradient of `log pi_tilde(y) = log pi_z(z(y)) + log|det dz/dy|` given
    /// `g_z = grad log pi_z(z)`:
    /// `(f/r) g_z + [(f' - f/r) (y . g_z) / r^2 + psi'(r) / r] y` (`g_z` itself inside the ball).
    pub fn pullback_grad(&self, y: &[f64], g_z: &[f64]) -> Vec<f64> {
        let r = norm(y);
        if self.is_identity() || r <= self.radius_r {
            return g_z.to_vec();
        }
        let p = self.profile(r);
        let a = p.f / r;
        let c = (p.df - a) * dot(y, g_z) / (r * r) + self.dpsi(r, y.len()) / r;
        y.iter().zip(g_z).map(|(yi, gi)| a * gi + c * yi).collect()
    }

    /// Inverse map `z -> y` by bracketed Halley iteration on `f(r) = |z|` over `[R, |z|]`
    /// (relative accuracy `~1e-15`).
    pub fn inverse(&self, z: &[f64]) -> Vec<f64> {
        let mut out = z.to_vec();
        self.inverse_in_place(&mut out);
        out
    }

    /// In-place inverse map `z <- F^{-1}(z)` with zero allocations.
    fn inverse_in_place(&self, z: &mut [f64]) {
        let rho = norm(z);
        if self.is_identity() || rho <= self.radius_r {
            return;
        }
        let r = self.inverse_radius(rho);
        let s = r / rho;
        for v in z.iter_mut() {
            *v *= s;
        }
    }

    /// Solve `f(r) = rho` and return `(r, log|det dz/dy| at radius r)` in a single pass
    /// without recomputing `norm(z)` or `profile(r)`.
    fn inverse_radius_and_log_abs_det(&self, rho: f64, d: usize) -> (f64, f64) {
        if self.is_identity() || rho <= self.radius_r {
            return (rho, 0.0);
        }
        let r = self.inverse_radius(rho);
        let p = self.profile(r);
        let lad = p.df.ln() + (d as f64 - 1.0) * (p.f.ln() - r.ln());
        (r, lad)
    }

    /// Solve `f(r) = rho` for `r` (`rho > R`).
    pub fn inverse_radius(&self, rho: f64) -> f64 {
        if self.is_identity() || rho <= self.radius_r {
            return rho;
        }
        let (mut lo, mut hi) = (self.radius_r, rho);
        // Initial guess: the larger of the linear and the exponential-branch asymptotics.
        let b = self.rate_b;
        let exp_guess = self.radius_r + (1.0 + b * b * (rho - self.radius_r)).ln() / b;
        let mut r = exp_guess.clamp(lo, hi);
        for _ in 0..200 {
            let p = self.profile(r);
            let phi = p.f - rho;
            if phi == 0.0 {
                return r;
            }
            if phi > 0.0 {
                hi = r;
            } else {
                lo = r;
            }
            // Halley step, falling back to bisection when it leaves the bracket.
            let denom = p.df - 0.5 * phi * p.d2f / p.df;
            let mut next = if denom.is_finite() && denom > 0.0 && phi.is_finite() {
                r - phi / denom
            } else {
                f64::NAN
            };
            if !(next > lo && next < hi) {
                next = 0.5 * (lo + hi);
            }
            if (next - r).abs() <= 4.0 * f64::EPSILON * r.max(1.0)
                || hi - lo <= 4.0 * f64::EPSILON * hi
            {
                return next;
            }
            r = next;
        }
        r
    }
}

#[inline]
fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

/// Scale factor representation of a [`BridgeChart`]: `O(D)` diagonal or `O(D^2)` dense lower
/// triangular (`DiagonalChartAndRqmc.lean`: `diagonal_chart_equivalence`).
#[derive(Clone, Debug, PartialEq)]
enum ChartScaleRep {
    /// Strictly diagonal positive scales `L = diag(scale)` with precomputed `inv_scale = 1 / scale`.
    Diag {
        scale: Vec<f64>,
        inv_scale: Vec<f64>,
    },
    /// General dense lower-triangular Cholesky factor `L` (row-major `d x d`), dispatched to
    /// `crate::linalg` SIMD/faer kernels.
    Dense(Vec<f64>),
}

impl ChartScaleRep {
    fn from_diag(scales: &[f64]) -> Result<(Self, f64), VNextError> {
        if scales.iter().any(|&v| !v.is_finite() || !(v > 0.0)) {
            return Err(VNextError::InvalidInput(
                "chart scale diagonal must be finite and > 0".into(),
            ));
        }
        let scale = scales.to_vec();
        let inv_scale: Vec<f64> = scale.iter().map(|&s| 1.0 / s).collect();
        let log_det_l: f64 = scale.iter().map(|s| s.ln()).sum();
        Ok((Self::Diag { scale, inv_scale }, log_det_l))
    }

    fn from_dense(chol: Vec<f64>, d: usize) -> Result<(Self, f64), VNextError> {
        if chol.len() != d * d || chol.iter().any(|v| !v.is_finite()) {
            return Err(VNextError::InvalidInput(
                "chart center / scale shape".into(),
            ));
        }
        if (0..d).any(|i| !(chol[i * d + i] > 0.0)) {
            return Err(VNextError::InvalidInput(
                "chart scale diagonal must be > 0".into(),
            ));
        }
        let is_diag = (1..d).all(|i| chol[i * d..i * d + i].iter().all(|&v| v == 0.0));
        if is_diag {
            let scale: Vec<f64> = (0..d).map(|i| chol[i * d + i]).collect();
            let inv_scale: Vec<f64> = scale.iter().map(|&s| 1.0 / s).collect();
            let log_det_l: f64 = scale.iter().map(|s| s.ln()).sum();
            Ok((Self::Diag { scale, inv_scale }, log_det_l))
        } else {
            let mut l = chol;
            for i in 0..d {
                for j in i + 1..d {
                    l[i * d + j] = 0.0;
                }
            }
            let log_det_l: f64 = (0..d).map(|i| l[i * d + i].ln()).sum();
            Ok((Self::Dense(l), log_det_l))
        }
    }

    fn to_dense(&self, d: usize) -> Vec<f64> {
        match self {
            Self::Diag { scale, .. } => {
                let mut l = vec![0.0_f64; d * d];
                for i in 0..d {
                    l[i * d + i] = scale[i];
                }
                l
            }
            Self::Dense(l) => l.clone(),
        }
    }

    #[inline]
    fn mul_lower_into(&self, d: usize, u: &[f64], out: &mut [f64]) {
        match self {
            Self::Diag { scale, .. } => {
                for ((o, &s), &ui) in out.iter_mut().zip(scale).zip(u) {
                    *o = s * ui;
                }
            }
            Self::Dense(l) => linalg::mul_lower_into(l, d, u, out),
        }
    }

    #[inline]
    fn solve_lower_in_place(&self, d: usize, v: &mut [f64]) {
        match self {
            Self::Diag { inv_scale, .. } => {
                for (vi, &inv) in v.iter_mut().zip(inv_scale) {
                    *vi *= inv;
                }
            }
            Self::Dense(l) => linalg::solve_lower(l, d, v),
        }
    }

    #[inline]
    fn mul_lower_t_into(&self, d: usize, g: &[f64], out: &mut [f64]) {
        match self {
            Self::Diag { scale, .. } => {
                for ((o, &s), &gi) in out.iter_mut().zip(scale).zip(g) {
                    *o = s * gi;
                }
            }
            Self::Dense(l) => linalg::mul_lower_t_into(l, d, g, out),
        }
    }

    #[inline]
    fn solve_upper_t_in_place(&self, d: usize, g: &mut [f64]) {
        match self {
            Self::Diag { inv_scale, .. } => {
                for (gi, &inv) in g.iter_mut().zip(inv_scale) {
                    *gi *= inv;
                }
            }
            Self::Dense(l) => linalg::solve_upper_t(l, d, g),
        }
    }
}

/// One chart `T(z) = center + L F(z)` with `z ~ N(0, I)`.
#[derive(Clone, Debug, PartialEq)]
pub struct BridgeChart {
    center: Vec<f64>,
    scale: ChartScaleRep,
    log_det_l: f64,
    radial: Option<RadialF2>,
}

impl BridgeChart {
    /// Chart with a lower-triangular scale `L` (row-major). Strictly diagonal matrices are
    /// automatically stored in `O(D)` diagonal form.
    ///
    /// # Errors
    /// [`VNextError::InvalidInput`] on shape mismatch, non-finite entries, or a non-positive
    /// diagonal.
    pub fn new(
        center: Vec<f64>,
        chol: Vec<f64>,
        radial: Option<RadialF2>,
    ) -> Result<Self, VNextError> {
        let d = center.len();
        if center.iter().any(|v| !v.is_finite()) {
            return Err(VNextError::InvalidInput(
                "chart center / scale shape".into(),
            ));
        }
        let (scale, log_det_l) = ChartScaleRep::from_dense(chol, d)?;
        Ok(Self {
            center,
            scale,
            log_det_l,
            radial,
        })
    }

    /// Chart with a diagonal scale (`O(D)` storage and operations, zero `D x D` allocation).
    ///
    /// # Errors
    /// As [`Self::new`].
    pub fn diagonal(
        center: Vec<f64>,
        scales: &[f64],
        radial: Option<RadialF2>,
    ) -> Result<Self, VNextError> {
        let d = center.len();
        if scales.len() != d {
            return Err(VNextError::InvalidInput("chart scale length".into()));
        }
        if center.iter().any(|v| !v.is_finite()) {
            return Err(VNextError::InvalidInput(
                "chart center / scale shape".into(),
            ));
        }
        let (scale, log_det_l) = ChartScaleRep::from_diag(scales)?;
        Ok(Self {
            center,
            scale,
            log_det_l,
            radial,
        })
    }

    fn from_scale_rep(
        center: Vec<f64>,
        scale: ChartScaleRep,
        log_det_l: f64,
        radial: Option<RadialF2>,
    ) -> Self {
        Self {
            center,
            scale,
            log_det_l,
            radial,
        }
    }

    /// Dimension.
    pub fn dim(&self) -> usize {
        self.center.len()
    }

    /// Chart center.
    pub fn center(&self) -> &[f64] {
        &self.center
    }

    /// `true` iff this chart uses the `O(D)` diagonal scale representation.
    pub const fn is_diagonal(&self) -> bool {
        matches!(self.scale, ChartScaleRep::Diag { .. })
    }

    /// Lower-triangular scale, row-major (borrows for dense charts, materializes for diagonal).
    pub fn chol(&self) -> Cow<'_, [f64]> {
        match &self.scale {
            ChartScaleRep::Dense(l) => Cow::Borrowed(l),
            ChartScaleRep::Diag { .. } => Cow::Owned(self.scale.to_dense(self.dim())),
        }
    }

    /// Optional radial tail map.
    pub const fn radial(&self) -> Option<RadialF2> {
        self.radial
    }

    /// `x = T(z)`.
    pub fn forward(&self, z: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0_f64; self.dim()];
        self.forward_into(z, &mut out);
        out
    }

    /// `out = T(z)` with zero heap allocations.
    fn forward_into(&self, z: &[f64], out: &mut [f64]) {
        let d = self.dim();
        match &self.radial {
            Some(rf) => with_scratch(&SCRATCH_A, d, |u| {
                rf.forward_into(z, u);
                self.scale.mul_lower_into(d, u, out);
            }),
            None => {
                self.scale.mul_lower_into(d, z, out);
            }
        }
        for (o, &c) in out.iter_mut().zip(&self.center) {
            *o += c;
        }
    }

    /// `z = T^{-1}(x)`.
    pub fn inverse(&self, x: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0_f64; self.dim()];
        self.inverse_into(x, &mut out);
        out
    }

    /// `out = T^{-1}(x)` with zero heap allocations.
    fn inverse_into(&self, x: &[f64], out: &mut [f64]) {
        let d = self.dim();
        for ((o, &xi), &ci) in out.iter_mut().zip(x).zip(&self.center) {
            *o = xi - ci;
        }
        self.scale.solve_lower_in_place(d, out);
        if let Some(rf) = &self.radial {
            rf.inverse_in_place(out);
        }
    }

    /// Compute `u_out = L^{-1}(x - center)` and return `(log q(x), radial_scale)` where
    /// `z = radial_scale * u_out`. Deferring the `radial_scale` multiplication skips an `O(D)`
    /// vector pass for every chart pruned in Pass 2 of [`MultiChartResidualBridge::log_q_grad_accum`].
    fn whiten_and_log_q_into(&self, x: &[f64], u_out: &mut [f64]) -> (f64, f64) {
        let d = self.dim();
        let rho_sq = match &self.scale {
            ChartScaleRep::Diag { inv_scale, .. } => {
                let mut sq = 0.0;
                for (((o, &xi), &ci), &inv) in
                    u_out.iter_mut().zip(x).zip(&self.center).zip(inv_scale)
                {
                    let v = (xi - ci) * inv;
                    *o = v;
                    sq += v * v;
                }
                sq
            }
            ChartScaleRep::Dense(_) => {
                for ((o, &xi), &ci) in u_out.iter_mut().zip(x).zip(&self.center) {
                    *o = xi - ci;
                }
                self.scale.solve_lower_in_place(d, u_out);
                dot(u_out, u_out)
            }
        };
        let (r_sq, lad, radial_scale) = match &self.radial {
            Some(rf) if !rf.is_identity() && rho_sq > rf.radius_r * rf.radius_r => {
                let rho = rho_sq.sqrt();
                let (r, lad) = rf.inverse_radius_and_log_abs_det(rho, d);
                (r * r, lad, r / rho)
            }
            _ => (rho_sq, 0.0, 1.0),
        };
        let lq = -0.5 * r_sq - HALF_LN_2PI * d as f64 - lad - self.log_det_l;
        (lq, radial_scale)
    }

    /// Accumulate `coeff * grad_x log q(x)` into `acc` given already-computed
    /// `u = L^{-1}(x - center)` and `radial_scale` (`z = radial_scale * u`) from Pass 1.
    fn add_scaled_grad_from_whitened(
        &self,
        u: &mut [f64],
        radial_scale: f64,
        coeff: f64,
        acc: &mut [f64],
        tmp: &mut [f64],
    ) {
        let d = self.dim();
        if self.radial.is_none()
            && let ChartScaleRep::Diag { inv_scale, .. } = &self.scale
        {
            for ((o, &ui), &inv) in acc.iter_mut().zip(u.iter()).zip(inv_scale) {
                *o += coeff * (-ui * inv);
            }
            return;
        }
        if radial_scale != 1.0 {
            for v in u.iter_mut() {
                *v *= radial_scale;
            }
        }
        match &self.radial {
            Some(rf) => {
                let _ = rf.log_q_grad_terms_into(u, tmp);
            }
            None => {
                for (g, &zi) in tmp.iter_mut().zip(u.iter()) {
                    *g = -zi;
                }
            }
        }
        self.scale.solve_upper_t_in_place(d, tmp);
        for (o, &gi) in acc.iter_mut().zip(tmp.iter()) {
            *o += coeff * gi;
        }
    }

    /// `J_T(z)^T g = J_F(z)^T L^T g`.
    pub fn jac_t_vec(&self, z: &[f64], g: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0_f64; self.dim()];
        self.jac_t_vec_into(z, g, &mut out);
        out
    }

    /// `out = J_T(z)^T g` with zero heap allocations.
    fn jac_t_vec_into(&self, z: &[f64], g: &[f64], out: &mut [f64]) {
        self.scale.mul_lower_t_into(self.dim(), g, out);
        if let Some(rf) = &self.radial {
            rf.jac_t_vec_in_place(z, out);
        }
    }

    /// `log q(x)` of the chart density `q = T_# N(0, I)`.
    pub fn log_q(&self, x: &[f64]) -> f64 {
        let d = self.dim();
        let rho_sq = match &self.scale {
            ChartScaleRep::Diag { inv_scale, .. } => x
                .iter()
                .zip(&self.center)
                .zip(inv_scale)
                .map(|((&xi, &ci), &inv)| {
                    let v = (xi - ci) * inv;
                    v * v
                })
                .sum(),
            ChartScaleRep::Dense { .. } => with_scratch(&SCRATCH_A, d, |u| {
                for ((o, &xi), &ci) in u.iter_mut().zip(x).zip(&self.center) {
                    *o = xi - ci;
                }
                self.scale.solve_lower_in_place(d, u);
                dot(u, u)
            }),
        };
        let (r_sq, lad) = match &self.radial {
            Some(rf) if !rf.is_identity() && rho_sq > rf.radius_r * rf.radius_r => {
                let (r, lad) = rf.inverse_radius_and_log_abs_det(rho_sq.sqrt(), d);
                (r * r, lad)
            }
            _ => (rho_sq, 0.0),
        };
        -0.5 * r_sq - HALF_LN_2PI * d as f64 - lad - self.log_det_l
    }

    /// `(log q(x), grad_x log q(x))`.
    pub fn log_q_grad(&self, x: &[f64]) -> (f64, Vec<f64>) {
        let mut grad = vec![0.0_f64; self.dim()];
        let lq = self.log_q_grad_into(x, &mut grad);
        (lq, grad)
    }

    /// Compute `log q(x)` and write `grad_x log q(x)` into `grad` with zero heap allocations.
    fn log_q_grad_into(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let d = self.dim();
        with_scratch(&SCRATCH_A, d, |u| {
            let (lq, radial_scale) = self.whiten_and_log_q_into(x, u);
            if radial_scale != 1.0 {
                for v in u.iter_mut() {
                    *v *= radial_scale;
                }
            }
            match &self.radial {
                Some(rf) => {
                    let _ = rf.log_q_grad_terms_into(u, grad);
                }
                None => {
                    for (g, &zi) in grad.iter_mut().zip(u.iter()) {
                        *g = -zi;
                    }
                }
            }
            self.scale.solve_upper_t_in_place(d, grad);
            lq
        })
    }
}

/// Configuration of [`MultiChartResidualBridge::from_basins`].
#[derive(Clone, Debug, PartialEq)]
pub struct BridgeBuildConfig {
    /// Covariance inflation of the defensive chart relative to the basin mixture covariance.
    pub defensive_inflation: f64,
    /// Importance draws per chart for the HZ-PSIS tail check.
    pub psis_draws: usize,
    /// Seed of the PSIS draws.
    pub seed: u64,
}

impl Default for BridgeBuildConfig {
    fn default() -> Self {
        Self {
            defensive_inflation: 4.0,
            psis_draws: 256,
            seed: 0x5f2b_1d6e,
        }
    }
}

/// Provenance of a chart's Cholesky scale factor `L`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChartScale {
    /// Cholesky factor `L` of inverse negative Hessian `H^{-1}` at the mode (`L L^T = H^{-1}`).
    /// For a `d`-dim Student-`t_nu(m, Sigma)`, `L_Sigma = sqrt((nu + d) / nu) * L`.
    LaplacePrecision,
    /// Cholesky factor already at the Student-`t` / typical-set scale (e.g. Pathfinder ELBO `b.q`).
    StudentScale,
}

/// Internal chart specification carrying separate Gaussian chart geometry and Student-`t`
/// geometry + provenance so `b.laplace` is never conflated with `b.q`.
struct ModeChartSpec {
    chart_mean: Vec<f64>,
    chart_scale: ChartScaleRep,
    chart_log_det: f64,
    student_mean: Vec<f64>,
    student_scale_rep: ChartScaleRep,
    student_same_as_chart: bool,
    student_scale: ChartScale,
}

/// Candidate Student-`t` degrees of freedom grid for conservative heavy-tail refitting.
const NU_GRID: [f64; 12] = [
    1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0, 25.0, 50.0,
];

/// Wilks 95% profile-likelihood ratio cutoff `chi^2_{1, 0.95} / 2`.
const WILKS_95_HALF: f64 = 1.92;

/// One multivariate Student-`t_nu(center, L L^T)` component.
#[derive(Clone, Debug, PartialEq)]
pub struct StudentTComponent {
    /// Center `mu`.
    pub center: Vec<f64>,
    /// Lower Cholesky factor `L` (row-major `d x d`).
    pub chol: Vec<f64>,
    /// Degrees of freedom `nu >= 0.5`.
    pub nu: f64,
    /// Precomputed `lgamma((nu+d)/2) - lgamma(nu/2) - (d/2) ln(nu pi) - sum_i ln L_ii`.
    norm_const: f64,
    /// Optional `O(D)` diagonal fast-path `(scale, inv_scale)` when `chol` is strictly diagonal.
    diag: Option<(Vec<f64>, Vec<f64>)>,
}

impl StudentTComponent {
    /// Construct a multivariate Student-`t` component with degrees of freedom `nu >= 0.5`
    /// and Cholesky factor `chol` already at the Student-`t` scale `L_Sigma`.
    ///
    /// # Errors
    /// [`VNextError::InvalidInput`] on invalid shape, `nu < 0.5` / non-finite, or non-positive diagonal.
    pub fn new(center: Vec<f64>, chol: Vec<f64>, nu: f64) -> Result<Self, VNextError> {
        let d = center.len();
        if chol.len() != d * d
            || !nu.is_finite()
            || nu < 0.5
            || center.iter().chain(&chol).any(|v| !v.is_finite())
        {
            return Err(VNextError::InvalidInput(
                "student-t component shape/nu (requires nu >= 0.5)".into(),
            ));
        }
        if (0..d).any(|i| !(chol[i * d + i] > 0.0)) {
            return Err(VNextError::InvalidInput(
                "student-t scale diagonal must be > 0".into(),
            ));
        }
        let mut l = chol;
        for i in 0..d {
            for j in i + 1..d {
                l[i * d + j] = 0.0;
            }
        }
        let is_diag = (1..d).all(|i| l[i * d..i * d + i].iter().all(|&v| v == 0.0));
        let diag = is_diag.then(|| {
            let scale: Vec<f64> = (0..d).map(|i| l[i * d + i]).collect();
            let inv_scale: Vec<f64> = scale.iter().map(|&s| 1.0 / s).collect();
            (scale, inv_scale)
        });
        let log_det_l: f64 = (0..d).map(|i| l[i * d + i].ln()).sum();
        let d_f = d as f64;
        let norm_const = lgamma(0.5 * (nu + d_f))
            - lgamma(0.5 * nu)
            - 0.5 * d_f * (nu * core::f64::consts::PI).ln()
            - log_det_l;
        Ok(Self {
            center,
            chol: l,
            nu,
            norm_const,
            diag,
        })
    }

    /// Construct a multivariate Student-`t` component respecting the provenance [`ChartScale`]
    /// of `chol`: rescales by `sqrt((nu + d) / nu)` ONLY when `scale == ChartScale::LaplacePrecision`.
    ///
    /// # Errors
    /// Propagates [`Self::new`] errors.
    pub fn from_scale(
        center: Vec<f64>,
        chol: Vec<f64>,
        nu: f64,
        scale: ChartScale,
    ) -> Result<Self, VNextError> {
        let d = center.len();
        if !nu.is_finite() || nu < 0.5 {
            return Err(VNextError::InvalidInput(
                "student-t component shape/nu (requires nu >= 0.5)".into(),
            ));
        }
        let scaled =
            if tail_geometry_is_laplace(u32::from(scale == ChartScale::LaplacePrecision), 1) == 1 {
                let factor = ((nu + d as f64) / nu).sqrt();
                chol.into_iter().map(|v| v * factor).collect()
            } else {
                chol
            };
        Self::new(center, scaled, nu)
    }

    /// Log density `log t_nu(x; center, L L^T)`.
    pub fn log_density(&self, x: &[f64]) -> f64 {
        let d = self.center.len();
        if let Some((_, inv_scale)) = &self.diag {
            let r2: f64 = x
                .iter()
                .zip(&self.center)
                .zip(inv_scale)
                .map(|((&xi, &ci), &inv)| {
                    let u = (xi - ci) * inv;
                    u * u
                })
                .sum();
            return self.norm_const - 0.5 * (self.nu + d as f64) * (r2 / self.nu).ln_1p();
        }
        with_scratch(&SCRATCH_A, d, |u| {
            for ((ui, &xi), &ci) in u.iter_mut().zip(x).zip(&self.center) {
                *ui = xi - ci;
            }
            linalg::solve_lower(&self.chol, d, u);
            let r2 = dot(u, u);
            self.norm_const - 0.5 * (self.nu + d as f64) * (r2 / self.nu).ln_1p()
        })
    }

    /// Compute whitened residual `u_out = L^{-1} (x - center)` and return `(log t_nu(x), r^2)`.
    fn whiten_and_log_density_into(&self, x: &[f64], u_out: &mut [f64]) -> (f64, f64) {
        let d = self.center.len();
        if let Some((_, inv_scale)) = &self.diag {
            let mut r2 = 0.0;
            for (((ui, &xi), &ci), &inv) in u_out.iter_mut().zip(x).zip(&self.center).zip(inv_scale)
            {
                let v = (xi - ci) * inv;
                *ui = v;
                r2 += v * v;
            }
            let lp = self.norm_const - 0.5 * (self.nu + d as f64) * (r2 / self.nu).ln_1p();
            return (lp, r2);
        }
        for ((ui, &xi), &ci) in u_out.iter_mut().zip(x).zip(&self.center) {
            *ui = xi - ci;
        }
        linalg::solve_lower(&self.chol, d, u_out);
        let r2 = dot(u_out, u_out);
        let lp = self.norm_const - 0.5 * (self.nu + d as f64) * (r2 / self.nu).ln_1p();
        (lp, r2)
    }

    /// Log density and gradient into `grad` with zero heap allocations.
    fn log_density_grad_into(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let d = self.center.len();
        let (lp, r2) = self.whiten_and_log_density_into(x, grad);
        let factor = -(self.nu + d as f64) / (self.nu + r2);
        if let Some((_, inv_scale)) = &self.diag {
            for (v, &inv) in grad.iter_mut().zip(inv_scale) {
                *v *= inv * factor;
            }
        } else {
            linalg::solve_upper_t(&self.chol, d, grad);
            for v in grad.iter_mut() {
                *v *= factor;
            }
        }
        lp
    }

    /// Log density and gradient `(log t_nu(x), grad_x log t_nu(x))`.
    pub fn log_density_grad(&self, x: &[f64]) -> (f64, Vec<f64>) {
        let mut grad = vec![0.0_f64; self.center.len()];
        let lp = self.log_density_grad_into(x, &mut grad);
        (lp, grad)
    }

    /// Exact draw `x = center + (L z) / sqrt(chi2(nu) / nu)` written into `x_out`, returning
    /// `log t_nu(x)` directly from `r^2 = ||z||^2 / w` with zero heap allocations and zero
    /// triangular solves.
    pub fn sample_with_log_density_into(&self, rng: &mut Substream, x_out: &mut [f64]) -> f64 {
        let d = self.center.len();
        debug_assert_eq!(x_out.len(), d);
        with_scratch(&SCRATCH_A, d, |z| {
            rng.fill_normal_f64(z);
            // Reject exact-zero or non-finite chi2/nu underflow draws instead of clamping to an
            // artificial floor that would distort the proposal density in the tails.
            let w = loop {
                let cand = sampling::chi2_over_nu(rng, self.nu);
                if cand.is_finite() && cand > 0.0 {
                    break cand;
                }
            };
            let r2 = dot(z, z) / w;
            let lp = self.norm_const - 0.5 * (self.nu + d as f64) * (r2 / self.nu).ln_1p();
            let inv_sqrt_w = w.sqrt().recip();
            if let Some((scale, _)) = &self.diag {
                for (((xi, &s), &zi), &c) in
                    x_out.iter_mut().zip(scale).zip(z.iter()).zip(&self.center)
                {
                    *xi = c + s * zi * inv_sqrt_w;
                }
            } else {
                linalg::mul_lower_into(&self.chol, d, z, x_out);
                for (xi, &c) in x_out.iter_mut().zip(&self.center) {
                    *xi = c + *xi * inv_sqrt_w;
                }
            }
            lp
        })
    }

    /// Exact draw `x = center + (L z) / sqrt(chi2(nu) / nu)` together with `log t_nu(x)`
    /// computed directly from `r^2 = ||z||^2 / w` with zero triangular solves.
    pub fn sample_with_log_density(&self, rng: &mut Substream) -> (Vec<f64>, f64) {
        let mut x = vec![0.0_f64; self.center.len()];
        let lp = self.sample_with_log_density_into(rng, &mut x);
        (x, lp)
    }

    /// Exact draw `x = center + (L z) / sqrt(chi2(nu) / nu)`.
    pub fn sample(&self, rng: &mut Substream) -> Vec<f64> {
        self.sample_with_log_density(rng).0
    }
}

/// Frozen multivariate Student-`t` mixture proposal for exact independence-MH (IMH) moves
/// lifted onto the augmented `(j, z)` bridge state space.
///
/// Using the *conservative* (lower confidence bound) `nu_j` improves empirical tail coverage
/// while mixing globally across separated heavy-tailed modes with zero extra gradient
/// evaluations (it does not guarantee geometric ergodicity for arbitrary targets).
#[derive(Clone, Debug, PartialEq)]
pub struct StudentTMixture {
    components: Vec<StudentTComponent>,
    log_w: Vec<f64>,
    weights: Vec<f64>,
}

impl StudentTMixture {
    /// Build a normalized Student-`t` mixture proposal.
    ///
    /// # Errors
    /// [`VNextError::InvalidInput`] on empty components, shape mismatch, or invalid weights.
    pub fn new(components: Vec<StudentTComponent>, weights: &[f64]) -> Result<Self, VNextError> {
        if components.is_empty() || components.len() != weights.len() {
            return Err(VNextError::InvalidInput(
                "student-t mixture needs one weight per component".into(),
            ));
        }
        let d = components[0].center.len();
        if components.iter().any(|c| c.center.len() != d) {
            return Err(VNextError::InvalidInput(
                "student-t mixture dimension".into(),
            ));
        }
        if weights.iter().any(|w| !(*w > 0.0) || !w.is_finite()) {
            return Err(VNextError::InvalidInput(
                "student-t mixture weights must be finite and > 0".into(),
            ));
        }
        let max_w = weights.iter().copied().fold(0.0, f64::max);
        let mut norm_w: Vec<f64> = weights.iter().map(|w| w / max_w).collect();
        let sum_w: f64 = norm_w.iter().sum();
        for w in &mut norm_w {
            *w = (*w / sum_w).max(f64::MIN_POSITIVE);
        }
        Ok(Self {
            components,
            log_w: norm_w.iter().map(|w| w.ln()).collect(),
            weights: norm_w,
        })
    }

    /// Components of this mixture proposal.
    pub fn components(&self) -> &[StudentTComponent] {
        &self.components
    }

    /// Mixture log density `logsumexp_k (log w_k + log t_{nu_k}(x))`.
    pub fn log_density(&self, x: &[f64]) -> f64 {
        let k = self.components.len();
        with_scratch(&SCRATCH_B, k, |terms| {
            for ((slot, c), &lw) in terms.iter_mut().zip(&self.components).zip(&self.log_w) {
                *slot = lw + c.log_density(x);
            }
            log_sum_exp(terms)
        })
    }

    /// Mixture log density and gradient `(log q(x), grad_x log q(x))`.
    pub fn log_density_grad(&self, x: &[f64]) -> (f64, Vec<f64>) {
        if self.components.len() == 1 {
            return self.components[0].log_density_grad(x);
        }
        let k = self.components.len();
        let d = x.len();
        let mut grad = vec![0.0_f64; d];
        let lse = with_scratch(&SCRATCH_B, 2 * k, |terms_and_r2| {
            let (terms, r2s) = terms_and_r2.split_at_mut(k);
            with_scratch(&SCRATCH_C, k * d, |us| {
                for (j, (c, &lw)) in self.components.iter().zip(&self.log_w).enumerate() {
                    let (lp, r2) = c.whiten_and_log_density_into(x, &mut us[j * d..(j + 1) * d]);
                    terms[j] = lw + lp;
                    r2s[j] = r2;
                }
                let lse = log_sum_exp(terms);
                if !lse.is_finite() {
                    return f64::NEG_INFINITY;
                }
                with_scratch(&SCRATCH_D, d, |g_tmp| {
                    let d_f = d as f64;
                    for (j, (&term, &r2)) in terms.iter().zip(r2s.iter()).enumerate() {
                        let diff = term - lse;
                        if diff <= LOG_RESP_PRUNE_THRESHOLD {
                            continue;
                        }
                        let resp = diff.exp();
                        if resp > 0.0 {
                            let c = &self.components[j];
                            let factor = resp * (-(c.nu + d_f) / (c.nu + r2));
                            let uj = &us[j * d..(j + 1) * d];
                            if let Some((_, inv_scale)) = &c.diag {
                                for ((out, &u_val), &inv) in grad.iter_mut().zip(uj).zip(inv_scale)
                                {
                                    *out += factor * u_val * inv;
                                }
                            } else {
                                g_tmp.copy_from_slice(uj);
                                linalg::solve_upper_t(&c.chol, d, g_tmp);
                                for (out, &gi) in grad.iter_mut().zip(g_tmp.iter()) {
                                    *out += factor * gi;
                                }
                            }
                        }
                    }
                });
                lse
            })
        });
        (lse, grad)
    }

    /// Exact draw from the mixture written into `x_out` with zero heap allocations, returning
    /// its mixture log density `log q(x)` while skipping the triangular solve for the generating
    /// component.
    pub fn sample_with_log_density_into(&self, rng: &mut Substream, x_out: &mut [f64]) -> f64 {
        if self.components.len() == 1 {
            return self.components[0].sample_with_log_density_into(rng, x_out);
        }
        let k = sampling::categorical(rng, &self.weights);
        let lp_k = self.components[k].sample_with_log_density_into(rng, x_out);
        let n = self.components.len();
        with_scratch(&SCRATCH_B, n, |terms| {
            for (j, ((slot, c), &lw)) in terms
                .iter_mut()
                .zip(&self.components)
                .zip(&self.log_w)
                .enumerate()
            {
                *slot = if j == k {
                    lw + lp_k
                } else {
                    lw + c.log_density(x_out)
                };
            }
            log_sum_exp(terms)
        })
    }

    /// Exact draw from the mixture together with its mixture log density `log q(x)`,
    /// skipping the triangular solve for the generating component.
    pub fn sample_with_log_density(&self, rng: &mut Substream) -> (Vec<f64>, f64) {
        let mut x = vec![0.0_f64; self.components[0].center.len()];
        let lq = self.sample_with_log_density_into(rng, &mut x);
        (x, lq)
    }

    /// Exact draw from the mixture.
    pub fn sample(&self, rng: &mut Substream) -> Vec<f64> {
        let k = sampling::categorical(rng, &self.weights);
        self.components[k].sample(rng)
    }
}

/// Fit a conservative Student-`t` degrees of freedom `nu_cons` from importance-weighted
/// squared Mahalanobis radii `(r2_i, lw_i)` for a `d`-dimensional chart.
///
/// Returns `(nu_mle, nu_conservative, heavy_tail_flag)`. `nu_conservative` is the smallest
/// candidate in the 95% Wilks profile-likelihood confidence set using the effective sample
/// size `n_eff`, ensuring proposal tails remain at least as heavy as target tails.
fn fit_conservative_nu(r2s: &[f64], lws: &[f64], d: usize, scale: ChartScale) -> (f64, f64, bool) {
    if r2s.len() < 8 || r2s.len() != lws.len() {
        return (NU_GRID[0], NU_GRID[0], false);
    }
    let finite: Vec<(f64, f64)> = r2s
        .iter()
        .zip(lws)
        .filter(|(r2, lw)| r2.is_finite() && **r2 >= 0.0 && lw.is_finite())
        .map(|(&r2, &lw)| (r2, lw))
        .collect();
    if finite.len() < 8 {
        return (NU_GRID[0], NU_GRID[0], true);
    }
    let lw_max = finite
        .iter()
        .map(|(_, lw)| *lw)
        .fold(f64::NEG_INFINITY, f64::max);
    let raw_w: Vec<f64> = finite.iter().map(|(_, lw)| (lw - lw_max).exp()).collect();
    let sum_w: f64 = raw_w.iter().sum::<f64>().max(1e-300);
    let p: Vec<f64> = raw_w.iter().map(|w| w / sum_w).collect();
    let sum_p2: f64 = p.iter().map(|pi| pi * pi).sum::<f64>().max(1e-300);
    let n_eff = (1.0 / sum_p2).max(1.0);

    let d_f = d as f64;
    let mut lls = [0.0_f64; NU_GRID.len()];
    let mut best_ll = f64::NEG_INFINITY;
    let mut best_idx = NU_GRID.len() - 1;
    for (idx, &nu) in NU_GRID.iter().enumerate() {
        // Apply the Laplace-to-Student-t variance factor `(nu + d) / nu` ONLY when `r2` is
        // measured in inverse-Hessian (`LaplacePrecision`) coordinates.
        let (scale_var, denom) =
            if tail_geometry_is_laplace(u32::from(scale == ChartScale::LaplacePrecision), 1) == 1 {
                ((nu + d_f) / nu, nu + d_f)
            } else {
                (1.0, nu)
            };
        let c = lgamma(0.5 * (nu + d_f))
            - lgamma(0.5 * nu)
            - 0.5 * d_f * (nu * core::f64::consts::PI).ln()
            - 0.5 * d_f * scale_var.ln();
        let ll: f64 = finite
            .iter()
            .zip(&p)
            .map(|((r2, _), pi)| pi * (c - 0.5 * (nu + d_f) * (r2 / denom).ln_1p()))
            .sum();
        lls[idx] = ll;
        if ll.is_finite() && ll > best_ll {
            best_ll = ll;
            best_idx = idx;
        }
    }
    let nu_mle = NU_GRID[best_idx];
    let mut nu_cons = nu_mle;
    for (idx, &nu) in NU_GRID.iter().enumerate() {
        if n_eff * (best_ll - lls[idx]) <= WILKS_95_HALF {
            nu_cons = nu;
            break;
        }
    }

    // Check log-radius dispersion vs Gaussian chi^2_d baseline (trigamma(d/2) ≈ 2/d for large d).
    let log_r2s: Vec<(f64, f64)> = finite
        .iter()
        .zip(&p)
        .filter(|((r2, _), _)| *r2 > 1e-12)
        .map(|((r2, _), &pi)| (r2.ln(), pi))
        .collect();
    let high_disp = if log_r2s.len() >= 8 {
        let wsum: f64 = log_r2s.iter().map(|(_, w)| *w).sum::<f64>().max(1e-300);
        let mean: f64 = log_r2s.iter().map(|(x, w)| x * w / wsum).sum();
        let var: f64 = log_r2s
            .iter()
            .map(|(x, w)| (x - mean).powi(2) * w / wsum)
            .sum();
        let gauss_var = (2.0 / d_f.max(1.0)).max(2.0 / (d_f + 1.0));
        var.sqrt() > 1.35 * gauss_var.sqrt()
    } else {
        false
    };
    let heavy = nu_mle <= 15.0 || nu_cons <= 10.0 || high_disp;
    (nu_mle, nu_cons.clamp(0.5, 30.0), heavy)
}

/// Multi-chart latent residual bridge over a target (chart `0` is defensive).
pub struct MultiChartResidualBridge<'t> {
    target: &'t dyn Target,
    charts: Vec<BridgeChart>,
    log_w: Vec<f64>,
    defensive_step_scale: f64,
    /// Optional frozen conservative-`nu` Student-`t` mixture IMH proposal (active on heavy tails).
    imh_proposal: Option<StudentTMixture>,
    /// Fitted conservative Student-`t` degrees of freedom per chart (when measured).
    chart_nu: Vec<Option<f64>>,
    /// Whether heavy tails were detected during bridge construction.
    heavy_tail_detected: bool,
}

impl core::fmt::Debug for MultiChartResidualBridge<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("MultiChartResidualBridge")
            .field("dim", &self.target.dim())
            .field("charts", &self.charts)
            .field("log_w", &self.log_w)
            .finish()
    }
}

/// State of one bridge replica: chart index and latent `z`.
#[derive(Clone, Debug, PartialEq)]
pub struct BridgeState {
    /// Chart index `j`.
    pub chart: usize,
    /// Latent `z`.
    pub z: Vec<f64>,
}

/// DEO bridge run configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct BridgeRunConfig {
    /// Inverse temperatures `0 = beta_0 < ... < beta_M = 1`.
    pub betas: Vec<f64>,
    /// Within-chart `ROW-MHMC` settings (identity-mass leapfrog on the latent).
    pub row: RowMhmcConfig,
    /// Within-chart transitions per round.
    pub n_within: usize,
    /// Fixed-`z` chart jumps per round.
    pub n_jumps: usize,
}

impl Default for BridgeRunConfig {
    fn default() -> Self {
        Self {
            betas: vec![0.0, 0.25, 0.5, 0.75, 1.0],
            row: RowMhmcConfig::default(),
            n_within: 2,
            n_jumps: 2,
        }
    }
}

/// Output of [`MultiChartResidualBridge::run_deo`].
#[derive(Clone, Debug, PartialEq)]
pub struct BridgeRun {
    /// Cold-replica (`beta = 1`) positions `x = T_j(z)`, one per round.
    pub draws: Vec<Vec<f64>>,
    /// Cold-replica chart index per round.
    pub charts: Vec<usize>,
    /// Acceptance rate of each adjacent swap `(i, i + 1)`.
    pub swap_accept: Vec<f64>,
    /// Acceptance rate of fixed-`z` chart jumps (all replicas with `beta > 0`).
    pub jump_accept: f64,
    /// Acceptance rate of cold-replica (`beta = 1`) Student-`t` IMH moves (`0.0` when inactive).
    pub imh_accept: f64,
    /// Fraction of within-chart transitions that selected a different window state.
    pub within_move: f64,
    /// Within-chart move rate at beta = 1 (pooled rate if no cold steps).
    pub cold_within_move: f64,
    /// Final replica states.
    pub states: Vec<BridgeState>,
}

/// Cached beta-independent evaluation recorded during a within-chart gradient call.
#[derive(Clone)]
struct ResidualEntry {
    z: Vec<f64>,
    x: Vec<f64>,
    target_lp: f64,
    log_q: f64,
    residual: f64,
    grad_r: Vec<f64>,
}

impl ResidualEntry {
    fn new(d: usize) -> Self {
        Self {
            z: vec![0.0; d],
            x: vec![0.0; d],
            target_lp: f64::NAN,
            log_q: f64::NAN,
            residual: f64::NEG_INFINITY,
            grad_r: vec![0.0; d],
        }
    }
}

/// Zero-allocation reusable scratch + per-step slot pool for [`MultiChartResidualBridge::within_chart_cached`].
struct WithinChartCache {
    d: usize,
    x_buf: Vec<f64>,
    gx_buf: Vec<f64>,
    gz_buf: Vec<f64>,
    entries: Vec<ResidualEntry>,
    len: usize,
    best: ResidualEntry,
    has_best: bool,
}

impl WithinChartCache {
    fn new(d: usize) -> Self {
        Self {
            d,
            x_buf: vec![0.0; d],
            gx_buf: vec![0.0; d],
            gz_buf: vec![0.0; d],
            entries: Vec::new(),
            len: 0,
            best: ResidualEntry::new(d),
            has_best: false,
        }
    }

    fn reset_transition(&mut self) {
        self.len = 0;
        self.has_best = false;
    }

    fn clear_step(&mut self) {
        self.len = 0;
    }

    fn record_current(&mut self, z: &[f64], target_lp: f64, log_q: f64, residual: f64) {
        if self.len == self.entries.len() {
            self.entries.push(ResidualEntry::new(self.d));
        }
        let slot = &mut self.entries[self.len];
        slot.z.copy_from_slice(z);
        slot.x.copy_from_slice(&self.x_buf);
        slot.target_lp = target_lp;
        slot.log_q = log_q;
        slot.residual = residual;
        slot.grad_r.copy_from_slice(&self.gz_buf);
        self.len += 1;
    }

    fn promote_match_to_best(&mut self, target_z: &[f64]) {
        if let Some(pos) = self.entries[..self.len]
            .iter()
            .rposition(|e| e.z.as_slice() == target_z)
        {
            std::mem::swap(&mut self.best, &mut self.entries[pos]);
            self.has_best = true;
        } else {
            self.has_best = false;
        }
    }
}

/// Internal replica state with bit-identical lazy cache for `(x, lp, log_q, residual, grad_r)`.
/// Reuses `x` and `grad_r` buffers across rounds to avoid per-round heap allocations.
/// Public [`BridgeState`] stays `{ chart, z }` so external callers keep exact compatibility.
#[derive(Clone)]
struct CachedState {
    state: BridgeState,
    x: Vec<f64>,
    has_x: bool,
    target_lp: Option<f64>,
    log_q: Option<f64>,
    residual: Option<f64>,
    grad_r: Vec<f64>,
    has_grad_r: bool,
}

impl CachedState {
    fn from_state(state: BridgeState) -> Self {
        let d = state.z.len();
        Self {
            state,
            x: vec![0.0; d],
            has_x: false,
            target_lp: None,
            log_q: None,
            residual: None,
            grad_r: vec![0.0; d],
            has_grad_r: false,
        }
    }

    fn copy_from_cached(&mut self, other: &Self) {
        self.state.chart = other.state.chart;
        self.state.z.copy_from_slice(&other.state.z);
        self.has_x = other.has_x;
        if other.has_x {
            self.x.copy_from_slice(&other.x);
        }
        self.target_lp = other.target_lp;
        self.log_q = other.log_q;
        self.residual = other.residual;
        self.has_grad_r = other.has_grad_r;
        if other.has_grad_r {
            self.grad_r.copy_from_slice(&other.grad_r);
        }
    }

    fn clear_cache(&mut self) {
        self.has_x = false;
        self.target_lp = None;
        self.log_q = None;
        self.residual = None;
        self.has_grad_r = false;
    }
}

/// Latent within-chart target `log phi(z) + beta R(T_j z)` (drops constants).
pub struct ChartLatentTarget<'b, 't> {
    bridge: &'b MultiChartResidualBridge<'t>,
    chart: usize,
    beta: f64,
}

impl core::fmt::Debug for ChartLatentTarget<'_, '_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ChartLatentTarget")
            .field("chart", &self.chart)
            .field("beta", &self.beta)
            .finish_non_exhaustive()
    }
}

impl Target for ChartLatentTarget<'_, '_> {
    fn dim(&self) -> usize {
        self.bridge.dim()
    }

    fn log_density(&self, z: &[f64]) -> f64 {
        let base = -0.5 * dot(z, z);
        if self.beta == 0.0 {
            return base;
        }
        let x = self.bridge.charts[self.chart].forward(z);
        let r = self.bridge.residual(&x);
        if r.is_finite() {
            base + self.beta * r
        } else {
            f64::NEG_INFINITY
        }
    }

    fn log_density_grad(&self, z: &[f64], grad: &mut [f64]) -> f64 {
        let base = -0.5 * dot(z, z);
        if self.beta == 0.0 {
            for (g, v) in grad.iter_mut().zip(z) {
                *g = -v;
            }
            return base;
        }
        let chart = &self.bridge.charts[self.chart];
        let x = chart.forward(z);
        let (_, _, r, gx) = self.bridge.residual_grad_parts(&x);
        if !r.is_finite() || gx.iter().any(|g| !g.is_finite()) {
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        }
        chart.jac_t_vec_into(z, &gx, grad);
        for (g, &v) in grad.iter_mut().zip(z) {
            *g = -v + self.beta * *g;
        }
        base + self.beta * r
    }
}

impl<'t> MultiChartResidualBridge<'t> {
    /// Bridge over `target` with `charts[0]` defensive and weights `weights` (normalized
    /// internally). The defensive weight is raised to the floor `1 / (2 (B + 1))` when below it
    /// (the mode weights are rescaled to keep the total at one).
    ///
    /// # Errors
    /// [`VNextError::InvalidInput`] without charts, on dimension mismatch, or on non-positive /
    /// non-finite weights.
    pub fn new(
        target: &'t dyn Target,
        charts: Vec<BridgeChart>,
        weights: &[f64],
    ) -> Result<Self, VNextError> {
        let d = target.dim();
        if charts.is_empty() || charts.len() != weights.len() {
            return Err(VNextError::InvalidInput(
                "bridge needs one weight per chart".into(),
            ));
        }
        if charts.iter().any(|c| c.dim() != d) {
            return Err(VNextError::InvalidInput("bridge chart dimension".into()));
        }
        if weights.iter().any(|w| !(*w > 0.0) || !w.is_finite()) {
            return Err(VNextError::InvalidInput(
                "bridge weights must be finite and > 0 (a zero-weight chart receives no flux)"
                    .into(),
            ));
        }
        // Divide before summing. Keep even a subnormal / MAX ratio
        // representable through the defensive rescaling and log round trip.
        let max_weight = weights.iter().copied().fold(0.0, f64::max);
        let mut w: Vec<_> = weights.iter().map(|v| v / max_weight).collect();
        let total: f64 = w.iter().sum();
        for v in &mut w {
            *v = (*v / total).max(f64::MIN_POSITIVE);
        }
        let floor = Self::defensive_floor(charts.len() - 1);
        if w[0] < floor {
            let rest: f64 = w[1..].iter().sum();
            for v in &mut w[1..] {
                *v *= (1.0 - floor) / rest;
            }
            w[0] = floor;
        }
        // Cache the median mode scale relative to the defensive scale.
        // Taking ratios in log space avoids overflows for extreme charts.
        let defensive_step_scale = if charts.len() > 1 {
            let mut ratios: Vec<_> = charts[1..]
                .iter()
                .map(|c| ((c.log_det_l - charts[0].log_det_l) / d as f64).exp())
                .collect();
            ratios.sort_by(f64::total_cmp);
            let n = ratios.len();
            (0.5 * (ratios[(n - 1) / 2] + ratios[n / 2])).clamp(0.15, 1.0)
        } else {
            1.0
        };
        let n_charts = charts.len();
        Ok(Self {
            target,
            defensive_step_scale,
            charts,
            log_w: w.iter().map(|v| v.ln()).collect(),
            imh_proposal: None,
            chart_nu: vec![None; n_charts],
            heavy_tail_detected: false,
        })
    }

    /// Attach a frozen conservative-`nu` Student-`t` mixture IMH proposal.
    #[must_use]
    pub fn with_imh(mut self, imh: Option<StudentTMixture>) -> Self {
        self.imh_proposal = imh;
        self
    }

    /// Frozen Student-`t` mixture IMH proposal, if active.
    pub const fn imh_proposal(&self) -> Option<&StudentTMixture> {
        self.imh_proposal.as_ref()
    }

    /// Per-chart conservative Student-`t` degrees of freedom fitted during construction.
    pub fn chart_nu(&self) -> &[Option<f64>] {
        &self.chart_nu
    }

    /// `true` iff heavy tails were detected during chart construction.
    pub const fn heavy_tail_detected(&self) -> bool {
        self.heavy_tail_detected
    }

    /// Defensive weight floor `1 / (2 (B + 1))` for `B` mode charts.
    pub fn defensive_floor(n_modes: usize) -> f64 {
        1.0 / (2.0 * (n_modes + 1) as f64)
    }

    /// Build from Cascade [`DiscoveredBasin`]s directly, reusing any saved local
    /// inverse-Hessian Cholesky factor `local_chol` at zero extra target evaluations.
    ///
    /// Eliminates redundant `v05::find_basins()` Pathfinder calls and guarantees no
    /// scout-discovered mode is dropped before bridge construction.
    ///
    /// # Errors
    /// [`VNextError::InvalidInput`] without valid basins; propagates chart construction errors.
    pub fn from_scout_basins(
        target: &'t dyn Target,
        basins: &[DiscoveredBasin],
        cfg: &BridgeBuildConfig,
    ) -> Result<Self, VNextError> {
        let d = target.dim();
        let valid: Vec<&DiscoveredBasin> = basins
            .iter()
            .filter(|b| {
                b.mode.len() == d
                    && b.diag_scale.len() == d
                    && b.mode.iter().all(|v| v.is_finite())
                    && b.diag_scale.iter().all(|v| v.is_finite() && *v > 0.0)
            })
            .collect();
        if valid.is_empty() {
            return Err(VNextError::InvalidInput(
                "from_scout_basins needs at least one valid basin".into(),
            ));
        }
        let elbos: Vec<f64> = valid
            .iter()
            .map(|b| if b.elbo.is_finite() { b.elbo } else { 0.0 })
            .collect();
        let w_modes = crate::num::normalize_log_weights(&elbos);

        // Reuse saved local Cholesky factors from `scout.rs` when valid; else `O(D)` diagonal.
        let mut mode_reps_and_scales: Vec<(ChartScaleRep, f64, ChartScale)> =
            Vec::with_capacity(valid.len());
        for b in &valid {
            let has_laplace = u32::from(b.local_chol.is_some());
            let factor_valid = u32::from(b.local_chol.as_ref().is_some_and(|l| {
                l.len() == d * d
                    && l.iter().all(|v| v.is_finite())
                    && (0..d).all(|i| l[i * d + i] > 0.0)
            }));
            if tail_geometry_is_laplace(has_laplace, factor_valid) == 1 {
                let (rep, log_det) =
                    ChartScaleRep::from_dense(b.local_chol.as_ref().expect("checked").clone(), d)?;
                mode_reps_and_scales.push((rep, log_det, ChartScale::LaplacePrecision));
            } else {
                let scales: Vec<f64> = b.diag_scale.iter().map(|&s| s.max(1e-9)).collect();
                let (rep, log_det) = ChartScaleRep::from_diag(&scales)?;
                mode_reps_and_scales.push((rep, log_det, ChartScale::StudentScale));
            }
        }

        // Weighted mixture mean & total covariance across discovered basins.
        let mut mean = vec![0.0_f64; d];
        for (b, &w) in valid.iter().zip(&w_modes) {
            for (m, &v) in mean.iter_mut().zip(&b.mode) {
                *m += w * v;
            }
        }
        let mut cov = vec![0.0_f64; d * d];
        for ((b, (rep, _, _)), &w) in valid.iter().zip(&mode_reps_and_scales).zip(&w_modes) {
            match rep {
                ChartScaleRep::Diag { scale, .. } => {
                    for i in 0..d {
                        let di = b.mode[i] - mean[i];
                        cov[i * d + i] += w * (scale[i] * scale[i] + di * di);
                        for j in 0..i {
                            let dj = b.mode[j] - mean[j];
                            let v = w * di * dj;
                            cov[i * d + j] += v;
                            cov[j * d + i] += v;
                        }
                    }
                }
                ChartScaleRep::Dense(l) => {
                    for i in 0..d {
                        let di = b.mode[i] - mean[i];
                        let row_i = &l[i * d..i * d + d];
                        for j in 0..=i {
                            let dj = b.mode[j] - mean[j];
                            let row_j = &l[j * d..j * d + d];
                            let mut c_ij = 0.0_f64;
                            for k in 0..=j {
                                c_ij += row_i[k] * row_j[k];
                            }
                            let v = w * (c_ij + di * dj);
                            cov[i * d + j] += v;
                            if j != i {
                                cov[j * d + i] += v;
                            }
                        }
                    }
                }
            }
        }
        for v in &mut cov {
            *v *= cfg.defensive_inflation;
        }
        for i in 0..d {
            cov[i * d + i] += 1e-9;
        }
        numenomics_ir::linalg::cholesky_f64(&mut cov, d)?;

        let mode_specs: Vec<ModeChartSpec> = valid
            .iter()
            .zip(mode_reps_and_scales)
            .map(|(b, (rep, log_det, scale))| ModeChartSpec {
                chart_mean: b.mode.clone(),
                chart_scale: rep.clone(),
                chart_log_det: log_det,
                student_mean: b.mode.clone(),
                student_scale_rep: rep,
                student_same_as_chart: true,
                student_scale: scale,
            })
            .collect();
        Self::build_with_tail_refit(target, mean, cov, &mode_specs, &w_modes, cfg)
    }

    /// Build from multi-path Pathfinder basins: one mode chart per basin (its Gaussian, with a
    /// [`RadialF2`] tail map when the chart's HZ-PSIS `k_hat` against the target exceeds `0.35`),
    /// mode weights `∝ exp(ELBO_j)`, and a defensive chart centered on the basin-mixture mean
    /// with `defensive_inflation` times its covariance and a radial tail.
    ///
    /// # Errors
    /// [`VNextError::InvalidInput`] without basins; propagates chart construction errors.
    pub fn from_basins(
        target: &'t dyn Target,
        reference: &MultipathReference,
        cfg: &BridgeBuildConfig,
    ) -> Result<Self, VNextError> {
        let d = target.dim();
        if reference.basins.is_empty() {
            return Err(VNextError::InvalidInput(
                "bridge builder needs at least one basin".into(),
            ));
        }
        let elbos: Vec<f64> = reference.basins.iter().map(|b| b.elbo).collect();
        let w_modes = crate::num::normalize_log_weights(&elbos);
        let (mean, mut cov) = basin_moments(reference, &w_modes);
        for v in &mut cov {
            *v *= cfg.defensive_inflation;
        }
        for i in 0..d {
            cov[i * d + i] += 1e-9;
        }
        numenomics_ir::linalg::cholesky_f64(&mut cov, d)?;
        let mut mode_specs = Vec::with_capacity(reference.basins.len());
        for b in &reference.basins {
            let (chart_scale, chart_log_det) = ChartScaleRep::from_dense(b.q.chol.clone(), d)?;
            let has_laplace = u32::from(b.laplace.is_some());
            let factor_valid = u32::from(b.laplace.as_ref().is_some_and(|lap| {
                lap.mean.len() == d
                    && lap.mean.iter().all(|v| v.is_finite())
                    && lap.chol.len() == d * d
                    && lap.chol.iter().all(|v| v.is_finite())
                    && (0..d).all(|i| lap.chol[i * d + i] > 0.0)
            }));
            let (student_mean, student_scale_rep, student_same_as_chart, student_scale) =
                if tail_geometry_is_laplace(has_laplace, factor_valid) == 1 {
                    let lap = b.laplace.as_ref().expect("checked");
                    let (rep, _) = ChartScaleRep::from_dense(lap.chol.clone(), d)?;
                    (lap.mean.clone(), rep, false, ChartScale::LaplacePrecision)
                } else {
                    (
                        b.q.mean.clone(),
                        chart_scale.clone(),
                        true,
                        ChartScale::StudentScale,
                    )
                };
            mode_specs.push(ModeChartSpec {
                chart_mean: b.q.mean.clone(),
                chart_scale,
                chart_log_det,
                student_mean,
                student_scale_rep,
                student_same_as_chart,
                student_scale,
            });
        }
        Self::build_with_tail_refit(target, mean, cov, &mode_specs, &w_modes, cfg)
    }

    /// Shared builder with HZ-PSIS tail check and conservative Student-`t` `nu` refitting.
    fn build_with_tail_refit(
        target: &'t dyn Target,
        def_mean: Vec<f64>,
        def_chol: Vec<f64>,
        mode_specs: &[ModeChartSpec],
        w_modes: &[f64],
        cfg: &BridgeBuildConfig,
    ) -> Result<Self, VNextError> {
        let d = target.dim();
        let typical = (d as f64).sqrt();
        let mut charts = vec![BridgeChart::new(
            def_mean.clone(),
            def_chol.clone(),
            Some(RadialF2::new(typical, 0.5)),
        )?];
        let mut chart_nu: Vec<Option<f64>> = vec![None];
        let mut any_heavy = false;
        let mut mode_nus: Vec<f64> = Vec::with_capacity(mode_specs.len());
        let mut z = vec![0.0_f64; d];
        let mut x = vec![0.0_f64; d];
        let mut u = vec![0.0_f64; d];
        let const_log_q_base = -HALF_LN_2PI * d as f64;

        for (k, spec) in mode_specs.iter().enumerate() {
            let plain = BridgeChart::from_scale_rep(
                spec.chart_mean.clone(),
                spec.chart_scale.clone(),
                spec.chart_log_det,
                None,
            );
            let mut rng =
                sampling::stream(cfg.seed, PhaseDomain::Pilot, k as u64, StreamTag::Fit, 0);
            let mut lw = Vec::with_capacity(cfg.psis_draws);
            let mut r2s = Vec::with_capacity(cfg.psis_draws);
            let log_q_const = const_log_q_base - plain.log_det_l;
            for _ in 0..cfg.psis_draws {
                rng.fill_normal_f64(&mut z);
                let z_sq = dot(&z, &z);
                plain.forward_into(&z, &mut x);
                // `plain` is affine (`radial = None`), so `plain.inverse(&x) == z` identically.
                let plain_log_q = -0.5 * z_sq + log_q_const;
                lw.push(target.log_density(&x) - plain_log_q);
                if spec.student_same_as_chart {
                    r2s.push(z_sq);
                } else {
                    for ((ui, &xi), &mi) in u.iter_mut().zip(&x).zip(&spec.student_mean) {
                        *ui = xi - mi;
                    }
                    spec.student_scale_rep.solve_lower_in_place(d, &mut u);
                    r2s.push(dot(&u, &u));
                }
            }
            let k_hat = numenomics_diag::psis::compute_hz_psis(
                &lw,
                numenomics_diag::psis::TiedWeightsPolicy::Undefined,
            )
            .k_hat
            .unwrap_or(f64::INFINITY);
            let (_nu_mle, mut nu_cons, heavy_chart) =
                fit_conservative_nu(&r2s, &lw, d, spec.student_scale);
            // Gaussian draws undersample polynomial tails; when HZ-PSIS k_hat > 0.35,
            // conservatively cap `nu_cons` via the Pareto tail index bound `~2 / k_hat`.
            if k_hat > 0.35 {
                let khat_cap = if k_hat.is_finite() {
                    (2.0 / k_hat.max(0.4)).clamp(1.0, 5.0)
                } else {
                    2.0
                };
                nu_cons = nu_cons.min(khat_cap);
            }
            let is_heavy = k_hat > 0.35 || heavy_chart;
            any_heavy |= is_heavy;
            chart_nu.push(Some(nu_cons));
            mode_nus.push(nu_cons);
            let radial = is_heavy.then(|| {
                let rate = if k_hat.is_finite() {
                    (k_hat - 0.4).clamp(0.15, 1.0)
                } else {
                    0.5
                };
                RadialF2::new(typical, rate)
            });
            charts.push(BridgeChart::from_scale_rep(
                spec.chart_mean.clone(),
                spec.chart_scale.clone(),
                spec.chart_log_det,
                radial,
            ));
        }

        let floor = Self::defensive_floor(mode_specs.len());
        let mut weights = vec![floor];
        weights.extend(w_modes.iter().map(|w| (w * (1.0 - floor)).max(1e-300)));

        let mut bridge = Self::new(target, charts, &weights)?;
        let min_nu = mode_nus.iter().copied().fold(30.0_f64, f64::min);
        chart_nu[0] = Some(min_nu.min(if any_heavy { 3.0 } else { min_nu }));
        bridge.chart_nu = chart_nu;
        bridge.heavy_tail_detected = any_heavy;

        // When heavy tails are detected, freeze a conservative-`nu` Student-`t` mixture IMH
        // proposal matching the bridge charts (zero extra gradient evaluations).
        if any_heavy {
            let mut comps = Vec::with_capacity(mode_specs.len() + 1);
            let def_nu = min_nu.clamp(0.5, 3.0);
            if let Ok(dc) = StudentTComponent::new(def_mean, def_chol, def_nu) {
                comps.push(dc);
                let mut ok = true;
                for (spec, &nu) in mode_specs.iter().zip(&mode_nus) {
                    let nu_clamped = nu.clamp(0.5, 30.0);
                    if let Ok(mc) = StudentTComponent::from_scale(
                        spec.student_mean.clone(),
                        spec.student_scale_rep.to_dense(d),
                        nu_clamped,
                        spec.student_scale,
                    ) {
                        comps.push(mc);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok && let Ok(mix) = StudentTMixture::new(comps, &bridge.weights()) {
                    bridge.imh_proposal = Some(mix);
                }
            }
        }
        Ok(bridge)
    }

    /// Dimension.
    pub fn dim(&self) -> usize {
        self.target.dim()
    }

    /// Charts (`0` is defensive).
    pub fn charts(&self) -> &[BridgeChart] {
        &self.charts
    }

    /// Normalized chart weights.
    pub fn weights(&self) -> Vec<f64> {
        self.log_w.iter().map(|v| v.exp()).collect()
    }

    /// `log q(x) = logsumexp_j (ln w_j + log q_j(x))`.
    pub fn log_q(&self, x: &[f64]) -> f64 {
        let k = self.charts.len();
        with_scratch(&SCRATCH_B, k, |terms| {
            for ((slot, c), &lw) in terms.iter_mut().zip(&self.charts).zip(&self.log_w) {
                *slot = lw + c.log_q(x);
            }
            log_sum_exp(terms)
        })
    }

    /// `(log q(x), grad log q(x))`.
    pub fn log_q_grad(&self, x: &[f64]) -> (f64, Vec<f64>) {
        let mut g = vec![0.0_f64; self.dim()];
        let lq = self.log_q_grad_into(x, &mut g);
        (lq, g)
    }

    /// Two-pass zero-allocation mixture log density + scaled gradient accumulation:
    /// Pass 1 computes whitened `u_j = L_j^{-1}(x - c_j)` and log-weights `l_j`, then `lq = log_sum_exp`;
    /// Pass 2 evaluates radial scaling and `solve_upper_t` ONLY for charts with `l_j - lq > -45.0`
    /// (`DiagonalChartAndRqmc.lean`: `responsibility_pruning_log_threshold_bound`).
    fn log_q_grad_accum(&self, x: &[f64], g: &mut [f64], sign: f64) -> f64 {
        let k = self.charts.len();
        let d = self.dim();
        with_scratch(&SCRATCH_B, 2 * k, |terms_and_scales| {
            let (terms, rad_scales) = terms_and_scales.split_at_mut(k);
            with_scratch(&SCRATCH_C, k * d, |us| {
                for (j, (c, &lw)) in self.charts.iter().zip(&self.log_w).enumerate() {
                    let (l, rs) = c.whiten_and_log_q_into(x, &mut us[j * d..(j + 1) * d]);
                    terms[j] = lw + l;
                    rad_scales[j] = rs;
                }
                let lq = log_sum_exp(terms);
                if lq.is_finite() {
                    with_scratch(&SCRATCH_D, d, |g_tmp| {
                        for (j, (&l, &rs)) in terms.iter().zip(rad_scales.iter()).enumerate() {
                            let diff = l - lq;
                            if diff <= LOG_RESP_PRUNE_THRESHOLD {
                                continue;
                            }
                            let r = diff.exp();
                            if r > 0.0 {
                                self.charts[j].add_scaled_grad_from_whitened(
                                    &mut us[j * d..(j + 1) * d],
                                    rs,
                                    sign * r,
                                    g,
                                    g_tmp,
                                );
                            }
                        }
                    });
                }
                lq
            })
        })
    }

    /// Compute `log q(x)` and write `grad log q(x)` into `g` with zero heap allocations.
    fn log_q_grad_into(&self, x: &[f64], g: &mut [f64]) -> f64 {
        g.fill(0.0);
        self.log_q_grad_accum(x, g, 1.0)
    }

    /// Compute `log q(x)` and subtract `grad log q(x)` from `g` in place (zero heap allocations).
    fn log_q_grad_sub_from(&self, x: &[f64], g: &mut [f64]) -> f64 {
        self.log_q_grad_accum(x, g, -1.0)
    }

    /// Residual `R(x) = log pi(x) - log q(x)` (`-inf` outside the support).
    pub fn residual(&self, x: &[f64]) -> f64 {
        let lp = self.target.log_density(x);
        if !lp.is_finite() {
            return f64::NEG_INFINITY;
        }
        lp - self.log_q(x)
    }

    /// Zero-allocation `(target_lp, log_q, R(x))`, writing `grad R(x)` into `g`.
    fn residual_grad_parts_into(&self, x: &[f64], g: &mut [f64]) -> (f64, f64, f64) {
        let lp = self.target.log_density_grad(x, g);
        if !lp.is_finite() {
            return (lp, f64::NAN, f64::NEG_INFINITY);
        }
        let lq = self.log_q_grad_sub_from(x, g);
        (lp, lq, lp - lq)
    }

    /// `(target_lp, log_q, R(x), grad R(x))`.
    fn residual_grad_parts(&self, x: &[f64]) -> (f64, f64, f64, Vec<f64>) {
        let mut g = vec![0.0; x.len()];
        let (lp, lq, r) = self.residual_grad_parts_into(x, &mut g);
        (lp, lq, r, g)
    }

    /// `(target_lp, log_q, R(x))` without gradient.
    fn residual_parts(&self, x: &[f64]) -> (f64, f64, f64) {
        let lp = self.target.log_density(x);
        if !lp.is_finite() {
            return (lp, f64::NAN, f64::NEG_INFINITY);
        }
        let lq = self.log_q(x);
        (lp, lq, lp - lq)
    }

    /// `(R(x), grad R(x))`.
    pub fn residual_grad(&self, x: &[f64]) -> (f64, Vec<f64>) {
        let (_, _, r, g) = self.residual_grad_parts(x);
        (r, g)
    }

    /// Unnormalized `ln Pi_beta(j, z) = ln w_j + log phi(z) + beta R(T_j z)` (constants dropped).
    pub fn log_joint(&self, state: &BridgeState, beta: f64) -> f64 {
        let base = self.log_w[state.chart] - 0.5 * dot(&state.z, &state.z);
        if beta == 0.0 {
            return base;
        }
        let r = self.residual(&self.charts[state.chart].forward(&state.z));
        if r.is_finite() {
            base + beta * r
        } else {
            f64::NEG_INFINITY
        }
    }

    /// Position `x = T_j(z)` of a state.
    pub fn position(&self, state: &BridgeState) -> Vec<f64> {
        self.charts[state.chart].forward(&state.z)
    }

    /// Exact draw from `Pi_beta` at `beta = 0`: `j ~ w`, `z ~ N(0, I)`.
    pub fn exact_reference_draw(&self, rng: &mut Substream) -> BridgeState {
        let w = self.weights();
        BridgeState {
            chart: sampling::categorical(rng, &w),
            z: sampling::std_normal_vec(rng, self.dim()),
        }
    }

    /// Fixed-`z` chart-jump Metropolis–Hastings move with a uniform proposal over the other
    /// charts; the latent density `phi(z)` cancels (`modeJumpAlpha_indep_phi`). Returns
    /// `true` when accepted.
    pub fn chart_jump_fixed_z(
        &self,
        state: &mut BridgeState,
        beta: f64,
        rng: &mut Substream,
    ) -> bool {
        let n = self.charts.len();
        if n < 2 {
            return false;
        }
        let mut k = ((rng.uniform_f64() * (n - 1) as f64) as usize).min(n - 2);
        if k >= state.chart {
            k += 1;
        }
        let cur = self.chart_score(state.chart, &state.z, beta);
        let prop = self.chart_score(k, &state.z, beta);
        let log_alpha = prop - cur;
        let accept = if cur == f64::NEG_INFINITY {
            prop > f64::NEG_INFINITY
        } else {
            log_alpha >= 0.0 || rng.uniform_f64().ln() < log_alpha
        };
        if accept {
            state.chart = k;
        }
        accept
    }

    /// `ln w_j + beta R(T_j z)` (the `z`-dependent prior `phi(z)` is common to all charts).
    fn chart_score(&self, j: usize, z: &[f64], beta: f64) -> f64 {
        if beta == 0.0 {
            return self.log_w[j];
        }
        let r = self.residual(&self.charts[j].forward(z));
        if r.is_finite() {
            self.log_w[j] + beta * r
        } else {
            f64::NEG_INFINITY
        }
    }

    /// Cached fixed-`z` chart-jump move: reuses `cs.residual` when available and transfers
    /// `(x, target_lp, log_q, residual)` onto `cs` if accepted. Bit-identical to
    /// [`Self::chart_jump_fixed_z`].
    fn chart_jump_fixed_z_cached(
        &self,
        cs: &mut CachedState,
        beta: f64,
        rng: &mut Substream,
        x_prop: &mut [f64],
    ) -> bool {
        let n = self.charts.len();
        if n < 2 {
            return false;
        }
        let mut k = ((rng.uniform_f64() * (n - 1) as f64) as usize).min(n - 2);
        if k >= cs.state.chart {
            k += 1;
        }
        let cur = if beta == 0.0 {
            self.log_w[cs.state.chart]
        } else {
            let r = if let Some(rc) = cs.residual {
                rc
            } else {
                self.charts[cs.state.chart].forward_into(&cs.state.z, &mut cs.x);
                let (lp, lq, rc) = self.residual_parts(&cs.x);
                cs.has_x = true;
                cs.target_lp = Some(lp);
                cs.log_q = Some(lq);
                cs.residual = Some(rc);
                rc
            };
            if r.is_finite() {
                self.log_w[cs.state.chart] + beta * r
            } else {
                f64::NEG_INFINITY
            }
        };
        let (prop, prop_cache) = if beta == 0.0 {
            (self.log_w[k], None)
        } else {
            self.charts[k].forward_into(&cs.state.z, x_prop);
            let (lp_p, lq_p, r_p) = self.residual_parts(x_prop);
            let score = if r_p.is_finite() {
                self.log_w[k] + beta * r_p
            } else {
                f64::NEG_INFINITY
            };
            (score, Some((lp_p, lq_p, r_p)))
        };
        let log_alpha = prop - cur;
        let accept = if cur == f64::NEG_INFINITY {
            prop > f64::NEG_INFINITY
        } else {
            log_alpha >= 0.0 || rng.uniform_f64().ln() < log_alpha
        };
        if accept {
            cs.state.chart = k;
            cs.has_grad_r = false;
            if let Some((lp_p, lq_p, r_p)) = prop_cache {
                cs.x.copy_from_slice(x_prop);
                cs.has_x = true;
                cs.target_lp = Some(lp_p);
                cs.log_q = Some(lq_p);
                cs.residual = Some(r_p);
            } else {
                cs.clear_cache();
            }
        }
        accept
    }

    /// Exact independence Metropolis–Hastings (IMH) move from the frozen `StudentTMixture`
    /// proposal `imh`, lifted onto the augmented `(j, z)` bridge state space with exact
    /// detailed balance for `Pi_beta(j, z) ∝ w_j phi(z) exp(beta R(T_j z))`.
    fn imh_student_t_cached(
        &self,
        cs: &mut CachedState,
        beta: f64,
        imh: &StudentTMixture,
        rng: &mut Substream,
    ) -> bool {
        if beta == 0.0 {
            return false;
        }
        // Ensure current `(x, target_lp, log_q)` are cached (0 evals when already warm).
        if !cs.has_x || cs.target_lp.is_none() || cs.log_q.is_none() {
            self.charts[cs.state.chart].forward_into(&cs.state.z, &mut cs.x);
            let (lp, lq, r) = self.residual_parts(&cs.x);
            cs.has_x = true;
            cs.target_lp = Some(lp);
            cs.log_q = Some(lq);
            cs.residual = Some(r);
        }
        let lp_cur = cs.target_lp.expect("just cached");
        let lq_cur = cs.log_q.expect("just cached");
        let lg_cur = imh.log_density(&cs.x);

        let (x_prop, lg_prop) = imh.sample_with_log_density(rng);
        if !lg_prop.is_finite() {
            return false;
        }
        let lp_prop = self.target.log_density(&x_prop);
        if !lp_prop.is_finite() {
            return false;
        }
        let terms: Vec<f64> = self
            .charts
            .iter()
            .zip(&self.log_w)
            .map(|(c, lw)| lw + c.log_q(&x_prop))
            .collect();
        let lq_prop = log_sum_exp(&terms);
        if !lq_prop.is_finite() {
            return false;
        }
        // Sample the lifted chart index and invert BEFORE the MH accept test so a
        // non-finite inversion is cleanly rejected without ever returning `false` after accept.
        let probs = crate::num::normalize_log_weights(&terms);
        let j_prop = sampling::categorical(rng, &probs);
        let z_prop = self.charts[j_prop].inverse(&x_prop);
        if !z_prop.iter().all(|v| v.is_finite()) {
            return false;
        }
        let score = |lp: f64, lq: f64, lg: f64| -> f64 {
            if !lp.is_finite() || !lg.is_finite() {
                f64::NEG_INFINITY
            } else if beta == 1.0 {
                lp - lg
            } else if lq.is_finite() {
                beta * lp + (1.0 - beta) * lq - lg
            } else {
                f64::NEG_INFINITY
            }
        };
        let cur_s = score(lp_cur, lq_cur, lg_cur);
        let prop_s = score(lp_prop, lq_prop, lg_prop);
        let accept = if cur_s == f64::NEG_INFINITY {
            prop_s > f64::NEG_INFINITY
        } else {
            let log_alpha = prop_s - cur_s;
            log_alpha >= 0.0 || rng.uniform_f64().ln() < log_alpha
        };
        if accept {
            cs.state.chart = j_prop;
            cs.state.z.copy_from_slice(&z_prop);
            cs.x.copy_from_slice(&x_prop);
            cs.has_x = true;
            cs.target_lp = Some(lp_prop);
            cs.log_q = Some(lq_prop);
            cs.residual = Some(lp_prop - lq_prop);
            cs.has_grad_r = false;
        }
        accept
    }

    /// Within-chart `ROW-MHMC` transitions targeting `phi(z) exp(beta R(T_j z))`.
    ///
    /// # Errors
    /// Propagates [`RowMhmcSampler::new`] errors.
    pub fn within_chart(
        &self,
        state: &mut BridgeState,
        beta: f64,
        row: &RowMhmcConfig,
        n_steps: usize,
        rng: &mut Substream,
    ) -> Result<(), VNextError> {
        self.within_chart_counted(state, beta, row, n_steps, rng)
            .map(|_| ())
    }

    fn within_chart_counted(
        &self,
        state: &mut BridgeState,
        beta: f64,
        row: &RowMhmcConfig,
        n_steps: usize,
        rng: &mut Substream,
    ) -> Result<(usize, usize), VNextError> {
        let latent = ChartLatentTarget {
            bridge: self,
            chart: state.chart,
            beta,
        };
        // Fixed for the whole reversible transition, independent of z and p.
        let mut row = row.clone();
        if state.chart == 0 && beta > 0.25 {
            row.step_size *= self.defensive_step_scale;
        }
        let sampler = RowMhmcSampler::new(&latent, row, RowIntegrator::Leapfrog)?;
        let Some(mut rs) = RowState::new(&latent, state.z.clone()) else {
            return Ok((0, 0));
        };
        let mut moved = 0;
        for _ in 0..n_steps {
            let tr = sampler.transition(&mut rs, rng);
            moved += usize::from(tr.selected != tr.origin);
        }
        state.z = rs.q;
        Ok((moved, n_steps))
    }

    /// Zero-allocation cached within-chart `ROW-MHMC` transition: reconstructs the entry
    /// `RowState` from `(residual, grad_r)` when available (saving 1 full gradient eval per
    /// replica per round, even across DEO temperature swaps) and updates the exact cache from
    /// the trajectory endpoint with zero `Mutex` locking and zero per-step heap allocations.
    #[allow(clippy::too_many_arguments)]
    fn within_chart_cached(
        &self,
        cs: &mut CachedState,
        beta: f64,
        row: &RowMhmcConfig,
        n_steps: usize,
        rng: &mut Substream,
        row_ws: &mut RowWorkspace,
        within_cache: &mut WithinChartCache,
        rs: &mut RowState,
    ) -> Result<(usize, usize), VNextError> {
        let chart_idx = cs.state.chart;
        let latent = ChartLatentTarget {
            bridge: self,
            chart: chart_idx,
            beta,
        };
        let mut row = row.clone();
        if chart_idx == 0 && beta > 0.25 {
            row.step_size *= self.defensive_step_scale;
        }
        let sampler = RowMhmcSampler::new(&latent, row, RowIntegrator::Leapfrog)?;
        let chart = &self.charts[chart_idx];

        within_cache.reset_transition();
        let eval_latent = |z: &[f64], grad: &mut [f64], wc: &mut WithinChartCache| -> f64 {
            let base = -0.5 * dot(z, z);
            if beta == 0.0 {
                for (g, &v) in grad.iter_mut().zip(z) {
                    *g = -v;
                }
                return base;
            }
            chart.forward_into(z, &mut wc.x_buf);
            let (target_lp, log_q, r) = self.residual_grad_parts_into(&wc.x_buf, &mut wc.gx_buf);
            if !r.is_finite() || wc.gx_buf.iter().any(|g| !g.is_finite()) {
                grad.fill(0.0);
                return f64::NEG_INFINITY;
            }
            chart.jac_t_vec_into(z, &wc.gx_buf, &mut wc.gz_buf);
            wc.record_current(z, target_lp, log_q, r);
            for ((g, &v), &gr) in grad.iter_mut().zip(z).zip(&wc.gz_buf) {
                *g = -v + beta * gr;
            }
            base + beta * r
        };

        rs.q.copy_from_slice(&cs.state.z);
        if beta > 0.0
            && cs.has_grad_r
            && let Some(r) = cs.residual
            && r.is_finite()
            && cs.grad_r.iter().all(|g| g.is_finite())
        {
            let base = -0.5 * dot(&cs.state.z, &cs.state.z);
            for ((g, &v), &gr) in rs.grad.iter_mut().zip(&cs.state.z).zip(&cs.grad_r) {
                *g = -v + beta * gr;
            }
            rs.lp = base + beta * r;
        } else {
            let lp = eval_latent(&rs.q, &mut rs.grad, within_cache);
            if !lp.is_finite() || rs.grad.iter().any(|g| !g.is_finite()) {
                return Ok((0, 0));
            }
            rs.lp = lp;
            if beta > 0.0 {
                within_cache.promote_match_to_best(&rs.q);
            }
        }

        let mut moved = 0;
        for _ in 0..n_steps {
            within_cache.clear_step();
            let tr = sampler.transition_with_eval(rs, rng, row_ws, &mut |z, grad| {
                eval_latent(z, grad, within_cache)
            });
            if tr.selected != tr.origin {
                moved += 1;
                if beta > 0.0 {
                    within_cache.promote_match_to_best(&rs.q);
                }
            }
        }
        cs.state.z.copy_from_slice(&rs.q);
        if within_cache.has_best && within_cache.best.z == cs.state.z {
            cs.x.copy_from_slice(&within_cache.best.x);
            cs.has_x = true;
            cs.target_lp = Some(within_cache.best.target_lp);
            cs.log_q = Some(within_cache.best.log_q);
            cs.residual = Some(within_cache.best.residual);
            cs.grad_r.copy_from_slice(&within_cache.best.grad_r);
            cs.has_grad_r = true;
        } else if moved > 0 {
            cs.clear_cache();
        }
        Ok((moved, n_steps))
    }

    /// Deterministic even/odd (DEO) parallel tempering over `cfg.betas`, starting from
    /// `init` (one state per temperature). Replica `0` (`beta = 0`) is refreshed exactly; the
    /// others take `n_jumps` chart jumps and `n_within` `ROW-MHMC` transitions per round.
    ///
    /// # Errors
    /// [`VNextError::InvalidInput`] on a malformed ladder or `init`; propagates kernel errors.
    pub fn run_deo(
        &self,
        init: &[BridgeState],
        cfg: &BridgeRunConfig,
        n_rounds: usize,
        seed: u64,
    ) -> Result<BridgeRun, VNextError> {
        self.run_deo_until(init, cfg, n_rounds, 0, seed, || false)
    }

    /// Cancellation-aware DEO parallel tempering starting at swap parity `start_parity & 1`.
    ///
    /// Uses bit-identical lazy caching of `(x, target_lp, log_q, residual, grad_r)` across
    /// chart jumps, within-chart `ROW-MHMC` transitions, and DEO temperature swaps.
    ///
    /// Retains every round that completed cleanly before `should_stop()` triggered, discarding
    /// any partially executed in-flight round when `should_stop()` latches mid-round.
    ///
    /// # Errors
    /// [`VNextError::InvalidInput`] on a malformed ladder or `init`; propagates kernel errors.
    pub fn run_deo_until(
        &self,
        init: &[BridgeState],
        cfg: &BridgeRunConfig,
        n_rounds: usize,
        start_parity: usize,
        seed: u64,
        mut should_stop: impl FnMut() -> bool,
    ) -> Result<BridgeRun, VNextError> {
        let betas = &cfg.betas;
        let m = betas.len();
        let d = self.dim();
        let ladder_ok = m >= 2
            && betas[0] == 0.0
            && betas[m - 1] == 1.0
            && betas.windows(2).all(|w| w[0] < w[1]);
        if !ladder_ok {
            return Err(VNextError::InvalidInput(
                "DEO ladder must satisfy 0 = beta_0 < ... < beta_M = 1".into(),
            ));
        }
        if init.len() != m
            || init
                .iter()
                .any(|s| s.chart >= self.charts.len() || s.z.len() != d)
        {
            return Err(VNextError::InvalidInput(
                "one valid initial state per temperature".into(),
            ));
        }
        let mut states: Vec<CachedState> =
            init.iter().cloned().map(CachedState::from_state).collect();
        let mut round_states: Vec<CachedState> = states.clone();
        let mut swap_acc = vec![0_usize; m - 1];
        let mut swap_try = vec![0_usize; m - 1];
        let mut r_swap_acc = vec![0_usize; m - 1];
        let mut r_swap_try = vec![0_usize; m - 1];
        let mut row_ws = RowWorkspace::new();
        let mut within_cache = WithinChartCache::new(d);
        let mut rs = RowState {
            q: vec![0.0; d],
            lp: 0.0,
            grad: vec![0.0; d],
        };
        let mut x_jump_buf = vec![0.0_f64; d];
        let (mut jump_acc, mut jump_try) = (0_usize, 0_usize);
        let (mut cold_imh_acc, mut cold_imh_try) = (0_usize, 0_usize);
        let (mut cold_moves, mut cold_steps) = (0_usize, 0_usize);
        let (mut within_moves, mut within_steps) = (0_usize, 0_usize);
        let mut draws = Vec::with_capacity(n_rounds);
        let mut charts = Vec::with_capacity(n_rounds);
        let mut stop_latched = false;
        let mut poll_stop = || {
            stop_latched = numenomics_kernels::cascade::poll_stop_step(
                stop_latched,
                !stop_latched && should_stop(),
            );
            stop_latched
        };
        for round in 0..n_rounds {
            if poll_stop() {
                break;
            }
            for (dst, src) in round_states.iter_mut().zip(&states) {
                dst.copy_from_cached(src);
            }
            let mut r_jump_acc = 0_usize;
            let mut r_jump_try = 0_usize;
            let mut r_cold_imh_acc = 0_usize;
            let mut r_cold_imh_try = 0_usize;
            let mut r_within_moves = 0_usize;
            let mut r_within_steps = 0_usize;
            let mut r_cold_moves = 0_usize;
            let mut r_cold_steps = 0_usize;
            let mut aborted = false;
            for (i, cs) in round_states.iter_mut().enumerate() {
                let mut rng = sampling::stream(
                    seed,
                    PhaseDomain::Production,
                    i as u64,
                    StreamTag::Island,
                    round as u64,
                );
                if betas[i] == 0.0 {
                    cs.state = self.exact_reference_draw(&mut rng);
                    cs.clear_cache();
                    continue;
                }
                for _ in 0..cfg.n_jumps {
                    r_jump_try += 1;
                    r_jump_acc += usize::from(self.chart_jump_fixed_z_cached(
                        cs,
                        betas[i],
                        &mut rng,
                        &mut x_jump_buf,
                    ));
                }
                if let Some(ref imh) = self.imh_proposal {
                    let mut imh_rng = sampling::stream(
                        seed,
                        PhaseDomain::Production,
                        i as u64,
                        StreamTag::Proposal,
                        round as u64,
                    );
                    let accepted = self.imh_student_t_cached(cs, betas[i], imh, &mut imh_rng);
                    if i == m - 1 {
                        r_cold_imh_try += 1;
                        r_cold_imh_acc += usize::from(accepted);
                    }
                }
                if poll_stop() {
                    aborted = true;
                    break;
                }
                let (moved, steps) = self.within_chart_cached(
                    cs,
                    betas[i],
                    &cfg.row,
                    cfg.n_within,
                    &mut rng,
                    &mut row_ws,
                    &mut within_cache,
                    &mut rs,
                )?;
                if poll_stop() {
                    aborted = true;
                    break;
                }
                r_within_moves += moved;
                r_within_steps += steps;
                if i == m - 1 {
                    r_cold_moves += moved;
                    r_cold_steps += steps;
                }
            }
            if aborted {
                break;
            }
            // DEO: even parity swaps (0,1), (2,3), ...; odd parity (1,2), (3,4), ...
            let mut rng = sampling::stream(
                seed,
                PhaseDomain::Production,
                m as u64,
                StreamTag::Resample,
                round as u64,
            );
            r_swap_acc.fill(0);
            r_swap_try.fill(0);
            let mut i = (start_parity + round) % 2;
            while i + 1 < m {
                let (b0, b1) = (betas[i], betas[i + 1]);
                let r0 = if let Some(rc) = round_states[i].residual {
                    rc
                } else {
                    let st = &mut round_states[i];
                    self.charts[st.state.chart].forward_into(&st.state.z, &mut st.x);
                    let (lp, lq, rc) = self.residual_parts(&st.x);
                    st.has_x = true;
                    st.target_lp = Some(lp);
                    st.log_q = Some(lq);
                    st.residual = Some(rc);
                    rc
                };
                let r1 = if let Some(rc) = round_states[i + 1].residual {
                    rc
                } else {
                    let st = &mut round_states[i + 1];
                    self.charts[st.state.chart].forward_into(&st.state.z, &mut st.x);
                    let (lp, lq, rc) = self.residual_parts(&st.x);
                    st.has_x = true;
                    st.target_lp = Some(lp);
                    st.log_q = Some(lq);
                    st.residual = Some(rc);
                    rc
                };
                if poll_stop() {
                    aborted = true;
                    break;
                }
                r_swap_try[i] += 1;
                // log ratio = (b1 - b0) (R(s_i) - R(s_{i+1})); -inf residuals only occur at
                // beta = 0 (zero-density draws), which a hotter replica must never receive.
                let log_alpha = if r0.is_finite() && r1.is_finite() {
                    (b1 - b0) * (r0 - r1)
                } else if r0.is_finite() {
                    f64::INFINITY
                } else {
                    f64::NEG_INFINITY
                };
                if log_alpha >= 0.0 || rng.uniform_f64().ln() < log_alpha {
                    round_states.swap(i, i + 1);
                    r_swap_acc[i] += 1;
                }
                i += 2;
            }
            if aborted {
                break;
            }
            std::mem::swap(&mut states, &mut round_states);
            jump_acc += r_jump_acc;
            jump_try += r_jump_try;
            cold_imh_acc += r_cold_imh_acc;
            cold_imh_try += r_cold_imh_try;
            within_moves += r_within_moves;
            within_steps += r_within_steps;
            cold_moves += r_cold_moves;
            cold_steps += r_cold_steps;
            for j in 0..(m - 1) {
                swap_acc[j] += r_swap_acc[j];
                swap_try[j] += r_swap_try[j];
            }
            let cold = &states[m - 1];
            let cold_x = if cold.has_x {
                cold.x.clone()
            } else {
                self.position(&cold.state)
            };
            draws.push(cold_x);
            charts.push(cold.state.chart);
        }
        let within_move = within_moves as f64 / within_steps.max(1) as f64;
        Ok(BridgeRun {
            draws,
            charts,
            swap_accept: swap_acc
                .iter()
                .zip(&swap_try)
                .map(|(a, t)| if *t > 0 { *a as f64 / *t as f64 } else { 0.0 })
                .collect(),
            jump_accept: if jump_try > 0 {
                jump_acc as f64 / jump_try as f64
            } else {
                0.0
            },
            imh_accept: if cold_imh_try > 0 {
                cold_imh_acc as f64 / cold_imh_try as f64
            } else {
                0.0
            },
            within_move,
            cold_within_move: if cold_steps > 0 {
                cold_moves as f64 / cold_steps as f64
            } else {
                within_move
            },
            states: states.into_iter().map(|cs| cs.state).collect(),
        })
    }

    /// Reference uncached DEO runner (used to verify bit-equivalence with [`Self::run_deo_until`]).
    #[cfg(test)]
    fn run_deo_until_uncached(
        &self,
        init: &[BridgeState],
        cfg: &BridgeRunConfig,
        n_rounds: usize,
        start_parity: usize,
        seed: u64,
    ) -> Result<BridgeRun, VNextError> {
        let betas = &cfg.betas;
        let m = betas.len();
        let mut states = init.to_vec();
        let mut swap_acc = vec![0_usize; m - 1];
        let mut swap_try = vec![0_usize; m - 1];
        let (mut jump_acc, mut jump_try) = (0_usize, 0_usize);
        let (mut cold_moves, mut cold_steps) = (0_usize, 0_usize);
        let (mut within_moves, mut within_steps) = (0_usize, 0_usize);
        let mut draws = Vec::with_capacity(n_rounds);
        let mut charts = Vec::with_capacity(n_rounds);
        for round in 0..n_rounds {
            for (i, st) in states.iter_mut().enumerate() {
                let mut rng = sampling::stream(
                    seed,
                    PhaseDomain::Production,
                    i as u64,
                    StreamTag::Island,
                    round as u64,
                );
                if betas[i] == 0.0 {
                    *st = self.exact_reference_draw(&mut rng);
                    continue;
                }
                for _ in 0..cfg.n_jumps {
                    jump_try += 1;
                    jump_acc += usize::from(self.chart_jump_fixed_z(st, betas[i], &mut rng));
                }
                let (moved, steps) =
                    self.within_chart_counted(st, betas[i], &cfg.row, cfg.n_within, &mut rng)?;
                within_moves += moved;
                within_steps += steps;
                if i == m - 1 {
                    cold_moves += moved;
                    cold_steps += steps;
                }
            }
            let mut rng = sampling::stream(
                seed,
                PhaseDomain::Production,
                m as u64,
                StreamTag::Resample,
                round as u64,
            );
            let mut i = (start_parity + round) % 2;
            while i + 1 < m {
                let (b0, b1) = (betas[i], betas[i + 1]);
                let r0 = self.residual(&self.position(&states[i]));
                let r1 = self.residual(&self.position(&states[i + 1]));
                swap_try[i] += 1;
                let log_alpha = if r0.is_finite() && r1.is_finite() {
                    (b1 - b0) * (r0 - r1)
                } else if r0.is_finite() {
                    f64::INFINITY
                } else {
                    f64::NEG_INFINITY
                };
                if log_alpha >= 0.0 || rng.uniform_f64().ln() < log_alpha {
                    states.swap(i, i + 1);
                    swap_acc[i] += 1;
                }
                i += 2;
            }
            let cold = &states[m - 1];
            draws.push(self.position(cold));
            charts.push(cold.chart);
        }
        let within_move = within_moves as f64 / within_steps.max(1) as f64;
        Ok(BridgeRun {
            draws,
            charts,
            swap_accept: swap_acc
                .iter()
                .zip(&swap_try)
                .map(|(a, t)| if *t > 0 { *a as f64 / *t as f64 } else { 0.0 })
                .collect(),
            jump_accept: if jump_try > 0 {
                jump_acc as f64 / jump_try as f64
            } else {
                0.0
            },
            imh_accept: 0.0,
            within_move,
            cold_within_move: if cold_steps > 0 {
                cold_moves as f64 / cold_steps as f64
            } else {
                within_move
            },
            states,
        })
    }
}

/// Mean and total covariance (within and between basins) for normalized weights.
pub(super) fn basin_moments(
    reference: &MultipathReference,
    weights: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let d = reference.basins[0].q.mean.len();
    let mut mean = vec![0.0; d];
    for (b, w) in reference.basins.iter().zip(weights) {
        for (m, v) in mean.iter_mut().zip(&b.q.mean) {
            *m += w * v;
        }
    }
    let mut cov = vec![0.0; d * d];
    for (b, w) in reference.basins.iter().zip(weights) {
        let c = b.q.cov();
        for i in 0..d {
            for j in 0..d {
                let di = b.q.mean[i] - mean[i];
                let dj = b.q.mean[j] - mean[j];
                cov[i * d + j] += w * (c[i * d + j] + di * dj);
            }
        }
    }
    (mean, cov)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::cascade::harmonic_window::WindowOrigin;
    use crate::target::FnTarget;

    #[test]
    fn cached_deo_is_bit_identical_to_uncached_and_saves_evals() {
        let evals_cached = AtomicUsize::new(0);
        let evals_uncached = AtomicUsize::new(0);
        let t_lp_c = |x: &[f64]| {
            evals_cached.fetch_add(1, Ordering::Relaxed);
            let a = -0.5 * ((x[0] + 3.0).powi(2) + x[1] * x[1]);
            let b = -0.5 * ((x[0] - 3.0).powi(2) + x[1] * x[1]);
            log_sum_exp(&[a, b])
        };
        let t_g_c = |x: &[f64], g: &mut [f64]| {
            evals_cached.fetch_add(1, Ordering::Relaxed);
            let a = -0.5 * ((x[0] + 3.0).powi(2) + x[1] * x[1]);
            let b = -0.5 * ((x[0] - 3.0).powi(2) + x[1] * x[1]);
            let m = log_sum_exp(&[a, b]);
            let (pa, pb) = ((a - m).exp(), (b - m).exp());
            g[0] = -pa * (x[0] + 3.0) - pb * (x[0] - 3.0);
            g[1] = -x[1];
            m
        };
        let t_lp_u = |x: &[f64]| {
            evals_uncached.fetch_add(1, Ordering::Relaxed);
            let a = -0.5 * ((x[0] + 3.0).powi(2) + x[1] * x[1]);
            let b = -0.5 * ((x[0] - 3.0).powi(2) + x[1] * x[1]);
            log_sum_exp(&[a, b])
        };
        let t_g_u = |x: &[f64], g: &mut [f64]| {
            evals_uncached.fetch_add(1, Ordering::Relaxed);
            let a = -0.5 * ((x[0] + 3.0).powi(2) + x[1] * x[1]);
            let b = -0.5 * ((x[0] - 3.0).powi(2) + x[1] * x[1]);
            let m = log_sum_exp(&[a, b]);
            let (pa, pb) = ((a - m).exp(), (b - m).exp());
            g[0] = -pa * (x[0] + 3.0) - pb * (x[0] - 3.0);
            g[1] = -x[1];
            m
        };
        let tc = FnTarget::new(2, t_lp_c, t_g_c);
        let tu = FnTarget::new(2, t_lp_u, t_g_u);
        let charts = vec![
            BridgeChart::diagonal(vec![0.0, 0.0], &[4.0, 2.0], None).unwrap(),
            BridgeChart::diagonal(vec![-3.0, 0.0], &[1.0, 1.0], None).unwrap(),
            BridgeChart::diagonal(vec![3.0, 0.0], &[1.0, 1.0], None).unwrap(),
        ];
        let bc = MultiChartResidualBridge::new(&tc, charts.clone(), &[0.2, 0.4, 0.4]).unwrap();
        let bu = MultiChartResidualBridge::new(&tu, charts, &[0.2, 0.4, 0.4]).unwrap();
        let cfg = BridgeRunConfig {
            betas: vec![0.0, 0.25, 0.5, 0.75, 1.0],
            row: RowMhmcConfig {
                window_len: 4,
                step_size: 0.45,
                step_jitter: 0.3,
                eta: 0.5,
                origin: WindowOrigin::Uniform,
            },
            n_within: 2,
            n_jumps: 2,
        };
        let init: Vec<BridgeState> = cfg
            .betas
            .iter()
            .map(|_| BridgeState {
                chart: 1,
                z: vec![0.1, -0.2],
            })
            .collect();
        let rc = bc
            .run_deo_until(&init, &cfg, 40, 0, 12345, || false)
            .unwrap();
        let ru = bu
            .run_deo_until_uncached(&init, &cfg, 40, 0, 12345)
            .unwrap();
        assert_eq!(rc, ru, "cached DEO must be bit-identical to uncached DEO");
        let ec = evals_cached.load(Ordering::Relaxed);
        let eu = evals_uncached.load(Ordering::Relaxed);
        assert!(
            ec < eu,
            "cached DEO must use fewer evals than uncached ({ec} vs {eu})"
        );
    }

    #[test]
    fn from_scout_basins_reuses_chol_and_fits_conservative_student_t_imh() {
        let nu_true = 3.0_f64;
        let d = 4_usize;
        let t = FnTarget::new(
            d,
            move |x: &[f64]| {
                let c1 = [-4.0, 0.0, 0.0, 0.0];
                let c2 = [4.0, 0.0, 0.0, 0.0];
                let lt = |c: &[f64]| {
                    let r2: f64 = x.iter().zip(c).map(|(a, b)| (a - b).powi(2)).sum();
                    -0.5 * (nu_true + d as f64) * (r2 / nu_true).ln_1p()
                };
                log_sum_exp(&[lt(&c1), lt(&c2)])
            },
            move |x: &[f64], g: &mut [f64]| {
                let c1 = [-4.0, 0.0, 0.0, 0.0];
                let c2 = [4.0, 0.0, 0.0, 0.0];
                let lt = |c: &[f64]| {
                    let r2: f64 = x.iter().zip(c).map(|(a, b)| (a - b).powi(2)).sum();
                    -0.5 * (nu_true + d as f64) * (r2 / nu_true).ln_1p()
                };
                let (l1, l2) = (lt(&c1), lt(&c2));
                let m = log_sum_exp(&[l1, l2]);
                let (p1, p2) = ((l1 - m).exp(), (l2 - m).exp());
                let r2_1: f64 = x.iter().zip(&c1).map(|(a, b)| (a - b).powi(2)).sum();
                let r2_2: f64 = x.iter().zip(&c2).map(|(a, b)| (a - b).powi(2)).sum();
                for j in 0..d {
                    g[j] = -p1 * (nu_true + d as f64) * (x[j] - c1[j]) / (nu_true + r2_1)
                        - p2 * (nu_true + d as f64) * (x[j] - c2[j]) / (nu_true + r2_2);
                }
                m
            },
        );
        let mut eye = vec![0.0; d * d];
        for i in 0..d {
            eye[i * d + i] = 1.0;
        }
        let basins = vec![
            DiscoveredBasin {
                mode: vec![-4.0, 0.0, 0.0, 0.0],
                diag_scale: vec![1.0; d],
                mode_lp: 0.0,
                elbo: 0.0,
                weight: 0.5,
                hit_count: 5,
                converged: true,
                local_chol: Some(eye.clone()),
            },
            DiscoveredBasin {
                mode: vec![4.0, 0.0, 0.0, 0.0],
                diag_scale: vec![1.0; d],
                mode_lp: 0.0,
                elbo: 0.0,
                weight: 0.5,
                hit_count: 5,
                converged: true,
                local_chol: Some(eye),
            },
        ];
        let bridge =
            MultiChartResidualBridge::from_scout_basins(&t, &basins, &BridgeBuildConfig::default())
                .expect("build from scout basins");
        assert_eq!(bridge.charts().len(), 3);
        assert!(
            bridge.heavy_tail_detected(),
            "must detect heavy-tailed Student-t"
        );
        let imh = bridge
            .imh_proposal()
            .expect("must activate StudentTMixture IMH");
        assert!(
            bridge
                .chart_nu()
                .iter()
                .all(|nu| nu.is_some_and(|v| v <= 5.0)),
            "expected conservative nu <= 5, got {:?}",
            bridge.chart_nu()
        );
        assert_eq!(imh.components().len(), 3);
        // Verify exact detailed balance by running DEO from a cold start at mode 1.
        let cfg = BridgeRunConfig {
            betas: vec![0.0, 0.5, 1.0],
            row: RowMhmcConfig {
                window_len: 4,
                step_size: 0.4,
                step_jitter: 0.3,
                eta: 0.5,
                origin: WindowOrigin::Uniform,
            },
            n_within: 1,
            n_jumps: 1,
        };
        let init: Vec<BridgeState> = cfg
            .betas
            .iter()
            .map(|_| BridgeState {
                chart: 1,
                z: vec![0.0; d],
            })
            .collect();
        let run = bridge.run_deo(&init, &cfg, 400, 77).expect("deo with imh");
        let right = run.draws[50..].iter().filter(|x| x[0] > 0.0).count() as f64
            / (run.draws.len() - 50) as f64;
        assert!(
            (right - 0.5).abs() < 0.12,
            "heavy-tailed bimodal IMH bridge should balance modes ~0.5, got {right}"
        );
    }

    #[test]
    fn from_basins_and_scout_basins_respect_chart_scale_provenance() {
        use crate::tce::pathfinder::{PathfinderConfig, PathfinderResult};
        use crate::tce::proposal::GaussianProposal;

        let d = 4_usize;
        let nu = 3.0_f64;
        // Exact Student-t_3(0, Sigma) with non-unit diagonal Sigma = diag(4, 1, 9, 0.25)
        // so L_Sigma = diag(2, 1, 3, 0.5).
        let sigma_scales = [2.0_f64, 1.0, 3.0, 0.5];
        let target = FnTarget::new(
            d,
            move |x: &[f64]| {
                let r2: f64 = x
                    .iter()
                    .zip(&sigma_scales)
                    .map(|(xi, si)| (xi / si).powi(2))
                    .sum();
                -0.5 * (nu + d as f64) * (r2 / nu).ln_1p()
            },
            move |x: &[f64], g: &mut [f64]| {
                let r2: f64 = x
                    .iter()
                    .zip(&sigma_scales)
                    .map(|(xi, si)| (xi / si).powi(2))
                    .sum();
                for j in 0..d {
                    let s2 = sigma_scales[j] * sigma_scales[j];
                    g[j] = -(nu + d as f64) * x[j] / (s2 * (nu + r2));
                }
                -0.5 * (nu + d as f64) * (r2 / nu).ln_1p()
            },
        );

        let laplace_factor = (nu / (nu + d as f64)).sqrt();
        let mut l_laplace = vec![0.0; d * d];
        let mut l_sigma = vec![0.0; d * d];
        let mut l_elbo_distinct = vec![0.0; d * d];
        for i in 0..d {
            l_laplace[i * d + i] = sigma_scales[i] * laplace_factor;
            l_sigma[i * d + i] = sigma_scales[i];
            // Intentionally distinct Pathfinder ELBO q (1.7x Student scale).
            l_elbo_distinct[i * d + i] = sigma_scales[i] * 1.7;
        }

        // 1. `from_basins` with `b.laplace = Some(...)` and intentionally distinct `b.q`:
        //    must use `b.laplace` with `ChartScale::LaplacePrecision` (NOT double-scale `b.q`).
        let basin_with_laplace = PathfinderResult {
            q: GaussianProposal::from_chol(vec![0.0; d], l_elbo_distinct.clone()),
            elbo: 0.0,
            mode: vec![0.0; d],
            iterations: 5,
            n_evals: 20,
            laplace: Some(GaussianProposal::from_chol(vec![0.0; d], l_laplace.clone())),
            saddle_escapes: 0,
        };
        let ref_lap = MultipathReference::from_basins(
            vec![basin_with_laplace],
            PathfinderConfig::new(1000, 0, 0.05),
            0.05,
        )
        .unwrap();
        let bridge_lap =
            MultiChartResidualBridge::from_basins(&target, &ref_lap, &BridgeBuildConfig::default())
                .expect("from_basins with laplace");
        let imh_lap = bridge_lap
            .imh_proposal()
            .expect("must activate IMH on heavy-tailed Student-t");
        let mode_comp = &imh_lap.components()[1];
        // Verify the mode component scale is derived from `b.laplace` (NOT `b.q`):
        let expected_scale_0 = l_laplace[0] * ((mode_comp.nu + d as f64) / mode_comp.nu).sqrt();
        assert!(
            (mode_comp.chol[0] - expected_scale_0).abs() < 1e-10,
            "expected Laplace-rescaled chol[0]={expected_scale_0}, got {}",
            mode_comp.chol[0]
        );
        // When `nu` matches, `log pi(x) - log q_mode(x)` is constant to < 1e-8 across mode & tails!
        let exact_comp = StudentTComponent::from_scale(
            vec![0.0; d],
            l_laplace.clone(),
            nu,
            ChartScale::LaplacePrecision,
        )
        .unwrap();
        let base_diff = target.log_density(&vec![0.0; d]) - exact_comp.log_density(&vec![0.0; d]);
        for r in [0.5_f64, 2.0, 8.0, 25.0] {
            let x = vec![r * sigma_scales[0], -0.5 * r * sigma_scales[1], 0.0, 0.0];
            let diff = target.log_density(&x) - exact_comp.log_density(&x);
            assert!(
                (diff - base_diff).abs() < 1e-8,
                "log pi - log q must be constant across mode & tails (r={r}): diff={diff}, base={base_diff}"
            );
        }

        // 2. `from_basins` with `b.laplace = None`: must use `b.q` with `ChartScale::StudentScale`
        //    (NEVER double-scale `b.q`!).
        let basin_no_laplace = PathfinderResult {
            q: GaussianProposal::from_chol(vec![0.0; d], l_sigma.clone()),
            elbo: 0.0,
            mode: vec![0.0; d],
            iterations: 5,
            n_evals: 20,
            laplace: None,
            saddle_escapes: 0,
        };
        let ref_nolap = MultipathReference::from_basins(
            vec![basin_no_laplace],
            PathfinderConfig::new(1000, 0, 0.05),
            0.05,
        )
        .unwrap();
        let bridge_nolap = MultiChartResidualBridge::from_basins(
            &target,
            &ref_nolap,
            &BridgeBuildConfig::default(),
        )
        .expect("from_basins without laplace");
        let imh_nolap = bridge_nolap.imh_proposal().expect("must activate IMH");
        let mode_comp_nolap = &imh_nolap.components()[1];
        assert!(
            (mode_comp_nolap.chol[0] - sigma_scales[0]).abs() < 1e-10,
            "must NOT double-scale b.q when laplace is None: got {}, expected {}",
            mode_comp_nolap.chol[0],
            sigma_scales[0]
        );

        // 3. `from_scout_basins` with `local_chol = Some(l_laplace)` vs `None`:
        let scout_with_chol = vec![DiscoveredBasin {
            mode: vec![0.0; d],
            diag_scale: vec![9.9; d], // intentionally distinct from local_chol
            mode_lp: 0.0,
            elbo: 0.0,
            weight: 1.0,
            hit_count: 4,
            converged: true,
            local_chol: Some(l_laplace.clone()),
        }];
        let bridge_scout = MultiChartResidualBridge::from_scout_basins(
            &target,
            &scout_with_chol,
            &BridgeBuildConfig::default(),
        )
        .expect("from_scout_basins with local_chol");
        let mc_scout = &bridge_scout.imh_proposal().expect("IMH").components()[1];
        let expected_scout_0 = l_laplace[0] * ((mc_scout.nu + d as f64) / mc_scout.nu).sqrt();
        assert!(
            (mc_scout.chol[0] - expected_scout_0).abs() < 1e-10,
            "from_scout_basins with local_chol must rescale with LaplacePrecision"
        );
    }

    #[test]
    fn zero_alloc_tls_scratch_exact_above_stack_cap() {
        let d = 140_usize;
        let mut l = vec![0.0_f64; d * d];
        for i in 0..d {
            l[i * d + i] = 1.0 + 0.005 * i as f64;
            if i > 0 {
                l[i * d + i - 1] = 0.02;
            }
        }
        let center1: Vec<f64> = (0..d).map(|i| 0.01 * i as f64).collect();
        let center2: Vec<f64> = (0..d).map(|i| -0.01 * i as f64).collect();
        let radial = Some(RadialF2::new(10.0, 0.25));
        let chart = BridgeChart::new(center1.clone(), l.clone(), radial).unwrap();
        let z: Vec<f64> = (0..d)
            .map(|i| if i % 2 == 0 { 1.2 } else { -0.9 })
            .collect();
        let x = chart.forward(&z);
        let z_rt = chart.inverse(&x);
        for (a, b) in z_rt.iter().zip(&z) {
            assert!((a - b).abs() < 1e-11, "chart roundtrip {a} vs {b}");
        }
        let lq = chart.log_q(&x);
        let (lq_g, grad) = chart.log_q_grad(&x);
        assert!((lq - lq_g).abs() < 1e-13, "log_q {lq} vs {lq_g}");
        let h = 1e-6;
        for j in [0, 1, 70, 139] {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[j] += h;
            xm[j] -= h;
            let num = (chart.log_q(&xp) - chart.log_q(&xm)) / (2.0 * h);
            assert!(
                (grad[j] - num).abs() < 1e-5 * (1.0 + num.abs()),
                "chart grad[{j}]: {} vs {num}",
                grad[j]
            );
        }

        let c1 = StudentTComponent::new(center1, l.clone(), 4.0).unwrap();
        let c2 = StudentTComponent::new(center2, l, 6.0).unwrap();
        let mix = StudentTMixture::new(vec![c1, c2], &[0.4, 0.6]).unwrap();
        let mut rng = sampling::stream(42, PhaseDomain::Pilot, 0, StreamTag::Proposal, 0);
        let (xs, lps) = mix.sample_with_log_density(&mut rng);
        let lp_check = mix.log_density(&xs);
        assert!(
            (lps - lp_check).abs() < 1e-11,
            "sample_with_log_density {lps} vs {lp_check}"
        );
        let (lp_g, mix_grad) = mix.log_density_grad(&xs);
        assert!((lp_g - lp_check).abs() < 1e-13);
        for j in [0, 64, 139] {
            let mut xp = xs.clone();
            let mut xm = xs.clone();
            xp[j] += h;
            xm[j] -= h;
            let num = (mix.log_density(&xp) - mix.log_density(&xm)) / (2.0 * h);
            assert!(
                (mix_grad[j] - num).abs() < 1e-5 * (1.0 + num.abs()),
                "mix grad[{j}]: {} vs {num}",
                mix_grad[j]
            );
        }
    }

    #[test]
    fn cached_deo_is_bit_identical_on_overlapping_and_extreme_separation() {
        let d = 8usize;
        for &sep in &[0.5_f64, 8.0, 50.0] {
            let target = FnTarget::new(
                d,
                move |x: &[f64]| {
                    let tail_sq: f64 = x[1..].iter().map(|v| v * v).sum();
                    let a = -0.5 * ((x[0] + sep).powi(2) + tail_sq);
                    let b = -0.5 * ((x[0] - sep).powi(2) + tail_sq);
                    log_sum_exp(&[a, b])
                },
                move |x: &[f64], g: &mut [f64]| {
                    let tail_sq: f64 = x[1..].iter().map(|v| v * v).sum();
                    let a = -0.5 * ((x[0] + sep).powi(2) + tail_sq);
                    let b = -0.5 * ((x[0] - sep).powi(2) + tail_sq);
                    let m = log_sum_exp(&[a, b]);
                    let (pa, pb) = ((a - m).exp(), (b - m).exp());
                    g[0] = -pa * (x[0] + sep) - pb * (x[0] - sep);
                    for j in 1..d {
                        g[j] = -x[j];
                    }
                    m
                },
            );
            let mut c_left = vec![0.0; d];
            let mut c_right = vec![0.0; d];
            c_left[0] = -sep;
            c_right[0] = sep;
            let mut dense_l = vec![0.0; d * d];
            for i in 0..d {
                dense_l[i * d + i] = sep.max(2.0);
                if i > 0 {
                    dense_l[i * d + i - 1] = 0.1;
                }
            }
            let charts = vec![
                BridgeChart::new(vec![0.0; d], dense_l, Some(RadialF2::new(3.0, 0.35))).unwrap(),
                BridgeChart::diagonal(c_left, &vec![1.0; d], None).unwrap(),
                BridgeChart::diagonal(c_right, &vec![1.0; d], None).unwrap(),
            ];
            let bridge = MultiChartResidualBridge::new(&target, charts, &[0.2, 0.4, 0.4]).unwrap();
            let cfg = BridgeRunConfig {
                betas: vec![0.0, 0.3, 0.65, 1.0],
                row: RowMhmcConfig {
                    window_len: 5,
                    step_size: 0.4,
                    step_jitter: 0.25,
                    eta: 0.5,
                    origin: WindowOrigin::Uniform,
                },
                n_within: 2,
                n_jumps: 2,
            };
            let init: Vec<BridgeState> = cfg
                .betas
                .iter()
                .map(|_| BridgeState {
                    chart: 1,
                    z: vec![0.1; d],
                })
                .collect();
            let rc = bridge
                .run_deo_until(&init, &cfg, 25, 0, 9001, || false)
                .unwrap();
            let ru = bridge
                .run_deo_until_uncached(&init, &cfg, 25, 0, 9001)
                .unwrap();
            assert_eq!(
                rc, ru,
                "cached DEO must be bit-identical to uncached at sep={sep}"
            );
        }
    }

    #[test]
    fn student_t_mixture_sample_into_matches_allocating_bit_exactly() {
        let d = 5;
        let mut diag_chol = vec![0.0_f64; d * d];
        for (i, &s) in [1.2, 0.7, 1.5, 0.9, 1.1].iter().enumerate() {
            diag_chol[i * d + i] = s;
        }
        let c1 = StudentTComponent::new(vec![0.5, -0.3, 1.1, 0.0, -0.8], diag_chol, 5.0)
            .expect("diag component");
        let mut chol = vec![0.0_f64; d * d];
        for i in 0..d {
            chol[i * d + i] = 0.8 + 0.1 * (i as f64);
            if i > 0 {
                chol[i * d + i - 1] = 0.15;
            }
        }
        let c2 = StudentTComponent::new(vec![-0.4, 0.9, -0.2, 0.6, 0.3], chol, 7.0)
            .expect("dense component");

        // Single-component and multi-component mixtures.
        let single = StudentTMixture::new(vec![c1.clone()], &[1.0]).expect("single mix");
        let multi = StudentTMixture::new(vec![c1, c2], &[0.35, 0.65]).expect("multi mix");

        for mix in [&single, &multi] {
            let mut rng_a = Substream::new(42, PhaseDomain::Production, 0, 0);
            let mut rng_b = Substream::new(42, PhaseDomain::Production, 0, 0);
            let mut buf = vec![0.0_f64; d];
            for _ in 0..32 {
                let (want_x, want_lq) = mix.sample_with_log_density(&mut rng_a);
                let got_lq = mix.sample_with_log_density_into(&mut rng_b, &mut buf);
                assert_eq!(got_lq.to_bits(), want_lq.to_bits());
                for (g, w) in buf.iter().zip(&want_x) {
                    assert_eq!(g.to_bits(), w.to_bits());
                }
            }
        }
    }
}
