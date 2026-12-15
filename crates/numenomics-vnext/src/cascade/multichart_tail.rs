//! **M3** — `C^2` radial tail map [`RadialF2`] and the multi-chart latent residual bridge
//! [`MultiChartResidualBridge`], matching `pudding/lean/Cascade/MultiChartTailBridge.lean`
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

use numenomics_core::rng::{PhaseDomain, Substream};

use crate::cascade::harmonic_window::{RowIntegrator, RowMhmcConfig, RowMhmcSampler, RowState};
use crate::error::VNextError;
use crate::linalg;
use crate::num::{HALF_LN_2PI, logsumexp};
use crate::sampling::{self, StreamTag};
use crate::target::Target;
use crate::tce::pathfinder::MultipathReference;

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
        let (g, dg) = if t < SERIES_T {
            let t2 = t * t;
            let t3 = t2 * t;
            (
                t3 / 6.0 + t3 * t / 24.0 + t3 * t2 / 120.0 + t3 * t3 / 720.0,
                t2 / 2.0 + t3 / 6.0 + t3 * t / 24.0 + t3 * t2 / 120.0,
            )
        } else {
            let em1 = t.exp_m1();
            (em1 - t - 0.5 * t * t, em1 - t)
        };
        RadialProfile {
            f: r + g / (b * b),
            df: 1.0 + dg / b,
            d2f: t.exp_m1(),
        }
    }

    /// Forward map `y -> (z, log|det dz/dy|)`.
    pub fn forward(&self, y: &[f64]) -> (Vec<f64>, f64) {
        let r = norm(y);
        if self.is_identity() || r <= self.radius_r {
            return (y.to_vec(), 0.0);
        }
        let p = self.profile(r);
        let scale = p.f / r;
        let d = y.len() as f64;
        (
            y.iter().map(|v| scale * v).collect(),
            p.df.ln() + (d - 1.0) * (p.f.ln() - r.ln()),
        )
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
        let r = norm(y);
        if self.is_identity() || r <= self.radius_r {
            return g.to_vec();
        }
        let p = self.profile(r);
        let a = p.f / r;
        let c = (p.df - a) * dot(y, g) / (r * r);
        y.iter().zip(g).map(|(yi, gi)| a * gi + c * yi).collect()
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
        let rho = norm(z);
        if self.is_identity() || rho <= self.radius_r {
            return z.to_vec();
        }
        let r = self.inverse_radius(rho);
        let s = r / rho;
        z.iter().map(|v| s * v).collect()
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
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[inline]
fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

/// One chart `T(z) = center + L F(z)` with `z ~ N(0, I)`.
#[derive(Clone, Debug, PartialEq)]
pub struct BridgeChart {
    center: Vec<f64>,
    /// Lower Cholesky factor `L` (row-major `d x d`).
    chol: Vec<f64>,
    log_det_l: f64,
    radial: Option<RadialF2>,
}

impl BridgeChart {
    /// Chart with a dense lower-triangular scale `L` (row-major).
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
        if chol.len() != d * d || center.iter().chain(&chol).any(|v| !v.is_finite()) {
            return Err(VNextError::InvalidInput(
                "chart center / scale shape".into(),
            ));
        }
        if (0..d).any(|i| !(chol[i * d + i] > 0.0)) {
            return Err(VNextError::InvalidInput(
                "chart scale diagonal must be > 0".into(),
            ));
        }
        let mut l = chol;
        for i in 0..d {
            for j in i + 1..d {
                l[i * d + j] = 0.0;
            }
        }
        let log_det_l = (0..d).map(|i| l[i * d + i].ln()).sum();
        Ok(Self {
            center,
            chol: l,
            log_det_l,
            radial,
        })
    }

    /// Chart with a diagonal scale.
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
        let mut l = vec![0.0; d * d];
        for i in 0..d {
            l[i * d + i] = scales[i];
        }
        Self::new(center, l, radial)
    }

    /// Dimension.
    pub fn dim(&self) -> usize {
        self.center.len()
    }

    /// Chart center.
    pub fn center(&self) -> &[f64] {
        &self.center
    }

    /// Lower-triangular scale, row-major.
    pub fn chol(&self) -> &[f64] {
        &self.chol
    }

    /// Optional radial tail map.
    pub const fn radial(&self) -> Option<RadialF2> {
        self.radial
    }

    /// `x = T(z)`.
    pub fn forward(&self, z: &[f64]) -> Vec<f64> {
        let d = self.dim();
        let u = match &self.radial {
            Some(rf) => rf.forward(z).0,
            None => z.to_vec(),
        };
        let lu = linalg::mul_lower(&self.chol, d, &u);
        self.center.iter().zip(lu).map(|(c, v)| c + v).collect()
    }

    /// `z = T^{-1}(x)`.
    pub fn inverse(&self, x: &[f64]) -> Vec<f64> {
        let d = self.dim();
        let mut u: Vec<f64> = x.iter().zip(&self.center).map(|(a, b)| a - b).collect();
        linalg::solve_lower(&self.chol, d, &mut u);
        match &self.radial {
            Some(rf) => rf.inverse(&u),
            None => u,
        }
    }

    /// `J_T(z)^T g = J_F(z)^T L^T g`.
    pub fn jac_t_vec(&self, z: &[f64], g: &[f64]) -> Vec<f64> {
        let lt = linalg::mul_lower_t(&self.chol, self.dim(), g);
        match &self.radial {
            Some(rf) => rf.jac_t_vec(z, &lt),
            None => lt,
        }
    }

    /// `log q(x)` of the chart density `q = T_# N(0, I)`.
    pub fn log_q(&self, x: &[f64]) -> f64 {
        let z = self.inverse(x);
        let lad = self.radial.map_or(0.0, |rf| rf.log_abs_det(&z));
        -0.5 * dot(&z, &z) - HALF_LN_2PI * self.dim() as f64 - lad - self.log_det_l
    }

    /// `(log q(x), grad_x log q(x))`.
    pub fn log_q_grad(&self, x: &[f64]) -> (f64, Vec<f64>) {
        let d = self.dim();
        let z = self.inverse(x);
        let (lad, mut gz) = match &self.radial {
            Some(rf) => {
                let glad = rf.grad_log_abs_det(&z);
                let gz: Vec<f64> = z.iter().zip(&glad).map(|(zi, gi)| -zi - gi).collect();
                (rf.log_abs_det(&z), rf.inv_jac_t_vec(&z, &gz))
            }
            None => (0.0, z.iter().map(|v| -v).collect()),
        };
        linalg::solve_upper_t(&self.chol, d, &mut gz);
        (
            -0.5 * dot(&z, &z) - HALF_LN_2PI * d as f64 - lad - self.log_det_l,
            gz,
        )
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

/// Multi-chart latent residual bridge over a target (chart `0` is defensive).
pub struct MultiChartResidualBridge<'t> {
    target: &'t dyn Target,
    charts: Vec<BridgeChart>,
    log_w: Vec<f64>,
    defensive_step_scale: f64,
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
    /// Fraction of within-chart transitions that selected a different window state.
    pub within_move: f64,
    /// Within-chart move rate at beta = 1 (pooled rate if no cold steps).
    pub cold_within_move: f64,
    /// Final replica states.
    pub states: Vec<BridgeState>,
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
        let (r, gx) = self.bridge.residual_grad(&x);
        if !r.is_finite() || gx.iter().any(|g| !g.is_finite()) {
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        }
        let gz = chart.jac_t_vec(z, &gx);
        for ((g, v), gr) in grad.iter_mut().zip(z).zip(gz) {
            *g = -v + self.beta * gr;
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
        Ok(Self {
            target,
            defensive_step_scale,
            charts,
            log_w: w.iter().map(|v| v.ln()).collect(),
        })
    }

    /// Defensive weight floor `1 / (2 (B + 1))` for `B` mode charts.
    pub fn defensive_floor(n_modes: usize) -> f64 {
        1.0 / (2.0 * (n_modes + 1) as f64)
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
        linalg::cholesky(&mut cov, d)?;
        let typical = (d as f64).sqrt();
        let mut charts = vec![BridgeChart::new(
            mean,
            cov,
            Some(RadialF2::new(typical, 0.5)),
        )?];
        for (k, b) in reference.basins.iter().enumerate() {
            let plain = BridgeChart::new(b.q.mean.clone(), b.q.chol.clone(), None)?;
            let mut rng =
                sampling::stream(cfg.seed, PhaseDomain::Pilot, k as u64, StreamTag::Fit, 0);
            let lw: Vec<f64> = (0..cfg.psis_draws)
                .map(|_| {
                    let z = sampling::std_normal_vec(&mut rng, d);
                    let x = plain.forward(&z);
                    target.log_density(&x) - plain.log_q(&x)
                })
                .collect();
            let k_hat = numenomics_diag::psis::compute_hz_psis(
                &lw,
                numenomics_diag::psis::TiedWeightsPolicy::Undefined,
            )
            .k_hat
            .unwrap_or(f64::INFINITY);
            let radial =
                (k_hat > 0.35).then(|| RadialF2::new(typical, (k_hat - 0.4).clamp(0.1, 1.0)));
            charts.push(BridgeChart::new(
                b.q.mean.clone(),
                b.q.chol.clone(),
                radial,
            )?);
        }
        let floor = Self::defensive_floor(reference.basins.len());
        let mut weights = vec![floor];
        weights.extend(w_modes.iter().map(|w| (w * (1.0 - floor)).max(1e-300)));
        Self::new(target, charts, &weights)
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
        let terms: Vec<f64> = self
            .charts
            .iter()
            .zip(&self.log_w)
            .map(|(c, lw)| lw + c.log_q(x))
            .collect();
        logsumexp(&terms)
    }

    /// `(log q(x), grad log q(x))`.
    pub fn log_q_grad(&self, x: &[f64]) -> (f64, Vec<f64>) {
        let d = self.dim();
        let parts: Vec<(f64, Vec<f64>)> = self
            .charts
            .iter()
            .zip(&self.log_w)
            .map(|(c, lw)| {
                let (l, g) = c.log_q_grad(x);
                (lw + l, g)
            })
            .collect();
        let terms: Vec<f64> = parts.iter().map(|p| p.0).collect();
        let lq = logsumexp(&terms);
        let mut g = vec![0.0; d];
        if lq.is_finite() {
            for (l, gk) in &parts {
                let r = (l - lq).exp();
                if r > 0.0 {
                    for (o, v) in g.iter_mut().zip(gk) {
                        *o += r * v;
                    }
                }
            }
        }
        (lq, g)
    }

    /// Residual `R(x) = log pi(x) - log q(x)` (`-inf` outside the support).
    pub fn residual(&self, x: &[f64]) -> f64 {
        let lp = self.target.log_density(x);
        if !lp.is_finite() {
            return f64::NEG_INFINITY;
        }
        lp - self.log_q(x)
    }

    /// `(R(x), grad R(x))`.
    pub fn residual_grad(&self, x: &[f64]) -> (f64, Vec<f64>) {
        let mut g = vec![0.0; x.len()];
        let lp = self.target.log_density_grad(x, &mut g);
        if !lp.is_finite() {
            return (f64::NEG_INFINITY, g);
        }
        let (lq, gq) = self.log_q_grad(x);
        for (a, b) in g.iter_mut().zip(gq) {
            *a -= b;
        }
        (lp - lq, g)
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
                .any(|s| s.chart >= self.charts.len() || s.z.len() != self.dim())
        {
            return Err(VNextError::InvalidInput(
                "one valid initial state per temperature".into(),
            ));
        }
        let mut states = init.to_vec();
        let mut swap_acc = vec![0_usize; m - 1];
        let mut swap_try = vec![0_usize; m - 1];
        let (mut jump_acc, mut jump_try) = (0_usize, 0_usize);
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
            let mut round_states = states.clone();
            let mut r_jump_acc = 0_usize;
            let mut r_jump_try = 0_usize;
            let mut r_within_moves = 0_usize;
            let mut r_within_steps = 0_usize;
            let mut r_cold_moves = 0_usize;
            let mut r_cold_steps = 0_usize;
            let mut aborted = false;
            for (i, st) in round_states.iter_mut().enumerate() {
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
                    r_jump_try += 1;
                    r_jump_acc += usize::from(self.chart_jump_fixed_z(st, betas[i], &mut rng));
                }
                if poll_stop() {
                    aborted = true;
                    break;
                }
                let (moved, steps) =
                    self.within_chart_counted(st, betas[i], &cfg.row, cfg.n_within, &mut rng)?;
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
            let mut r_swap_acc = vec![0_usize; m - 1];
            let mut r_swap_try = vec![0_usize; m - 1];
            let mut i = (start_parity + round) % 2;
            while i + 1 < m {
                let (b0, b1) = (betas[i], betas[i + 1]);
                let r0 = self.residual(&self.position(&round_states[i]));
                let r1 = self.residual(&self.position(&round_states[i + 1]));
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
            states = round_states;
            jump_acc += r_jump_acc;
            jump_try += r_jump_try;
            within_moves += r_within_moves;
            within_steps += r_within_steps;
            cold_moves += r_cold_moves;
            cold_steps += r_cold_steps;
            for j in 0..(m - 1) {
                swap_acc[j] += r_swap_acc[j];
                swap_try[j] += r_swap_try[j];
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
