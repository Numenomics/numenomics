//! **M2** — mode-centered `O(dk)` split-harmonic flow and the antithetic random-origin
//! windowed orbit sampler (`ROW-MHMC`), matching `pudding/lean/src/Cascade/Kernels/SplitHarmonicWindow.lean`.
//!
//! * [`FrozenDplrHarmonic`] freezes a diagonal-plus-low-rank quadratic model
//!   `U_0(z) = 1/2 (z - c)^T A (z - c)`, `A = a I + V diag(lambda) V^T`, and integrates its
//!   harmonic part exactly in `O(dk)` (`harmonicStepVec`). The palindromic Strang step
//!   `kick(h/2) o harmonic(h) o kick(h/2)` on the residual `R = U - U_0`
//!   (`splitHarmonicStepVec_reversible`) is exact on any Gaussian whose precision is `A`, for
//!   every step size `h`.
//! * [`AntitheticWindowKernel`] is the window selection matrix
//!   `P_{ij} = w_j (1 - eta u_i . u_j)` (`antitheticKernel`): stochastic, `w`-reversible and
//!   nonnegative whenever `||u_j|| <= 1`, `sum_j w_j u_j = 0`, `eta in [0, 1)`.
//! * [`RowMhmcSampler`] draws the window origin uniformly (`randomOriginWindow2_detailed_balance`);
//!   [`WindowOrigin::FixedZero`] reproduces the invalid fixed-origin rule
//!   (`fixedOriginWindow2_violates_detailed_balance`) and exists only to test that it is caught.

use std::cell::RefCell;

use numenomics_core::rng::{PhaseDomain, Substream};

use crate::error::VNextError;
use crate::sampling::{self, StreamTag};
use crate::target::Target;

/// Reusable scratch buffers for zero-allocation [`FrozenDplrHarmonic`] steps.
#[derive(Clone, Debug, Default)]
pub(crate) struct HarmonicScratch {
    dz: Vec<f64>,
    ad: Vec<f64>,
    alpha: Vec<f64>,
    pi: Vec<f64>,
}

impl HarmonicScratch {
    fn ensure(&mut self, d: usize, k: usize) {
        if self.dz.len() != d {
            self.dz.resize(d, 0.0);
        }
        if self.ad.len() != d {
            self.ad.resize(d, 0.0);
        }
        if self.alpha.len() != k {
            self.alpha.resize(k, 0.0);
        }
        if self.pi.len() != k {
            self.pi.resize(k, 0.0);
        }
    }
}

/// Reusable workspace for zero-allocation [`RowMhmcSampler`] transitions.
#[derive(Clone, Debug, Default)]
pub(crate) struct RowWorkspace {
    p0: Vec<f64>,
    q_cur: Vec<f64>,
    p_cur: Vec<f64>,
    g_cur: Vec<f64>,
    qs: Vec<f64>,
    grads: Vec<f64>,
    lps: Vec<f64>,
    energies: Vec<f64>,
    w: Vec<f64>,
    bar: Vec<f64>,
    u: Vec<f64>,
    row: Vec<f64>,
    harmonic: HarmonicScratch,
}

impl RowWorkspace {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    fn ensure(&mut self, d: usize, l: usize, k: usize) {
        let ld = l * d;
        if self.p0.len() != d {
            self.p0.resize(d, 0.0);
            self.q_cur.resize(d, 0.0);
            self.p_cur.resize(d, 0.0);
            self.g_cur.resize(d, 0.0);
            self.bar.resize(d, 0.0);
        }
        if self.qs.len() != ld {
            self.qs.resize(ld, 0.0);
            self.grads.resize(ld, 0.0);
            self.u.resize(ld, 0.0);
        }
        if self.lps.len() != l {
            self.lps.resize(l, f64::NEG_INFINITY);
            self.energies.resize(l, f64::INFINITY);
            self.w.resize(l, 0.0);
            self.row.resize(l, 0.0);
        }
        self.harmonic.ensure(d, k);
    }
}

thread_local! {
    static TLS_HARMONIC_SCRATCH: RefCell<HarmonicScratch> = RefCell::new(HarmonicScratch::default());
    static TLS_ROW_WORKSPACE: RefCell<RowWorkspace> = RefCell::new(RowWorkspace::default());
}

/// Orthonormality tolerance for the low-rank frame `V`.
const ORTHO_TOL: f64 = 1e-8;

/// Frozen diagonal-plus-low-rank harmonic model around `center`.
#[derive(Clone, Debug, PartialEq)]
pub struct FrozenDplrHarmonic {
    center: Vec<f64>,
    a: f64,
    v_cols: Vec<Vec<f64>>,
    lambda: Vec<f64>,
    /// `omega_m = sqrt(a + lambda_m)`.
    omega: Vec<f64>,
    /// `omega_0 = sqrt(a)`.
    omega0: f64,
}

impl FrozenDplrHarmonic {
    /// Build the model `A = a I + V diag(lambda) V^T` around `center`.
    ///
    /// # Errors
    /// [`VNextError::InvalidInput`] unless `a > 0`, `a + lambda_m > 0`, every column of `V`
    /// has length `d`, and the columns are orthonormal (to `1e-8`).
    pub fn new(
        center: Vec<f64>,
        a: f64,
        v_cols: Vec<Vec<f64>>,
        lambda: Vec<f64>,
    ) -> Result<Self, VNextError> {
        let d = center.len();
        if !(a > 0.0) || !a.is_finite() {
            return Err(VNextError::InvalidInput(format!(
                "harmonic floor a = {a} must be > 0"
            )));
        }
        if v_cols.len() != lambda.len() || v_cols.iter().any(|v| v.len() != d) {
            return Err(VNextError::InvalidInput("harmonic low-rank shapes".into()));
        }
        if lambda.iter().any(|l| !(a + l > 0.0) || !l.is_finite())
            || center.iter().any(|c| !c.is_finite())
        {
            return Err(VNextError::InvalidInput(
                "harmonic model needs finite center and a + lambda_m > 0".into(),
            ));
        }
        for (k, vk) in v_cols.iter().enumerate() {
            for (l, vl) in v_cols.iter().enumerate().skip(k) {
                let dot: f64 = vk.iter().zip(vl).map(|(x, y)| x * y).sum();
                let want = if k == l { 1.0 } else { 0.0 };
                if !((dot - want).abs() <= ORTHO_TOL) {
                    return Err(VNextError::InvalidInput(format!(
                        "harmonic frame columns {k}, {l} not orthonormal ({dot})"
                    )));
                }
            }
        }
        let omega = lambda.iter().map(|l| (a + l).sqrt()).collect();
        Ok(Self {
            center,
            a,
            v_cols,
            lambda,
            omega,
            omega0: a.sqrt(),
        })
    }

    /// Isotropic model `A = a I` (`k = 0`).
    ///
    /// # Errors
    /// As [`Self::new`].
    pub fn isotropic(center: Vec<f64>, a: f64) -> Result<Self, VNextError> {
        Self::new(center, a, Vec::new(), Vec::new())
    }

    /// Dimension `d`.
    pub fn dim(&self) -> usize {
        self.center.len()
    }

    /// Model center `c`.
    pub fn center(&self) -> &[f64] {
        &self.center
    }

    /// `A x` in `O(dk)`, written into `out` with zero heap allocations.
    fn apply_a_into(&self, x: &[f64], out: &mut [f64]) {
        for (o, &v) in out.iter_mut().zip(x) {
            *o = self.a * v;
        }
        for (v, l) in self.v_cols.iter().zip(&self.lambda) {
            let c = l * v.iter().zip(x).map(|(a, b)| a * b).sum::<f64>();
            for (o, vi) in out.iter_mut().zip(v) {
                *o += c * vi;
            }
        }
    }

    /// `A x` in `O(dk)`.
    pub fn apply_a(&self, x: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; x.len()];
        self.apply_a_into(x, &mut out);
        out
    }

    /// Low-rank frame width `k`.
    fn rank(&self) -> usize {
        self.v_cols.len()
    }

    /// `U_0(z) = 1/2 (z - c)^T A (z - c)`.
    pub fn quadratic_potential(&self, z: &[f64]) -> f64 {
        let dz: Vec<f64> = z.iter().zip(&self.center).map(|(a, b)| a - b).collect();
        0.5 * dz
            .iter()
            .zip(self.apply_a(&dz))
            .map(|(a, b)| a * b)
            .sum::<f64>()
    }

    /// Harmonic Hamiltonian `H_0(z, p) = 1/2 ||p||^2 + U_0(z)`.
    pub fn harmonic_energy(&self, z: &[f64], p: &[f64]) -> f64 {
        0.5 * p.iter().map(|v| v * v).sum::<f64>() + self.quadratic_potential(z)
    }

    /// Residual potential gradient `grad R(z) = grad U(z) - A (z - c)` from `grad U`.
    pub fn residual_grad(&self, z: &[f64], grad_u: &[f64]) -> Vec<f64> {
        let dz: Vec<f64> = z.iter().zip(&self.center).map(|(a, b)| a - b).collect();
        grad_u
            .iter()
            .zip(self.apply_a(&dz))
            .map(|(g, ad)| g - ad)
            .collect()
    }

    /// Zero-allocation exact harmonic flow of `H_0` for time `h` using caller-supplied scratch.
    fn harmonic_flow_with_scratch(
        &self,
        z: &mut [f64],
        p: &mut [f64],
        h: f64,
        scratch: &mut HarmonicScratch,
    ) {
        let d = z.len();
        let k = self.v_cols.len();
        scratch.ensure(d, k);
        let dz = &mut scratch.dz[..d];
        for ((d, &zi), &ci) in dz.iter_mut().zip(z.iter()).zip(&self.center) {
            *d = zi - ci;
        }
        // Coordinates in V; remove them to leave the V^perp parts.
        for (m, v) in self.v_cols.iter().enumerate() {
            let al: f64 = v.iter().zip(dz.iter()).map(|(a, b)| a * b).sum();
            let pm: f64 = v.iter().zip(p.iter()).map(|(a, b)| a * b).sum();
            for i in 0..d {
                dz[i] -= al * v[i];
                p[i] -= pm * v[i];
            }
            scratch.alpha[m] = al;
            scratch.pi[m] = pm;
        }
        let (s0, c0) = (self.omega0 * h).sin_cos();
        for i in 0..d {
            let (q, m) = (dz[i], p[i]);
            dz[i] = c0 * q + s0 / self.omega0 * m;
            p[i] = -self.omega0 * s0 * q + c0 * m;
        }
        for (m, (v, &w)) in self.v_cols.iter().zip(&self.omega).enumerate() {
            let al = scratch.alpha[m];
            let pm = scratch.pi[m];
            let (s, c) = (w * h).sin_cos();
            let al2 = c * al + s / w * pm;
            let pm2 = -w * s * al + c * pm;
            for i in 0..d {
                dz[i] += al2 * v[i];
                p[i] += pm2 * v[i];
            }
        }
        for i in 0..d {
            z[i] = self.center[i] + dz[i];
        }
    }

    /// Exact harmonic flow of `H_0` for time `h`, in place, `O(dk)`: rotates
    /// `(z - c, p)` with frequency `omega_m = sqrt(a + lambda_m)` along each `v_m` and
    /// `omega_0 = sqrt(a)` on `V^perp`.
    pub fn harmonic_flow(&self, z: &mut [f64], p: &mut [f64], h: f64) {
        TLS_HARMONIC_SCRATCH.with(|cell| {
            if let Ok(mut scratch) = cell.try_borrow_mut() {
                self.harmonic_flow_with_scratch(z, p, h, &mut scratch);
            } else {
                let mut scratch = HarmonicScratch::default();
                self.harmonic_flow_with_scratch(z, p, h, &mut scratch);
            }
        });
    }

    /// Zero-allocation momentum kick by the residual force:
    /// `p += t (grad log pi(z) + A (z - c))` (that is, `p -= t grad R(z)` with `U = -log pi`).
    fn residual_kick_with_scratch(
        &self,
        z: &[f64],
        grad_lp: &[f64],
        p: &mut [f64],
        t: f64,
        scratch: &mut HarmonicScratch,
    ) {
        let d = z.len();
        scratch.ensure(d, self.v_cols.len());
        let dz = &mut scratch.dz[..d];
        let ad = &mut scratch.ad[..d];
        for ((d, &zi), &ci) in dz.iter_mut().zip(z).zip(&self.center) {
            *d = zi - ci;
        }
        self.apply_a_into(dz, ad);
        for ((pi, &g), &adi) in p.iter_mut().zip(grad_lp).zip(ad.iter()) {
            *pi += t * (g + adi);
        }
    }

    /// Zero-allocation palindromic Strang step using caller-supplied gradient closure and scratch.
    fn split_harmonic_step_with_eval(
        &self,
        eval_grad: &mut impl FnMut(&[f64], &mut [f64]) -> f64,
        z: &mut [f64],
        p: &mut [f64],
        grad: &mut [f64],
        h: f64,
        scratch: &mut HarmonicScratch,
    ) -> f64 {
        self.residual_kick_with_scratch(z, grad, p, 0.5 * h, scratch);
        self.harmonic_flow_with_scratch(z, p, h, scratch);
        let lp = eval_grad(z, grad);
        if !lp.is_finite() || grad.iter().any(|g| !g.is_finite()) {
            return f64::NEG_INFINITY;
        }
        self.residual_kick_with_scratch(z, grad, p, 0.5 * h, scratch);
        lp
    }

    /// One palindromic Strang step `kick(h/2) o harmonic_flow(h) o kick(h/2)` on
    /// `H(z, p) = -log pi(z) + 1/2 ||p||^2`, in place. `grad` must hold `grad log pi(z)` on
    /// entry and holds it at the new `z` on exit; returns the new `log pi(z)` (`-inf` when the
    /// target rejects the state).
    pub fn split_harmonic_step(
        &self,
        target: &dyn Target,
        z: &mut [f64],
        p: &mut [f64],
        grad: &mut [f64],
        h: f64,
    ) -> f64 {
        let mut eval = |q: &[f64], g: &mut [f64]| target.log_density_grad(q, g);
        TLS_HARMONIC_SCRATCH.with(|cell| {
            if let Ok(mut scratch) = cell.try_borrow_mut() {
                self.split_harmonic_step_with_eval(&mut eval, z, p, grad, h, &mut scratch)
            } else {
                let mut scratch = HarmonicScratch::default();
                self.split_harmonic_step_with_eval(&mut eval, z, p, grad, h, &mut scratch)
            }
        })
    }
}

/// Reversible integrator used inside one [`RowMhmcSampler`] window.
#[derive(Clone, Debug, PartialEq)]
pub enum RowIntegrator {
    /// Velocity-Verlet leapfrog with identity mass.
    Leapfrog,
    /// Mode-centered split-harmonic Strang step.
    SplitHarmonic(FrozenDplrHarmonic),
}

impl RowIntegrator {
    fn harmonic_rank(&self) -> usize {
        match self {
            Self::Leapfrog => 0,
            Self::SplitHarmonic(m) => m.rank(),
        }
    }

    /// Zero-allocation step of size `h` using caller-supplied gradient evaluator and scratch.
    fn step_with_eval(
        &self,
        eval_grad: &mut impl FnMut(&[f64], &mut [f64]) -> f64,
        q: &mut [f64],
        p: &mut [f64],
        grad: &mut [f64],
        h: f64,
        scratch: &mut HarmonicScratch,
    ) -> f64 {
        match self {
            Self::Leapfrog => {
                for (pi, g) in p.iter_mut().zip(grad.iter()) {
                    *pi += 0.5 * h * g;
                }
                for (qi, pi) in q.iter_mut().zip(p.iter()) {
                    *qi += h * pi;
                }
                let lp = eval_grad(q, grad);
                if !lp.is_finite() || grad.iter().any(|g| !g.is_finite()) {
                    return f64::NEG_INFINITY;
                }
                for (pi, g) in p.iter_mut().zip(grad.iter()) {
                    *pi += 0.5 * h * g;
                }
                lp
            }
            Self::SplitHarmonic(model) => {
                model.split_harmonic_step_with_eval(eval_grad, q, p, grad, h, scratch)
            }
        }
    }

    /// One step of size `h`, in place; returns the new `log pi(q)` (`-inf` on rejection).
    pub fn step(
        &self,
        target: &dyn Target,
        q: &mut [f64],
        p: &mut [f64],
        grad: &mut [f64],
        h: f64,
    ) -> f64 {
        let mut eval = |x: &[f64], g: &mut [f64]| target.log_density_grad(x, g);
        match self {
            Self::Leapfrog => {
                let mut unused = HarmonicScratch::default();
                self.step_with_eval(&mut eval, q, p, grad, h, &mut unused)
            }
            Self::SplitHarmonic(model) => model.split_harmonic_step(target, q, p, grad, h),
        }
    }
}

/// Antithetic window selection `P_{ij} = w_j (1 - eta u_i . u_j)` (`antitheticKernel`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AntitheticWindowKernel {
    /// Antithetic strength `eta in [0, 1)` (`0` is plain Boltzmann selection).
    pub eta: f64,
}

impl AntitheticWindowKernel {
    /// Kernel with strength `eta`.
    ///
    /// # Errors
    /// [`VNextError::InvalidInput`] unless `0 <= eta < 1`.
    pub fn new(eta: f64) -> Result<Self, VNextError> {
        if !(0.0..1.0).contains(&eta) {
            return Err(VNextError::InvalidInput(format!(
                "eta = {eta} must lie in [0, 1)"
            )));
        }
        Ok(Self { eta })
    }

    /// Normalized Boltzmann weights `w_j ∝ exp(-H_j)` (zero for non-finite energies).
    pub fn boltzmann_weights(energies: &[f64]) -> Vec<f64> {
        let lw: Vec<f64> = energies.iter().map(|h| -h).collect();
        crate::num::normalize_log_weights(&lw)
    }

    /// Orbit-reversal-invariant bounded features
    /// `u_j = (q_j - bar_q) / max_l ||q_l - bar_q||` with `bar_q = sum_l w_l q_l`
    /// (all zero when the spread is `<= 1e-15`; zero for zero-weight states).
    ///
    /// They depend on positions only, so a momentum flip leaves them unchanged; by construction
    /// `||u_j|| <= 1` and `sum_j w_j u_j = 0`.
    pub fn features(positions: &[Vec<f64>], weights: &[f64]) -> Vec<Vec<f64>> {
        let d = positions.first().map_or(0, Vec::len);
        let mut bar = vec![0.0; d];
        for (q, &w) in positions.iter().zip(weights) {
            if w > 0.0 {
                for (b, x) in bar.iter_mut().zip(q) {
                    *b += w * x;
                }
            }
        }
        let mut u: Vec<Vec<f64>> = positions
            .iter()
            .zip(weights)
            .map(|(q, &w)| {
                if w > 0.0 {
                    q.iter().zip(&bar).map(|(a, b)| a - b).collect()
                } else {
                    vec![0.0; d]
                }
            })
            .collect();
        let max_norm = u
            .iter()
            .map(|v| v.iter().map(|x| x * x).sum::<f64>().sqrt())
            .fold(0.0_f64, f64::max);
        if max_norm <= 1e-15 {
            for v in &mut u {
                v.fill(0.0);
            }
        } else {
            for v in &mut u {
                for x in v.iter_mut() {
                    *x /= max_norm;
                }
            }
        }
        u
    }

    /// Row `i` of the selection matrix: `P_{ij} = w_j (1 - eta u_i . u_j)` (nonnegative).
    pub fn row(&self, weights: &[f64], features: &[Vec<f64>], i: usize) -> Vec<f64> {
        let ui = &features[i];
        weights
            .iter()
            .zip(features)
            .map(|(&w, uj)| {
                let dot: f64 = ui.iter().zip(uj).map(|(a, b)| a * b).sum();
                (w * (1.0 - self.eta * dot)).max(0.0)
            })
            .collect()
    }
}

/// How the window origin is chosen.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WindowOrigin {
    /// `i0 ~ Unif{0, ..., L - 1}` — exact Boltzmann detailed balance.
    #[default]
    Uniform,
    /// `i0 = 0` always. **Invalid** (violates detailed balance); kept only so tests can show
    /// the stationarity check detects it.
    FixedZero,
}

/// `ROW-MHMC` configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct RowMhmcConfig {
    /// Window length `L >= 2` (states per transition, current one included).
    pub window_len: usize,
    /// Base step size `h > 0`.
    pub step_size: f64,
    /// Uniform step jitter: `h ~ step_size * (1 + jitter * U(-1, 1))`, `jitter in [0, 1)`.
    pub step_jitter: f64,
    /// Antithetic strength `eta in [0, 1)`.
    pub eta: f64,
    /// Window-origin rule.
    pub origin: WindowOrigin,
}

impl Default for RowMhmcConfig {
    fn default() -> Self {
        Self {
            window_len: 8,
            step_size: 0.25,
            step_jitter: 0.0,
            eta: 0.5,
            origin: WindowOrigin::Uniform,
        }
    }
}

/// Chain state: position with its cached log density and gradient.
#[derive(Clone, Debug, PartialEq)]
pub struct RowState {
    /// Position.
    pub q: Vec<f64>,
    /// `log pi(q)`.
    pub lp: f64,
    /// `grad log pi(q)`.
    pub grad: Vec<f64>,
}

impl RowState {
    /// Evaluate `target` at `q`; `None` outside the support.
    pub fn new(target: &dyn Target, q: Vec<f64>) -> Option<Self> {
        let mut grad = vec![0.0; q.len()];
        let lp = target.log_density_grad(&q, &mut grad);
        (lp.is_finite() && grad.iter().all(|g| g.is_finite())).then_some(Self { q, lp, grad })
    }
}

/// Maximum dimension for the random-origin antithetic radial-scaling window in [`RowMhmcSampler`].
pub const ROW_RADIAL_MAX_DIM: usize = 32;
/// Fixed state-independent probability of a radial-scaling window transition on non-Gaussian
/// `SplitHarmonic` targets (`window_len >= 3`, `1 <= d <= ROW_RADIAL_MAX_DIM`).
const ROW_RADIAL_PROB: f64 = 0.12;
/// Number of geometric rungs in each random-origin radial-scaling window.
const ROW_RADIAL_K: usize = 11;

/// Summary of one [`RowMhmcSampler::transition`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RowTransition {
    /// Window origin `i0` (index of the incoming state).
    pub origin: usize,
    /// Selected window index `j`.
    pub selected: usize,
    /// Step size used.
    pub step_size: f64,
    /// Gradient evaluations spent.
    pub n_grad: usize,
    /// `true` iff this transition was a full-step HMC orbit (excluding radial-scaling and
    /// fine-scale `0.2 * h` sub-step transitions so warmup step-size tuning stays uncontaminated).
    pub is_full_hmc: bool,
}

/// Antithetic random-origin windowed-orbit HMC (`ROW-MHMC`).
pub struct RowMhmcSampler<'t> {
    target: &'t dyn Target,
    config: RowMhmcConfig,
    integrator: RowIntegrator,
    kernel: AntitheticWindowKernel,
}

impl core::fmt::Debug for RowMhmcSampler<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RowMhmcSampler")
            .field("dim", &self.target.dim())
            .field("config", &self.config)
            .field("integrator", &self.integrator)
            .finish()
    }
}

impl<'t> RowMhmcSampler<'t> {
    /// Sampler for `target`.
    ///
    /// # Errors
    /// [`VNextError::InvalidInput`] unless `L >= 2`, `h > 0`, `jitter in [0, 1)`,
    /// `eta in [0, 1)`, and a split-harmonic model (if any) has the target's dimension.
    pub fn new(
        target: &'t dyn Target,
        config: RowMhmcConfig,
        integrator: RowIntegrator,
    ) -> Result<Self, VNextError> {
        if config.window_len < 2 {
            return Err(VNextError::InvalidInput(
                "ROW-MHMC window length must be >= 2".into(),
            ));
        }
        if !(config.step_size > 0.0) || !config.step_size.is_finite() {
            return Err(VNextError::InvalidInput(
                "ROW-MHMC step size must be > 0".into(),
            ));
        }
        if !(0.0..1.0).contains(&config.step_jitter) {
            return Err(VNextError::InvalidInput(
                "ROW-MHMC jitter must lie in [0, 1)".into(),
            ));
        }
        if let RowIntegrator::SplitHarmonic(m) = &integrator
            && m.dim() != target.dim()
        {
            return Err(VNextError::InvalidInput("harmonic model dimension".into()));
        }
        let kernel = AntitheticWindowKernel::new(config.eta)?;
        Ok(Self {
            target,
            config,
            integrator,
            kernel,
        })
    }

    /// Configuration.
    pub const fn config(&self) -> &RowMhmcConfig {
        &self.config
    }

    /// Whether the radial-scaling mixture transition is active for `(config, dim, is_split_harmonic)`.
    #[inline]
    pub(crate) const fn radial_window_active(
        config: &RowMhmcConfig,
        dim: usize,
        is_split_harmonic: bool,
    ) -> bool {
        matches!(config.origin, WindowOrigin::Uniform)
            && config.window_len >= 3
            && dim >= 1
            && dim <= ROW_RADIAL_MAX_DIM
            && is_split_harmonic
    }

    /// Expected target gradient evaluations per transition (used for capped-budget thinning and
    /// warmup-length planning in `cascade::plan`).
    #[inline]
    pub(crate) fn expected_evals_per_transition(
        config: &RowMhmcConfig,
        dim: usize,
        is_split_harmonic: bool,
    ) -> f64 {
        let hmc_cost = config.window_len.saturating_sub(1) as f64;
        if Self::radial_window_active(config, dim, is_split_harmonic) {
            (1.0 - ROW_RADIAL_PROB) * hmc_cost + ROW_RADIAL_PROB * ((ROW_RADIAL_K - 1) as f64)
        } else {
            hmc_cost
        }
    }

    /// One `ROW-MHMC` transition, in place, using a caller-owned workspace and custom gradient
    /// evaluator (zero heap allocations per transition; bit-identical to [`Self::transition`]).
    ///
    /// When `origin == WindowOrigin::Uniform`, `window_len >= 3`, `1 <= d <= ROW_RADIAL_MAX_DIM`,
    /// and `integrator` is [`RowIntegrator::SplitHarmonic`] (non-Gaussian / general targets;
    /// `window_len == 2` exact-Gaussian quarter-rotation and `MultiChartResidualBridge`
    /// [`RowIntegrator::Leapfrog`] are untouched), mixes in a fixed state-independent
    /// [`ROW_RADIAL_PROB`] (`12%`) strictly `pi`-reversible random-origin antithetic radial-scaling
    /// window (`K = 11` geometric rungs, exact dilation Jacobian `exp(d u)`), preserving exact
    /// detailed balance while eliminating radial entropic trapping on narrow-central-mode +
    /// broad-background scale mixtures.
    pub(crate) fn transition_with_eval(
        &self,
        state: &mut RowState,
        rng: &mut Substream,
        ws: &mut RowWorkspace,
        eval_grad: &mut impl FnMut(&[f64], &mut [f64]) -> f64,
    ) -> RowTransition {
        let d = state.q.len();
        let l = self.config.window_len;
        let radial_active = Self::radial_window_active(
            &self.config,
            d,
            matches!(self.integrator, RowIntegrator::SplitHarmonic(_)),
        );
        let buf_len = if radial_active {
            l.max(ROW_RADIAL_K)
        } else {
            l
        };
        ws.ensure(d, buf_len, self.integrator.harmonic_rank());

        if let (true, RowIntegrator::SplitHarmonic(m)) = (radial_active, &self.integrator) {
            if rng.uniform_f64() < ROW_RADIAL_PROB {
                const K: usize = ROW_RADIAL_K;
                const RADIAL_ETA: f64 = 0.9;
                // Dimension-matched log-scale step `du ~ (1.1 / sqrt(d)) * Unif(0.5, 1.5)` with
                // no hard lower floor so acceptance scales smoothly with `1 / sqrt(d)` up to
                // `d = ROW_RADIAL_MAX_DIM`, depending only on `d` (exact detailed balance).
                let base_du = (1.1 / (d as f64).sqrt()).min(0.8);
                let du = base_du * (0.5 + rng.uniform_f64());
                let i0 = ((rng.uniform_f64() * (K as f64)) as usize).min(K - 1);
                let mut lws = [f64::NEG_INFINITY; K];
                let mut us = [0.0_f64; K];
                ws.lps[..K].fill(f64::NEG_INFINITY);
                ws.qs[i0 * d..(i0 + 1) * d].copy_from_slice(&state.q);
                ws.grads[i0 * d..(i0 + 1) * d].copy_from_slice(&state.grad);
                ws.lps[i0] = state.lp;
                lws[i0] = state.lp;
                let mut n_grad = 0_usize;
                // State-independent 50/50 choice between the frozen harmonic center `m.center()`
                // and the latent coordinate origin `0` (the mode anchor in `LatentGeometry`,
                // immune to noisy sample-mean drift in `fit_dplr` on broad-background mixtures).
                let c_slice = m.center();
                let use_origin = rng.uniform_f64() < 0.5;

                for k in 0..K {
                    if k == i0 {
                        continue;
                    }
                    let u_k = ((k as isize) - (i0 as isize)) as f64 * du;
                    us[k] = u_k;
                    let scale = u_k.exp();
                    if use_origin {
                        for j in 0..d {
                            ws.q_cur[j] = scale * state.q[j];
                        }
                    } else {
                        for j in 0..d {
                            ws.q_cur[j] = c_slice[j] + scale * (state.q[j] - c_slice[j]);
                        }
                    }
                    if !ws.q_cur[..d].iter().all(|v| v.is_finite()) {
                        continue;
                    }
                    let lp_k = eval_grad(&ws.q_cur[..d], &mut ws.g_cur[..d]);
                    n_grad += 1;
                    if lp_k.is_finite() && ws.g_cur[..d].iter().all(|g| g.is_finite()) {
                        let lw = lp_k + (d as f64) * u_k;
                        if lw.is_finite() {
                            ws.qs[k * d..(k + 1) * d].copy_from_slice(&ws.q_cur[..d]);
                            ws.grads[k * d..(k + 1) * d].copy_from_slice(&ws.g_cur[..d]);
                            ws.lps[k] = lp_k;
                            lws[k] = lw;
                        }
                    }
                }

                let max_lw = lws.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mut w = [0.0_f64; K];
                let mut sum_w = 0.0_f64;
                if max_lw.is_finite() {
                    for k in 0..K {
                        if lws[k].is_finite() {
                            let wk = (lws[k] - max_lw).exp();
                            w[k] = wk;
                            sum_w += wk;
                        }
                    }
                }
                if sum_w > 0.0 && sum_w.is_finite() {
                    for wk in &mut w {
                        *wk /= sum_w;
                    }
                    // Orbit-invariant bounded 1D log-radius features `f_k in [-1, 1]` with
                    // `sum_k w_k f_k = 0`: depends only on `u_k - bar_u` (invariant under origin
                    // relabeling `u_k -> u_k + const`!).
                    let bar_u: f64 = w.iter().zip(&us).map(|(&wk, &uk)| wk * uk).sum();
                    let mut feat = [0.0_f64; K];
                    let mut max_abs = 0.0_f64;
                    for k in 0..K {
                        if w[k] > 0.0 {
                            feat[k] = us[k] - bar_u;
                            max_abs = max_abs.max(feat[k].abs());
                        }
                    }
                    if max_abs > 1e-15 {
                        for f in &mut feat {
                            *f /= max_abs;
                        }
                    } else {
                        feat.fill(0.0);
                    }
                    let fi0 = feat[i0];
                    let mut row = [0.0_f64; K];
                    let mut total = 0.0_f64;
                    for k in 0..K {
                        let pk = (w[k] * (1.0 - RADIAL_ETA * fi0 * feat[k])).max(0.0);
                        row[k] = pk;
                        total += pk;
                    }
                    let mut selected = i0;
                    if total > 0.0 && total.is_finite() {
                        let target_mass = rng.uniform_f64() * total;
                        let mut acc = 0.0_f64;
                        for (k, &pk) in row.iter().enumerate() {
                            acc += pk;
                            if pk > 0.0 && acc >= target_mass {
                                selected = k;
                                break;
                            }
                            if pk > 0.0 {
                                selected = k;
                            }
                        }
                    }
                    if selected != i0 {
                        state
                            .q
                            .copy_from_slice(&ws.qs[selected * d..(selected + 1) * d]);
                        state
                            .grad
                            .copy_from_slice(&ws.grads[selected * d..(selected + 1) * d]);
                        state.lp = ws.lps[selected];
                    }
                    return RowTransition {
                        origin: i0,
                        selected,
                        step_size: du,
                        n_grad,
                        is_full_hmc: false,
                    };
                }
                return RowTransition {
                    origin: i0,
                    selected: i0,
                    step_size: du,
                    n_grad,
                    is_full_hmc: false,
                };
            }
        }

        let fine_hmc = radial_active && self.config.step_jitter > 0.0 && rng.uniform_f64() < 0.25;
        let base_h = if fine_hmc {
            0.2 * self.config.step_size
        } else {
            self.config.step_size
        };
        let h = base_h * (1.0 + self.config.step_jitter * (2.0 * rng.uniform_f64() - 1.0));
        rng.fill_normal_f64(&mut ws.p0[..d]);
        let i0 = match self.config.origin {
            WindowOrigin::Uniform => ((rng.uniform_f64() * l as f64) as usize).min(l - 1),
            WindowOrigin::FixedZero => 0,
        };

        ws.lps[..l].fill(f64::NEG_INFINITY);
        ws.energies[..l].fill(f64::INFINITY);
        let kinetic = |p: &[f64]| 0.5 * p.iter().map(|v| v * v).sum::<f64>();
        ws.qs[i0 * d..(i0 + 1) * d].copy_from_slice(&state.q);
        ws.grads[i0 * d..(i0 + 1) * d].copy_from_slice(&state.grad);
        ws.lps[i0] = state.lp;
        ws.energies[i0] = -state.lp + kinetic(&ws.p0[..d]);
        let mut n_grad = 0;

        // Forward from (q0, p0): indices i0 + 1 .. L - 1.
        // Backward from (q0, -p0): indices i0 - 1 down to 0 (physical momentum = -p).
        for (sign, count) in [(1.0_f64, l - 1 - i0), (-1.0_f64, i0)] {
            ws.q_cur[..d].copy_from_slice(&state.q);
            for (dst, &src) in ws.p_cur[..d].iter_mut().zip(&ws.p0[..d]) {
                *dst = sign * src;
            }
            ws.g_cur[..d].copy_from_slice(&state.grad);
            for k in 1..=count {
                let lp = self.integrator.step_with_eval(
                    eval_grad,
                    &mut ws.q_cur[..d],
                    &mut ws.p_cur[..d],
                    &mut ws.g_cur[..d],
                    h,
                    &mut ws.harmonic,
                );
                n_grad += 1;
                if !lp.is_finite() || ws.q_cur[..d].iter().any(|v| !v.is_finite()) {
                    break;
                }
                let idx = if sign > 0.0 { i0 + k } else { i0 - k };
                ws.qs[idx * d..(idx + 1) * d].copy_from_slice(&ws.q_cur[..d]);
                ws.grads[idx * d..(idx + 1) * d].copy_from_slice(&ws.g_cur[..d]);
                ws.lps[idx] = lp;
                ws.energies[idx] = -lp + kinetic(&ws.p_cur[..d]);
            }
        }

        // Boltzmann weights w_j ∝ exp(-H_j), bit-identical to `normalize_log_weights`.
        let max_lw = ws.energies[..l]
            .iter()
            .map(|&e| -e)
            .fold(f64::NEG_INFINITY, f64::max);
        if !max_lw.is_finite() {
            ws.w[..l].fill(0.0);
        } else {
            let mut sum_w = 0.0;
            for j in 0..l {
                let lw = -ws.energies[j];
                let val = if lw.is_finite() {
                    (lw - max_lw).exp()
                } else {
                    0.0
                };
                ws.w[j] = val;
                sum_w += val;
            }
            if sum_w > 0.0 && sum_w.is_finite() {
                for wi in &mut ws.w[..l] {
                    *wi /= sum_w;
                }
            } else {
                ws.w[..l].fill(0.0);
            }
        }

        // Orbit-reversal-invariant bounded features u_j = (q_j - bar_q) / max_l ||q_l - bar_q||.
        ws.bar[..d].fill(0.0);
        for j in 0..l {
            let wj = ws.w[j];
            if wj > 0.0 {
                let qj = &ws.qs[j * d..(j + 1) * d];
                for (b, &x) in ws.bar[..d].iter_mut().zip(qj) {
                    *b += wj * x;
                }
            }
        }
        let mut max_norm = 0.0_f64;
        for j in 0..l {
            let wj = ws.w[j];
            let uj = &mut ws.u[j * d..(j + 1) * d];
            if wj > 0.0 {
                let qj = &ws.qs[j * d..(j + 1) * d];
                let mut sq = 0.0;
                for ((u_slot, &q_val), &b_val) in uj.iter_mut().zip(qj).zip(&ws.bar[..d]) {
                    let diff = q_val - b_val;
                    *u_slot = diff;
                    sq += diff * diff;
                }
                max_norm = max_norm.max(sq.sqrt());
            } else {
                uj.fill(0.0);
            }
        }
        if max_norm <= 1e-15 {
            ws.u[..l * d].fill(0.0);
        } else {
            for x in &mut ws.u[..l * d] {
                *x /= max_norm;
            }
        }

        // Row `i0` of the antithetic selection matrix: P_{i0, j} = w_j (1 - eta u_{i0} . u_j).
        let ui_start = i0 * d;
        let mut total = 0.0;
        for j in 0..l {
            let uj_start = j * d;
            let mut dot = 0.0;
            for c in 0..d {
                dot += ws.u[ui_start + c] * ws.u[uj_start + c];
            }
            let pj = (ws.w[j] * (1.0 - self.kernel.eta * dot)).max(0.0);
            ws.row[j] = pj;
            total += pj;
        }

        let mut selected = i0;
        if total > 0.0 && total.is_finite() {
            let target_mass = rng.uniform_f64() * total;
            let mut acc = 0.0;
            for (j, &pj) in ws.row[..l].iter().enumerate() {
                acc += pj;
                if pj > 0.0 && acc >= target_mass {
                    selected = j;
                    break;
                }
                if pj > 0.0 {
                    selected = j;
                }
            }
        }
        if selected != i0 {
            state
                .q
                .copy_from_slice(&ws.qs[selected * d..(selected + 1) * d]);
            state
                .grad
                .copy_from_slice(&ws.grads[selected * d..(selected + 1) * d]);
            state.lp = ws.lps[selected];
        }
        RowTransition {
            origin: i0,
            selected,
            step_size: h,
            n_grad,
            is_full_hmc: !fine_hmc,
        }
    }

    /// One `ROW-MHMC` transition, in place.
    pub fn transition(&self, state: &mut RowState, rng: &mut Substream) -> RowTransition {
        let mut eval = |q: &[f64], g: &mut [f64]| self.target.log_density_grad(q, g);
        TLS_ROW_WORKSPACE.with(|cell| {
            if let Ok(mut ws) = cell.try_borrow_mut() {
                self.transition_with_eval(state, rng, &mut ws, &mut eval)
            } else {
                let mut ws = RowWorkspace::new();
                self.transition_with_eval(state, rng, &mut ws, &mut eval)
            }
        })
    }

    /// Run `n_steps` transitions from `init` on the deterministic substream family
    /// `(seed, Production, lane)`; returns the visited positions (after each transition).
    ///
    /// # Errors
    /// [`VNextError::InvalidInput`] when `init` is outside the support.
    pub fn sample(
        &self,
        init: &[f64],
        n_steps: usize,
        seed: u64,
        lane: u64,
    ) -> Result<Vec<Vec<f64>>, VNextError> {
        let mut state = RowState::new(self.target, init.to_vec())
            .ok_or_else(|| VNextError::InvalidInput("ROW-MHMC init outside support".into()))?;
        let mut ws = RowWorkspace::new();
        let mut eval = |q: &[f64], g: &mut [f64]| self.target.log_density_grad(q, g);
        let mut out = Vec::with_capacity(n_steps);
        for t in 0..n_steps {
            let mut rng = sampling::stream(
                seed,
                PhaseDomain::Production,
                lane,
                StreamTag::Kernel,
                t as u64,
            );
            self.transition_with_eval(&mut state, &mut rng, &mut ws, &mut eval);
            out.push(state.q.clone());
        }
        Ok(out)
    }
}
