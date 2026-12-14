//! **M2** — mode-centered `O(dk)` split-harmonic flow and the antithetic random-origin
//! windowed orbit sampler (`ROW-MHMC`), matching `pudding/lean/Cascade/SplitHarmonicWindow.lean`.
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

use numenomics_core::rng::{PhaseDomain, Substream};

use crate::error::VNextError;
use crate::sampling::{self, StreamTag};
use crate::target::Target;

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

    /// `A x` in `O(dk)`.
    pub fn apply_a(&self, x: &[f64]) -> Vec<f64> {
        let mut out: Vec<f64> = x.iter().map(|v| self.a * v).collect();
        for (v, l) in self.v_cols.iter().zip(&self.lambda) {
            let c = l * v.iter().zip(x).map(|(a, b)| a * b).sum::<f64>();
            for (o, vi) in out.iter_mut().zip(v) {
                *o += c * vi;
            }
        }
        out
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

    /// Exact harmonic flow of `H_0` for time `h`, in place, `O(dk)`: rotates
    /// `(z - c, p)` with frequency `omega_m = sqrt(a + lambda_m)` along each `v_m` and
    /// `omega_0 = sqrt(a)` on `V^perp`.
    pub fn harmonic_flow(&self, z: &mut [f64], p: &mut [f64], h: f64) {
        let d = z.len();
        let mut dz: Vec<f64> = z.iter().zip(&self.center).map(|(a, b)| a - b).collect();
        // Coordinates in V; remove them to leave the V^perp parts.
        let mut alpha = Vec::with_capacity(self.v_cols.len());
        let mut pi = Vec::with_capacity(self.v_cols.len());
        for v in &self.v_cols {
            let al: f64 = v.iter().zip(&dz).map(|(a, b)| a * b).sum();
            let pm: f64 = v.iter().zip(p.iter()).map(|(a, b)| a * b).sum();
            for i in 0..d {
                dz[i] -= al * v[i];
                p[i] -= pm * v[i];
            }
            alpha.push(al);
            pi.push(pm);
        }
        let (s0, c0) = (self.omega0 * h).sin_cos();
        for i in 0..d {
            let (q, m) = (dz[i], p[i]);
            dz[i] = c0 * q + s0 / self.omega0 * m;
            p[i] = -self.omega0 * s0 * q + c0 * m;
        }
        for ((v, w), (al, pm)) in self
            .v_cols
            .iter()
            .zip(&self.omega)
            .zip(alpha.iter().zip(&pi))
        {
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

    /// Momentum kick by the residual force: `p += t (grad log pi(z) + A (z - c))`
    /// (that is, `p -= t grad R(z)` with `U = -log pi`).
    fn residual_kick(&self, z: &[f64], grad_lp: &[f64], p: &mut [f64], t: f64) {
        let dz: Vec<f64> = z.iter().zip(&self.center).map(|(a, b)| a - b).collect();
        for ((pi, g), ad) in p.iter_mut().zip(grad_lp).zip(self.apply_a(&dz)) {
            *pi += t * (g + ad);
        }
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
        self.residual_kick(z, grad, p, 0.5 * h);
        self.harmonic_flow(z, p, h);
        let lp = target.log_density_grad(z, grad);
        if !lp.is_finite() || grad.iter().any(|g| !g.is_finite()) {
            return f64::NEG_INFINITY;
        }
        self.residual_kick(z, grad, p, 0.5 * h);
        lp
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
    /// One step of size `h`, in place; returns the new `log pi(q)` (`-inf` on rejection).
    pub fn step(
        &self,
        target: &dyn Target,
        q: &mut [f64],
        p: &mut [f64],
        grad: &mut [f64],
        h: f64,
    ) -> f64 {
        match self {
            Self::Leapfrog => {
                for (pi, g) in p.iter_mut().zip(grad.iter()) {
                    *pi += 0.5 * h * g;
                }
                for (qi, pi) in q.iter_mut().zip(p.iter()) {
                    *qi += h * pi;
                }
                let lp = target.log_density_grad(q, grad);
                if !lp.is_finite() || grad.iter().any(|g| !g.is_finite()) {
                    return f64::NEG_INFINITY;
                }
                for (pi, g) in p.iter_mut().zip(grad.iter()) {
                    *pi += 0.5 * h * g;
                }
                lp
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

    /// One `ROW-MHMC` transition, in place.
    pub fn transition(&self, state: &mut RowState, rng: &mut Substream) -> RowTransition {
        let d = state.q.len();
        let l = self.config.window_len;
        let h = self.config.step_size
            * (1.0 + self.config.step_jitter * (2.0 * rng.uniform_f64() - 1.0));
        let mut p0 = vec![0.0; d];
        rng.fill_normal_f64(&mut p0);
        let i0 = match self.config.origin {
            WindowOrigin::Uniform => ((rng.uniform_f64() * l as f64) as usize).min(l - 1),
            WindowOrigin::FixedZero => 0,
        };

        let mut qs: Vec<Vec<f64>> = vec![Vec::new(); l];
        let mut grads: Vec<Vec<f64>> = vec![Vec::new(); l];
        let mut lps = vec![f64::NEG_INFINITY; l];
        let mut energies = vec![f64::INFINITY; l];
        let kinetic = |p: &[f64]| 0.5 * p.iter().map(|v| v * v).sum::<f64>();
        qs[i0].clone_from(&state.q);
        grads[i0].clone_from(&state.grad);
        lps[i0] = state.lp;
        energies[i0] = -state.lp + kinetic(&p0);
        let mut n_grad = 0;

        // Forward from (q0, p0): indices i0 + 1 .. L - 1.
        // Backward from (q0, -p0): indices i0 - 1 down to 0 (physical momentum = -p).
        for (sign, count) in [(1.0_f64, l - 1 - i0), (-1.0_f64, i0)] {
            let mut q = state.q.clone();
            let mut p: Vec<f64> = p0.iter().map(|v| sign * v).collect();
            let mut g = state.grad.clone();
            for k in 1..=count {
                let lp = self.integrator.step(self.target, &mut q, &mut p, &mut g, h);
                n_grad += 1;
                if !lp.is_finite() || q.iter().any(|v| !v.is_finite()) {
                    break;
                }
                let idx = if sign > 0.0 { i0 + k } else { i0 - k };
                qs[idx].clone_from(&q);
                grads[idx].clone_from(&g);
                lps[idx] = lp;
                energies[idx] = -lp + kinetic(&p);
            }
        }

        let w = AntitheticWindowKernel::boltzmann_weights(&energies);
        let positions: Vec<Vec<f64>> = qs
            .iter()
            .map(|q| {
                if q.is_empty() {
                    vec![0.0; d]
                } else {
                    q.clone()
                }
            })
            .collect();
        let u = AntitheticWindowKernel::features(&positions, &w);
        let row = self.kernel.row(&w, &u, i0);
        let total: f64 = row.iter().sum();
        let mut selected = i0;
        if total > 0.0 && total.is_finite() {
            let target_mass = rng.uniform_f64() * total;
            let mut acc = 0.0;
            for (j, &pj) in row.iter().enumerate() {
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
            state.q.clone_from(&qs[selected]);
            state.grad.clone_from(&grads[selected]);
            state.lp = lps[selected];
        }
        RowTransition {
            origin: i0,
            selected,
            step_size: h,
            n_grad,
        }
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
        let mut out = Vec::with_capacity(n_steps);
        for t in 0..n_steps {
            let mut rng = sampling::stream(
                seed,
                PhaseDomain::Production,
                lane,
                StreamTag::Kernel,
                t as u64,
            );
            self.transition(&mut state, &mut rng);
            out.push(state.q.clone());
        }
        Ok(out)
    }
}
