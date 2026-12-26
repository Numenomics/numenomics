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
use numenomics_core::simd;

use crate::error::VNextError;
use crate::sampling::{self, StreamTag};
use crate::target::Target;

/// Orthonormality tolerance for the low-rank frame `V`.
const ORTHO_TOL: f64 = 1e-8;

/// Tight orthonormality threshold enabling the 1-pass `R_0 + sum_m (R_m - R_0)` harmonic flow.
const TIGHT_ORTHO_TOL: f64 = 1e-12;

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
    /// True when `V^T V = I` to `<= TIGHT_ORTHO_TOL`, enabling 1-pass harmonic flow.
    tight_ortho: bool,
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
        let mut tight_ortho = true;
        for (k, vk) in v_cols.iter().enumerate() {
            for (l, vl) in v_cols.iter().enumerate().skip(k) {
                let dot: f64 = simd::dot(vk, vl);
                let want = if k == l { 1.0 } else { 0.0 };
                let err = (dot - want).abs();
                if !(err <= ORTHO_TOL) {
                    return Err(VNextError::InvalidInput(format!(
                        "harmonic frame columns {k}, {l} not orthonormal ({dot})"
                    )));
                }
                if err > TIGHT_ORTHO_TOL {
                    tight_ortho = false;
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
            tight_ortho,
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

    /// Low-rank basis size `k`.
    pub fn rank(&self) -> usize {
        self.v_cols.len()
    }

    /// `A x` in `O(dk)`.
    pub fn apply_a(&self, x: &[f64]) -> Vec<f64> {
        let mut out: Vec<f64> = x.iter().map(|v| self.a * v).collect();
        for (v, &l) in self.v_cols.iter().zip(&self.lambda) {
            let c = l * simd::dot(v, x);
            simd::axpy(&mut out, c, v);
        }
        out
    }

    /// `U_0(z) = 1/2 (z - c)^T A (z - c)`.
    pub fn quadratic_potential(&self, z: &[f64]) -> f64 {
        let dz: Vec<f64> = z.iter().zip(&self.center).map(|(a, b)| a - b).collect();
        0.5 * simd::dot(&dz, &self.apply_a(&dz))
    }

    /// Harmonic Hamiltonian `H_0(z, p) = 1/2 ||p||^2 + U_0(z)`.
    pub fn harmonic_energy(&self, z: &[f64], p: &[f64]) -> f64 {
        0.5 * simd::dot(p, p) + self.quadratic_potential(z)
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

    /// Populate window-invariant trig scalars `(cos(omega h), sin(omega h) / omega,
    /// -omega sin(omega h))` inside `scratch` whenever `h` changes.
    fn ensure_trig_cache(&self, h: f64, scratch: &mut RowScratch) {
        let k = self.v_cols.len();
        if scratch.cached_h.to_bits() == h.to_bits() && scratch.c_modes.len() == k {
            return;
        }
        scratch.cached_h = h;
        let (s0, c0) = (self.omega0 * h).sin_cos();
        scratch.c0 = c0;
        scratch.s0_div_w0 = s0 / self.omega0;
        scratch.neg_w0_s0 = -self.omega0 * s0;
        scratch.c_modes.resize(k, 0.0);
        scratch.s_div_w_modes.resize(k, 0.0);
        scratch.neg_w_s_modes.resize(k, 0.0);
        for (m, &w) in self.omega.iter().enumerate() {
            let (s, c) = (w * h).sin_cos();
            scratch.c_modes[m] = c;
            scratch.s_div_w_modes[m] = s / w;
            scratch.neg_w_s_modes[m] = -w * s;
        }
    }

    /// Exact harmonic flow of `H_0` for time `h`, in place, `O(dk)`: rotates
    /// `(z - c, p)` with frequency `omega_m = sqrt(a + lambda_m)` along each `v_m` and
    /// `omega_0 = sqrt(a)` on `V^perp`.
    pub fn harmonic_flow(&self, z: &mut [f64], p: &mut [f64], h: f64) {
        let mut scratch = RowScratch::new(z.len(), self.v_cols.len(), 1);
        self.harmonic_flow_with_scratch(z, p, h, &mut scratch);
    }

    /// Zero-allocation exact harmonic flow using preallocated `scratch` and hoisted trig.
    fn harmonic_flow_with_scratch(
        &self,
        z: &mut [f64],
        p: &mut [f64],
        h: f64,
        scratch: &mut RowScratch,
    ) {
        let d = z.len();
        let k = self.v_cols.len();
        self.ensure_trig_cache(h, scratch);
        if scratch.dz.len() != d {
            scratch.dz.resize(d, 0.0);
        }
        for i in 0..d {
            scratch.dz[i] = z[i] - self.center[i];
        }
        self.harmonic_flow_from_dz(z, p, scratch, k);
    }

    /// Exact harmonic flow assuming `scratch.dz` already holds `z - self.center` and
    /// `scratch` trig cache is populated for the active step size `h`.
    fn harmonic_flow_from_dz(
        &self,
        z: &mut [f64],
        p: &mut [f64],
        scratch: &mut RowScratch,
        k: usize,
    ) {
        let d = z.len();
        let c0 = scratch.c0;
        let s0_div_w0 = scratch.s0_div_w0;
        let neg_w0_s0 = scratch.neg_w0_s0;

        if k > 0 && self.tight_ortho {
            // Orthonormal basis: `R(dz, p) = R_0(dz, p) + sum_m (R_m - R_0)(<v_m, dz>, <v_m, p>) v_m`.
            // Eliminates all `2k` deflation AXPY passes over `dz` and `p`.
            if scratch.alpha_rot.len() != k {
                scratch.alpha_rot.resize(k, 0.0);
                scratch.pi_rot.resize(k, 0.0);
            }
            for (m, v) in self.v_cols.iter().enumerate() {
                let (al, pm) = simd::dot2(v, &scratch.dz, p);
                let dc = scratch.c_modes[m] - c0;
                scratch.alpha_rot[m] = dc * al + (scratch.s_div_w_modes[m] - s0_div_w0) * pm;
                scratch.pi_rot[m] = (scratch.neg_w_s_modes[m] - neg_w0_s0) * al + dc * pm;
            }
            for i in 0..d {
                let q = scratch.dz[i];
                let m = p[i];
                scratch.dz[i] = c0 * q + s0_div_w0 * m;
                p[i] = neg_w0_s0 * q + c0 * m;
            }
            let mut m = 0;
            while m + 4 <= k {
                simd::axpy4(
                    &mut scratch.dz,
                    scratch.alpha_rot[m],
                    &self.v_cols[m],
                    scratch.alpha_rot[m + 1],
                    &self.v_cols[m + 1],
                    scratch.alpha_rot[m + 2],
                    &self.v_cols[m + 2],
                    scratch.alpha_rot[m + 3],
                    &self.v_cols[m + 3],
                );
                simd::axpy4(
                    p,
                    scratch.pi_rot[m],
                    &self.v_cols[m],
                    scratch.pi_rot[m + 1],
                    &self.v_cols[m + 1],
                    scratch.pi_rot[m + 2],
                    &self.v_cols[m + 2],
                    scratch.pi_rot[m + 3],
                    &self.v_cols[m + 3],
                );
                m += 4;
            }
            while m < k {
                let v = &self.v_cols[m];
                simd::axpy(&mut scratch.dz, scratch.alpha_rot[m], v);
                simd::axpy(p, scratch.pi_rot[m], v);
                m += 1;
            }
            for i in 0..d {
                z[i] = self.center[i] + scratch.dz[i];
            }
            return;
        }

        if k > 0 {
            if scratch.alpha.len() != k {
                scratch.alpha.resize(k, 0.0);
                scratch.pi.resize(k, 0.0);
            }
            for (m, v) in self.v_cols.iter().enumerate() {
                let (al, pm) = simd::dot2(v, &scratch.dz, p);
                simd::axpy(&mut scratch.dz, -al, v);
                simd::axpy(p, -pm, v);
                scratch.alpha[m] = al;
                scratch.pi[m] = pm;
            }
        }
        for i in 0..d {
            let q = scratch.dz[i];
            let m = p[i];
            scratch.dz[i] = c0 * q + s0_div_w0 * m;
            p[i] = neg_w0_s0 * q + c0 * m;
        }
        if k > 0 {
            if scratch.alpha_rot.len() != k {
                scratch.alpha_rot.resize(k, 0.0);
                scratch.pi_rot.resize(k, 0.0);
            }
            for m in 0..k {
                let al = scratch.alpha[m];
                let pm = scratch.pi[m];
                let c = scratch.c_modes[m];
                scratch.alpha_rot[m] = c * al + scratch.s_div_w_modes[m] * pm;
                scratch.pi_rot[m] = scratch.neg_w_s_modes[m] * al + c * pm;
            }
            let mut m = 0;
            while m + 4 <= k {
                simd::axpy4(
                    &mut scratch.dz,
                    scratch.alpha_rot[m],
                    &self.v_cols[m],
                    scratch.alpha_rot[m + 1],
                    &self.v_cols[m + 1],
                    scratch.alpha_rot[m + 2],
                    &self.v_cols[m + 2],
                    scratch.alpha_rot[m + 3],
                    &self.v_cols[m + 3],
                );
                simd::axpy4(
                    p,
                    scratch.pi_rot[m],
                    &self.v_cols[m],
                    scratch.pi_rot[m + 1],
                    &self.v_cols[m + 1],
                    scratch.pi_rot[m + 2],
                    &self.v_cols[m + 2],
                    scratch.pi_rot[m + 3],
                    &self.v_cols[m + 3],
                );
                m += 4;
            }
            while m < k {
                let v = &self.v_cols[m];
                simd::axpy(&mut scratch.dz, scratch.alpha_rot[m], v);
                simd::axpy(p, scratch.pi_rot[m], v);
                m += 1;
            }
        }
        for i in 0..d {
            z[i] = self.center[i] + scratch.dz[i];
        }
    }

    /// Momentum kick by the residual force using `scratch.dz = z - center`:
    /// forms `ad = A dz = a * dz + sum_m lambda_m <v_m, dz> v_m` in `scratch.ad` first so
    /// `grad_lp + ad` cancels exactly on matched Gaussians even at huge `t = h / 2`, then
    /// updates `p[i] += t * (grad_lp[i] + ad[i])`.
    fn residual_kick_from_dz(
        &self,
        grad_lp: &[f64],
        p: &mut [f64],
        t: f64,
        scratch: &mut RowScratch,
    ) {
        let d = p.len();
        if scratch.ad.len() != d {
            scratch.ad.resize(d, 0.0);
        }
        let a = self.a;
        for i in 0..d {
            scratch.ad[i] = a * scratch.dz[i];
        }
        let k = self.v_cols.len();
        if k > 0 {
            if scratch.kick_coeffs.len() != k {
                scratch.kick_coeffs.resize(k, 0.0);
            }
            for (m, (v, &lam)) in self.v_cols.iter().zip(&self.lambda).enumerate() {
                scratch.kick_coeffs[m] = lam * simd::dot(v, &scratch.dz);
            }
            let mut m = 0;
            while m + 4 <= k {
                simd::axpy4(
                    &mut scratch.ad,
                    scratch.kick_coeffs[m],
                    &self.v_cols[m],
                    scratch.kick_coeffs[m + 1],
                    &self.v_cols[m + 1],
                    scratch.kick_coeffs[m + 2],
                    &self.v_cols[m + 2],
                    scratch.kick_coeffs[m + 3],
                    &self.v_cols[m + 3],
                );
                m += 4;
            }
            while m < k {
                simd::axpy(&mut scratch.ad, scratch.kick_coeffs[m], &self.v_cols[m]);
                m += 1;
            }
        }
        for i in 0..d {
            p[i] += t * (grad_lp[i] + scratch.ad[i]);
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
        let mut scratch = RowScratch::new(z.len(), self.v_cols.len(), 1);
        self.split_harmonic_step_with_scratch(target, z, p, grad, h, &mut scratch)
    }

    /// Zero-allocation palindromic Strang step reusing `scratch` and window-hoisted trig.
    fn split_harmonic_step_with_scratch(
        &self,
        target: &dyn Target,
        z: &mut [f64],
        p: &mut [f64],
        grad: &mut [f64],
        h: f64,
        scratch: &mut RowScratch,
    ) -> f64 {
        let d = z.len();
        let k = self.v_cols.len();
        self.ensure_trig_cache(h, scratch);
        if scratch.dz.len() != d {
            scratch.dz.resize(d, 0.0);
        }
        for i in 0..d {
            scratch.dz[i] = z[i] - self.center[i];
        }
        self.residual_kick_from_dz(grad, p, 0.5 * h, scratch);
        self.harmonic_flow_from_dz(z, p, scratch, k);
        let lp = target.log_density_grad(z, grad);
        if !lp.is_finite() || grad.iter().any(|g| !g.is_finite()) {
            return f64::NEG_INFINITY;
        }
        for i in 0..d {
            scratch.dz[i] = z[i] - self.center[i];
        }
        self.residual_kick_from_dz(grad, p, 0.5 * h, scratch);
        lp
    }
}

/// Reusable scratch buffers and window-cached trigonometric factors for [`RowMhmcSampler`].
///
/// Eliminates all per-step and per-transition heap allocations when reused across transitions
/// via [`RowMhmcSampler::transition_with_scratch`] (automatically used by
/// [`RowMhmcSampler::sample`]).
#[derive(Clone, Debug)]
pub struct RowScratch {
    p0: Vec<f64>,
    q_work: Vec<f64>,
    p_work: Vec<f64>,
    g_work: Vec<f64>,
    dz: Vec<f64>,
    ad: Vec<f64>,
    alpha: Vec<f64>,
    pi: Vec<f64>,
    alpha_rot: Vec<f64>,
    pi_rot: Vec<f64>,
    kick_coeffs: Vec<f64>,
    cached_h: f64,
    c0: f64,
    s0_div_w0: f64,
    neg_w0_s0: f64,
    c_modes: Vec<f64>,
    s_div_w_modes: Vec<f64>,
    neg_w_s_modes: Vec<f64>,
    qs: Vec<f64>,
    grads: Vec<f64>,
    lps: Vec<f64>,
    energies: Vec<f64>,
    weights: Vec<f64>,
    bar: Vec<f64>,
    u: Vec<f64>,
    row_probs: Vec<f64>,
}

impl RowScratch {
    /// Preallocate scratch buffers for dimension `d`, harmonic rank `k`, and window length `l`.
    #[must_use]
    pub fn new(d: usize, k: usize, l: usize) -> Self {
        Self {
            p0: vec![0.0; d],
            q_work: vec![0.0; d],
            p_work: vec![0.0; d],
            g_work: vec![0.0; d],
            dz: vec![0.0; d],
            ad: vec![0.0; d],
            alpha: vec![0.0; k],
            pi: vec![0.0; k],
            alpha_rot: vec![0.0; k],
            pi_rot: vec![0.0; k],
            kick_coeffs: vec![0.0; k],
            cached_h: f64::NAN,
            c0: 1.0,
            s0_div_w0: 0.0,
            neg_w0_s0: 0.0,
            c_modes: Vec::with_capacity(k),
            s_div_w_modes: Vec::with_capacity(k),
            neg_w_s_modes: Vec::with_capacity(k),
            qs: vec![0.0; l * d],
            grads: vec![0.0; l * d],
            lps: vec![f64::NEG_INFINITY; l],
            energies: vec![f64::INFINITY; l],
            weights: vec![0.0; l],
            bar: vec![0.0; d],
            u: vec![0.0; l * d],
            row_probs: vec![0.0; l],
        }
    }

    fn ensure_shape(&mut self, d: usize, l: usize) {
        if self.p0.len() != d {
            self.p0.resize(d, 0.0);
            self.q_work.resize(d, 0.0);
            self.p_work.resize(d, 0.0);
            self.g_work.resize(d, 0.0);
            self.dz.resize(d, 0.0);
            self.ad.resize(d, 0.0);
            self.bar.resize(d, 0.0);
        }
        let ld = l * d;
        if self.qs.len() != ld {
            self.qs.resize(ld, 0.0);
            self.grads.resize(ld, 0.0);
            self.u.resize(ld, 0.0);
        }
        if self.lps.len() != l {
            self.lps.resize(l, f64::NEG_INFINITY);
            self.energies.resize(l, f64::INFINITY);
            self.weights.resize(l, 0.0);
            self.row_probs.resize(l, 0.0);
        }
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
                simd::axpy(p, 0.5 * h, grad);
                simd::axpy(q, h, p);
                let lp = target.log_density_grad(q, grad);
                if !lp.is_finite() || grad.iter().any(|g| !g.is_finite()) {
                    return f64::NEG_INFINITY;
                }
                simd::axpy(p, 0.5 * h, grad);
                lp
            }
            Self::SplitHarmonic(model) => model.split_harmonic_step(target, q, p, grad, h),
        }
    }

    fn step_with_scratch(
        &self,
        target: &dyn Target,
        q: &mut [f64],
        p: &mut [f64],
        grad: &mut [f64],
        h: f64,
        scratch: &mut RowScratch,
    ) -> f64 {
        match self {
            Self::Leapfrog => {
                simd::axpy(p, 0.5 * h, grad);
                simd::axpy(q, h, p);
                let lp = target.log_density_grad(q, grad);
                if !lp.is_finite() || grad.iter().any(|g| !g.is_finite()) {
                    return f64::NEG_INFINITY;
                }
                simd::axpy(p, 0.5 * h, grad);
                lp
            }
            Self::SplitHarmonic(model) => {
                model.split_harmonic_step_with_scratch(target, q, p, grad, h, scratch)
            }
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

    /// Allocate a reusable [`RowScratch`] sized for this sampler's dimension, harmonic rank,
    /// and window length.
    #[must_use]
    pub fn new_scratch(&self) -> RowScratch {
        let k = match &self.integrator {
            RowIntegrator::Leapfrog => 0,
            RowIntegrator::SplitHarmonic(m) => m.rank(),
        };
        RowScratch::new(self.target.dim(), k, self.config.window_len)
    }

    /// One `ROW-MHMC` transition, in place.
    pub fn transition(&self, state: &mut RowState, rng: &mut Substream) -> RowTransition {
        let mut scratch = self.new_scratch();
        self.transition_with_scratch(state, rng, &mut scratch)
    }

    /// One `ROW-MHMC` transition, in place, reusing `scratch` (zero per-step allocations
    /// and window-hoisted harmonic trig factors).
    pub fn transition_with_scratch(
        &self,
        state: &mut RowState,
        rng: &mut Substream,
        scratch: &mut RowScratch,
    ) -> RowTransition {
        let d = state.q.len();
        let l = self.config.window_len;
        scratch.ensure_shape(d, l);
        let h = self.config.step_size
            * (1.0 + self.config.step_jitter * (2.0 * rng.uniform_f64() - 1.0));
        rng.fill_normal_f64(&mut scratch.p0[..d]);
        let i0 = match self.config.origin {
            WindowOrigin::Uniform => ((rng.uniform_f64() * l as f64) as usize).min(l - 1),
            WindowOrigin::FixedZero => 0,
        };

        scratch.lps[..l].fill(f64::NEG_INFINITY);
        scratch.energies[..l].fill(f64::INFINITY);
        scratch.qs[i0 * d..(i0 + 1) * d].copy_from_slice(&state.q);
        scratch.grads[i0 * d..(i0 + 1) * d].copy_from_slice(&state.grad);
        scratch.lps[i0] = state.lp;
        scratch.energies[i0] = -state.lp + 0.5 * simd::dot(&scratch.p0[..d], &scratch.p0[..d]);
        let mut n_grad = 0;

        // Forward from (q0, p0): indices i0 + 1 .. L - 1.
        // Backward from (q0, -p0): indices i0 - 1 down to 0 (physical momentum = -p).
        let mut q = core::mem::take(&mut scratch.q_work);
        let mut p = core::mem::take(&mut scratch.p_work);
        let mut g = core::mem::take(&mut scratch.g_work);
        for (sign, count) in [(1.0_f64, l - 1 - i0), (-1.0_f64, i0)] {
            if count == 0 {
                continue;
            }
            q.copy_from_slice(&state.q);
            for i in 0..d {
                p[i] = sign * scratch.p0[i];
            }
            g.copy_from_slice(&state.grad);
            for k in 1..=count {
                let lp = self.integrator.step_with_scratch(
                    self.target,
                    &mut q,
                    &mut p,
                    &mut g,
                    h,
                    scratch,
                );
                n_grad += 1;
                if !lp.is_finite() || q.iter().any(|v| !v.is_finite()) {
                    break;
                }
                let idx = if sign > 0.0 { i0 + k } else { i0 - k };
                scratch.qs[idx * d..(idx + 1) * d].copy_from_slice(&q);
                scratch.grads[idx * d..(idx + 1) * d].copy_from_slice(&g);
                scratch.lps[idx] = lp;
                scratch.energies[idx] = -lp + 0.5 * simd::dot(&p, &p);
            }
        }
        scratch.q_work = q;
        scratch.p_work = p;
        scratch.g_work = g;

        // Normalized Boltzmann weights w_j ∝ exp(-energies[j]) in place.
        let mut max_lw = f64::NEG_INFINITY;
        for &en in &scratch.energies[..l] {
            let lw = -en;
            if lw > max_lw {
                max_lw = lw;
            }
        }
        if max_lw.is_finite() {
            let mut w_total = 0.0_f64;
            for j in 0..l {
                let lw = -scratch.energies[j];
                let wj = if lw.is_finite() {
                    (lw - max_lw).exp()
                } else {
                    0.0
                };
                scratch.weights[j] = wj;
                w_total += wj;
            }
            if w_total > 0.0 && w_total.is_finite() {
                for wj in &mut scratch.weights[..l] {
                    *wj /= w_total;
                }
            } else {
                scratch.weights[..l].fill(0.0);
            }
        } else {
            scratch.weights[..l].fill(0.0);
        }

        // Orbit-reversal-invariant bounded features u_j = (q_j - bar_q) / max_norm.
        scratch.bar[..d].fill(0.0);
        for j in 0..l {
            let wj = scratch.weights[j];
            if wj > 0.0 {
                simd::axpy(&mut scratch.bar[..d], wj, &scratch.qs[j * d..(j + 1) * d]);
            }
        }
        let mut max_norm_sq = 0.0_f64;
        for j in 0..l {
            let uj = &mut scratch.u[j * d..(j + 1) * d];
            if scratch.weights[j] > 0.0 {
                let qj = &scratch.qs[j * d..(j + 1) * d];
                for i in 0..d {
                    uj[i] = qj[i] - scratch.bar[i];
                }
                let nsq = simd::dot(uj, uj);
                if nsq > max_norm_sq {
                    max_norm_sq = nsq;
                }
            } else {
                uj.fill(0.0);
            }
        }
        let max_norm = max_norm_sq.sqrt();
        if max_norm <= 1e-15 {
            scratch.u[..l * d].fill(0.0);
        } else {
            let inv_norm = 1.0 / max_norm;
            for x in &mut scratch.u[..l * d] {
                *x *= inv_norm;
            }
        }

        // Row i0 of selection matrix P_{i0, j} = w_j (1 - eta u_{i0} . u_j).
        let ui0_start = i0 * d;
        let eta = self.kernel.eta;
        let mut total = 0.0_f64;
        for j in 0..l {
            let wj = scratch.weights[j];
            let pj = if wj > 0.0 {
                let dot = simd::dot(
                    &scratch.u[ui0_start..ui0_start + d],
                    &scratch.u[j * d..(j + 1) * d],
                );
                (wj * (1.0 - eta * dot)).max(0.0)
            } else {
                0.0
            };
            scratch.row_probs[j] = pj;
            total += pj;
        }

        let mut selected = i0;
        if total > 0.0 && total.is_finite() {
            let target_mass = rng.uniform_f64() * total;
            let mut acc = 0.0;
            for (j, &pj) in scratch.row_probs[..l].iter().enumerate() {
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
                .copy_from_slice(&scratch.qs[selected * d..(selected + 1) * d]);
            state
                .grad
                .copy_from_slice(&scratch.grads[selected * d..(selected + 1) * d]);
            state.lp = scratch.lps[selected];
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
        let mut scratch = self.new_scratch();
        let mut out = Vec::with_capacity(n_steps);
        for t in 0..n_steps {
            let mut rng = sampling::stream(
                seed,
                PhaseDomain::Production,
                lane,
                StreamTag::Kernel,
                t as u64,
            );
            self.transition_with_scratch(&mut state, &mut rng, &mut scratch);
            out.push(state.q.clone());
        }
        Ok(out)
    }
}
