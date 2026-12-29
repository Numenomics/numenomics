//! Non-stiff initial value problems with forward sensitivities, step for step as Stan's
//! `ode_rk45` / `integrate_ode_rk45` solves them.
//!
//! A numerical solution is a function of the solver, not of the equation alone: at the loose
//! tolerances used in models, two correct solvers differ in the third or fourth digit. The
//! compiled density must agree with the oracle to rounding, so this module reproduces
//! Boost.Odeint's controlled dense-output Dormand-Prince 5(4) stepper: the same tableau, error
//! norm (over states and sensitivities), step controller, first step and interpolation.

use core::cell::RefCell;

use numenomics_core::special::fmax_nan;

use crate::program::{Program, ProgramScratch};

/// Reusable RHS program scratch and pre-split Jacobian index buffers per thread so repeated
/// [`Rk45::solve`] calls perform zero heap allocations while remaining thread-safe and re-entrant.
#[derive(Default)]
struct OdeScratch {
    program: ProgramScratch,
    /// `(dst_row_off, src_row_off, val_at)` for `df/dz` entries (`arg < n_states`).
    state_entries: Vec<(usize, usize, usize)>,
    /// `(dst_flat_idx, val_at)` for `df/dtheta` entries (`arg >= n_states`, when `active[1]`).
    param_entries: Vec<(usize, usize)>,
}

thread_local! {
    static ODE_SCRATCH: RefCell<OdeScratch> = RefCell::new(OdeScratch::default());
}

fn with_ode_scratch<R>(f: impl FnOnce(&mut OdeScratch) -> R) -> R {
    ODE_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            f(&mut guard)
        } else {
            let mut fallback = OdeScratch::default();
            f(&mut fallback)
        }
    })
}

/// Boost's `failed_step_checker`: a step fails after this many rejected trials.
const MAX_REJECTIONS: usize = 500;
/// Stan's initial step size.
const FIRST_STEP: f64 = 0.1;

/// Nonzero entry of the Jacobian of the right-hand side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct JacobianEntry {
    pub(crate) state: usize,
    /// Differentiated argument: states first, then parameters.
    pub(crate) arg: usize,
    /// Value position in the right-hand side program.
    pub(crate) at: u32,
}

/// `dz/dt = f(t, z, theta)`, `z(t0) = z0`, as a map from `(z0, theta)` to `z(ts)`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Rk45 {
    pub(crate) n_states: usize,
    pub(crate) n_params: usize,
    /// Whether the initial state and the parameters depend on model parameters. Stan
    /// integrates sensitivities for exactly those, and they take part in the error control.
    pub(crate) active: [bool; 2],
    pub(crate) t0: f64,
    /// Output times, ascending and after `t0`.
    pub(crate) ts: Vec<f64>,
    pub(crate) rel_tol: f64,
    pub(crate) abs_tol: f64,
    /// Steps allowed between two output times.
    pub(crate) max_steps: usize,
    /// Computes `f` and its Jacobian from the slots `t, z, theta`.
    pub(crate) rhs: Program,
    pub(crate) derivatives: Vec<u32>,
    pub(crate) jacobian: Vec<JacobianEntry>,
}

/// Right-hand side of the coupled system: `n` states, then the sensitivities of each state.
struct Coupled<'a> {
    ode: &'a Rk45,
    scratch: &'a mut OdeScratch,
    ns: usize,
}

impl<'a> Coupled<'a> {
    fn new(ode: &'a Rk45, theta: &[f64], scratch: &'a mut OdeScratch) -> Self {
        let n = ode.n_states;
        let ns = ode.n_sens();
        ode.rhs.prepare(&mut scratch.program);
        scratch.program.vals[1 + n..][..theta.len()].copy_from_slice(theta);
        // Pre-split Jacobian entries into branch-free state and parameter lists once per solve.
        scratch.state_entries.clear();
        scratch.param_entries.clear();
        if ns > 0 {
            let param_col_base = ns.saturating_sub(ode.n_params);
            for e in &ode.jacobian {
                if e.arg < n {
                    scratch
                        .state_entries
                        .push((e.state * ns, e.arg * ns, e.at as usize));
                } else if ode.active[1] {
                    scratch
                        .param_entries
                        .push((e.state * ns + param_col_base + e.arg - n, e.at as usize));
                }
            }
        }
        Self { ode, scratch, ns }
    }

    #[inline]
    fn eval(&mut self, t: f64, x: &[f64], dx: &mut [f64]) {
        let n = self.ode.n_states;
        let ns = self.ns;
        self.scratch.program.vals[0] = t;
        self.scratch.program.vals[1..=n].copy_from_slice(&x[..n]);
        self.ode.rhs.run(&mut self.scratch.program);
        let vals = &self.scratch.program.vals;
        for (d, &p) in dx[..n].iter_mut().zip(&self.ode.derivatives) {
            *d = vals[p as usize];
        }
        if ns == 0 {
            return;
        }
        let (sens, d_sens) = (&x[n..], &mut dx[n..]);
        d_sens.fill(0.0);
        for &(dst_off, src_off, at) in &self.scratch.state_entries {
            let v = vals[at];
            let row = &mut d_sens[dst_off..dst_off + ns];
            let src = &sens[src_off..src_off + ns];
            for (d, &s) in row.iter_mut().zip(src) {
                *d += v * s;
            }
        }
        for &(dst_idx, at) in &self.scratch.param_entries {
            d_sens[dst_idx] += vals[at];
        }
    }

    #[inline]
    fn eval_state_only(&mut self, t: f64, x: &[f64], dx: &mut [f64]) {
        let n = self.ode.n_states;
        self.scratch.program.vals[0] = t;
        self.scratch.program.vals[1..=n].copy_from_slice(&x[..n]);
        self.ode.rhs.run(&mut self.scratch.program);
        let vals = &self.scratch.program.vals;
        for (d, &p) in dx[..n].iter_mut().zip(&self.ode.derivatives) {
            *d = vals[p as usize];
        }
    }
}

/// `out = x + sum_j k[j] * d[j]`.
#[inline]
fn combine<const K: usize>(out: &mut [f64], x: &[f64], k: [f64; K], d: [&[f64]; K]) {
    let m = out.len();
    let (x, d) = (&x[..m], d.map(|d| &d[..m]));
    for i in 0..m {
        let mut v = x[i];
        for j in 0..K {
            v += k[j] * d[j][i];
        }
        out[i] = v;
    }
}

impl Rk45 {
    pub(crate) const fn n_in(&self) -> usize {
        self.n_states + self.n_params
    }

    pub(crate) const fn n_out(&self) -> usize {
        self.n_states * self.ts.len()
    }

    /// Sensitivities per state.
    const fn n_sens(&self) -> usize {
        let states = if self.active[0] { self.n_states } else { 0 };
        states + if self.active[1] { self.n_params } else { 0 }
    }

    const fn coupled_len(&self) -> usize {
        self.n_states * (1 + self.n_sens())
    }

    pub(crate) const fn n_work(&self) -> usize {
        self.n_out() * self.n_sens() + 11 * self.coupled_len()
    }

    /// Work-buffer length required by [`Self::solve_value_only`].
    #[allow(dead_code)]
    pub(crate) const fn n_work_value_only(&self) -> usize {
        11 * self.n_states
    }

    /// Validates solver parameters before stepping (`EXC-01` domain-boundary contract).
    fn validate_params(&self) -> bool {
        if !(self.t0.is_finite()
            && !self.ts.is_empty()
            && self.rel_tol.is_finite()
            && self.rel_tol > 0.0
            && self.abs_tol.is_finite()
            && self.abs_tol > 0.0
            && self.max_steps > 0)
        {
            return false;
        }
        // Stan requires `t0 < ts[0]` and non-decreasing subsequent times `ts[i] >= ts[i - 1]`
        // (repeated output times such as `[1.0, 2.0, 2.0]` are valid).
        let Some(&first) = self.ts.first() else {
            return false;
        };
        if !(first.is_finite() && first > self.t0) {
            return false;
        }
        let mut prev = first;
        for &t in &self.ts[1..] {
            if !(t.is_finite() && t >= prev) {
                return false;
            }
            prev = t;
        }
        true
    }

    /// Write `z(ts)` to `out` and its Jacobian to the front of `work`. Returns `false` where
    /// Stan reports a failed integration.
    pub(crate) fn solve(&self, arg: &[f64], out: &mut [f64], work: &mut [f64]) -> bool {
        if !self.validate_params() || arg.iter().any(|x| !x.is_finite()) {
            return false;
        }
        with_ode_scratch(|scratch| {
            if self.n_sens() == 0 {
                self.solve_value_only_with_scratch(arg, out, work, scratch)
            } else {
                self.solve_with_scratch(arg, out, work, scratch)
            }
        })
    }

    /// Value-only fast path integrating only the `n_states` state equations (decoupled from the
    /// variational sensitivity system; Lean `IrDiscreteAndJetIdentities.coupled_ode_state_eq_decoupled`).
    ///
    /// Writes `z(ts)` to `out`; `work` must have length at least [`Self::n_work_value_only`].
    #[allow(dead_code)]
    pub(crate) fn solve_value_only(&self, arg: &[f64], out: &mut [f64], work: &mut [f64]) -> bool {
        if !self.validate_params() || arg.iter().any(|x| !x.is_finite()) {
            return false;
        }
        with_ode_scratch(|scratch| self.solve_value_only_with_scratch(arg, out, work, scratch))
    }

    fn solve_value_only_with_scratch(
        &self,
        arg: &[f64],
        out: &mut [f64],
        work: &mut [f64],
        scratch: &mut OdeScratch,
    ) -> bool {
        let n = self.n_states;
        let (z0, theta) = arg.split_at(n);
        self.rhs.prepare(&mut scratch.program);
        scratch.program.vals[1 + n..][..theta.len()].copy_from_slice(theta);
        let mut f = Coupled {
            ode: self,
            scratch,
            ns: 0,
        };
        let mut buffers = work[..11 * n].chunks_exact_mut(n);
        let mut next = || buffers.next().expect("eleven buffers");
        let (mut x, mut x_new, tmp) = (next(), next(), next());
        let (mut k1, k2, k3, k4, k5, k6, mut k7) =
            (next(), next(), next(), next(), next(), next(), next());
        let dense = next();
        x.copy_from_slice(z0);

        let last = self.ts[self.ts.len() - 1];
        let reached = |a: f64, b: f64| a - b <= f64::EPSILON;
        let (mut t_old, mut t, mut dt) = (self.t0, self.t0, FIRST_STEP);
        let mut fresh = true;
        let (mut done, mut steps) = (0, 0);
        loop {
            while done < self.ts.len() && reached(self.ts[done], t) {
                let h = t - t_old;
                let b = interpolation((self.ts[done] - t_old) / h).map(|b| h * b);
                combine(dense, x_new, b, [k1, k3, k4, k5, k6, k7]);
                if !dense.iter().all(|v| v.is_finite()) {
                    return false;
                }
                out[done * n..][..n].copy_from_slice(dense);
                (done, steps) = (done + 1, 0);
            }
            if done == self.ts.len() {
                return true;
            }
            if !reached(t + dt, last) {
                (dt, fresh) = (last - t, true);
            }
            if steps == self.max_steps {
                return false;
            }
            steps += 1;
            if fresh {
                f.eval_state_only(t, x, k1);
                if !k1.iter().all(|v| v.is_finite()) {
                    return false;
                }
                fresh = false;
            } else {
                core::mem::swap(&mut k1, &mut k7);
            }
            t_old = t;
            let mut rejected = 0;
            loop {
                let h = dt;
                combine(tmp, x, [h / 5.0], [k1]);
                f.eval_state_only(t + h * (1.0 / 5.0), tmp, k2);
                combine(tmp, x, [h * (3.0 / 40.0), h * (9.0 / 40.0)], [k1, k2]);
                f.eval_state_only(t + h * (3.0 / 10.0), tmp, k3);
                let b = [44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0].map(|b| h * b);
                combine(tmp, x, b, [k1, k2, k3]);
                f.eval_state_only(t + h * (4.0 / 5.0), tmp, k4);
                let b = [
                    19372.0 / 6561.0,
                    -25360.0 / 2187.0,
                    64448.0 / 6561.0,
                    -212.0 / 729.0,
                ];
                combine(tmp, x, b.map(|b| h * b), [k1, k2, k3, k4]);
                f.eval_state_only(t + h * (8.0 / 9.0), tmp, k5);
                let b = [
                    9017.0 / 3168.0,
                    -355.0 / 33.0,
                    46732.0 / 5247.0,
                    49.0 / 176.0,
                    -5103.0 / 18656.0,
                ];
                combine(tmp, x, b.map(|b| h * b), [k1, k2, k3, k4, k5]);
                f.eval_state_only(t + h, tmp, k6);
                combine(x_new, x, FIFTH_ORDER.map(|b| h * b), [k1, k3, k4, k5, k6]);
                f.eval_state_only(t + h, x_new, k7);

                let e = ERROR_WEIGHTS.map(|b| h * b);
                let h_abs = h.abs();
                let mut error = 0.0_f64;
                for i in 0..n {
                    let diff = e[0] * k1[i]
                        + e[1] * k3[i]
                        + e[2] * k4[i]
                        + e[3] * k5[i]
                        + e[4] * k6[i]
                        + e[5] * k7[i];
                    let size = x[i].abs() + h_abs * k1[i].abs();
                    error = fmax_nan(error, diff.abs() / (self.abs_tol + self.rel_tol * size));
                }
                let stage_finite =
                    x_new.iter().all(|v| v.is_finite()) && k7.iter().all(|v| v.is_finite());
                if !error.is_finite() || error > 1.0 || !stage_finite {
                    dt *= if error.is_finite() && error > 1.0 {
                        fmax_nan(0.9 * error.powf(-1.0 / 3.0), 0.2)
                    } else {
                        0.2
                    };
                    rejected += 1;
                    if rejected == MAX_REJECTIONS || !(dt > 0.0 && dt.is_finite()) || !(t + dt > t)
                    {
                        return false;
                    }
                    continue;
                }
                t += h;
                if error < 0.5 {
                    dt *= 0.9 * fmax_nan(error, 5.0_f64.powi(-5)).powf(-1.0 / 5.0);
                }
                break;
            }
            core::mem::swap(&mut x, &mut x_new);
        }
    }

    fn solve_with_scratch(
        &self,
        arg: &[f64],
        out: &mut [f64],
        work: &mut [f64],
        scratch: &mut OdeScratch,
    ) -> bool {
        let (n, ns, m) = (self.n_states, self.n_sens(), self.coupled_len());
        let (z0, theta) = arg.split_at(n);
        let mut f = Coupled::new(self, theta, scratch);
        let (jac, rest) = work.split_at_mut(self.n_out() * ns);
        let mut buffers = rest.chunks_exact_mut(m);
        let mut next = || buffers.next().expect("eleven buffers");
        let (mut x, mut x_new, tmp) = (next(), next(), next());
        // `k[0]` and `k[6]` are the derivatives at the two ends of the current step.
        let (mut k1, k2, k3, k4, k5, k6, mut k7) =
            (next(), next(), next(), next(), next(), next(), next());
        let dense = next();
        x.fill(0.0);
        x[..n].copy_from_slice(z0);
        if self.active[0] {
            for i in 0..n {
                x[n + i * ns + i] = 1.0;
            }
        }

        let last = self.ts[self.ts.len() - 1];
        let reached = |a: f64, b: f64| a - b <= f64::EPSILON;
        let (mut t_old, mut t, mut dt) = (self.t0, self.t0, FIRST_STEP);
        let mut fresh = true;
        let (mut done, mut steps) = (0, 0);
        loop {
            while done < self.ts.len() && reached(self.ts[done], t) {
                let h = t - t_old;
                let b = interpolation((self.ts[done] - t_old) / h).map(|b| h * b);
                // `x_new` holds the state at the start of the step just taken.
                combine(dense, x_new, b, [k1, k3, k4, k5, k6, k7]);
                if !dense.iter().all(|v| v.is_finite()) {
                    return false;
                }
                out[done * n..][..n].copy_from_slice(&dense[..n]);
                jac[done * n * ns..][..n * ns].copy_from_slice(&dense[n..]);
                (done, steps) = (done + 1, 0);
            }
            if done == self.ts.len() {
                return true;
            }
            if !reached(t + dt, last) {
                // Finish exactly on the last output time.
                (dt, fresh) = (last - t, true);
            }
            if steps == self.max_steps {
                return false;
            }
            steps += 1;
            if fresh {
                f.eval(t, x, k1);
                if !k1.iter().all(|v| v.is_finite()) {
                    return false;
                }
                fresh = false;
            } else {
                // First same as last: the derivative at the end starts the next step.
                core::mem::swap(&mut k1, &mut k7);
            }
            t_old = t;
            let mut rejected = 0;
            loop {
                let h = dt;
                combine(tmp, x, [h / 5.0], [k1]);
                f.eval(t + h * (1.0 / 5.0), tmp, k2);
                combine(tmp, x, [h * (3.0 / 40.0), h * (9.0 / 40.0)], [k1, k2]);
                f.eval(t + h * (3.0 / 10.0), tmp, k3);
                let b = [44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0].map(|b| h * b);
                combine(tmp, x, b, [k1, k2, k3]);
                f.eval(t + h * (4.0 / 5.0), tmp, k4);
                let b = [
                    19372.0 / 6561.0,
                    -25360.0 / 2187.0,
                    64448.0 / 6561.0,
                    -212.0 / 729.0,
                ];
                combine(tmp, x, b.map(|b| h * b), [k1, k2, k3, k4]);
                f.eval(t + h * (8.0 / 9.0), tmp, k5);
                let b = [
                    9017.0 / 3168.0,
                    -355.0 / 33.0,
                    46732.0 / 5247.0,
                    49.0 / 176.0,
                    -5103.0 / 18656.0,
                ];
                combine(tmp, x, b.map(|b| h * b), [k1, k2, k3, k4, k5]);
                f.eval(t + h, tmp, k6);
                combine(x_new, x, FIFTH_ORDER.map(|b| h * b), [k1, k3, k4, k5, k6]);
                f.eval(t + h, x_new, k7);

                let e = ERROR_WEIGHTS.map(|b| h * b);
                let h_abs = h.abs();
                let mut error = 0.0_f64;
                for i in 0..m {
                    let diff = e[0] * k1[i]
                        + e[1] * k3[i]
                        + e[2] * k4[i]
                        + e[3] * k5[i]
                        + e[4] * k6[i]
                        + e[5] * k7[i];
                    let size = x[i].abs() + h_abs * k1[i].abs();
                    error = fmax_nan(error, diff.abs() / (self.abs_tol + self.rel_tol * size));
                }
                let stage_finite =
                    x_new.iter().all(|v| v.is_finite()) && k7.iter().all(|v| v.is_finite());
                if !error.is_finite() || error > 1.0 || !stage_finite {
                    dt *= if error.is_finite() && error > 1.0 {
                        fmax_nan(0.9 * error.powf(-1.0 / 3.0), 0.2)
                    } else {
                        0.2
                    };
                    rejected += 1;
                    if rejected == MAX_REJECTIONS || !(dt > 0.0 && dt.is_finite()) || !(t + dt > t)
                    {
                        return false;
                    }
                    continue;
                }
                t += h;
                if error < 0.5 {
                    dt *= 0.9 * fmax_nan(error, 5.0_f64.powi(-5)).powf(-1.0 / 5.0);
                }
                break;
            }
            core::mem::swap(&mut x, &mut x_new);
        }
    }

    /// See [`ArrayMap::vjp`](crate::array_map::ArrayMap::vjp).
    pub(crate) fn vjp(&self, work: &[f64], g_out: &[f64], g_in: &mut [f64]) {
        let ns = self.n_sens();
        let active = &mut g_in[if self.active[0] { 0 } else { self.n_states }..][..ns];
        for (o, &g) in g_out.iter().enumerate() {
            for (a, s) in active.iter_mut().zip(&work[o * ns..][..ns]) {
                *a += g * s;
            }
        }
    }
}

/// Fifth-order weights of stages 1, 3, 4, 5, 6.
const FIFTH_ORDER: [f64; 5] = [
    35.0 / 384.0,
    500.0 / 1113.0,
    125.0 / 192.0,
    -2187.0 / 6784.0,
    11.0 / 84.0,
];

/// Precomputed fifth minus fourth order error weights of stages 1, 3, 4, 5, 6, 7.
const ERROR_WEIGHTS: [f64; 6] = error_weights();

/// Fifth minus fourth order weights of stages 1, 3, 4, 5, 6, 7.
const fn error_weights() -> [f64; 6] {
    let [c1, c3, c4, c5, c6] = FIFTH_ORDER;
    [
        c1 - 5179.0 / 57600.0,
        c3 - 7571.0 / 16695.0,
        c4 - 393.0 / 640.0,
        c5 + 92097.0 / 339_200.0,
        c6 - 187.0 / 2100.0,
        -1.0 / 40.0,
    ]
}

/// Weights of stages 1, 3, 4, 5, 6, 7 for the state at the fraction `theta` of a step.
fn interpolation(theta: f64) -> [f64; 6] {
    let [b1, b3, b4, b5, b6] = FIFTH_ORDER;
    let x1 = 5.0 * (2_558_722_523.0 - 31_403_016.0 * theta) / 11_282_082_432.0;
    let x3 = 100.0 * (882_725_551.0 - 15_701_508.0 * theta) / 32_700_410_799.0;
    let x4 = 25.0 * (443_332_067.0 - 31_403_016.0 * theta) / 1_880_347_072.0;
    let x5 = 32_805.0 * (23_143_187.0 - 3_489_224.0 * theta) / 199_316_789_632.0;
    let x6 = 55.0 * (29_972_135.0 - 7_076_736.0 * theta) / 822_651_844.0;
    let x7 = 10.0 * (7_414_447.0 - 829_305.0 * theta) / 29_380_423.0;
    let (m, sq) = (theta - 1.0, theta * theta);
    let (a, b, c, d) = (sq * (3.0 - 2.0 * theta), sq * m, sq * m * m, theta * m * m);
    [
        a * b1 - c * x1 + d,
        a * b3 + c * x3,
        a * b4 - c * x4,
        a * b5 + c * x5,
        a * b6 - c * x6,
        b + c * x7,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::Expr;
    use crate::program::ProgramBuilder;

    /// Build a Lotka–Volterra `Rk45` system:
    /// `du/dt = alpha * u - beta * u * v`
    /// `dv/dt = -gamma * v + delta * u * v`
    fn lotka_volterra_ode(rel_tol: f64, abs_tol: f64, max_steps: usize, active: [bool; 2]) -> Rk45 {
        let (n, p) = (2usize, 4usize);
        let mut pb = ProgramBuilder::new(1 + n + p, Vec::new());
        let u = Expr::Slot(1);
        let v = Expr::Slot(2);
        let alpha = Expr::Slot(3);
        let beta = Expr::Slot(4);
        let gamma = Expr::Slot(5);
        let delta = Expr::Slot(6);
        let du = alpha * u.clone() - beta * u.clone() * v.clone();
        let dv = -gamma * v.clone() + delta * u * v;

        let args: Vec<u32> = (1..=n + p).map(|s| pb.slot(s)).collect();
        let mut roots = vec![pb.expr(&du).unwrap(), pb.expr(&dv).unwrap()];
        let mut entries = Vec::new();
        for state in 0..n {
            let g = pb.gradient(roots[state], &args).unwrap();
            for (arg, d) in g.into_iter().enumerate() {
                if let Some(d) = d {
                    entries.push((state, arg));
                    roots.push(d);
                }
            }
        }
        let (rhs, pos) = pb.finish(&roots);
        let at = |id: u32| pos[id as usize];
        let derivatives = roots[..n].iter().map(|&r| at(r)).collect();
        let jacobian = entries
            .iter()
            .zip(&roots[n..])
            .map(|(&(state, arg), &d)| JacobianEntry {
                state,
                arg,
                at: at(d),
            })
            .collect();
        Rk45 {
            n_states: n,
            n_params: p,
            active,
            t0: 0.0,
            ts: (1..=20).map(f64::from).collect(),
            rel_tol,
            abs_tol,
            max_steps,
            rhs,
            derivatives,
            jacobian,
        }
    }

    /// Build a linear decay ODE `dz_i/dt = -lambda_i * z_i` with exact solution `z0_i * exp(-lambda_i * t)`.
    fn decay_ode(lambdas_n: usize, rel_tol: f64, abs_tol: f64, max_steps: usize) -> Rk45 {
        let (n, p) = (lambdas_n, lambdas_n);
        let mut pb = ProgramBuilder::new(1 + n + p, Vec::new());
        let args: Vec<u32> = (1..=n + p).map(|s| pb.slot(s)).collect();
        let mut roots = Vec::with_capacity(n);
        for i in 0..n {
            let expr = -Expr::Slot(1 + n + i) * Expr::Slot(1 + i);
            roots.push(pb.expr(&expr).unwrap());
        }
        let mut entries = Vec::new();
        for state in 0..n {
            let g = pb.gradient(roots[state], &args).unwrap();
            for (arg, d) in g.into_iter().enumerate() {
                if let Some(d) = d {
                    entries.push((state, arg));
                    roots.push(d);
                }
            }
        }
        let (rhs, pos) = pb.finish(&roots);
        let at = |id: u32| pos[id as usize];
        Rk45 {
            n_states: n,
            n_params: p,
            active: [true, true],
            t0: 0.0,
            ts: vec![0.25, 0.5, 1.0, 2.0, 5.0],
            rel_tol,
            abs_tol,
            max_steps,
            rhs,
            derivatives: roots[..n].iter().map(|&r| at(r)).collect(),
            jacobian: entries
                .iter()
                .zip(&roots[n..])
                .map(|(&(state, arg), &d)| JacobianEntry {
                    state,
                    arg,
                    at: at(d),
                })
                .collect(),
        }
    }

    /// Build a finite-time blowup ODE `dz/dt = z^2` (`z(t) = z0 / (1 - z0 * t)` blows up at `t = 1/z0`).
    fn blowup_ode(max_steps: usize) -> Rk45 {
        let mut pb = ProgramBuilder::new(2, Vec::new());
        let z = Expr::Slot(1);
        let dz = z.clone() * z;
        let args = vec![pb.slot(1)];
        let r0 = pb.expr(&dz).unwrap();
        let g = pb.gradient(r0, &args).unwrap();
        let mut roots = vec![r0];
        let mut entries = Vec::new();
        if let Some(d) = g[0] {
            entries.push((0, 0));
            roots.push(d);
        }
        let (rhs, pos) = pb.finish(&roots);
        Rk45 {
            n_states: 1,
            n_params: 0,
            active: [true, false],
            t0: 0.0,
            ts: vec![2.0],
            rel_tol: 1e-6,
            abs_tol: 1e-6,
            max_steps,
            rhs,
            derivatives: vec![pos[roots[0] as usize]],
            jacobian: entries
                .iter()
                .zip(&roots[1..])
                .map(|(&(state, arg), &d)| JacobianEntry {
                    state,
                    arg,
                    at: pos[d as usize],
                })
                .collect(),
        }
    }

    #[test]
    fn lotka_volterra_solve_value_only_and_sensitivities_match_exact() {
        // Tight tolerance verifies solve_value_only vs solve agreement to < 1e-11 (and exact
        // coupled vs decoupled trajectory agreement).
        let ode = lotka_volterra_ode(1e-12, 1e-12, 100_000, [true, true]);
        let arg = [30.0, 4.0, 0.55, 0.028, 0.84, 0.026];
        let mut out_full = vec![0.0; ode.n_out()];
        let mut work_full = vec![0.0; ode.n_work()];
        assert!(ode.solve(&arg, &mut out_full, &mut work_full));

        let mut out_val = vec![0.0; ode.n_out()];
        let mut work_val = vec![0.0; ode.n_work_value_only()];
        assert!(ode.solve_value_only(&arg, &mut out_val, &mut work_val));

        for (i, (&a, &b)) in out_full.iter().zip(&out_val).enumerate() {
            assert!(
                (a - b).abs() <= 1e-10 * (1.0 + a.abs()),
                "LV state[{i}]: full={a} vs val_only={b}"
            );
        }

        // Verify multi-parameter VJP against central finite differences.
        let weights: Vec<f64> = (0..ode.n_out())
            .map(|i| if i % 2 == 0 { 0.3 } else { -0.7 } / f64::from(u32::try_from(i + 1).unwrap()))
            .collect();
        let mut g_in = vec![0.0; arg.len()];
        ode.vjp(&work_full, &weights, &mut g_in);

        let h = 1e-6;
        for k in 0..arg.len() {
            let mut ap = arg;
            let mut am = arg;
            ap[k] += h;
            am[k] -= h;
            let mut op = vec![0.0; ode.n_out()];
            let mut om = vec![0.0; ode.n_out()];
            assert!(ode.solve_value_only(&ap, &mut op, &mut work_val));
            assert!(ode.solve_value_only(&am, &mut om, &mut work_val));
            let fp: f64 = op.iter().zip(&weights).map(|(x, w)| x * w).sum();
            let fm: f64 = om.iter().zip(&weights).map(|(x, w)| x * w).sum();
            let fd = (fp - fm) / (2.0 * h);
            assert!(
                (g_in[k] - fd).abs() <= 1e-6 * (1.0 + fd.abs()),
                "LV sens[{k}]: got={} vs fd={fd}",
                g_in[k]
            );
        }

        // When active == [false, false], solve() dispatches to solve_value_only bit-for-bit.
        let inactive = lotka_volterra_ode(1e-8, 1e-8, 10_000, [false, false]);
        let mut out_a = vec![0.0; inactive.n_out()];
        let mut work_a = vec![0.0; inactive.n_work()];
        let mut out_b = vec![0.0; inactive.n_out()];
        let mut work_b = vec![0.0; inactive.n_work_value_only()];
        assert!(inactive.solve(&arg, &mut out_a, &mut work_a));
        assert!(inactive.solve_value_only(&arg, &mut out_b, &mut work_b));
        for (a, b) in out_a.iter().zip(&out_b) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn stiff_and_nonstiff_decay_ode_matches_analytic_solution() {
        // Stiff-ish multi-scale decay: lambda = [0.2, 5.0, 25.0]
        let ode = decay_ode(3, 1e-11, 1e-11, 50_000);
        let arg = [2.0, -1.5, 3.0, 0.2, 5.0, 25.0];
        let mut out_full = vec![0.0; ode.n_out()];
        let mut work_full = vec![0.0; ode.n_work()];
        let mut out_val = vec![0.0; ode.n_out()];
        let mut work_val = vec![0.0; ode.n_work_value_only()];
        assert!(ode.solve(&arg, &mut out_full, &mut work_full));
        assert!(ode.solve_value_only(&arg, &mut out_val, &mut work_val));

        for (ti, &t) in ode.ts.iter().enumerate() {
            for s in 0..3 {
                let exact = arg[s] * (-arg[3 + s] * t).exp();
                let got_f = out_full[ti * 3 + s];
                let got_v = out_val[ti * 3 + s];
                assert!(
                    (got_f - exact).abs() <= 1e-9 * (1.0 + exact.abs()),
                    "decay full t={t} s={s}: {got_f} vs {exact}"
                );
                assert!(
                    (got_v - exact).abs() <= 1e-9 * (1.0 + exact.abs()),
                    "decay val_only t={t} s={s}: {got_v} vs {exact}"
                );
            }
        }
    }

    #[test]
    fn ode_bad_conditions_step_limit_blowup_and_nonfinite_inputs() {
        // 1. Non-finite inputs rejected immediately by both solve and solve_value_only.
        let ode = lotka_volterra_ode(1e-6, 1e-6, 10_000, [true, true]);
        let mut out = vec![0.0; ode.n_out()];
        let mut work_full = vec![0.0; ode.n_work()];
        let mut work_val = vec![0.0; ode.n_work_value_only()];
        let bad_nan = [f64::NAN, 4.0, 0.55, 0.028, 0.84, 0.026];
        let bad_inf = [30.0, f64::INFINITY, 0.55, 0.028, 0.84, 0.026];
        assert!(!ode.solve(&bad_nan, &mut out, &mut work_full));
        assert!(!ode.solve_value_only(&bad_nan, &mut out, &mut work_val));
        assert!(!ode.solve(&bad_inf, &mut out, &mut work_full));
        assert!(!ode.solve_value_only(&bad_inf, &mut out, &mut work_val));

        // 2. Step limit exceeded returns false cleanly.
        let tight_steps = lotka_volterra_ode(1e-9, 1e-9, 2, [true, true]);
        let arg = [30.0, 4.0, 0.55, 0.028, 0.84, 0.026];
        assert!(!tight_steps.solve(&arg, &mut out, &mut work_full));
        assert!(!tight_steps.solve_value_only(&arg, &mut out, &mut work_val));

        // 3. Finite-time blowup dz/dt = z^2 with z0 = 1.0 blows up at t = 1.0 < ts = 2.0.
        let blowup = blowup_ode(200);
        let mut bout = vec![0.0; blowup.n_out()];
        let mut bwork_full = vec![0.0; blowup.n_work()];
        let mut bwork_val = vec![0.0; blowup.n_work_value_only()];
        assert!(!blowup.solve(&[1.0], &mut bout, &mut bwork_full));
        assert!(!blowup.solve_value_only(&[1.0], &mut bout, &mut bwork_val));
    }

    /// `EXC-01` + `CMP-03`: domain-boundary parameter validation and RHS NaN rejection.
    ///
    /// Previously `error = error.max(...)` silently swallowed `NaN` from `k7` or stage RHS
    /// domain singularities (`ln(z)` at `z <= 0`), allowing a NaN step to be accepted and
    /// interpolated into `out`.
    #[test]
    fn exc01_cmp03_ode_rejects_invalid_params_and_rhs_nan_stages() {
        let base = lotka_volterra_ode(1e-6, 1e-6, 1_000, [true, true]);
        let arg = [30.0, 4.0, 0.55, 0.028, 0.84, 0.026];
        let mut out = vec![0.0; base.n_out()];
        let mut work_full = vec![0.0; base.n_work()];
        let mut work_val = vec![0.0; base.n_work_value_only()];

        let invalid_cases: Vec<Rk45> = vec![
            Rk45 {
                rel_tol: 0.0,
                ..base.clone()
            },
            Rk45 {
                rel_tol: -1e-6,
                ..base.clone()
            },
            Rk45 {
                rel_tol: f64::NAN,
                ..base.clone()
            },
            Rk45 {
                abs_tol: 0.0,
                ..base.clone()
            },
            Rk45 {
                abs_tol: f64::INFINITY,
                ..base.clone()
            },
            Rk45 {
                max_steps: 0,
                ..base.clone()
            },
            Rk45 {
                t0: f64::NAN,
                ..base.clone()
            },
            Rk45 {
                ts: Vec::new(),
                ..base.clone()
            },
            Rk45 {
                ts: vec![0.0, 1.0],
                ..base.clone()
            },
            Rk45 {
                ts: vec![2.0, 1.0],
                ..base.clone()
            },
            Rk45 {
                ts: vec![1.0, f64::NAN],
                ..base.clone()
            },
        ];
        for (idx, bad) in invalid_cases.iter().enumerate() {
            let mut o = vec![0.0; bad.n_out()];
            let mut wf = vec![0.0; bad.n_work()];
            let mut wv = vec![0.0; bad.n_work_value_only()];
            assert!(!bad.solve(&arg, &mut o, &mut wf), "case {idx} solve");
            assert!(
                !bad.solve_value_only(&arg, &mut o, &mut wv),
                "case {idx} solve_value_only"
            );
        }

        // Stan-valid repeated output times `ts = [1.0, 2.0, 2.0]` (`ts[0] > t0`, `ts[i] >= ts[i-1]`)
        // must succeed and match `[1.0, 2.0]` identically at the repeated time point.
        let ref_ode = Rk45 {
            ts: vec![1.0, 2.0],
            ..base.clone()
        };
        let rep_ode = Rk45 {
            ts: vec![1.0, 2.0, 2.0],
            ..base.clone()
        };
        let mut ref_out = vec![0.0; ref_ode.n_out()];
        let mut ref_wf = vec![0.0; ref_ode.n_work()];
        let mut ref_wv = vec![0.0; ref_ode.n_work_value_only()];
        let mut rep_out = vec![0.0; rep_ode.n_out()];
        let mut rep_wf = vec![0.0; rep_ode.n_work()];
        let mut rep_wv = vec![0.0; rep_ode.n_work_value_only()];
        assert!(ref_ode.solve(&arg, &mut ref_out, &mut ref_wf));
        assert!(rep_ode.solve(&arg, &mut rep_out, &mut rep_wf));
        assert_eq!(rep_out[0..2], ref_out[0..2]);
        assert_eq!(rep_out[2..4], ref_out[2..4]);
        assert_eq!(rep_out[4..6], ref_out[2..4]);
        let ns = rep_ode.n_sens();
        let n_st = rep_ode.n_states;
        assert_eq!(
            rep_wf[n_st * ns..2 * n_st * ns],
            rep_wf[2 * n_st * ns..3 * n_st * ns]
        );
        assert!(ref_ode.solve_value_only(&arg, &mut ref_out, &mut ref_wv));
        assert!(rep_ode.solve_value_only(&arg, &mut rep_out, &mut rep_wv));
        assert_eq!(rep_out[0..2], ref_out[0..2]);
        assert_eq!(rep_out[2..4], ref_out[2..4]);
        assert_eq!(rep_out[4..6], ref_out[2..4]);

        // RHS `dz/dt = -1 + 0 * ln(z)` stays finite at z = 0.05 (k1 = -1), so after h = 0.1
        // `x_new = -0.05` is STILL finite, while `k7 = -1 + 0 * ln(-0.05) = NaN`!
        // With bare `error.max(NaN)`, `error` stayed 0.0 and accepted the NaN `k7` into `out`!
        let mut pb = ProgramBuilder::new(2, Vec::new());
        let z = Expr::Slot(1);
        let dz = Expr::Const(-1.0) + Expr::Const(0.0) * z.ln();
        let args = vec![pb.slot(1)];
        let r0 = pb.expr(&dz).unwrap();
        let g = pb.gradient(r0, &args).unwrap();
        let mut roots = vec![r0];
        let mut entries = Vec::new();
        if let Some(d) = g[0] {
            entries.push((0, 0));
            roots.push(d);
        }
        let (rhs, pos) = pb.finish(&roots);
        let domain_ode = Rk45 {
            n_states: 1,
            n_params: 0,
            active: [true, false],
            t0: 0.0,
            ts: vec![0.1],
            rel_tol: 1e-6,
            abs_tol: 1e-6,
            max_steps: 200,
            rhs,
            derivatives: vec![pos[roots[0] as usize]],
            jacobian: entries
                .iter()
                .zip(&roots[1..])
                .map(|(&(state, arg_idx), &d)| JacobianEntry {
                    state,
                    arg: arg_idx,
                    at: pos[d as usize],
                })
                .collect(),
        };
        let mut dout = vec![0.0; domain_ode.n_out()];
        let mut dwf = vec![0.0; domain_ode.n_work()];
        let mut dwv = vec![0.0; domain_ode.n_work_value_only()];
        assert!(
            !domain_ode.solve(&[0.05], &mut dout, &mut dwf),
            "k7 NaN must be rejected in coupled solve (never swallowed into out={dout:?})"
        );
        assert!(
            !domain_ode.solve_value_only(&[0.05], &mut dout, &mut dwv),
            "k7 NaN must be rejected in solve_value_only (never swallowed into out={dout:?})"
        );

        // `ORD-02`: exact bit-for-bit determinism across repeated solves.
        assert!(base.solve(&arg, &mut out, &mut work_full));
        let out_first = out.clone();
        let work_first = work_full.clone();
        assert!(base.solve(&arg, &mut out, &mut work_full));
        assert_eq!(
            out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            out_first.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            work_full[..base.n_out() * base.n_sens()]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            work_first[..base.n_out() * base.n_sens()]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
        assert!(base.solve_value_only(&arg, &mut out, &mut work_val));
        let val_first = out.clone();
        assert!(base.solve_value_only(&arg, &mut out, &mut work_val));
        assert_eq!(
            out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            val_first.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    #[test]
    #[ignore = "microbenchmark"]
    fn bench_ode_lotka_volterra() {
        use std::hint::black_box;
        use std::time::Instant;

        let ode = lotka_volterra_ode(1e-6, 1e-6, 100_000, [true, true]);
        let arg = [30.0, 4.0, 0.55, 0.028, 0.84, 0.026];
        let mut out = vec![0.0; ode.n_out()];
        let mut work_full = vec![0.0; ode.n_work()];
        let mut work_val = vec![0.0; ode.n_work_value_only()];
        assert!(ode.solve(&arg, &mut out, &mut work_full));
        assert!(ode.solve_value_only(&arg, &mut out, &mut work_val));

        let iters = 2_000usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            black_box(ode.solve(&arg, &mut out, &mut work_full));
            black_box(&out);
        }
        let full_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t1 = Instant::now();
        for _ in 0..iters {
            black_box(ode.solve_value_only(&arg, &mut out, &mut work_val));
            black_box(&out);
        }
        let val_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
        eprintln!(
            "ode lotka_volterra: solve(coupled m=14)={full_us:8.2} us  solve_value_only(m=2)={val_us:8.2} us  ratio={:.2}x",
            full_us / val_us
        );
    }
}
