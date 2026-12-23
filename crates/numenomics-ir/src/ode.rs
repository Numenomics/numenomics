//! Non-stiff initial value problems with forward sensitivities, step for step as Stan's
//! `ode_rk45` / `integrate_ode_rk45` solves them.
//!
//! A numerical solution is a function of the solver, not of the equation alone: at the loose
//! tolerances used in models, two correct solvers differ in the third or fourth digit. The
//! compiled density must agree with the oracle to rounding, so this module reproduces
//! Boost.Odeint's controlled dense-output Dormand-Prince 5(4) stepper: the same tableau, error
//! norm (over states and sensitivities), step controller, first step and interpolation.

use core::cell::RefCell;

use crate::program::{Program, ProgramScratch};

thread_local! {
    /// Reusable RHS scratch per thread so repeated [`Rk45::solve`] calls perform zero heap
    /// allocations while remaining thread-safe and re-entrant.
    static ODE_SCRATCH: RefCell<ProgramScratch> = RefCell::new(ProgramScratch::default());
}

fn with_ode_scratch<R>(f: impl FnOnce(&mut ProgramScratch) -> R) -> R {
    ODE_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            f(&mut guard)
        } else {
            let mut fallback = ProgramScratch::default();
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
    scratch: &'a mut ProgramScratch,
}

impl<'a> Coupled<'a> {
    fn new(ode: &'a Rk45, theta: &[f64], scratch: &'a mut ProgramScratch) -> Self {
        ode.rhs.prepare(scratch);
        scratch.vals[1 + ode.n_states..][..theta.len()].copy_from_slice(theta);
        Self { ode, scratch }
    }

    fn eval(&mut self, t: f64, x: &[f64], dx: &mut [f64]) {
        let n = self.ode.n_states;
        let ns = self.ode.n_sens();
        self.scratch.vals[0] = t;
        self.scratch.vals[1..=n].copy_from_slice(&x[..n]);
        self.ode.rhs.run(self.scratch);
        let vals = &self.scratch.vals;
        for (d, &p) in dx.iter_mut().zip(&self.ode.derivatives) {
            *d = vals[p as usize];
        }
        let (sens, d_sens) = (&x[n..], &mut dx[n..]);
        d_sens.fill(0.0);
        for e in &self.ode.jacobian {
            let v = vals[e.at as usize];
            let row = &mut d_sens[e.state * ns..][..ns];
            if e.arg < n {
                for (d, s) in row.iter_mut().zip(&sens[e.arg * ns..][..ns]) {
                    *d += v * s;
                }
            } else if self.ode.active[1] {
                row[ns - self.ode.n_params + e.arg - n] += v;
            }
        }
    }
}

/// `out = x + sum_j k[j] * d[j]`.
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

    /// Write `z(ts)` to `out` and its Jacobian to the front of `work`. Returns `false` where
    /// Stan reports a failed integration.
    pub(crate) fn solve(&self, arg: &[f64], out: &mut [f64], work: &mut [f64]) -> bool {
        if arg.iter().any(|x| !x.is_finite()) {
            return false;
        }
        with_ode_scratch(|scratch| self.solve_with_scratch(arg, out, work, scratch))
    }

    fn solve_with_scratch(
        &self,
        arg: &[f64],
        out: &mut [f64],
        work: &mut [f64],
        scratch: &mut ProgramScratch,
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

                let e = error_weights().map(|b| h * b);
                let mut error = 0.0_f64;
                for i in 0..m {
                    let diff = e[0] * k1[i]
                        + e[1] * k3[i]
                        + e[2] * k4[i]
                        + e[3] * k5[i]
                        + e[4] * k6[i]
                        + e[5] * k7[i];
                    let size = x[i].abs() + h.abs() * k1[i].abs();
                    error = error.max(diff.abs() / (self.abs_tol + self.rel_tol * size));
                }
                if error > 1.0 {
                    dt *= (0.9 * error.powf(-1.0 / 3.0)).max(0.2);
                    rejected += 1;
                    if rejected == MAX_REJECTIONS {
                        return false;
                    }
                    continue;
                }
                t += h;
                if error < 0.5 {
                    dt *= 0.9 * error.max(5.0_f64.powi(-5)).powf(-1.0 / 5.0);
                }
                break;
            }
            // A state that is not finite never becomes finite again.
            if !x_new.iter().all(|x| x.is_finite()) {
                return false;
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
