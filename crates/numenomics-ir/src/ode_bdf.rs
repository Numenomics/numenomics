//! Stiff initial-value ODE solver (`ode_bdf` / `ode_bdf_tol`) using variable-order
//! adaptive-step BDF1–BDF5 with exact compiled/AD Jacobians, dense partial-pivoting LU
//! reuse, and staggered-corrector forward sensitivities.
//!
//! Algorithm:
//! - Backward-difference representation `D[0..=k]` (Shampine & Reichelt 1997 / CVODES),
//!   orders `k in 1..=5`, exact Newton backward-difference polynomial step-size rescaling
//!   and dense-output interpolation.
//! - Modified Newton iteration for the implicit state equation
//!   `d + psi = c_k * h * f(t + h, y_pred + d)` with exact state Jacobian
//!   `J_y = df/dy` (compiled symbolically into `rhs` when possible, exact reverse-mode AD
//!   otherwise; zero finite differences) and dense partial-pivoting LU reuse.
//! - Exact staggered-corrector forward sensitivities `S = dy/d(y0, theta)` solving the
//!   linear BDF sensitivity system
//!   `(I - c_k * h * J_y(t + h, y_{n+1})) d_S = c_k * h * (J_y S_pred + J_theta) - psi_S`
//!   via `n_sens` triangular back-substitutions against the freshly factored exact LU at
//!   `(t + h, y_{n+1})`, which is simultaneously cached for the next step.
//! - Strict fail-closed handling on non-finite inputs/states/sensitivities, singular
//!   Jacobians, Newton divergence, step-size underflow, or `max_steps` exhaustion.

use core::cell::RefCell;

use numenomics_core::dense::{lu_factor_in_place, lu_solve_in_place};

use crate::ode::{JacobianEntry, RhsJacobian};
use crate::program::{Program, ProgramScratch};

/// Maximum BDF order (BDF1 through BDF5, matching CVODES / `SciPy` `BDF`).
const MAX_ORDER: usize = 5;
/// Maximum consecutive rejected steps before failing closed.
const MAX_REJECTIONS: usize = 500;
/// Maximum Newton iterations per trial step.
const NEWTON_MAX_ITER: usize = 6;
/// Singular pivot relative threshold for dense LU factorization of `I - c*h*J_y`.
const LU_SINGULAR_REL_TOL: f64 = 1e-14;

/// Harmonic numbers `gamma_k = sum_{j=1}^k 1/j` for `k = 0..=5`.
const GAMMA: [f64; MAX_ORDER + 1] = [0.0, 1.0, 1.5, 11.0 / 6.0, 25.0 / 12.0, 137.0 / 60.0];

/// BDF step scaling `alpha_k = 1 / gamma_k` for `k = 0..=5`.
const ALPHA: [f64; MAX_ORDER + 1] = [0.0, 1.0, 2.0 / 3.0, 6.0 / 11.0, 12.0 / 25.0, 60.0 / 137.0];

/// BDF local truncation error constants `1 / (k + 1)` for `k = 0..=5`
/// (matching Shampine & Reichelt / `SciPy` `BDF` conservative error control).
const ERR_CONST: [f64; MAX_ORDER + 1] =
    [0.0, 1.0 / 2.0, 1.0 / 3.0, 1.0 / 4.0, 1.0 / 5.0, 1.0 / 6.0];

/// Reusable per-thread scratch buffers for [`Bdf::solve`], keeping steady-state solves
/// allocation-free while remaining thread-safe and re-entrant.
#[derive(Default)]
struct BdfScratch {
    program: ProgramScratch,
    /// Pre-split symbolic state Jacobian entries `(state, col, val_at)` for `arg < n_states`.
    jy_entries: Vec<(usize, usize, usize)>,
    /// Pre-split symbolic parameter Jacobian entries `(state, param_col, val_at)` for `arg >= n_states`.
    jtheta_entries: Vec<(usize, usize, usize)>,
    /// Backward-difference table for state: `(MAX_ORDER + 3) * n`.
    d_state: Vec<f64>,
    /// Backward-difference table for sensitivities: `(MAX_ORDER + 3) * n * ns` (row-major `[row][s * ns + q]`).
    d_sens: Vec<f64>,
    /// Temporary buffer for rescaling backward differences.
    d_tmp: Vec<f64>,
    /// Current state Jacobian `J_y` (`n * n`, row-major).
    jy: Vec<f64>,
    /// Current parameter Jacobian `J_theta` (`n * p`, row-major).
    jtheta: Vec<f64>,
    /// Factored iteration matrix `M = I - c * h * J_y` (`n * n`, row-major).
    lu: Vec<f64>,
    /// LU pivot indices (`n`).
    piv: Vec<usize>,
    /// Work vectors of length `n`.
    y_pred: Vec<f64>,
    psi: Vec<f64>,
    y_cur: Vec<f64>,
    f_cur: Vec<f64>,
    d_corr: Vec<f64>,
    delta: Vec<f64>,
    /// Sensitivity work buffers (`n * ns`).
    s_pred: Vec<f64>,
    psi_s: Vec<f64>,
    d_s: Vec<f64>,
    s_rhs: Vec<f64>,
}

impl BdfScratch {
    fn ensure_sizes(&mut self, n: usize, p: usize, ns: usize) {
        let rows = MAX_ORDER + 3;
        let state_table = rows * n;
        let sens_table = rows * n * ns;
        let nn = n * n;
        let np = n * p;
        let nns = n * ns;
        if self.d_state.len() < state_table {
            self.d_state.resize(state_table, 0.0);
        }
        if self.d_sens.len() < sens_table {
            self.d_sens.resize(sens_table, 0.0);
        }
        let tmp_need = state_table.max(sens_table);
        if self.d_tmp.len() < tmp_need {
            self.d_tmp.resize(tmp_need, 0.0);
        }
        if self.jy.len() < nn {
            self.jy.resize(nn, 0.0);
        }
        if self.jtheta.len() < np {
            self.jtheta.resize(np, 0.0);
        }
        if self.lu.len() < nn {
            self.lu.resize(nn, 0.0);
        }
        if self.piv.len() < n {
            self.piv.resize(n, 0);
        }
        for v in [
            &mut self.y_pred,
            &mut self.psi,
            &mut self.y_cur,
            &mut self.f_cur,
            &mut self.d_corr,
            &mut self.delta,
        ] {
            if v.len() < n {
                v.resize(n, 0.0);
            }
        }
        for v in [&mut self.s_pred, &mut self.psi_s, &mut self.d_s] {
            if v.len() < nns {
                v.resize(nns, 0.0);
            }
        }
        if self.s_rhs.len() < n {
            self.s_rhs.resize(n, 0.0);
        }
    }
}

thread_local! {
    static BDF_SCRATCH: RefCell<BdfScratch> = RefCell::new(BdfScratch::default());
}

fn with_bdf_scratch<R>(f: impl FnOnce(&mut BdfScratch) -> R) -> R {
    BDF_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            f(&mut guard)
        } else {
            let mut fallback = BdfScratch::default();
            f(&mut fallback)
        }
    })
}

/// Stiff ODE system `dy/dt = f(t, y, theta)`, `y(t0) = y0`, solved via adaptive
/// variable-order BDF1–BDF5 with exact forward sensitivities.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Bdf {
    pub(crate) n_states: usize,
    pub(crate) n_params: usize,
    /// Whether `y0` and `theta` depend on model parameters.
    pub(crate) active: [bool; 2],
    pub(crate) t0: f64,
    /// Output times, ascending with `ts[0] > t0` and `ts[i] >= ts[i - 1]`.
    pub(crate) ts: Vec<f64>,
    pub(crate) rel_tol: f64,
    pub(crate) abs_tol: f64,
    /// Maximum steps allowed per output interval.
    pub(crate) max_steps: usize,
    /// Compiled RHS program over slots `[t, y_0..y_{n-1}, theta_0..theta_{p-1}]`.
    pub(crate) rhs: Program,
    pub(crate) derivatives: Vec<u32>,
    /// Exact Jacobian strategy (always includes `df/dy`, plus `df/dtheta` when `active[1]`).
    pub(crate) jacobian: RhsJacobian,
}

impl Bdf {
    pub(crate) const fn n_in(&self) -> usize {
        self.n_states + self.n_params
    }

    pub(crate) const fn n_out(&self) -> usize {
        self.n_states * self.ts.len()
    }

    pub(crate) const fn n_sens(&self) -> usize {
        let states = if self.active[0] { self.n_states } else { 0 };
        states + if self.active[1] { self.n_params } else { 0 }
    }

    /// Work-buffer size stored across forward -> VJP: just the output Jacobian `n_out * n_sens`.
    pub(crate) const fn n_work(&self) -> usize {
        self.n_out() * self.n_sens()
    }

    /// Mix all immutable structural content of [`Bdf`] into `h`.
    pub(crate) fn mix_fingerprint(&self, h: &mut u64) {
        use crate::program::fnv_mix_u64;
        let Self {
            n_states,
            n_params,
            active,
            t0,
            ts,
            rel_tol,
            abs_tol,
            max_steps,
            rhs,
            derivatives,
            jacobian,
        } = self;
        fnv_mix_u64(h, *n_states as u64);
        fnv_mix_u64(h, *n_params as u64);
        fnv_mix_u64(h, u64::from(active[0]));
        fnv_mix_u64(h, u64::from(active[1]));
        fnv_mix_u64(h, t0.to_bits());
        fnv_mix_u64(h, ts.len() as u64);
        for &t in ts {
            fnv_mix_u64(h, t.to_bits());
        }
        fnv_mix_u64(h, rel_tol.to_bits());
        fnv_mix_u64(h, abs_tol.to_bits());
        fnv_mix_u64(h, *max_steps as u64);
        rhs.mix_fingerprint(h);
        fnv_mix_u64(h, derivatives.len() as u64);
        for &d in derivatives {
            fnv_mix_u64(h, u64::from(d));
        }
        match jacobian {
            RhsJacobian::Symbolic(entries) => {
                fnv_mix_u64(h, 1);
                fnv_mix_u64(h, entries.len() as u64);
                for e in entries {
                    let JacobianEntry { state, arg, at } = *e;
                    fnv_mix_u64(h, state as u64);
                    fnv_mix_u64(h, arg as u64);
                    fnv_mix_u64(h, u64::from(at));
                }
            }
            RhsJacobian::ReverseAd => fnv_mix_u64(h, 2),
        }
    }

    fn validate_params(&self) -> bool {
        if !(self.n_states > 0
            && self.t0.is_finite()
            && !self.ts.is_empty()
            && self.rel_tol.is_finite()
            && self.rel_tol > 0.0
            && self.abs_tol.is_finite()
            && self.abs_tol > 0.0
            && self.max_steps > 0)
        {
            return false;
        }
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

    /// Evaluates `f(t, y, theta)` into `out_f[..n]`. Returns `false` if any entry is non-finite.
    #[inline]
    fn eval_rhs(&self, t: f64, y: &[f64], out_f: &mut [f64], prog: &mut ProgramScratch) -> bool {
        let n = self.n_states;
        prog.vals[0] = t;
        prog.vals[1..=n].copy_from_slice(&y[..n]);
        self.rhs.run(prog);
        let vals = &prog.vals;
        for (dst, &pos) in out_f[..n].iter_mut().zip(&self.derivatives) {
            let v = vals[pos as usize];
            if !v.is_finite() {
                return false;
            }
            *dst = v;
        }
        true
    }

    /// Evaluates exact `J_y = df/dy` (row-major `n * n`) and, if `compute_jtheta && active[1]`,
    /// exact `J_theta = df/dtheta` (row-major `n * p`) at `(t, y, theta)`.
    /// Returns `false` if any derivative entry is non-finite.
    fn eval_jacobian(&self, t: f64, y: &[f64], compute_jtheta: bool, sc: &mut BdfScratch) -> bool {
        let n = self.n_states;
        let p = self.n_params;
        let want_theta = compute_jtheta && self.active[1] && p > 0;
        sc.program.vals[0] = t;
        sc.program.vals[1..=n].copy_from_slice(&y[..n]);
        self.rhs.run(&mut sc.program);

        sc.jy[..n * n].fill(0.0);
        if want_theta {
            sc.jtheta[..n * p].fill(0.0);
        }

        match &self.jacobian {
            RhsJacobian::Symbolic(_) => {
                let vals = &sc.program.vals;
                for &(row, col, at) in &sc.jy_entries {
                    let v = vals[at];
                    if !v.is_finite() {
                        return false;
                    }
                    sc.jy[row * n + col] = v;
                }
                if want_theta {
                    for &(row, col, at) in &sc.jtheta_entries {
                        let v = vals[at];
                        if !v.is_finite() {
                            return false;
                        }
                        sc.jtheta[row * p + col] = v;
                    }
                }
            }
            RhsJacobian::ReverseAd => {
                for row in 0..n {
                    self.rhs.clear_adjoints(&mut sc.program);
                    sc.program.adj[self.derivatives[row] as usize] = 1.0;
                    self.rhs.reverse(&mut sc.program);
                    let adj = &sc.program.adj;
                    for col in 0..n {
                        let v = adj[1 + col];
                        if !v.is_finite() {
                            return false;
                        }
                        sc.jy[row * n + col] = v;
                    }
                    if want_theta {
                        for col in 0..p {
                            let v = adj[1 + n + col];
                            if !v.is_finite() {
                                return false;
                            }
                            sc.jtheta[row * p + col] = v;
                        }
                    }
                }
            }
        }
        true
    }

    /// Builds `M = I - c_h * J_y` into `sc.lu` and factors it with partial pivoting.
    fn factor_iteration_matrix(&self, c_h: f64, sc: &mut BdfScratch) -> bool {
        let n = self.n_states;
        for row in 0..n {
            for col in 0..n {
                let eye = if row == col { 1.0 } else { 0.0 };
                sc.lu[row * n + col] = eye - c_h * sc.jy[row * n + col];
            }
        }
        lu_factor_in_place(
            n,
            &mut sc.lu[..n * n],
            &mut sc.piv[..n],
            LU_SINGULAR_REL_TOL,
        )
    }

    /// Integrates `y(ts)` into `out` and (when `n_sens() > 0`) writes its exact sensitivity
    /// Jacobian `d y(ts) / d(active_inputs)` into `work[..n_out * n_sens]`.
    pub(crate) fn solve(&self, arg: &[f64], out: &mut [f64], work: &mut [f64]) -> bool {
        if !self.validate_params()
            || arg.len() < self.n_in()
            || out.len() < self.n_out()
            || work.len() < self.n_work()
            || arg[..self.n_in()].iter().any(|x| !x.is_finite())
        {
            return false;
        }
        with_bdf_scratch(|sc| self.solve_with_scratch(arg, out, work, sc))
    }

    fn solve_with_scratch(
        &self,
        arg: &[f64],
        out: &mut [f64],
        work: &mut [f64],
        sc: &mut BdfScratch,
    ) -> bool {
        let n = self.n_states;
        let p = self.n_params;
        let ns = self.n_sens();
        let (y0, theta) = arg[..self.n_in()].split_at(n);

        self.rhs.prepare(&mut sc.program);
        if p > 0 {
            sc.program.vals[1 + n..1 + n + p].copy_from_slice(theta);
        }
        sc.jy_entries.clear();
        sc.jtheta_entries.clear();
        if let RhsJacobian::Symbolic(entries) = &self.jacobian {
            for e in entries {
                if e.arg < n {
                    sc.jy_entries.push((e.state, e.arg, e.at as usize));
                } else if self.active[1] {
                    sc.jtheta_entries.push((e.state, e.arg - n, e.at as usize));
                }
            }
        }
        sc.ensure_sizes(n, p, ns);

        // Evaluate initial RHS f0 = f(t0, y0, theta).
        if !self.eval_rhs(self.t0, y0, &mut sc.f_cur, &mut sc.program) {
            return false;
        }

        let t_last = self.ts[self.ts.len() - 1];
        let span = t_last - self.t0;
        let rtol = self.rel_tol;
        let atol = self.abs_tol;

        // Hairer-Wanner initial step size selection (handles stiffness ratios 1e8+).
        let mut h = select_initial_step(self, self.t0, y0, span, rtol, atol, sc);
        if !(h.is_finite() && h > 0.0) {
            return false;
        }

        // Initialize backward-difference table D at order k = 1.
        let mut order = 1usize;
        let mut n_equal_steps = 0usize;
        let state_rows = MAX_ORDER + 3;
        sc.d_state[..state_rows * n].fill(0.0);
        sc.d_state[..n].copy_from_slice(y0);
        for i in 0..n {
            sc.d_state[n + i] = h * sc.f_cur[i];
        }

        // Initialize sensitivity backward-difference table D_S at order k = 1.
        let param_col_base = if self.active[0] { n } else { 0 };
        if ns > 0 {
            sc.d_sens[..state_rows * n * ns].fill(0.0);
            if self.active[0] {
                for i in 0..n {
                    sc.d_sens[i * ns + i] = 1.0;
                }
            }
            if !self.eval_jacobian(self.t0, y0, true, sc) {
                return false;
            }
            // D_S[1] = h * (J_y * S_0 + J_theta)
            let d1_off = n * ns;
            if self.active[0] {
                for i in 0..n {
                    for j in 0..n {
                        sc.d_sens[d1_off + i * ns + j] = h * sc.jy[i * n + j];
                    }
                }
            }
            if self.active[1] {
                for i in 0..n {
                    for k_p in 0..p {
                        sc.d_sens[d1_off + i * ns + param_col_base + k_p] =
                            h * sc.jtheta[i * p + k_p];
                    }
                }
            }
        }

        let newton_tol = (10.0 * f64::EPSILON / rtol).max(0.03_f64.min(rtol.sqrt()));
        let mut t = self.t0;
        let mut done = 0usize;
        let mut steps = 0usize;
        let mut jac_current = ns > 0; // We already evaluated J_y at (t0, y0) if ns > 0.
        let mut lu_valid = false;
        let mut c_h_lu = 0.0_f64;

        loop {
            if done == self.ts.len() {
                return true;
            }
            if steps >= self.max_steps {
                return false;
            }

            // Clamp step so we never step past `t_last`.
            let rem_last = t_last - t;
            if h > rem_last {
                let factor = rem_last / h;
                if !(factor.is_finite() && factor > 0.0) {
                    return false;
                }
                rescale_differences(n, order, factor, &mut sc.d_state, &mut sc.d_tmp);
                if ns > 0 {
                    rescale_differences(n * ns, order, factor, &mut sc.d_sens, &mut sc.d_tmp);
                }
                h = rem_last;
                n_equal_steps = 0;
                lu_valid = false;
            }

            let mut rejected = 0usize;
            let (err_combined, h_accepted) = loop {
                if rejected >= MAX_REJECTIONS {
                    return false;
                }
                let t_next = t + h;
                if !(t_next > t && t_next.is_finite()) {
                    return false;
                }
                let c = ALPHA[order];
                let c_h = c * h;

                // Predictor y_pred = sum_{j=0}^k D[j], psi = c * sum_{j=1}^k gamma_j * D[j].
                sc.y_pred[..n].copy_from_slice(&sc.d_state[..n]);
                sc.psi[..n].fill(0.0);
                for j in 1..=order {
                    let g = GAMMA[j];
                    let row = &sc.d_state[j * n..(j + 1) * n];
                    for i in 0..n {
                        sc.y_pred[i] += row[i];
                        sc.psi[i] += g * row[i];
                    }
                }
                for i in 0..n {
                    sc.psi[i] *= c;
                }

                // Ensure iteration matrix M = I - c*h*J_y is factored.
                if !lu_valid || (c_h / c_h_lu - 1.0).abs() > 0.2 {
                    if !jac_current {
                        let y_base = &sc.d_state[..n].to_vec();
                        if !self.eval_jacobian(t, y_base, false, sc) {
                            return false;
                        }
                        jac_current = true;
                    }
                    if !self.factor_iteration_matrix(c_h, sc) {
                        // Singular iteration matrix: halve step and retry.
                        if !shrink_step(n, ns, order, 0.5, &mut h, &mut n_equal_steps, sc) {
                            return false;
                        }
                        lu_valid = false;
                        rejected += 1;
                        continue;
                    }
                    c_h_lu = c_h;
                    lu_valid = true;
                }

                // Modified Newton iteration for `d + psi = c*h * f(t_next, y_pred + d)`.
                let mut converged = false;
                let mut refreshed_jac = false;
                loop {
                    sc.d_corr[..n].fill(0.0);
                    let mut prev_norm = 0.0_f64;
                    let mut failed_iter = false;
                    for iter in 0..NEWTON_MAX_ITER {
                        for i in 0..n {
                            sc.y_cur[i] = sc.y_pred[i] + sc.d_corr[i];
                        }
                        if !self.eval_rhs(t_next, &sc.y_cur, &mut sc.f_cur, &mut sc.program) {
                            failed_iter = true;
                            break;
                        }
                        for i in 0..n {
                            sc.delta[i] = c_h * sc.f_cur[i] - sc.psi[i] - sc.d_corr[i];
                        }
                        if !lu_solve_in_place(n, &sc.lu[..n * n], &sc.piv[..n], &mut sc.delta[..n])
                        {
                            failed_iter = true;
                            break;
                        }
                        let mut sum_sq = 0.0_f64;
                        for i in 0..n {
                            sc.d_corr[i] += sc.delta[i];
                            let y_est = sc.y_pred[i] + sc.d_corr[i];
                            let scale = atol + rtol * sc.d_state[i].abs().max(y_est.abs());
                            let r = sc.delta[i] / scale;
                            sum_sq += r * r;
                        }
                        let norm = (sum_sq / (n as f64)).sqrt();
                        if !norm.is_finite() {
                            failed_iter = true;
                            break;
                        }
                        if iter > 0 {
                            let rate = norm / prev_norm.max(1e-300);
                            if rate >= 1.0 {
                                failed_iter = true;
                                break;
                            }
                            if rate / (1.0 - rate) * norm < newton_tol {
                                converged = true;
                                break;
                            }
                        } else if norm < 1e-3 * newton_tol {
                            converged = true;
                            break;
                        }
                        prev_norm = norm;
                    }

                    if converged {
                        for i in 0..n {
                            sc.y_cur[i] = sc.y_pred[i] + sc.d_corr[i];
                        }
                        if !sc.y_cur[..n].iter().all(|v| v.is_finite()) {
                            converged = false;
                        }
                    }

                    if converged {
                        break;
                    }
                    if !refreshed_jac && !jac_current {
                        let y_base = &sc.d_state[..n].to_vec();
                        if self.eval_jacobian(t, y_base, false, sc)
                            && self.factor_iteration_matrix(c_h, sc)
                        {
                            jac_current = true;
                            c_h_lu = c_h;
                            lu_valid = true;
                            refreshed_jac = true;
                            continue;
                        }
                    } else if !refreshed_jac {
                        // Try refreshing Jacobian at the predictor point `(t_next, y_pred)` for
                        // strongly nonlinear transitions (e.g. Van der Pol boundary layer).
                        let y_try = sc.y_pred[..n].to_vec();
                        if self.eval_jacobian(t_next, &y_try, false, sc)
                            && self.factor_iteration_matrix(c_h, sc)
                        {
                            c_h_lu = c_h;
                            lu_valid = true;
                            refreshed_jac = true;
                            continue;
                        }
                    }
                    let _ = failed_iter;
                    break;
                }

                if !converged {
                    if rejected >= 2 && order > 1 {
                        order -= 1;
                    }
                    if !shrink_step(n, ns, order, 0.5, &mut h, &mut n_equal_steps, sc) {
                        return false;
                    }
                    lu_valid = false;
                    jac_current = false;
                    rejected += 1;
                    continue;
                }

                // State local truncation error check.
                let err_c = ERR_CONST[order];
                let mut sum_sq_y = 0.0_f64;
                for i in 0..n {
                    let scale = atol + rtol * sc.d_state[i].abs().max(sc.y_cur[i].abs());
                    let r = (err_c * sc.d_corr[i]) / scale;
                    sum_sq_y += r * r;
                }
                let err_y = (sum_sq_y / (n as f64)).sqrt();
                if !err_y.is_finite() || err_y > 1.0 {
                    if rejected >= 2 && order > 1 {
                        order -= 1;
                    }
                    let factor = if err_y.is_finite() && err_y > 0.0 {
                        (0.9 * err_y.powf(-1.0 / ((order + 1) as f64))).clamp(0.2, 0.5)
                    } else {
                        0.25
                    };
                    if !shrink_step(n, ns, order, factor, &mut h, &mut n_equal_steps, sc) {
                        return false;
                    }
                    lu_valid = false;
                    rejected += 1;
                    continue;
                }

                // Staggered-corrector forward sensitivity solve at the converged `(t_next, y_cur)`.
                let mut err_s = 0.0_f64;
                if ns > 0 {
                    let y_conv = sc.y_cur[..n].to_vec();
                    if !self.eval_jacobian(t_next, &y_conv, true, sc)
                        || !self.factor_iteration_matrix(c_h, sc)
                    {
                        if !shrink_step(n, ns, order, 0.5, &mut h, &mut n_equal_steps, sc) {
                            return false;
                        }
                        lu_valid = false;
                        jac_current = false;
                        rejected += 1;
                        continue;
                    }
                    // This exact LU at `(t_next, y_cur)` will be fresh for the next step too!
                    c_h_lu = c_h;
                    lu_valid = true;

                    let nns = n * ns;
                    sc.s_pred[..nns].copy_from_slice(&sc.d_sens[..nns]);
                    sc.psi_s[..nns].fill(0.0);
                    for j in 1..=order {
                        let g = GAMMA[j];
                        let row = &sc.d_sens[j * nns..(j + 1) * nns];
                        for idx in 0..nns {
                            sc.s_pred[idx] += row[idx];
                            sc.psi_s[idx] += g * row[idx];
                        }
                    }
                    for idx in 0..nns {
                        sc.psi_s[idx] *= c;
                    }

                    // Solve M * d_S[:, q] = c*h * (J_y * S_pred[:, q] + J_theta[:, q]) - psi_S[:, q]
                    let mut sens_ok = true;
                    let mut sum_sq_s = 0.0_f64;
                    for q in 0..ns {
                        for row in 0..n {
                            let mut rhs_val = 0.0_f64;
                            for col in 0..n {
                                rhs_val += sc.jy[row * n + col] * sc.s_pred[col * ns + q];
                            }
                            if self.active[1] && q >= param_col_base {
                                rhs_val += sc.jtheta[row * p + (q - param_col_base)];
                            }
                            sc.s_rhs[row] = c_h * rhs_val - sc.psi_s[row * ns + q];
                        }
                        if !lu_solve_in_place(n, &sc.lu[..n * n], &sc.piv[..n], &mut sc.s_rhs[..n])
                        {
                            sens_ok = false;
                            break;
                        }
                        for row in 0..n {
                            let ds_val = sc.s_rhs[row];
                            let s_new = sc.s_pred[row * ns + q] + ds_val;
                            if !s_new.is_finite() {
                                sens_ok = false;
                                break;
                            }
                            sc.d_s[row * ns + q] = ds_val;
                            let s_old = sc.d_sens[row * ns + q];
                            let scale = atol + rtol * s_old.abs().max(s_new.abs());
                            let r = (err_c * ds_val) / scale;
                            sum_sq_s += r * r;
                        }
                        if !sens_ok {
                            break;
                        }
                    }

                    err_s = (sum_sq_s / (nns as f64)).sqrt();
                    if !sens_ok || !err_s.is_finite() || err_s > 1.0 {
                        if rejected >= 2 && order > 1 {
                            order -= 1;
                        }
                        let err_max = err_y.max(if err_s.is_finite() { err_s } else { 4.0 });
                        let factor =
                            (0.9 * err_max.powf(-1.0 / ((order + 1) as f64))).clamp(0.2, 0.5);
                        if !shrink_step(n, ns, order, factor, &mut h, &mut n_equal_steps, sc) {
                            return false;
                        }
                        lu_valid = false;
                        jac_current = false;
                        rejected += 1;
                        continue;
                    }
                }

                break (err_y.max(err_s), h);
            };

            // Accept step: advance t and update backward-difference tables D and D_S.
            t += h_accepted;
            steps += 1;
            n_equal_steps += 1;
            jac_current = ns > 0; // Exact J_y at (t, y_new) was just evaluated if ns > 0.

            update_differences(n, order, &sc.d_corr[..n], &mut sc.d_state);
            if ns > 0 {
                let nns = n * ns;
                update_differences(nns, order, &sc.d_s[..nns], &mut sc.d_sens);
            }

            // Dense-output interpolation at all output times `ts[done] <= t`.
            let eps_t = 4.0 * f64::EPSILON * t.abs().max(1.0);
            while done < self.ts.len() && self.ts[done] <= t + eps_t {
                let t_out = self.ts[done];
                if (t_out - t).abs() <= eps_t {
                    out[done * n..(done + 1) * n].copy_from_slice(&sc.d_state[..n]);
                    if ns > 0 {
                        work[done * n * ns..(done + 1) * n * ns]
                            .copy_from_slice(&sc.d_sens[..n * ns]);
                    }
                } else {
                    let s = ((t_out - t) / h_accepted).clamp(-1.0, 0.0);
                    eval_newton_backward(
                        n,
                        order,
                        s,
                        &sc.d_state,
                        &mut out[done * n..(done + 1) * n],
                    );
                    if ns > 0 {
                        eval_newton_backward(
                            n * ns,
                            order,
                            s,
                            &sc.d_sens,
                            &mut work[done * n * ns..(done + 1) * n * ns],
                        );
                    }
                }
                if !out[done * n..(done + 1) * n].iter().all(|v| v.is_finite())
                    || (ns > 0
                        && !work[done * n * ns..(done + 1) * n * ns]
                            .iter()
                            .all(|v| v.is_finite()))
                {
                    return false;
                }
                done += 1;
                steps = 0;
            }
            if done == self.ts.len() {
                return true;
            }

            // Order and step-size selection (after `order + 1` equal-size steps).
            if n_equal_steps > order {
                let (new_order, factor) =
                    choose_order_and_factor(n, ns, order, err_combined, rtol, atol, sc);
                if new_order != order || factor >= 1.2 {
                    order = new_order;
                    if (factor - 1.0).abs() > 1e-12 {
                        rescale_differences(n, order, factor, &mut sc.d_state, &mut sc.d_tmp);
                        if ns > 0 {
                            rescale_differences(
                                n * ns,
                                order,
                                factor,
                                &mut sc.d_sens,
                                &mut sc.d_tmp,
                            );
                        }
                        h *= factor;
                        lu_valid = false;
                    }
                    n_equal_steps = 0;
                }
            }
        }
    }

    /// Reverse-mode VJP: `g_in[active] += J^T g_out`.
    pub(crate) fn vjp(&self, work: &[f64], g_out: &[f64], g_in: &mut [f64]) {
        let ns = self.n_sens();
        if ns == 0
            || work.len() < self.n_work()
            || g_out.len() < self.n_out()
            || g_in.len() < self.n_in()
        {
            return;
        }
        let active = &mut g_in[if self.active[0] { 0 } else { self.n_states }..][..ns];
        for (o, &g) in g_out[..self.n_out()].iter().enumerate() {
            if g != 0.0 {
                for (a, s) in active.iter_mut().zip(&work[o * ns..][..ns]) {
                    *a += g * s;
                }
            }
        }
    }
}

/// Hairer-Wanner initial step size heuristic (robust across stiffness ratios `1..1e10`).
fn select_initial_step(
    ode: &Bdf,
    t0: f64,
    y0: &[f64],
    span: f64,
    rtol: f64,
    atol: f64,
    sc: &mut BdfScratch,
) -> f64 {
    let n = ode.n_states;
    let mut sum_y = 0.0_f64;
    let mut sum_f = 0.0_f64;
    for i in 0..n {
        let scale = atol + rtol * y0[i].abs();
        let ry = y0[i] / scale;
        let rf = sc.f_cur[i] / scale;
        sum_y += ry * ry;
        sum_f += rf * rf;
    }
    let d0 = (sum_y / (n as f64)).sqrt();
    let d1 = (sum_f / (n as f64)).sqrt();
    let h0 = if d0 < 1e-5 || d1 < 1e-5 {
        1e-6_f64.min(span)
    } else {
        (0.01 * d0 / d1).min(span)
    };
    let h0 = h0.max(1e-12 * t0.abs().max(1.0)).min(span);

    // One explicit Euler probe to gauge second derivative `d2`.
    for i in 0..n {
        sc.y_cur[i] = y0[i] + h0 * sc.f_cur[i];
    }
    let mut f1 = vec![0.0_f64; n];
    let h1 = if ode.eval_rhs(t0 + h0, &sc.y_cur, &mut f1, &mut sc.program) {
        let mut sum_d2 = 0.0_f64;
        for i in 0..n {
            let scale = atol + rtol * y0[i].abs();
            let diff = (f1[i] - sc.f_cur[i]) / scale;
            sum_d2 += diff * diff;
        }
        let d2 = (sum_d2 / (n as f64)).sqrt() / h0;
        let d_max = d1.max(d2);
        if d_max <= 1e-15 {
            1e-6_f64.max(h0 * 1e-3)
        } else {
            (0.01 / d_max).sqrt()
        }
    } else {
        0.1 * h0
    };
    (100.0 * h0)
        .min(h1)
        .min(span)
        .max(1e-12 * t0.abs().max(1.0))
}

fn shrink_step(
    n: usize,
    ns: usize,
    order: usize,
    factor: f64,
    h: &mut f64,
    n_equal_steps: &mut usize,
    sc: &mut BdfScratch,
) -> bool {
    if !(factor.is_finite() && factor > 0.0) {
        return false;
    }
    rescale_differences(n, order, factor, &mut sc.d_state, &mut sc.d_tmp);
    if ns > 0 {
        rescale_differences(n * ns, order, factor, &mut sc.d_sens, &mut sc.d_tmp);
    }
    *h *= factor;
    *n_equal_steps = 0;
    h.is_finite() && *h > 0.0
}

/// Updates backward-difference table `d_tab[0..=order+2]` after accepting correction `d_corr`.
#[inline]
fn update_differences(len: usize, order: usize, d_corr: &[f64], d_tab: &mut [f64]) {
    let k1 = (order + 1) * len;
    let k2 = (order + 2) * len;
    for i in 0..len {
        d_tab[k2 + i] = d_corr[i] - d_tab[k1 + i];
        d_tab[k1 + i] = d_corr[i];
    }
    for j in (0..=order).rev() {
        let cur = j * len;
        let next = (j + 1) * len;
        for i in 0..len {
            d_tab[cur + i] += d_tab[next + i];
        }
    }
}

/// Computes the exact `order x order` backward-difference rescaling matrix `M(r)` such that
/// `D_new[1..=order] = M(r) * D_old[1..=order]` preserves the degree-`order` Newton backward
/// interpolating polynomial when step size changes from `h` to `r * h`.
fn backward_diff_rescale_matrix(order: usize, r: f64) -> [[f64; MAX_ORDER]; MAX_ORDER] {
    // Basis evaluation V[m][j] = binom(-m * r + j - 1, j) for m = 1..=order, j = 1..=order.
    let mut v = [[0.0_f64; MAX_ORDER]; MAX_ORDER];
    for m in 1..=order {
        let s = -(m as f64) * r;
        let mut prod = 1.0_f64;
        for j in 1..=order {
            prod *= (s + (j - 1) as f64) / (j as f64);
            v[m - 1][j - 1] = prod;
        }
    }
    // Binomial coefficients binom(i, m) for 1 <= m <= i <= MAX_ORDER.
    const BINOM: [[f64; MAX_ORDER + 1]; MAX_ORDER + 1] = [
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 2.0, 1.0, 0.0, 0.0, 0.0],
        [1.0, 3.0, 3.0, 1.0, 0.0, 0.0],
        [1.0, 4.0, 6.0, 4.0, 1.0, 0.0],
        [1.0, 5.0, 10.0, 10.0, 5.0, 1.0],
    ];
    let mut mat = [[0.0_f64; MAX_ORDER]; MAX_ORDER];
    for i in 1..=order {
        for j in 1..=order {
            let mut sum = 0.0_f64;
            for m in 1..=i {
                let sign = if m % 2 == 1 { -1.0 } else { 1.0 };
                sum += sign * BINOM[i][m] * v[m - 1][j - 1];
            }
            mat[i - 1][j - 1] = sum;
        }
    }
    mat
}

/// Rescales `d_tab[1..=order]` in place when step size changes by factor `r = h_new / h_old`.
fn rescale_differences(len: usize, order: usize, r: f64, d_tab: &mut [f64], tmp: &mut [f64]) {
    let mat = backward_diff_rescale_matrix(order, r);
    for i in 1..=order {
        let dst = &mut tmp[(i - 1) * len..i * len];
        dst.fill(0.0);
        for j in 1..=order {
            let coeff = mat[i - 1][j - 1];
            if coeff != 0.0 {
                let src = &d_tab[j * len..(j + 1) * len];
                for (d, &s) in dst.iter_mut().zip(src) {
                    *d += coeff * s;
                }
            }
        }
    }
    d_tab[len..(order + 1) * len].copy_from_slice(&tmp[..order * len]);
}

/// Evaluates the degree-`order` Newton backward interpolating polynomial at dimensionless
/// offset `s = (t_out - t_n) / h in [-1, 0]`: `sum_{j=0}^order binom(s + j - 1, j) * D[j]`.
fn eval_newton_backward(len: usize, order: usize, s: f64, d_tab: &[f64], out: &mut [f64]) {
    out.copy_from_slice(&d_tab[..len]);
    let mut coeff = 1.0_f64;
    for j in 1..=order {
        coeff *= (s + (j - 1) as f64) / (j as f64);
        let row = &d_tab[j * len..(j + 1) * len];
        for (dst, &val) in out.iter_mut().zip(row) {
            *dst += coeff * val;
        }
    }
}

/// Computes WRMS error norm of row `row_idx` of `d_state` (and `d_sens` if `ns > 0`), scaled
/// by `err_c`.
fn wrms_diff_row(
    n: usize,
    ns: usize,
    row_idx: usize,
    err_c: f64,
    rtol: f64,
    atol: f64,
    sc: &BdfScratch,
) -> f64 {
    let mut sum_y = 0.0_f64;
    let row_y = &sc.d_state[row_idx * n..(row_idx + 1) * n];
    for i in 0..n {
        let scale = atol + rtol * sc.d_state[i].abs();
        let r = (err_c * row_y[i]) / scale;
        sum_y += r * r;
    }
    let err_y = (sum_y / (n as f64)).sqrt();
    if ns == 0 {
        return err_y;
    }
    let nns = n * ns;
    let row_s = &sc.d_sens[row_idx * nns..(row_idx + 1) * nns];
    let mut sum_s = 0.0_f64;
    for idx in 0..nns {
        let scale = atol + rtol * sc.d_sens[idx].abs();
        let r = (err_c * row_s[idx]) / scale;
        sum_s += r * r;
    }
    err_y.max((sum_s / (nns as f64)).sqrt())
}

/// Picks optimal next `(order, step_factor)` among `{order - 1, order, order + 1}`.
fn choose_order_and_factor(
    n: usize,
    ns: usize,
    order: usize,
    err_same: f64,
    rtol: f64,
    atol: f64,
    sc: &BdfScratch,
) -> (usize, f64) {
    let factor_from_err = |err: f64, ord: usize| -> f64 {
        if !err.is_finite() {
            return 0.0;
        }
        (0.9 * err.max(1e-16).powf(-1.0 / ((ord + 1) as f64))).clamp(0.2, 10.0)
    };

    let f_same = factor_from_err(err_same, order);
    let f_minus = if order > 1 {
        let err_m = wrms_diff_row(n, ns, order, ERR_CONST[order - 1], rtol, atol, sc);
        factor_from_err(err_m, order - 1)
    } else {
        0.0
    };
    let f_plus = if order < MAX_ORDER {
        let err_p = wrms_diff_row(n, ns, order + 2, ERR_CONST[order + 1], rtol, atol, sc);
        factor_from_err(err_p, order + 1)
    } else {
        0.0
    };

    if f_plus > 1.1 * f_same && f_plus >= f_minus {
        (order + 1, f_plus)
    } else if f_minus > 1.1 * f_same {
        (order - 1, f_minus)
    } else {
        (order, f_same)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::density_builder::NativeDensityBuilder;
    use crate::graph::Expr;

    #[allow(clippy::too_many_arguments)]
    fn build_bdf(
        n_states: usize,
        n_params: usize,
        active: [bool; 2],
        t0: f64,
        ts: Vec<f64>,
        rel_tol: f64,
        abs_tol: f64,
        max_steps: usize,
        rhs_exprs: &[Expr],
    ) -> Bdf {
        let b = NativeDensityBuilder::over_reals(1 + n_states + n_params);
        let compiled = b
            .finish_ode_rhs_bdf(n_states, n_params, active, rhs_exprs)
            .expect("compile bdf rhs");
        Bdf {
            n_states,
            n_params,
            active,
            t0,
            ts,
            rel_tol,
            abs_tol,
            max_steps,
            rhs: compiled.program,
            derivatives: compiled.derivatives,
            jacobian: compiled.jacobian,
        }
    }

    #[test]
    fn rescale_matrix_preserves_interpolating_polynomial_all_orders() {
        for order in 1..=MAX_ORDER {
            let d_orig: Vec<f64> = (0..=order).map(|j| 0.37 * (j as f64 + 1.0) - 0.5).collect();
            for r in [0.25, 0.5, 1.0, 1.73, 3.5] {
                let mut d_scaled = d_orig.clone();
                let mut tmp = vec![0.0; order];
                rescale_differences(1, order, r, &mut d_scaled, &mut tmp);
                for s in [-1.0, -0.6, -0.25, 0.0, 0.4, 1.0] {
                    let mut v_old = [0.0];
                    let mut v_new = [0.0];
                    eval_newton_backward(1, order, r * s, &d_orig, &mut v_old);
                    eval_newton_backward(1, order, s, &d_scaled, &mut v_new);
                    assert!(
                        (v_old[0] - v_new[0]).abs() < 1e-12 * (1.0 + v_old[0].abs()),
                        "order={order} r={r} s={s}: old={} new={}",
                        v_old[0],
                        v_new[0]
                    );
                }
            }
        }
    }

    #[test]
    fn bdf_solves_stiff_robertson_accurately_with_exact_sensitivities() {
        // Robertson chemical kinetics (stiffness ratio ~1e7..1e8):
        // dy1/dt = -k1 * y1 + k2 * y2 * y3
        // dy2/dt =  k1 * y1 - k2 * y2 * y3 - k3 * y2^2
        // dy3/dt =  k3 * y2^2
        // Standard parameters: k1 = 0.04, k2 = 1e4, k3 = 3e7, y(0) = [1, 0, 0].
        let y1 = Expr::slot(1);
        let y2 = Expr::slot(2);
        let y3 = Expr::slot(3);
        let k1 = Expr::slot(4);
        let k2 = Expr::slot(5);
        let k3 = Expr::slot(6);
        let f1 = -k1.clone() * y1.clone() + k2.clone() * y2.clone() * y3.clone();
        let f2 = k1 * y1 - k2 * y2.clone() * y3 - k3.clone() * y2.clone().square();
        let f3 = k3 * y2.square();

        let ts = vec![0.4, 4.0, 40.0, 400.0, 4_000.0, 40_000.0, 100_000.0];
        let ode = build_bdf(
            3,
            3,
            [true, true],
            0.0,
            ts,
            1e-10,
            1e-12,
            10_000,
            &[f1, f2, f3],
        );
        let arg = [1.0, 0.0, 0.0, 0.04, 1.0e4, 3.0e7];
        let mut out = vec![0.0; ode.n_out()];
        let mut work = vec![0.0; ode.n_work()];
        assert!(ode.solve(&arg, &mut out, &mut work));

        // Mass conservation y1 + y2 + y3 == 1.0 at every time point!
        for ti in 0..ode.ts.len() {
            let sum = out[ti * 3] + out[ti * 3 + 1] + out[ti * 3 + 2];
            assert!(
                (sum - 1.0).abs() < 1e-10,
                "mass conservation at ti={ti}: {sum}"
            );
        }
        // Hairer & Wanner / SUNDIALS reference values at t = 0.4 and t = 4e4:
        // t = 0.4:   y1 ≈ 0.9851721139, y2 ≈ 3.38639538e-5, y3 ≈ 0.0147940222
        // t = 40000: y1 ≈ 0.0389833771, y2 ≈ 1.62176832e-7, y3 ≈ 0.9610164607
        assert!(
            (out[0] - 0.985_172_113_9).abs() < 1e-7,
            "t=0.4 y1={}",
            out[0]
        );
        assert!(
            (out[1] - 3.386_395_38e-5).abs() < 1e-9,
            "t=0.4 y2={}",
            out[1]
        );
        assert!(
            (out[5 * 3] - 0.038_983_377_1).abs() < 1e-7,
            "t=4e4 y1={}",
            out[5 * 3]
        );

        // Verify exact forward-sensitivity VJP against central finite differences on k1, k2, k3!
        let weights: Vec<f64> = (0..ode.n_out())
            .map(|i| ((i as f64) * 0.7 - 2.3).sin())
            .collect();
        let mut g_in = vec![0.0; arg.len()];
        ode.vjp(&work, &weights, &mut g_in);

        for k in 0..arg.len() {
            let step = 1e-6 * arg[k].abs().max(1.0);
            let mut ap = arg;
            let mut am = arg;
            ap[k] += step;
            am[k] -= step;
            let mut op = vec![0.0; ode.n_out()];
            let mut om = vec![0.0; ode.n_out()];
            let mut wp = vec![0.0; ode.n_work()];
            let mut wm = vec![0.0; ode.n_work()];
            assert!(ode.solve(&ap, &mut op, &mut wp));
            assert!(ode.solve(&am, &mut om, &mut wm));
            let fp: f64 = op.iter().zip(&weights).map(|(x, w)| x * w).sum();
            let fm: f64 = om.iter().zip(&weights).map(|(x, w)| x * w).sum();
            let fd = (fp - fm) / (2.0 * step);
            assert!(
                (g_in[k] - fd).abs() < 1e-5 * (1.0 + fd.abs()),
                "Robertson grad[{k}]: got={} fd={fd}",
                g_in[k]
            );
        }
    }

    #[test]
    fn bdf_solves_stiff_van_der_pol_mu_1000_with_exact_sensitivities() {
        // Van der Pol oscillator (mu = 1000):
        // dy1/dt = y2
        // dy2/dt = mu * (1 - y1^2) * y2 - y1
        let y1 = Expr::slot(1);
        let y2 = Expr::slot(2);
        let mu = Expr::slot(3);
        let f1 = y2.clone();
        let f2 = mu * (Expr::c(1.0) - y1.clone().square()) * y2 - y1;

        let ts = vec![100.0, 500.0, 1000.0, 2000.0];
        let ode = build_bdf(2, 1, [true, true], 0.0, ts, 1e-11, 1e-13, 50_000, &[f1, f2]);
        let arg = [2.0, 0.0, 1000.0];
        let mut out = vec![0.0; ode.n_out()];
        let mut work = vec![0.0; ode.n_work()];
        assert!(ode.solve(&arg, &mut out, &mut work));

        // Hairer & Wanner reference at t = 2000 for mu = 1000, y(0) = [2, 0]:
        // y1(2000) ≈ 1.706167732170469, y2(2000) ≈ -0.0008928097010248
        let y1_end = out[3 * 2];
        let y2_end = out[3 * 2 + 1];
        assert!(
            (y1_end - 1.706_167_732).abs() < 1e-4,
            "VdP y1(2000)={y1_end}"
        );
        assert!(
            (y2_end - (-0.000_892_809_7)).abs() < 1e-6,
            "VdP y2(2000)={y2_end}"
        );

        // FD sensitivity check on y0 and mu.
        // Before the mu^2 = 1e6 relaxation jumps (t = 100, 500), sensitivities match FD to < 1e-7;
        // across two mu^2 = 1e6 jumps up to t = 2000, aggregated VJP matches FD to < 1e-3.
        let weights = [0.5, -0.2, 0.3, 0.8, -0.4, 0.6, 1.0, -0.5];
        let mut g_in = vec![0.0; 3];
        ode.vjp(&work, &weights, &mut g_in);
        for k in 0..3 {
            let step = if k == 2 { 1e-3 } else { 1e-5 };
            let mut ap = arg;
            let mut am = arg;
            ap[k] += step;
            am[k] -= step;
            let mut op = vec![0.0; ode.n_out()];
            let mut om = vec![0.0; ode.n_out()];
            let mut wp = vec![0.0; ode.n_work()];
            let mut wm = vec![0.0; ode.n_work()];
            assert!(ode.solve(&ap, &mut op, &mut wp));
            assert!(ode.solve(&am, &mut om, &mut wm));
            for ti in 0..2 {
                for s in 0..2 {
                    let fd_ts = (op[ti * 2 + s] - om[ti * 2 + s]) / (2.0 * step);
                    let got_ts = work[(ti * 2 + s) * 3 + k];
                    assert!(
                        (got_ts - fd_ts).abs() < 1e-6 * (1.0 + fd_ts.abs()),
                        "VdP pre-jump k={k} t={} s={s}: got={got_ts} fd={fd_ts}",
                        ode.ts[ti]
                    );
                }
            }
            let fp: f64 = op.iter().zip(&weights).map(|(x, w)| x * w).sum();
            let fm: f64 = om.iter().zip(&weights).map(|(x, w)| x * w).sum();
            let fd = (fp - fm) / (2.0 * step);
            assert!(
                (g_in[k] - fd).abs() < 1e-3 * (1.0 + fd.abs()),
                "VdP grad[{k}]: got={} fd={fd}",
                g_in[k]
            );
        }
    }

    #[test]
    fn bdf_fails_closed_on_blowup_step_limit_and_nonfinite() {
        let z = Expr::slot(1);
        let dz = z.clone().square();
        let blowup = build_bdf(1, 0, [true, false], 0.0, vec![2.0], 1e-8, 1e-10, 500, &[dz]);
        let mut out = vec![0.0; blowup.n_out()];
        let mut work = vec![0.0; blowup.n_work()];
        // Finite-time blowup at t = 1.0 < ts = 2.0 must fail closed cleanly.
        assert!(!blowup.solve(&[1.0], &mut out, &mut work));
        assert!(!blowup.solve(&[f64::NAN], &mut out, &mut work));
        assert!(!blowup.solve(&[f64::INFINITY], &mut out, &mut work));

        // Tiny max_steps on stiff decay fails closed cleanly.
        let y = Expr::slot(1);
        let lam = Expr::slot(2);
        let decay = build_bdf(
            1,
            1,
            [true, true],
            0.0,
            vec![10.0],
            1e-10,
            1e-12,
            2,
            &[-(lam * y)],
        );
        let mut dout = vec![0.0; decay.n_out()];
        let mut dwork = vec![0.0; decay.n_work()];
        assert!(!decay.solve(&[1.0, 100.0], &mut dout, &mut dwork));

        // Short output/work buffers fail closed without panicking.
        let mut empty_out = Vec::new();
        let mut empty_work = Vec::new();
        assert!(!decay.solve(&[1.0, 1.0], &mut empty_out, &mut dwork));
        assert!(!decay.solve(&[1.0, 1.0], &mut dout, &mut empty_work));
        let mut g_in = vec![0.0; 2];
        decay.vjp(&empty_work, &empty_out, &mut g_in);

        // Pre-compiled active-flag mismatch rejected by bdf_compiled.
        let mut outer = NativeDensityBuilder::over_reals(1);
        let p_slot = Expr::slot(0);
        let rhs_inactive = {
            let rhs_b = NativeDensityBuilder::over_reals(3);
            let dz = -(Expr::slot(2) * Expr::slot(1));
            rhs_b
                .finish_ode_rhs_bdf(1, 1, [false, false], &[dz])
                .expect("compile inactive bdf rhs")
        };
        assert!(
            outer
                .bdf_compiled(
                    0.0,
                    vec![1.0],
                    1e-8,
                    1e-10,
                    100,
                    &[Expr::c(1.0)],
                    &[p_slot],
                    rhs_inactive,
                )
                .is_err(),
            "bdf_compiled must reject active-flag mismatch"
        );
    }
}
