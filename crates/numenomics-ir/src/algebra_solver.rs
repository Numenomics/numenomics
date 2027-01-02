//! Nonlinear algebraic root-finder (`algebra_solver` / `algebra_solver_newton`) with exact
//! Implicit Function Theorem (IFT) reverse-mode VJP.
//!
//! Solves `F(y*, theta) = 0` for `y* in R^K` given initial guess `y0 in R^K` and captured
//! parameters `theta in R^P`:
//! - Exact state Jacobian `J_y = dF/dy` (compiled symbolically into `system` when possible,
//!   exact reverse-mode AD otherwise; zero finite differences).
//! - Dense partial-pivoting LU solve with strict singularity / ill-conditioning fail-closed
//!   detection.
//! - Armijo backtracking line search on `phi(y) = 0.5 * ||F(y)||_2^2` with domain-safe
//!   backtracking on non-finite trial residuals.
//! - Strict residual & step convergence verification (`||F(y*)||_inf <= f_tol` and
//!   `||delta||_rel <= rel_tol`) plus exact LU factorization of `J_y(y*, theta)` at the
//!   converged root.
//! - Exact Implicit Function Theorem reverse-mode VJP:
//!   `J_y(y*, theta) (dy*/dtheta) = -J_theta(y*, theta)`
//!   `=> g_theta -= J_theta(y*, theta)^T (J_y(y*, theta)^T)^{-1} g_y*`,
//!   evaluated in O(1) reverse passes of `F` plus one O(K^2) transposed LU triangular solve.

use core::cell::RefCell;

use numenomics_core::dense::{lu_factor_in_place, lu_solve_in_place, lu_solve_transpose_in_place};

use crate::ode::{JacobianEntry, RhsJacobian};
use crate::program::{Program, ProgramScratch};

/// Armijo sufficient-decrease slope constant `c_1`.
const ARMIJO_C1: f64 = 1e-4;
/// Maximum line-search halvings per Newton step (`2^-25 ≈ 3e-8`).
const MAX_LINE_SEARCH_STEPS: usize = 25;
/// Relative pivot threshold below which `J_y` is rejected as singular / ill-conditioned.
const LU_SINGULAR_REL_TOL: f64 = 1e-13;

/// Reusable per-thread scratch for [`AlgebraSolver::solve`] and [`AlgebraSolver::vjp`].
#[derive(Default)]
struct AlgebraScratch {
    program: ProgramScratch,
    jy_entries: Vec<(usize, usize, usize)>,
    y_cur: Vec<f64>,
    y_cand: Vec<f64>,
    f_cur: Vec<f64>,
    f_cand: Vec<f64>,
    step: Vec<f64>,
    lu: Vec<f64>,
    piv: Vec<usize>,
    adj_rhs: Vec<f64>,
}

impl AlgebraScratch {
    fn ensure_sizes(&mut self, n: usize) {
        let nn = n * n;
        for v in [
            &mut self.y_cur,
            &mut self.y_cand,
            &mut self.f_cur,
            &mut self.f_cand,
            &mut self.step,
            &mut self.adj_rhs,
        ] {
            if v.len() < n {
                v.resize(n, 0.0);
            }
        }
        if self.lu.len() < nn {
            self.lu.resize(nn, 0.0);
        }
        if self.piv.len() < n {
            self.piv.resize(n, 0);
        }
    }
}

thread_local! {
    static ALGEBRA_SCRATCH: RefCell<AlgebraScratch> = RefCell::new(AlgebraScratch::default());
}

fn with_algebra_scratch<R>(f: impl FnOnce(&mut AlgebraScratch) -> R) -> R {
    ALGEBRA_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            f(&mut guard)
        } else {
            let mut fallback = AlgebraScratch::default();
            f(&mut fallback)
        }
    })
}

/// Nonlinear algebraic system `F(y, theta) = 0` solved for `y* in R^{n_unknowns}`.
///
/// Inputs to the `ArrayMap` are `[y_guess[0..n_unknowns], theta[0..n_params]]`.
/// Outputs are `y*[0..n_unknowns]`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct AlgebraSolver {
    pub(crate) n_unknowns: usize,
    pub(crate) n_params: usize,
    /// Whether `theta` depends on model parameters (`y_guess` always has zero IFT gradient).
    pub(crate) active_params: bool,
    pub(crate) rel_tol: f64,
    pub(crate) f_tol: f64,
    pub(crate) max_steps: usize,
    /// Residual program over slots `[y_0..y_{n-1}, theta_0..theta_{p-1}]`.
    pub(crate) system: Program,
    pub(crate) residuals: Vec<u32>,
    /// Exact Jacobian strategy (`dF/dy` always present; `dF/dtheta` present when `active_params`).
    pub(crate) jacobian: RhsJacobian,
}

impl AlgebraSolver {
    pub(crate) const fn n_in(&self) -> usize {
        self.n_unknowns + self.n_params
    }

    pub(crate) const fn n_out(&self) -> usize {
        self.n_unknowns
    }

    /// Work buffer stored across forward -> VJP:
    /// `[y_star (n), theta (p), lu (n*n), piv_f64 (n)]` when `active_params`, else `0`.
    pub(crate) const fn n_work(&self) -> usize {
        if self.active_params {
            self.n_unknowns + self.n_params + self.n_unknowns * self.n_unknowns + self.n_unknowns
        } else {
            0
        }
    }

    pub(crate) fn mix_fingerprint(&self, h: &mut u64) {
        use crate::program::fnv_mix_u64;
        let Self {
            n_unknowns,
            n_params,
            active_params,
            rel_tol,
            f_tol,
            max_steps,
            system,
            residuals,
            jacobian,
        } = self;
        fnv_mix_u64(h, *n_unknowns as u64);
        fnv_mix_u64(h, *n_params as u64);
        fnv_mix_u64(h, u64::from(*active_params));
        fnv_mix_u64(h, rel_tol.to_bits());
        fnv_mix_u64(h, f_tol.to_bits());
        fnv_mix_u64(h, *max_steps as u64);
        system.mix_fingerprint(h);
        fnv_mix_u64(h, residuals.len() as u64);
        for &r in residuals {
            fnv_mix_u64(h, u64::from(r));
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
        self.n_unknowns > 0
            && self.rel_tol.is_finite()
            && self.rel_tol > 0.0
            && self.f_tol.is_finite()
            && self.f_tol > 0.0
            && self.max_steps > 0
    }

    /// Evaluates `F(y, theta)` into `out_f[..n]`. Returns `false` if any entry is non-finite.
    #[inline]
    fn eval_residual(&self, y: &[f64], out_f: &mut [f64], prog: &mut ProgramScratch) -> bool {
        let n = self.n_unknowns;
        prog.vals[..n].copy_from_slice(&y[..n]);
        self.system.run(prog);
        let vals = &prog.vals;
        for (dst, &pos) in out_f[..n].iter_mut().zip(&self.residuals) {
            let v = vals[pos as usize];
            if !v.is_finite() {
                return false;
            }
            *dst = v;
        }
        true
    }

    /// Evaluates exact `J_y = dF/dy` (row-major `n * n`) into `sc.lu[..n*n]`.
    fn eval_jy(&self, y: &[f64], sc: &mut AlgebraScratch) -> bool {
        let n = self.n_unknowns;
        sc.program.vals[..n].copy_from_slice(&y[..n]);
        self.system.run(&mut sc.program);
        sc.lu[..n * n].fill(0.0);

        match &self.jacobian {
            RhsJacobian::Symbolic(_) => {
                let vals = &sc.program.vals;
                for &(row, col, at) in &sc.jy_entries {
                    let v = vals[at];
                    if !v.is_finite() {
                        return false;
                    }
                    sc.lu[row * n + col] = v;
                }
            }
            RhsJacobian::ReverseAd => {
                for row in 0..n {
                    self.system.clear_adjoints(&mut sc.program);
                    sc.program.adj[self.residuals[row] as usize] = 1.0;
                    self.system.reverse(&mut sc.program);
                    let adj = &sc.program.adj;
                    for col in 0..n {
                        let v = adj[col];
                        if !v.is_finite() {
                            return false;
                        }
                        sc.lu[row * n + col] = v;
                    }
                }
            }
        }
        true
    }

    /// Solves `F(y*, theta) = 0` via damped Newton-Raphson with Armijo backtracking line search
    /// and caches `(y*, theta, LU(J_y(y*, theta)))` in `work` for exact IFT VJP.
    pub(crate) fn solve(&self, arg: &[f64], out: &mut [f64], work: &mut [f64]) -> bool {
        if !self.validate_params()
            || arg.len() < self.n_in()
            || out.len() < self.n_out()
            || work.len() < self.n_work()
            || arg[..self.n_in()].iter().any(|x| !x.is_finite())
        {
            return false;
        }
        with_algebra_scratch(|sc| self.solve_with_scratch(arg, out, work, sc))
    }

    fn solve_with_scratch(
        &self,
        arg: &[f64],
        out: &mut [f64],
        work: &mut [f64],
        sc: &mut AlgebraScratch,
    ) -> bool {
        let n = self.n_unknowns;
        let p = self.n_params;
        let (y_guess, theta) = arg[..self.n_in()].split_at(n);

        self.system.prepare(&mut sc.program);
        if p > 0 {
            sc.program.vals[n..n + p].copy_from_slice(theta);
        }
        sc.jy_entries.clear();
        if let RhsJacobian::Symbolic(entries) = &self.jacobian {
            for e in entries {
                if e.arg < n {
                    sc.jy_entries.push((e.state, e.arg, e.at as usize));
                }
            }
        }
        sc.ensure_sizes(n);
        sc.y_cur[..n].copy_from_slice(y_guess);

        if !self.eval_residual(&sc.y_cur, &mut sc.f_cur, &mut sc.program) {
            return false;
        }
        let (mut f_inf, mut phi) = residual_norms(&sc.f_cur[..n]);
        if !(f_inf.is_finite() && phi.is_finite()) {
            return false;
        }

        let mut converged = false;

        // Check if initial guess is already a verified root with nonsingular Jacobian.
        if f_inf <= self.f_tol {
            let y_snap = sc.y_cur[..n].to_vec();
            if !self.eval_jy(&y_snap, sc)
                || !lu_factor_in_place(
                    n,
                    &mut sc.lu[..n * n],
                    &mut sc.piv[..n],
                    LU_SINGULAR_REL_TOL,
                )
            {
                return false;
            }
            for i in 0..n {
                sc.step[i] = -sc.f_cur[i];
            }
            if !lu_solve_in_place(n, &sc.lu[..n * n], &sc.piv[..n], &mut sc.step[..n]) {
                return false;
            }
            let rel_step = relative_step_norm(&sc.step[..n], &sc.y_cur[..n]);
            if rel_step <= self.rel_tol {
                converged = true;
            }
        }

        let mut iter = 0usize;
        while !converged && iter < self.max_steps {
            iter += 1;
            let y_snap = sc.y_cur[..n].to_vec();
            if !self.eval_jy(&y_snap, sc) {
                return false;
            }
            if !lu_factor_in_place(
                n,
                &mut sc.lu[..n * n],
                &mut sc.piv[..n],
                LU_SINGULAR_REL_TOL,
            ) {
                return false;
            }
            for i in 0..n {
                sc.step[i] = -sc.f_cur[i];
            }
            if !lu_solve_in_place(n, &sc.lu[..n * n], &sc.piv[..n], &mut sc.step[..n]) {
                return false;
            }

            // Armijo backtracking line search on phi(y) = 0.5 * ||F(y)||_2^2.
            let mut alpha = 1.0_f64;
            let mut accepted = false;
            let mut full_step = false;
            let mut cand_f_inf = 0.0_f64;
            let mut cand_phi = 0.0_f64;
            for ls in 0..=MAX_LINE_SEARCH_STEPS {
                let mut all_finite = true;
                for i in 0..n {
                    let v = sc.y_cur[i] + alpha * sc.step[i];
                    if !v.is_finite() {
                        all_finite = false;
                        break;
                    }
                    sc.y_cand[i] = v;
                }
                if all_finite && self.eval_residual(&sc.y_cand, &mut sc.f_cand, &mut sc.program) {
                    let (ci, cp) = residual_norms(&sc.f_cand[..n]);
                    // Exact Newton direction has directional derivative -2 * phi, so Armijo
                    // condition is phi(y + alpha * p) <= (1 - 2 * c1 * alpha) * phi(y).
                    // Only allow the `ci <= f_tol` relaxation on a full undamped step (`ls == 0`)
                    // so backtracking cannot accept a non-decreasing tiny step.
                    if ci.is_finite()
                        && cp.is_finite()
                        && (cp <= (1.0 - 2.0 * ARMIJO_C1 * alpha) * phi
                            || (ls == 0 && ci <= self.f_tol)
                            || cp <= 1e-30 * phi.max(1.0))
                    {
                        cand_f_inf = ci;
                        cand_phi = cp;
                        accepted = true;
                        full_step = ls == 0;
                        break;
                    }
                }
                alpha *= 0.5;
            }
            if !accepted {
                return false;
            }

            // Check the unscaled Newton step and require a full undamped step (`full_step`)
            // so tiny Armijo backtracking steps (e.g. `alpha = 2^-25`) never declare false convergence.
            let step_rel = relative_step_norm(&sc.step[..n], &sc.y_cand[..n]);
            sc.y_cur[..n].copy_from_slice(&sc.y_cand[..n]);
            sc.f_cur[..n].copy_from_slice(&sc.f_cand[..n]);
            f_inf = cand_f_inf;
            phi = cand_phi;

            if full_step && f_inf <= self.f_tol && step_rel <= self.rel_tol {
                converged = true;
            }
        }

        if !converged || f_inf > self.f_tol || !sc.y_cur[..n].iter().all(|v| v.is_finite()) {
            return false;
        }

        // Evaluate & factor exact J_y(y*, theta) at the converged root to certify IFT
        // non-singularity and cache LU factors for O(K^2) reverse-mode VJP.
        let y_final = sc.y_cur[..n].to_vec();
        if !self.eval_jy(&y_final, sc)
            || !lu_factor_in_place(
                n,
                &mut sc.lu[..n * n],
                &mut sc.piv[..n],
                LU_SINGULAR_REL_TOL,
            )
        {
            return false;
        }

        out[..n].copy_from_slice(&y_final);
        if self.active_params {
            let mut off = 0usize;
            work[off..off + n].copy_from_slice(&y_final);
            off += n;
            work[off..off + p].copy_from_slice(theta);
            off += p;
            work[off..off + n * n].copy_from_slice(&sc.lu[..n * n]);
            off += n * n;
            for i in 0..n {
                work[off + i] = sc.piv[i] as f64;
            }
        }
        true
    }

    /// Exact Implicit Function Theorem VJP:
    /// `g_theta -= J_theta(y*, theta)^T (J_y(y*, theta)^T)^{-1} g_out`,
    /// while `g_y_guess += 0` (the locally unique root is independent of `y_guess`).
    pub(crate) fn vjp(&self, work: &[f64], g_out: &[f64], g_in: &mut [f64]) {
        if !self.active_params
            || self.n_params == 0
            || work.len() < self.n_work()
            || g_out.len() < self.n_out()
            || g_in.len() < self.n_in()
        {
            return;
        }
        let n = self.n_unknowns;
        let p = self.n_params;
        if g_out[..n].iter().all(|&g| g == 0.0) {
            return;
        }
        with_algebra_scratch(|sc| {
            sc.ensure_sizes(n);
            let y_star = &work[..n];
            let theta = &work[n..n + p];
            let lu = &work[n + p..n + p + n * n];
            let piv_f64 = &work[n + p + n * n..n + p + n * n + n];
            for i in 0..n {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                {
                    sc.piv[i] = piv_f64[i] as usize;
                }
            }
            sc.adj_rhs[..n].copy_from_slice(&g_out[..n]);
            if !lu_solve_transpose_in_place(n, lu, &sc.piv[..n], &mut sc.adj_rhs[..n]) {
                g_in[n..n + p].fill(f64::NAN);
                return;
            }
            // Now sc.adj_rhs[..n] holds w = (J_y^T)^{-1} g_out.
            // Accumulate g_in[n..n+p] -= J_theta(y*, theta)^T w.
            self.system.prepare(&mut sc.program);
            sc.program.vals[..n].copy_from_slice(y_star);
            sc.program.vals[n..n + p].copy_from_slice(theta);
            self.system.run(&mut sc.program);

            match &self.jacobian {
                RhsJacobian::Symbolic(entries) => {
                    let vals = &sc.program.vals;
                    for e in entries {
                        if e.arg >= n {
                            g_in[n + (e.arg - n)] -= sc.adj_rhs[e.state] * vals[e.at as usize];
                        }
                    }
                }
                RhsJacobian::ReverseAd => {
                    // Single reverse pass of F(y*, theta) with output adjoints = -w!
                    self.system.clear_adjoints(&mut sc.program);
                    for i in 0..n {
                        sc.program.adj[self.residuals[i] as usize] = -sc.adj_rhs[i];
                    }
                    self.system.reverse(&mut sc.program);
                    let adj = &sc.program.adj;
                    for k in 0..p {
                        g_in[n + k] += adj[n + k];
                    }
                }
            }
        });
    }
}

#[inline]
fn residual_norms(f: &[f64]) -> (f64, f64) {
    let mut f_inf = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    for &v in f {
        let a = v.abs();
        if a > f_inf {
            f_inf = a;
        }
        sum_sq += v * v;
    }
    (f_inf, 0.5 * sum_sq)
}

#[inline]
fn relative_step_norm(step: &[f64], y: &[f64]) -> f64 {
    let mut max_r = 0.0_f64;
    for (&s, &yv) in step.iter().zip(y) {
        let r = s.abs() / (1.0 + yv.abs());
        if r > max_r {
            max_r = r;
        }
    }
    max_r
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::density_builder::NativeDensityBuilder;
    use crate::graph::Expr;

    fn build_solver(
        n_unknowns: usize,
        n_params: usize,
        active_params: bool,
        rel_tol: f64,
        f_tol: f64,
        max_steps: usize,
        residuals: &[Expr],
    ) -> AlgebraSolver {
        let b = NativeDensityBuilder::over_reals(n_unknowns + n_params);
        let compiled = b
            .finish_algebra_system(n_unknowns, n_params, active_params, residuals)
            .expect("compile algebra system");
        AlgebraSolver {
            n_unknowns,
            n_params,
            active_params,
            rel_tol,
            f_tol,
            max_steps,
            system: compiled.program,
            residuals: compiled.residuals,
            jacobian: compiled.jacobian,
        }
    }

    #[test]
    fn algebra_solver_nonlinear_system_exact_root_and_ift_vjp() {
        // 2D nonlinear coupled system:
        // F0(y, theta) = y0^2 + y1 - theta0 = 0
        // F1(y, theta) = exp(theta1 * y0) - y1 - theta2 = 0
        // (with theta = [5.0, 0.5, 1.0], guess = [1.0, 1.0]).
        let y0 = Expr::slot(0);
        let y1 = Expr::slot(1);
        let th0 = Expr::slot(2);
        let th1 = Expr::slot(3);
        let th2 = Expr::slot(4);
        let f0 = y0.clone().square() + y1.clone() - th0;
        let f1 = (th1 * y0).exp() - y1 - th2;

        let solver = build_solver(2, 3, true, 1e-12, 1e-12, 200, &[f0, f1]);
        let arg = [1.0, 1.0, 5.0, 0.5, 1.0];
        let mut out = vec![0.0; solver.n_out()];
        let mut work = vec![0.0; solver.n_work()];
        assert!(solver.solve(&arg, &mut out, &mut work));

        // Verify residuals at root < 1e-12.
        let r0 = out[0] * out[0] + out[1] - arg[2];
        let r1 = (arg[3] * out[0]).exp() - out[1] - arg[4];
        assert!(r0.abs() < 1e-12, "r0={r0}");
        assert!(r1.abs() < 1e-12, "r1={r1}");

        // Verify exact IFT VJP against central finite differences!
        let g_out = [1.3, -0.7];
        let mut g_in = vec![0.0; arg.len()];
        solver.vjp(&work, &g_out, &mut g_in);
        // Gradient w.r.t. initial guess y_guess must be identically 0.
        assert_eq!(g_in[0], 0.0);
        assert_eq!(g_in[1], 0.0);

        let h = 1e-6;
        for k in 2..5 {
            let mut ap = arg;
            let mut am = arg;
            ap[k] += h;
            am[k] -= h;
            let mut op = vec![0.0; 2];
            let mut om = vec![0.0; 2];
            let mut wp = vec![0.0; solver.n_work()];
            let mut wm = vec![0.0; solver.n_work()];
            assert!(solver.solve(&ap, &mut op, &mut wp));
            assert!(solver.solve(&am, &mut om, &mut wm));
            let fp = op[0] * g_out[0] + op[1] * g_out[1];
            let fm = om[0] * g_out[0] + om[1] * g_out[1];
            let fd = (fp - fm) / (2.0 * h);
            assert!(
                (g_in[k] - fd).abs() < 1e-9 * (1.0 + fd.abs()),
                "IFT VJP[{k}]: got={} fd={fd}",
                g_in[k]
            );
        }
    }

    #[test]
    fn algebra_solver_fails_closed_on_no_root_singular_jacobian_and_max_steps() {
        // 1. No real root: F(y) = y^2 + 1 = 0 -> fails closed cleanly.
        let y = Expr::slot(0);
        let no_root = build_solver(
            1,
            0,
            false,
            1e-10,
            1e-10,
            100,
            &[y.clone().square() + Expr::c(1.0)],
        );
        let mut out = vec![0.0; 1];
        let mut work = vec![0.0; no_root.n_work()];
        assert!(!no_root.solve(&[0.5], &mut out, &mut work));

        // 2. Singular Jacobian at root: F(y) = y^2 = 0 starting at y = 0.0 -> J_y(0) = 0!
        let sing = build_solver(
            1,
            1,
            true,
            1e-10,
            1e-10,
            100,
            &[y.clone().square() + Expr::c(0.0) * Expr::slot(1)],
        );
        let mut swork = vec![0.0; sing.n_work()];
        assert!(!sing.solve(&[0.0, 1.0], &mut out, &mut swork));

        // 3. Singular 2x2 Jacobian (collinear rows): [y0 + y1 - 1, 2*y0 + 2*y1 - 2].
        let y0 = Expr::slot(0);
        let y1 = Expr::slot(1);
        let collinear = build_solver(
            2,
            0,
            false,
            1e-10,
            1e-10,
            100,
            &[
                y0.clone() + y1.clone() - Expr::c(1.0),
                Expr::c(2.0) * y0 + Expr::c(2.0) * y1 - Expr::c(2.0),
            ],
        );
        let mut out2 = vec![0.0; 2];
        assert!(!collinear.solve(&[0.5, 0.5], &mut out2, &mut []));

        // 4. Non-finite initial guess / parameter -> fails closed.
        let lin = build_solver(
            1,
            1,
            true,
            1e-10,
            1e-10,
            50,
            &[Expr::slot(0) - Expr::slot(1)],
        );
        let mut lwork = vec![0.0; lin.n_work()];
        assert!(!lin.solve(&[f64::NAN, 2.0], &mut out, &mut lwork));
        assert!(!lin.solve(&[0.0, f64::INFINITY], &mut out, &mut lwork));

        // 5. Max steps exceeded: F(y) = y^3 - 1000 starting far away with max_steps = 1.
        let slow = build_solver(
            1,
            0,
            false,
            1e-12,
            1e-12,
            1,
            &[Expr::slot(0) * Expr::slot(0) * Expr::slot(0) - Expr::c(1000.0)],
        );
        assert!(!slow.solve(&[0.1], &mut out, &mut []));

        // 6. Short output/work buffers fail closed without panicking.
        let mut empty_out = Vec::new();
        let mut empty_work = Vec::new();
        assert!(!lin.solve(&[0.0, 2.0], &mut empty_out, &mut lwork));
        assert!(!lin.solve(&[0.0, 2.0], &mut out, &mut empty_work));
        let mut g_in = vec![0.0; 2];
        lin.vjp(&empty_work, &empty_out, &mut g_in);

        // 7. Pre-compiled active_params mismatch rejected by algebra_solver_compiled.
        let mut outer = NativeDensityBuilder::over_reals(1);
        let p_slot = Expr::slot(0);
        let sys_inactive = {
            let sys_b = NativeDensityBuilder::over_reals(2);
            let res = Expr::slot(0) - Expr::slot(1);
            sys_b
                .finish_algebra_system(1, 1, false, &[res])
                .expect("compile inactive system")
        };
        assert!(
            outer
                .algebra_solver_compiled(1e-10, 1e-10, 50, &[Expr::c(1.0)], &[p_slot], sys_inactive)
                .is_err(),
            "algebra_solver_compiled must reject active_params mismatch"
        );
    }

    #[test]
    fn algebra_solver_no_false_convergence_on_tiny_backtracking_step() {
        // F(y) = 1e-8 * (exp(20 * y) - 1), exact root y* = 0.0.
        // At y0 = -0.6: |F(y0)| ≈ 1e-8 <= f_tol (1e-6), while the unscaled Newton step is
        // ~+8137 >> rel_tol (1e-2). Armijo backtracking must shrink alpha without declaring
        // false convergence on a tiny damped step `alpha * step <= rel_tol`.
        let y = Expr::slot(0);
        let residual = Expr::c(1e-8) * ((Expr::c(20.0) * y).exp() - Expr::c(1.0));

        // With max_steps = 1, the damped step cannot converge -> must fail closed (not falsely succeed).
        let one_step = build_solver(1, 0, false, 1e-2, 1e-6, 1, std::slice::from_ref(&residual));
        let mut out = [0.0_f64];
        assert!(
            !one_step.solve(&[-0.6], &mut out, &mut []),
            "tiny Armijo backtracking step must not falsely declare convergence (got y={})",
            out[0]
        );

        // With sufficient budget, Newton continues past backtracking to the true root y* = 0.0.
        let full = build_solver(1, 0, false, 1e-10, 1e-12, 100, &[residual]);
        assert!(full.solve(&[-0.6], &mut out, &mut []));
        assert!(
            out[0].abs() < 1e-8,
            "expected convergence to true root y*=0.0, got {}",
            out[0]
        );
    }
}
