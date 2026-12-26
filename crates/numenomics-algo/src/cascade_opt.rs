//! Cascade `optimum` engine: big-valley basin surrogate + IPOP-CMA-ES + projected quasi-Newton /
//! kink / pattern polish + sound certified branch-and-bound.
//!
//! Pure-Rust port of `apin/contenders_cascade/opt_contender.py` (portable to `wasm32`: no OS threads,
//! no `std::time`, no I/O; all randomness from the counter-based Philox-4x32-10 [`Substream`]).
//! Every budget is an *evaluation* budget (the Python wall-clock checkpoints become evaluation
//! fractions), so runs are bit-reproducible across hosts.
//!
//! Pipeline ([`cascade_minimize`]):
//!
//! 1. **Certificate warm-up** (interval oracle or Lipschitz constant): a short best-first
//!    branch-and-bound pass yields a sound lower bound before the search starts, so the search can
//!    stop *only* once `best_f - lower_bound <= target_gap` against a sound bound (no premature exit
//!    on a missing or stale bound).
//! 2. **Multistart basin census** (gradient mode): stratified starts descended by projected BFGS;
//!    Boender–Rinnooy Kan Bayesian stopping on landscapes with few basins.
//! 3. **Big-valley surrogate**: a rotation-invariant isotropic quadratic `c + a ||x - m||^2` refit on
//!    the nearest local minima seeds the next descent; trust-region rounds with smoothed-gradient
//!    probes until two consecutive rounds fail to improve.
//! 4. **IPOP-CMA-ES** (full covariance via `faer` symmetric eigendecomposition; separable CMA-ES for
//!    `dim > 100`) with restarts on stagnation and doubling population, strictly inside `max_evals`.
//! 5. **Polish**: projected BFGS to `1e-11` projected gradient, exact golden-section steepest-descent
//!    ray searches for cone-shaped (kinked) minima, and an adaptive coordinate pattern search.
//! 6. **Certified B&B** continuation: best-first box splitting along the longest relative axis,
//!    parents retained until both children carry valid bounds, pruning only when `lb > ub`, and the
//!    reported bound `next_down^2(min(best_f, active, frozen, pruned))`. The leaves always partition
//!    the box, so `lower_bound <= global_min` whenever the interval oracle / Lipschitz constant is valid.

#![allow(
    // NaN-aware guards such as `!(x > 0.0)` are deliberate.
    clippy::neg_cmp_op_on_partial_ord,
    clippy::manual_midpoint,
    clippy::excessive_precision,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::needless_range_loop,
    clippy::float_cmp,
    clippy::suboptimal_flops
)]

use core::cmp::Ordering;
use core::fmt;
use std::collections::BinaryHeap;

use faer::diag::Diag;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor::{
    LltRegularization, cholesky_in_place, cholesky_in_place_scratch,
};
use faer::linalg::evd::{ComputeEigenvectors, self_adjoint_evd, self_adjoint_evd_scratch};
use faer::linalg::matmul::matmul;
use faer::linalg::triangular_solve::{
    solve_lower_triangular_in_place, solve_upper_triangular_in_place,
};
use faer::{Accum, Mat, MatMut, MatRef, Par, Spec};
use numenomics_core::rng::{PhaseDomain, Substream};
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Objective oracle. Only [`OptOracle::eval_f`] is required; the optional methods return `None`
/// when unsupported (a C-ABI binding maps each method to one nullable function pointer).
pub trait OptOracle {
    /// Objective value `f(x)` (non-finite values are treated as `+inf`).
    fn eval_f(&mut self, x: &[f64]) -> f64;

    /// Value and exact gradient (written into `grad`), or `None` when no gradient is available.
    fn eval_grad(&mut self, _x: &[f64], _grad: &mut [f64]) -> Option<f64> {
        None
    }

    /// Sound enclosure `(lower, upper)` of `f` over the box `[lo, hi]`, or `None` when unsupported.
    fn eval_interval(&mut self, _lo: &[f64], _hi: &[f64]) -> Option<(f64, f64)> {
        None
    }
}

/// Value-only closure oracle.
pub struct FnOracle<F: FnMut(&[f64]) -> f64>(pub F);

impl<F: FnMut(&[f64]) -> f64> fmt::Debug for FnOracle<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("FnOracle(..)")
    }
}

impl<F: FnMut(&[f64]) -> f64> OptOracle for FnOracle<F> {
    fn eval_f(&mut self, x: &[f64]) -> f64 {
        (self.0)(x)
    }
}

/// Closure oracle with exact gradient: `fg(x, grad) -> f(x)` (fills `grad`).
pub struct FnGradOracle<F: FnMut(&[f64], &mut [f64]) -> f64>(pub F);

impl<F: FnMut(&[f64], &mut [f64]) -> f64> fmt::Debug for FnGradOracle<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("FnGradOracle(..)")
    }
}

impl<F: FnMut(&[f64], &mut [f64]) -> f64> OptOracle for FnGradOracle<F> {
    fn eval_f(&mut self, x: &[f64]) -> f64 {
        let mut g = vec![0.0; x.len()];
        (self.0)(x, &mut g)
    }
    fn eval_grad(&mut self, x: &[f64], grad: &mut [f64]) -> Option<f64> {
        Some((self.0)(x, grad))
    }
}

fn default_true() -> bool {
    true
}

/// Optimizer configuration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CascadeOptConfig {
    /// Dimension.
    pub dim: usize,
    /// Box lower bounds.
    pub lower: Vec<f64>,
    /// Box upper bounds.
    pub upper: Vec<f64>,
    /// Hard cap on objective evaluations (`eval_f` and `eval_grad` each count one).
    pub max_evals: usize,
    /// Hard cap on interval-oracle calls.
    #[serde(default = "default_max_interval")]
    pub max_interval_evals: usize,
    /// Root Philox seed.
    #[serde(default)]
    pub seed: u64,
    /// Stop once a sound certificate shows `best_f - lower_bound <= target_gap`.
    #[serde(default = "default_gap")]
    pub target_gap: f64,
    /// Global Lipschitz constant (Euclidean) enabling the Lipschitz B&B certificate.
    #[serde(default)]
    pub lipschitz_constant: Option<f64>,
    /// Use [`OptOracle::eval_interval`] for the interval B&B certificate.
    #[serde(default)]
    pub has_interval_oracle: bool,
    /// Use [`OptOracle::eval_grad`] when available (else central finite differences).
    #[serde(default = "default_true")]
    pub use_gradient: bool,
    /// Verify the published gradient against central differences before trusting it.
    #[serde(default = "default_true")]
    pub check_gradient: bool,
    /// Optional feasible starting point evaluated before search and B&B (seeds `best_f`).
    #[serde(default)]
    pub initial_x: Option<Vec<f64>>,
}

fn default_max_interval() -> usize {
    200_000
}

fn default_gap() -> f64 {
    1e-8
}

impl CascadeOptConfig {
    /// Configuration for a box with defaults for everything else.
    #[must_use]
    pub fn new(lower: Vec<f64>, upper: Vec<f64>, max_evals: usize) -> Self {
        Self {
            dim: lower.len(),
            lower,
            upper,
            max_evals,
            max_interval_evals: default_max_interval(),
            seed: 0,
            target_gap: default_gap(),
            lipschitz_constant: None,
            has_interval_oracle: false,
            use_gradient: true,
            check_gradient: true,
            initial_x: None,
        }
    }
}

/// Optimizer result.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CascadeOptResult {
    /// Best point found (inside the box).
    pub best_x: Vec<f64>,
    /// Objective at `best_x` (an achieved value: an upper bound on the global minimum).
    pub best_f: f64,
    /// Sound lower bound on the global minimum (`-inf` without a certificate).
    pub lower_bound: f64,
    /// `best_f - lower_bound` (`+inf` without a certificate).
    pub gap: f64,
    /// `true` iff a sound certificate reached `gap <= target_gap`.
    pub certified: bool,
    /// Objective evaluations used.
    pub n_evals: usize,
    /// Interval-oracle calls used.
    pub n_interval_evals: usize,
    /// Whether the exact gradient was trusted.
    pub used_exact_gradient: bool,
}

/// Configuration errors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OptError {
    /// Invalid configuration.
    InvalidConfig(String),
}

impl fmt::Display for OptError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(m) => write!(f, "invalid optimizer config: {m}"),
        }
    }
}

impl std::error::Error for OptError {}

// ---------------------------------------------------------------------------
// Objective gateway
// ---------------------------------------------------------------------------

/// Why a stage had to stop early.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stop {
    /// `max_evals` spent.
    Budget,
    /// Sound certificate reached `target_gap`.
    Gap,
}

type R<T> = Result<T, Stop>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GradMode {
    Exact,
    FiniteDiff,
}

/// Single gateway to the oracle: budget-checked BEFORE every call, incumbent tracked.
struct Objective<'a, O: OptOracle + ?Sized> {
    oracle: &'a mut O,
    lo: Vec<f64>,
    hi: Vec<f64>,
    n_evals: usize,
    max_evals: usize,
    best_x: Vec<f64>,
    best_f: f64,
    mode: GradMode,
    fd_h: f64,
    lower_bound: f64,
    target_gap: f64,
    n_interval: usize,
    max_interval: usize,
    /// Set when a stage refused a multi-evaluation step the remaining budget cannot cover.
    exhausted: bool,
}

#[inline]
fn upper_gap(best_f: f64, lower_bound: f64) -> f64 {
    if !(best_f.is_finite() && lower_bound.is_finite()) {
        return f64::INFINITY;
    }
    if best_f <= lower_bound {
        return 0.0;
    }
    // Knuth TwoSum error-free transformation: `best_f - lower_bound == s + err` in exact real
    // arithmetic (when `s` is finite), so stepping up by 1 ULP iff `err > 0` yields a strictly
    // sound IEEE-754 upward-rounded optimality gap.
    let b_neg = -lower_bound;
    let s = best_f + b_neg;
    if !s.is_finite() {
        return f64::INFINITY;
    }
    let bb = s - best_f;
    let err = (best_f - (s - bb)) + (b_neg - bb);
    if err > 0.0 { s.next_up() } else { s }
}

impl<O: OptOracle + ?Sized> Objective<'_, O> {
    fn dim(&self) -> usize {
        self.lo.len()
    }

    fn remaining(&self) -> usize {
        self.max_evals.saturating_sub(self.n_evals)
    }

    fn gap_reached(&self) -> bool {
        self.target_gap.is_finite()
            && self.best_f.is_finite()
            && self.lower_bound.is_finite()
            && upper_gap(self.best_f, self.lower_bound) <= self.target_gap
    }

    fn check(&self) -> R<()> {
        if self.gap_reached() {
            return Err(Stop::Gap);
        }
        if self.exhausted || self.n_evals >= self.max_evals {
            return Err(Stop::Budget);
        }
        Ok(())
    }

    fn track(&mut self, x: &[f64], f: f64) {
        if f < self.best_f
            && x.len() == self.lo.len()
            && (0..x.len()).all(|i| x[i] >= self.lo[i] && x[i] <= self.hi[i])
        {
            self.best_f = f;
            self.best_x.copy_from_slice(x);
        }
    }

    fn v(&mut self, x: &[f64]) -> R<f64> {
        self.check()?;
        self.n_evals += 1;
        let f = self.oracle.eval_f(x);
        if !f.is_finite() {
            return Ok(f64::INFINITY);
        }
        self.track(x, f);
        Ok(f)
    }

    fn raw_vg(&mut self, x: &[f64], g: &mut [f64]) -> R<Option<f64>> {
        self.check()?;
        self.n_evals += 1;
        let Some(f) = self.oracle.eval_grad(x, g) else {
            // No gradient support: nothing was evaluated, so nothing is charged.
            self.n_evals -= 1;
            return Ok(None);
        };
        if f.is_finite() {
            self.track(x, f);
        }
        Ok(Some(f))
    }

    fn vg(&mut self, x: &[f64], g: &mut [f64]) -> R<f64> {
        if self.mode == GradMode::FiniteDiff {
            return self.vg_fd(x, g);
        }
        match self.raw_vg(x, g)? {
            Some(f) if f.is_finite() && g.iter().all(|v| v.is_finite()) => Ok(f),
            Some(_) => {
                g.fill(0.0);
                Ok(f64::INFINITY)
            }
            None => {
                self.mode = GradMode::FiniteDiff;
                self.vg_fd(x, g)
            }
        }
    }

    fn vg_fd(&mut self, x: &[f64], g: &mut [f64]) -> R<f64> {
        let d = self.dim();
        if self.remaining() < 1 + 2 * d {
            // A partial finite-difference gradient is useless: refuse up-front.
            self.exhausted = true;
            return Err(Stop::Budget);
        }
        let f = self.v(x)?;
        let mut xp = x.to_vec();
        for i in 0..d {
            let up = (x[i] + self.fd_h).min(self.hi[i]);
            let dn = (x[i] - self.fd_h).max(self.lo[i]);
            xp[i] = up;
            let fp = self.v(&xp)?;
            xp[i] = dn;
            let fm = self.v(&xp)?;
            xp[i] = x[i];
            g[i] = if up > dn { (fp - fm) / (up - dn) } else { 0.0 };
        }
        if !f.is_finite() || g.iter().any(|v| !v.is_finite()) {
            g.fill(0.0);
            return Ok(f64::INFINITY);
        }
        Ok(f)
    }

    fn interval(&mut self, lo: &[f64], hi: &[f64]) -> Option<(f64, f64)> {
        if self.n_interval >= self.max_interval {
            return None;
        }
        self.n_interval += 1;
        match self.oracle.eval_interval(lo, hi) {
            Some((l, u)) if !l.is_nan() && l < f64::INFINITY && (u.is_nan() || u >= l) => {
                Some((l, if u.is_nan() { f64::INFINITY } else { u }))
            }
            _ => None,
        }
    }

    fn clip(&self, x: &mut [f64]) {
        for i in 0..x.len() {
            x[i] = x[i].clamp(self.lo[i], self.hi[i]);
        }
    }

    /// Central-difference directional-derivative check of the published gradient.
    fn check_gradient(&mut self, rng: &mut Substream) -> R<bool> {
        let d = self.dim();
        let span: Vec<f64> = (0..d).map(|i| self.hi[i] - self.lo[i]).collect();
        let max_span = span.iter().copied().fold(0.0, f64::max);
        let min_span = span.iter().copied().fold(f64::INFINITY, f64::min);
        let h = (1e-6 * max_span).min(0.05 * min_span);
        if !(h > 0.0 && h.is_finite()) {
            return Ok(true);
        }
        let affordable = 3.min(self.remaining() / 2 / 3);
        let mut g = vec![0.0; d];
        let mut v = vec![0.0; d];
        for _ in 0..affordable {
            let x: Vec<f64> = (0..d)
                .map(|i| self.lo[i] + (0.1 + 0.8 * rng.uniform_f64()) * span[i])
                .collect();
            rng.fill_normal_f64(&mut v);
            let nv = norm(&v).max(1e-300);
            for e in &mut v {
                *e /= nv;
            }
            let Some(f0) = self.raw_vg(&x, &mut g)? else {
                return Ok(false);
            };
            let xp: Vec<f64> = (0..d).map(|i| x[i] + h * v[i]).collect();
            let xm: Vec<f64> = (0..d).map(|i| x[i] - h * v[i]).collect();
            let fp = self.v(&xp)?;
            let fm = self.v(&xm)?;
            let fd = (fp - fm) / (2.0 * h);
            let an = dot(&g, &v);
            if !(fd.is_finite() && an.is_finite()) {
                continue;
            }
            let tol = 1e-4 * (fd.abs() + an.abs()) + 1e-13 * f0.abs().max(1.0) / h;
            if (fd - an).abs() > tol + 1e-6 {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, v| m.max(v.abs()))
}

// ---------------------------------------------------------------------------
// Local solvers
// ---------------------------------------------------------------------------

struct Local {
    x: Vec<f64>,
    f: f64,
    g: Vec<f64>,
    converged: bool,
}

/// Newton step length along `dir` from one secant curvature probe.
fn first_step<O: OptOracle + ?Sized>(
    obj: &mut Objective<'_, O>,
    x: &[f64],
    g: &[f64],
    dir: &[f64],
    max_span: f64,
) -> R<f64> {
    let dn = norm(dir);
    if dn == 0.0 {
        return Ok(0.0);
    }
    let cap = 0.1 * max_span / dn;
    let eps = (1e-4 * max_span).min(0.5 * cap * dn) / dn;
    let mut xp: Vec<f64> = (0..x.len()).map(|i| x[i] + eps * dir[i]).collect();
    obj.clip(&mut xp);
    let mut gp = vec![0.0; x.len()];
    let _ = obj.vg(&xp, &mut gp)?;
    let step: Vec<f64> = (0..x.len()).map(|i| xp[i] - x[i]).collect();
    let yv: Vec<f64> = (0..x.len()).map(|i| gp[i] - g[i]).collect();
    let curv = dot(&yv, &step) / dot(&step, &step).max(1e-300);
    if curv.is_finite() && curv != 0.0 {
        Ok(cap.min(-dot(g, dir) / (curv.abs() * dn * dn)))
    } else {
        Ok(cap)
    }
}

/// Projected quasi-Newton descent on the box (dense BFGS inverse Hessian, Armijo backtracking).
fn proj_bfgs<O: OptOracle + ?Sized>(
    obj: &mut Objective<'_, O>,
    x0: &[f64],
    maxiter: usize,
    gtol: f64,
    start: Option<(f64, Vec<f64>)>,
) -> R<Local> {
    let n = obj.dim();
    let lo = obj.lo.clone();
    let hi = obj.hi.clone();
    let mut x = x0.to_vec();
    obj.clip(&mut x);
    let (mut f, mut g) = if let Some((f0, g0)) = start {
        (f0, g0)
    } else {
        let mut g = vec![0.0; n];
        let f = obj.vg(&x, &mut g)?;
        (f, g)
    };
    let proj_grad = |x: &[f64], g: &[f64]| -> Vec<f64> {
        (0..n)
            .map(|i| x[i] - (x[i] - g[i]).clamp(lo[i], hi[i]))
            .collect()
    };
    if !f.is_finite() {
        return Ok(Local {
            x,
            f,
            g,
            converged: false,
        });
    }
    let max_span = (0..n).map(|i| hi[i] - lo[i]).fold(0.0, f64::max);
    let mut h_inv: Option<Vec<f64>> = None;
    let mut stall = 0;
    let mut bound = vec![false; n];
    let mut dir = vec![0.0; n];
    let mut xn = vec![0.0; n];
    let mut gn = vec![0.0; n];
    let mut fnew;
    for _ in 0..maxiter {
        let on_box = (0..n).any(|i| x[i] <= lo[i] || x[i] >= hi[i]);
        let pg = if on_box {
            for i in 0..n {
                bound[i] = (x[i] <= lo[i] && g[i] > 0.0) || (x[i] >= hi[i] && g[i] < 0.0);
            }
            proj_grad(&x, &g)
        } else {
            bound.fill(false);
            g.clone()
        };
        if max_abs(&pg) <= gtol {
            return Ok(Local {
                x,
                f,
                g,
                converged: true,
            });
        }
        let mut alpha;
        if let Some(h) = &h_inv {
            let gq: Vec<f64> = (0..n).map(|i| if bound[i] { 0.0 } else { g[i] }).collect();
            for i in 0..n {
                dir[i] = if bound[i] {
                    0.0
                } else {
                    -(0..n).map(|j| h[i * n + j] * gq[j]).sum::<f64>()
                };
            }
            alpha = 1.0;
        } else {
            for i in 0..n {
                dir[i] = if bound[i] { 0.0 } else { -g[i] };
            }
            alpha = first_step(obj, &x, &g, &dir, max_span)?;
        }
        let mut gd = dot(&g, &dir);
        if !(gd < 0.0) {
            for i in 0..n {
                dir[i] = if bound[i] { 0.0 } else { -g[i] };
            }
            gd = dot(&g, &dir);
            h_inv = None;
            alpha = first_step(obj, &x, &g, &dir, max_span)?;
            if !(gd < 0.0) {
                break;
            }
        }
        let mut accepted = false;
        fnew = f64::INFINITY;
        for _ in 0..40 {
            for i in 0..n {
                xn[i] = (x[i] + alpha * dir[i]).clamp(lo[i], hi[i]);
            }
            let dphi: f64 = (0..n).map(|i| g[i] * (xn[i] - x[i])).sum();
            if dphi == 0.0 {
                break;
            }
            fnew = obj.vg(&xn, &mut gn)?;
            if fnew <= f + 1e-4 * dphi {
                accepted = true;
                break;
            }
            let denom = 2.0 * (fnew - f - dphi);
            if fnew < f64::INFINITY && denom > 0.0 {
                alpha *= (-dphi / denom).clamp(0.1, 0.5);
            } else {
                alpha *= 0.25;
            }
        }
        if !accepted {
            if h_inv.is_some() {
                h_inv = None;
                continue;
            }
            break;
        }
        let step: Vec<f64> = (0..n).map(|i| xn[i] - x[i]).collect();
        let y: Vec<f64> = (0..n).map(|i| gn[i] - g[i]).collect();
        let sy = dot(&step, &y);
        let yy = dot(&y, &y);
        if sy > 1e-12 * (dot(&step, &step) * yy).sqrt() {
            let h = h_inv.get_or_insert_with(|| {
                let mut m = vec![0.0; n * n];
                for i in 0..n {
                    m[i * n + i] = sy / yy;
                }
                m
            });
            let hy: Vec<f64> = (0..n)
                .map(|i| (0..n).map(|j| h[i * n + j] * y[j]).sum())
                .collect();
            let coef = (sy + dot(&y, &hy)) / (sy * sy);
            for i in 0..n {
                let ui = coef * step[i] - hy[i] / sy;
                for j in 0..n {
                    h[i * n + j] += ui * step[j] - step[i] * hy[j] / sy;
                }
            }
        }
        let small = f - fnew <= 1e-16 * f.abs().max(1.0);
        x.copy_from_slice(&xn);
        g.copy_from_slice(&gn);
        f = fnew;
        if small {
            stall += 1;
            if stall >= 4 {
                break;
            }
        } else {
            stall = 0;
        }
    }
    let converged = max_abs(&proj_grad(&x, &g)) <= gtol;
    Ok(Local { x, f, g, converged })
}

/// Golden-section minimization of `f(clip(x + t d))` over `t in [0, t_hi]` (handles kinks).
fn ray_min<O: OptOracle + ?Sized>(
    obj: &mut Objective<'_, O>,
    x: &[f64],
    f: f64,
    dir: &[f64],
    t_hi: f64,
) -> R<(Vec<f64>, f64)> {
    let gr = 0.5 * (5.0_f64.sqrt() - 1.0);
    let n = x.len();
    let point = |obj: &Objective<'_, O>, t: f64| -> Vec<f64> {
        let mut p: Vec<f64> = (0..n).map(|i| x[i] + t * dir[i]).collect();
        obj.clip(&mut p);
        p
    };
    let (mut a, mut b) = (0.0, t_hi);
    let mut c = b - gr * (b - a);
    let mut e = a + gr * (b - a);
    let mut fc = obj.v(&point(obj, c))?;
    let mut fe = obj.v(&point(obj, e))?;
    for _ in 0..70 {
        if b - a <= 1e-15 * b.max(1.0) {
            break;
        }
        if fc <= fe {
            b = e;
            e = c;
            fe = fc;
            c = b - gr * (b - a);
            fc = obj.v(&point(obj, c))?;
        } else {
            a = c;
            c = e;
            fc = fe;
            e = a + gr * (b - a);
            fe = obj.v(&point(obj, e))?;
        }
    }
    let (t, ft) = if fc <= fe { (c, fc) } else { (e, fe) };
    if ft < f {
        Ok((point(obj, t), ft))
    } else {
        Ok((x.to_vec(), f))
    }
}

/// Exact steepest-descent ray searches for minima where the gradient does not vanish.
fn kink_polish<O: OptOracle + ?Sized>(
    obj: &mut Objective<'_, O>,
    x0: Vec<f64>,
    f0: f64,
    g0: Vec<f64>,
    rounds: usize,
    inner_qn: bool,
) -> R<(Vec<f64>, f64, bool)> {
    let base_h = obj.fd_h;
    let res = kink_polish_inner(obj, x0, f0, g0, rounds, inner_qn);
    obj.fd_h = base_h;
    res
}

fn kink_polish_inner<O: OptOracle + ?Sized>(
    obj: &mut Objective<'_, O>,
    mut x: Vec<f64>,
    mut f: f64,
    mut g: Vec<f64>,
    rounds: usize,
    inner_qn: bool,
) -> R<(Vec<f64>, f64, bool)> {
    let n = x.len();
    let base_h = obj.fd_h;
    let span_max = (0..n).map(|i| obj.hi[i] - obj.lo[i]).fold(0.0, f64::max);
    let mut t_last: Option<f64> = None;
    for _ in 0..rounds {
        let pg: Vec<f64> = (0..n)
            .map(|i| x[i] - (x[i] - g[i]).clamp(obj.lo[i], obj.hi[i]))
            .collect();
        let gn = norm(&pg);
        if gn <= 1e-300 || !gn.is_finite() {
            break;
        }
        let dir: Vec<f64> = pg.iter().map(|v| -v / gn).collect();
        let t_hi = match t_last {
            None => span_max.min((4.0 * f.abs() / gn).max(1e-6)),
            Some(t) => span_max.min((4.0 * t).max(1e-15 * span_max)),
        };
        let (xn, fnew) = ray_min(obj, &x, f, &dir, t_hi)?;
        if fnew >= f - 1e-15 * f.abs().max(1.0) {
            break;
        }
        let t = norm(&(0..n).map(|i| xn[i] - x[i]).collect::<Vec<_>>());
        t_last = Some(t);
        x = xn;
        if obj.mode == GradMode::FiniteDiff {
            obj.fd_h = base_h.min((1e-4 * t).max(1e-15 * span_max));
        }
        f = obj.vg(&x, &mut g)?;
        if inner_qn {
            let loc = proj_bfgs(obj, &x, 30, 1e-12, Some((f, g.clone())))?;
            x = loc.x;
            f = loc.f;
            g = loc.g;
        }
    }
    let converged = t_last.is_some_and(|t| t <= 1e-11 * span_max);
    Ok((x, f, converged))
}

/// Adaptive coordinate pattern search (value-only; robust on cones and kinks).
fn pattern_search<O: OptOracle + ?Sized>(
    obj: &mut Objective<'_, O>,
    mut x: Vec<f64>,
    mut f: f64,
    rel_step: f64,
    max_evals: usize,
) -> R<(Vec<f64>, f64)> {
    let n = x.len();
    let span: Vec<f64> = (0..n).map(|i| obj.hi[i] - obj.lo[i]).collect();
    let mut step: Vec<f64> = span.iter().map(|s| rel_step * s).collect();
    let start = obj.n_evals;
    let mut xt = x.clone();
    while obj.n_evals - start < max_evals {
        if (0..n).all(|i| step[i] <= 1e-15 * span[i].max(1e-300)) {
            break;
        }
        for i in 0..n {
            if step[i] <= 1e-15 * span[i] {
                continue;
            }
            let mut improved = false;
            for sgn in [1.0, -1.0] {
                xt.copy_from_slice(&x);
                xt[i] = (x[i] + sgn * step[i]).clamp(obj.lo[i], obj.hi[i]);
                if xt[i] == x[i] {
                    continue;
                }
                let ft = obj.v(&xt)?;
                if ft < f {
                    x.copy_from_slice(&xt);
                    f = ft;
                    improved = true;
                    break;
                }
            }
            if improved {
                step[i] *= 2.0;
            } else {
                step[i] *= 0.5;
            }
        }
    }
    Ok((x, f))
}

fn polish<O: OptOracle + ?Sized>(obj: &mut Objective<'_, O>, x: &[f64]) -> R<(Vec<f64>, f64)> {
    let n = x.len();
    if obj.mode == GradMode::FiniteDiff {
        let mut g = vec![0.0; n];
        let f = obj.vg(x, &mut g)?;
        let (x, f, conv) = kink_polish(obj, x.to_vec(), f, g, 60, false)?;
        if conv {
            return Ok((x, f));
        }
        let budget = (40 * n).min(obj.remaining() / 4);
        return pattern_search(obj, x, f, 1e-6, budget);
    }
    let loc = proj_bfgs(obj, x, 400, 1e-11, None)?;
    if loc.converged {
        return Ok((loc.x, loc.f));
    }
    let f_before = loc.f;
    let (x, f, conv) = kink_polish(obj, loc.x, loc.f, loc.g, 12, true)?;
    if conv || f < f_before - 1e-12 * f_before.abs().max(1.0) {
        return Ok((x, f));
    }
    // Fallback value-only pattern search only if ray searches made no progress.
    let budget = (40 * n).min(obj.remaining() / 4);
    pattern_search(obj, x, f, 1e-6, budget)
}

// ---------------------------------------------------------------------------
// Stage 1+2: basin census, Boender–Rinnooy Kan stopping, big-valley surrogate
// ---------------------------------------------------------------------------

/// Distinct local minima found so far.
struct Pool {
    xs: Vec<Vec<f64>>,
    fs: Vec<f64>,
    n_starts: usize,
    travel: Vec<f64>,
    tol: f64,
}

impl Pool {
    fn new(span: &[f64]) -> Self {
        Self {
            xs: Vec::new(),
            fs: Vec::new(),
            n_starts: 0,
            travel: Vec::new(),
            tol: 1e-4 * span.iter().copied().fold(f64::INFINITY, f64::min),
        }
    }

    fn add(&mut self, x: &[f64], f: f64) {
        self.n_starts += 1;
        if !f.is_finite() {
            return;
        }
        for (i, xi) in self.xs.iter_mut().enumerate() {
            let dev = xi
                .iter()
                .zip(x)
                .fold(0.0, |m: f64, (a, b)| m.max((a - b).abs()));
            if dev < self.tol {
                if f < self.fs[i] {
                    xi.copy_from_slice(x);
                    self.fs[i] = f;
                }
                return;
            }
        }
        self.xs.push(x.to_vec());
        self.fs.push(f);
    }

    /// Expected number of basins `w = k (N - 1) / (N - k - 2)` below `k + 0.5`.
    fn boender_done(&self) -> bool {
        let (n, k) = (self.n_starts as f64, self.xs.len() as f64);
        if n - k - 2.0 <= 0.0 {
            return false;
        }
        k * (n - 1.0) / (n - k - 2.0) < k + 0.5
    }

    fn best(&self) -> Option<(Vec<f64>, f64)> {
        let i = (0..self.fs.len()).min_by(|&a, &b| self.fs[a].total_cmp(&self.fs[b]))?;
        Some((self.xs[i].clone(), self.fs[i]))
    }
}

/// Stratified (Latin hypercube) starts over the box.
fn lhs(rng: &mut Substream, lo: &[f64], hi: &[f64], m: usize) -> Vec<Vec<f64>> {
    let d = lo.len();
    let mut pts = vec![vec![0.0; d]; m];
    let mut perm: Vec<usize> = (0..m).collect();
    for j in 0..d {
        for i in (1..m).rev() {
            let k = (rng.next_u64() % (i as u64 + 1)) as usize;
            perm.swap(i, k);
        }
        for i in 0..m {
            let u = (perm[i] as f64 + rng.uniform_f64()) / m as f64;
            pts[i][j] = lo[j] + u * (hi[j] - lo[j]);
        }
    }
    pts
}

/// Least-squares fit `f ~ c + a ||x||^2 + b.x`; centre `m = -b / (2a)` (requires `a > 0`).
fn isotropic_centre(xs: &[&Vec<f64>], fs: &[f64]) -> Option<Vec<f64>> {
    let n = xs.len();
    let d = xs.first()?.len();
    if n < d + 3 {
        return None;
    }
    let p = d + 2;
    let feat = |x: &[f64], k: usize| -> f64 {
        match k {
            0 => 1.0,
            1 => dot(x, x),
            _ => x[k - 2],
        }
    };
    // Column scaling by standard deviation (constant column unscaled).
    let mut scale = vec![1.0; p];
    for k in 1..p {
        let mean = xs.iter().map(|x| feat(x, k)).sum::<f64>() / n as f64;
        let var = xs.iter().map(|x| (feat(x, k) - mean).powi(2)).sum::<f64>() / n as f64;
        scale[k] = var.sqrt().max(1e-12);
    }
    let mut a_buf = vec![0.0; n * p];
    for (row_idx, x) in xs.iter().enumerate() {
        let dst = &mut a_buf[row_idx * p..(row_idx + 1) * p];
        dst[0] = 1.0;
        dst[1] = dot(x, x) / scale[1];
        for j in 0..d {
            dst[j + 2] = x[j] / scale[j + 2];
        }
    }
    let mut ata = Mat::<f64>::zeros(p, p);
    let mut atb = vec![0.0; p];
    let a_ref = MatRef::from_row_major_slice(&a_buf, n, p);
    let f_ref = MatRef::from_column_major_slice(fs, n, 1);
    let atb_mut = MatMut::from_column_major_slice_mut(&mut atb, p, 1);
    matmul(
        ata.as_mut(),
        Accum::Replace,
        a_ref.transpose(),
        a_ref,
        1.0,
        Par::Seq,
    );
    matmul(
        atb_mut,
        Accum::Replace,
        a_ref.transpose(),
        f_ref,
        1.0,
        Par::Seq,
    );
    let tr: f64 = (0..p).map(|i| ata[(i, i)]).sum::<f64>() / p as f64;
    for i in 0..p {
        ata[(i, i)] += 1e-12 * tr;
    }
    let coef = solve_spd(&ata, &atb)?;
    let coef: Vec<f64> = (0..p).map(|k| coef[k] / scale[k]).collect();
    let a = coef[1];
    if !(a > 0.0 && a.is_finite()) {
        return None;
    }
    let m: Vec<f64> = (0..d).map(|i| -coef[i + 2] / (2.0 * a)).collect();
    m.iter().all(|v| v.is_finite()).then_some(m)
}

fn solve_spd(a: &Mat<f64>, b: &[f64]) -> Option<Vec<f64>> {
    let n = a.nrows();
    if n == 0 {
        return Some(Vec::new());
    }
    let mut chol = a.clone();
    let mut mem = MemBuffer::new(cholesky_in_place_scratch::<f64>(
        n,
        Par::Seq,
        Spec::default(),
    ));
    cholesky_in_place(
        chol.as_mut(),
        LltRegularization::default(),
        Par::Seq,
        MemStack::new(&mut mem),
        Spec::default(),
    )
    .ok()?;
    for i in 0..n {
        let diag = chol[(i, i)];
        if !(diag > 0.0 && diag.is_finite()) {
            return None;
        }
    }
    let mut y = b.to_vec();
    let mut y_col = MatMut::from_column_major_slice_mut(&mut y, n, 1);
    solve_lower_triangular_in_place(chol.as_ref(), y_col.as_mut(), Par::Seq);
    solve_upper_triangular_in_place(chol.transpose(), y_col, Par::Seq);
    y.iter().all(|v| v.is_finite()).then_some(y)
}

fn descend<O: OptOracle + ?Sized>(
    obj: &mut Objective<'_, O>,
    pool: &mut Pool,
    x0: &[f64],
) -> R<(Vec<f64>, f64)> {
    let loc = proj_bfgs(obj, x0, 150, 1e-7, None)?;
    pool.add(&loc.x, loc.f);
    let mut xc = x0.to_vec();
    obj.clip(&mut xc);
    pool.travel.push(norm(
        &(0..xc.len()).map(|i| loc.x[i] - xc[i]).collect::<Vec<_>>(),
    ));
    Ok((loc.x, loc.f))
}

/// Compute `(tr(C), ||C||_F^2)` for `C = (1 / (m - 1)) * G_c^T G_c` where `G_c` is row-major
/// `[m, d]`, using `O(m d)` trace identity `tr(C) = ||G_c||_F^2 / (m - 1)` and cyclic Frobenius
/// duality `||C||_F^2 = ||G_c G_c^T||_F^2 / (m - 1)^2` when `m < d` (via BLAS-3 `Par::Seq`).
fn covariance_trace_and_frob_sq(gc: &[f64], m: usize, d: usize) -> (f64, f64) {
    if m < 2 || d == 0 {
        return (0.0, 0.0);
    }
    let alpha = 1.0 / (m - 1) as f64;
    let sum_sq: f64 = gc.iter().map(|&v| v * v).sum();
    let tr = alpha * sum_sq;
    if tr <= 0.0 {
        return (tr, 0.0);
    }
    let gc_ref = MatRef::from_row_major_slice(gc, m, d);
    let fro = if m < d {
        let mut gram = Mat::<f64>::zeros(m, m);
        matmul(
            gram.as_mut(),
            Accum::Replace,
            gc_ref,
            gc_ref.transpose(),
            alpha,
            Par::Seq,
        );
        let mut acc = 0.0;
        for col in 0..m {
            for row in 0..m {
                let v = gram[(row, col)];
                acc += v * v;
            }
        }
        acc
    } else {
        let mut gram = Mat::<f64>::zeros(d, d);
        matmul(
            gram.as_mut(),
            Accum::Replace,
            gc_ref.transpose(),
            gc_ref,
            alpha,
            Par::Seq,
        );
        let mut acc = 0.0;
        for col in 0..d {
            for row in 0..d {
                let v = gram[(row, col)];
                acc += v * v;
            }
        }
        acc
    };
    (tr, fro)
}

/// Antithetic Gaussian-smoothed gradient at scale `sigma`; returns the unit descent direction of
/// the smoothed objective and whether its mean is significantly non-zero.
fn smoothed_gradient<O: OptOracle + ?Sized>(
    obj: &mut Objective<'_, O>,
    x: &[f64],
    sigma: f64,
    rng: &mut Substream,
) -> R<(Vec<f64>, bool)> {
    let d = x.len();
    let n_pairs = d.max(8);
    let mut gs = vec![0.0; n_pairs * d];
    let mut u = vec![0.0; d];
    let mut xp = vec![0.0; d];
    let mut xm = vec![0.0; d];
    let mut g1 = vec![0.0; d];
    let mut g2 = vec![0.0; d];
    let mut gbar = vec![0.0; d];
    for k in 0..n_pairs {
        rng.fill_normal_f64(&mut u);
        for i in 0..d {
            xp[i] = x[i] + sigma * u[i];
            xm[i] = x[i] - sigma * u[i];
        }
        obj.clip(&mut xp);
        obj.clip(&mut xm);
        obj.vg(&xp, &mut g1)?;
        obj.vg(&xm, &mut g2)?;
        let row = &mut gs[k * d..(k + 1) * d];
        for i in 0..d {
            let val = 0.5 * (g1[i] + g2[i]);
            row[i] = val;
            gbar[i] += val;
        }
    }
    let inv_n = 1.0 / n_pairs as f64;
    for v in &mut gbar {
        *v *= inv_n;
    }
    let nrm = norm(&gbar);
    if nrm == 0.0 || !nrm.is_finite() {
        return Ok((vec![0.0; d], false));
    }
    for k in 0..n_pairs {
        let row = &mut gs[k * d..(k + 1) * d];
        for i in 0..d {
            row[i] -= gbar[i];
        }
    }
    let unit: Vec<f64> = gbar.iter().map(|v| v / nrm).collect();
    let (tr, fro) = covariance_trace_and_frob_sq(&gs, n_pairs, d);
    if tr <= 0.0 {
        return Ok((unit, true));
    }
    let k_eff = (tr * tr / fro.max(1e-300)).max(1.0);
    let t_stat = n_pairs as f64 * nrm * nrm / tr;
    Ok((unit, t_stat > 1.0 + 4.0 * (2.0 / k_eff).sqrt()))
}

/// Returns `settled` (the stopping evidence was met).
fn basin_search<O: OptOracle + ?Sized>(
    obj: &mut Objective<'_, O>,
    rng: &mut Substream,
    search_budget: usize,
) -> R<bool> {
    let lo = obj.lo.clone();
    let hi = obj.hi.clone();
    let d = lo.len();
    let span: Vec<f64> = (0..d).map(|i| hi[i] - lo[i]).collect();
    let span_norm = norm(&span);
    let mut pool = Pool::new(&span);
    let n0 = 12.max(3 * d / 2);
    for x0 in lhs(rng, &lo, &hi, n0) {
        descend(obj, &mut pool, &x0)?;
    }
    // Few basins so far and cheap descents: keep sampling until the unobserved basin volume
    // estimate is tiny (skip when descents are expensive valleys like ill-conditioned Rosenbrock).
    let census_evals = obj.n_evals;
    let ext_limit = obj.n_evals.saturating_add((search_budget / 6).min(600));
    while pool.boender_done() && census_evals <= 60 * n0 && obj.n_evals < ext_limit {
        let (n, k) = (pool.n_starts as f64, pool.xs.len() as f64);
        if k * (k + 1.0) / (n * (n - 1.0)) < 1e-4 {
            break;
        }
        for x0 in lhs(rng, &lo, &hi, 16) {
            if obj.n_evals >= ext_limit {
                break;
            }
            descend(obj, &mut pool, &x0)?;
        }
    }
    let mut escape_only =
        pool.boender_done() || (pool.xs.len() < d + 3 && pool.xs.len() * 2 <= pool.n_starts);
    let Some((mut x_best, mut f_best)) = pool.best() else {
        return Ok(false);
    };
    let mut travel = pool.travel.clone();
    travel.sort_by(f64::total_cmp);
    let spacing = travel[travel.len() / 2].max(1e-9 * span_norm);
    let mut dists: Vec<f64> = pool
        .xs
        .iter()
        .map(|x| norm(&(0..d).map(|i| x[i] - x_best[i]).collect::<Vec<_>>()))
        .collect();
    dists.sort_by(f64::total_cmp);
    let mut rho = (0.5 * dists[dists.len() / 2]).min(2.0 * spacing);
    let rho_floor = 1e-6 * span_norm;
    let mut no_improve = 0;
    let mut n_round = if escape_only { 0 } else { 4.max(d / 4) };
    let mut u = vec![0.0; d];
    for _ in 0..400 {
        let dist: Vec<f64> = pool
            .xs
            .iter()
            .map(|x| norm(&(0..d).map(|i| x[i] - x_best[i]).collect::<Vec<_>>()))
            .collect();
        let n_min = d + 6;
        let mut near: Vec<usize> = (0..pool.xs.len())
            .filter(|&i| dist[i] <= 2.0 * rho)
            .collect();
        if near.len() < n_min {
            let mut order: Vec<usize> = (0..pool.xs.len()).collect();
            order.sort_by(|&a, &b| dist[a].total_cmp(&dist[b]));
            order.truncate(n_min);
            near = order;
        }
        let mut cands: Vec<Vec<f64>> = Vec::new();
        if !escape_only {
            let xs: Vec<&Vec<f64>> = near.iter().map(|&i| &pool.xs[i]).collect();
            let fs: Vec<f64> = near.iter().map(|&i| pool.fs[i]).collect();
            if let Some(mut m) = isotropic_centre(&xs, &fs) {
                obj.clip(&mut m);
                cands.push(m);
            }
        }
        let (g_dir, significant) =
            smoothed_gradient(obj, &x_best, spacing / (d as f64).sqrt(), rng)?;
        if significant {
            for t in [0.5, 1.0, 2.0, 4.0] {
                let mut c: Vec<f64> = (0..d).map(|i| x_best[i] - t * spacing * g_dir[i]).collect();
                obj.clip(&mut c);
                cands.push(c);
            }
        }
        let n_guided = cands.len();
        let n_rand = if no_improve == 0 {
            n_round
        } else {
            n_round / 2
        };
        for _ in 0..n_rand {
            rng.fill_normal_f64(&mut u);
            let r = rng.uniform_f64().powf(1.0 / d as f64) / norm(&u).max(1e-300);
            let mut c: Vec<f64> = (0..d).map(|i| x_best[i] + rho * r * u[i]).collect();
            obj.clip(&mut c);
            cands.push(c);
        }
        let mut improved = false;
        for (i_c, x0) in cands.iter().enumerate() {
            if improved && i_c >= n_guided {
                break;
            }
            let (xc, fc) = descend(obj, &mut pool, x0)?;
            if fc < f_best - 1e-12 * f_best.abs().max(1.0) {
                let step = norm(&(0..d).map(|i| xc[i] - x_best[i]).collect::<Vec<_>>());
                x_best = xc;
                f_best = fc;
                improved = true;
                rho = rho.max(step);
            }
        }
        if improved {
            no_improve = 0;
            if escape_only {
                escape_only = false;
                n_round = 4.max(d / 4);
            }
        } else if escape_only {
            return Ok(true);
        } else {
            no_improve += 1;
            rho *= 0.5;
            if no_improve >= 2 || rho < rho_floor {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

// ---------------------------------------------------------------------------
// Stage 3: IPOP-CMA-ES
// ---------------------------------------------------------------------------

/// Symmetric eigendecomposition `C = B diag(D^2) B^T` via explicit `Par::Seq` `faer` EVD
/// (returns `(B row-major, D)`).
fn sym_eigen(cov: &[f64], n: usize) -> Option<(Vec<f64>, Vec<f64>)> {
    let m = Mat::from_fn(n, n, |i, j| {
        if i >= j {
            cov[i * n + j]
        } else {
            cov[j * n + i]
        }
    });
    let mut s_diag = Diag::<f64>::zeros(n);
    let mut u = Mat::<f64>::zeros(n, n);
    let mut mem = MemBuffer::new(self_adjoint_evd_scratch::<f64>(
        n,
        ComputeEigenvectors::Yes,
        Par::Seq,
        Spec::default(),
    ));
    self_adjoint_evd(
        m.as_ref(),
        s_diag.as_mut(),
        Some(u.as_mut()),
        Par::Seq,
        MemStack::new(&mut mem),
        Spec::default(),
    )
    .ok()?;
    let s = s_diag.column_vector();
    let mut b = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            b[i * n + j] = u[(i, j)];
        }
    }
    let dv = (0..n).map(|k| s[k].max(1e-30).sqrt()).collect();
    Some((b, dv))
}

/// IPOP-CMA-ES on the box-normalized problem (full covariance; separable for `n > 100`).
fn cmaes_ipop<O: OptOracle + ?Sized>(
    obj: &mut Objective<'_, O>,
    rng: &mut Substream,
    x_start: &[f64],
    search_budget: usize,
) -> R<()> {
    const HANDOFF_SIGMA: f64 = 1e-3;
    let lo = obj.lo.clone();
    let hi = obj.hi.clone();
    let n = lo.len();
    let nf = n as f64;
    let separable = n > 100;
    let span: Vec<f64> = (0..n).map(|i| hi[i] - lo[i]).collect();
    let lam0 = 4 + (3.0 * nf.ln()) as usize;
    let checkpoints: Vec<usize> = [0.25, 0.75]
        .iter()
        .map(|c| (c * search_budget as f64) as usize)
        .collect();
    let mut cp_idx = checkpoints
        .iter()
        .take_while(|&&c| obj.n_evals >= c)
        .count();
    let mut last_cp_best = obj.best_f;
    let mut restart = 0u32;
    let mut xu = vec![0.0; n];
    let mut xr = vec![0.0; n];
    let mut xe = vec![0.0; n];
    loop {
        let lam = lam0 << restart.min(12);
        let mu = lam / 2;
        let mut w: Vec<f64> = (1..=mu)
            .map(|i| (mu as f64 + 0.5).ln() - (i as f64).ln())
            .collect();
        let ws: f64 = w.iter().sum();
        for v in &mut w {
            *v /= ws;
        }
        let mueff = 1.0 / w.iter().map(|v| v * v).sum::<f64>();
        let cc = (4.0 + mueff / nf) / (nf + 4.0 + 2.0 * mueff / nf);
        let cs = (mueff + 2.0) / (nf + mueff + 5.0);
        let mut c1 = 2.0 / ((nf + 1.3).powi(2) + mueff);
        let mut cmu =
            (1.0 - c1).min(2.0 * (mueff - 2.0 + 1.0 / mueff) / ((nf + 2.0).powi(2) + mueff));
        if separable {
            let boost = (nf + 2.0) / 3.0;
            c1 = (c1 * boost).min(0.5);
            cmu = (cmu * boost).min(1.0 - c1);
        }
        let damps = 1.0 + 2.0 * (((mueff - 1.0) / (nf + 1.0)).sqrt() - 1.0).max(0.0) + cs;
        let chi_n = nf.sqrt() * (1.0 - 1.0 / (4.0 * nf) + 1.0 / (21.0 * nf * nf));
        let mut mean: Vec<f64> = if restart == 0 {
            (0..n).map(|i| (x_start[i] - lo[i]) / span[i]).collect()
        } else {
            (0..n).map(|_| rng.uniform_f64()).collect()
        };
        let mut sigma = 0.3;
        let mut pc = vec![0.0; n];
        let mut ps = vec![0.0; n];
        let mut cov = vec![0.0; n * n];
        let mut bm = vec![0.0; n * n];
        let mut bd = vec![0.0; n * n];
        for i in 0..n {
            cov[i * n + i] = 1.0;
            bm[i * n + i] = 1.0;
            bd[i * n + i] = 1.0;
        }
        let mut dv = vec![1.0; n];
        let mut eigen_generation = 0usize;
        let mut generation = 0usize;
        let mut hist: Vec<f64> = Vec::new();
        let mut stagnated = false;
        let mut run_best = f64::INFINITY;
        let mut zs = vec![0.0; lam * n];
        let mut ys = vec![0.0; lam * n];
        let mut y_w = vec![0.0; mu * n];
        let mut fit = vec![0.0; lam];
        loop {
            generation += 1;
            rng.fill_normal_f64(&mut zs);
            if separable {
                for k in 0..lam {
                    let z = &zs[k * n..(k + 1) * n];
                    let y = &mut ys[k * n..(k + 1) * n];
                    for i in 0..n {
                        y[i] = dv[i] * z[i];
                    }
                }
            } else {
                // Batched BLAS-3 sampling: Y = Z * BD^T (`Par::Seq`).
                let zs_ref = MatRef::from_row_major_slice(&zs, lam, n);
                let bd_ref = MatRef::from_row_major_slice(&bd, n, n);
                let ys_mut = MatMut::from_row_major_slice_mut(&mut ys, lam, n);
                matmul(
                    ys_mut,
                    Accum::Replace,
                    zs_ref,
                    bd_ref.transpose(),
                    1.0,
                    Par::Seq,
                );
            }
            for k in 0..lam {
                let y = &ys[k * n..(k + 1) * n];
                for i in 0..n {
                    xu[i] = mean[i] + sigma * y[i];
                    xr[i] = xu[i].clamp(0.0, 1.0);
                    xe[i] = lo[i] + xr[i] * span[i];
                }
                let fv = obj.v(&xe)?;
                let pen: f64 = (0..n).map(|i| (xu[i] - xr[i]).powi(2)).sum();
                fit[k] = if fv.is_finite() {
                    fv + 1e3 * pen * (1.0 + fv.abs())
                } else {
                    f64::INFINITY
                };
            }
            let mut order: Vec<usize> = (0..lam).collect();
            order.sort_by(|&a, &b| fit[a].total_cmp(&fit[b]));
            run_best = run_best.min(fit[order[0]]);
            let old_mean = mean.clone();
            let mut ymean = vec![0.0; n];
            for (r, &k) in order.iter().take(mu).enumerate() {
                for i in 0..n {
                    ymean[i] += w[r] * ys[k * n + i];
                }
            }
            for i in 0..n {
                mean[i] = old_mean[i] + sigma * ymean[i];
            }
            // C^{-1/2} ymean = B diag(1/D) B^T ymean.
            let cinv_y: Vec<f64> = if separable {
                (0..n).map(|i| ymean[i] / dv[i]).collect()
            } else {
                let bt_y: Vec<f64> = (0..n)
                    .map(|j| (0..n).map(|i| bm[i * n + j] * ymean[i]).sum::<f64>() / dv[j])
                    .collect();
                (0..n)
                    .map(|i| (0..n).map(|j| bm[i * n + j] * bt_y[j]).sum())
                    .collect()
            };
            let csq = (cs * (2.0 - cs) * mueff).sqrt();
            for i in 0..n {
                ps[i] = (1.0 - cs) * ps[i] + csq * cinv_y[i];
            }
            let ps_norm = norm(&ps);
            let hsig = ps_norm / (1.0 - (1.0 - cs).powi(2 * generation as i32)).sqrt() / chi_n
                < 1.4 + 2.0 / (nf + 1.0);
            let ccq = (cc * (2.0 - cc) * mueff).sqrt();
            for i in 0..n {
                pc[i] = (1.0 - cc) * pc[i] + if hsig { ccq * ymean[i] } else { 0.0 };
            }
            let delta_h = if hsig { 0.0 } else { cc * (2.0 - cc) };
            if separable {
                for i in 0..n {
                    let rank_mu: f64 = order
                        .iter()
                        .take(mu)
                        .enumerate()
                        .map(|(r, &k)| w[r] * ys[k * n + i] * ys[k * n + i])
                        .sum();
                    let c = (1.0 - c1 - cmu) * cov[i * n + i]
                        + c1 * (pc[i] * pc[i] + delta_h * cov[i * n + i])
                        + cmu * rank_mu;
                    cov[i * n + i] = c;
                    dv[i] = c.max(1e-30).sqrt();
                }
            } else {
                let cov_scale = 1.0 - c1 - cmu + c1 * delta_h;
                for a in 0..n {
                    let pca = c1 * pc[a];
                    let row = &mut cov[a * n..(a + 1) * n];
                    for b in 0..n {
                        row[b] = cov_scale * row[b] + pca * pc[b];
                    }
                }
                // BLAS-3 rank-mu covariance update: C += Y_w^T Y_w (`Par::Seq`).
                for (r, &k) in order.iter().take(mu).enumerate() {
                    let sw = (cmu * w[r]).max(0.0).sqrt();
                    let yk = &ys[k * n..(k + 1) * n];
                    let dst = &mut y_w[r * n..(r + 1) * n];
                    for a in 0..n {
                        dst[a] = sw * yk[a];
                    }
                }
                if mu > 0 {
                    let yw_ref = MatRef::from_row_major_slice(&y_w, mu, n);
                    let cov_mut = MatMut::from_row_major_slice_mut(&mut cov, n, n);
                    matmul(
                        cov_mut,
                        Accum::Add,
                        yw_ref.transpose(),
                        yw_ref,
                        1.0,
                        Par::Seq,
                    );
                }
                for a in 0..n {
                    for b in 0..a {
                        let avg = f64::midpoint(cov[a * n + b], cov[b * n + a]);
                        cov[a * n + b] = avg;
                        cov[b * n + a] = avg;
                    }
                }
            }
            sigma *= ((cs / damps) * (ps_norm / chi_n - 1.0)).exp();
            if !separable
                && (generation - eigen_generation) as f64 > lam as f64 / (c1 + cmu) / nf / 10.0
            {
                eigen_generation = generation;
                if let Some((b, d)) = sym_eigen(&cov, n) {
                    bm = b;
                    dv = d;
                    for i in 0..n {
                        for j in 0..n {
                            bd[i * n + j] = bm[i * n + j] * dv[j];
                        }
                    }
                }
            }
            hist.push(run_best);
            let dmax = dv.iter().copied().fold(0.0, f64::max);
            let dmin = dv.iter().copied().fold(f64::INFINITY, f64::min);
            let width = sigma * dmax;
            let window = 10 + (30.0 * nf / lam as f64) as usize;
            // Evaluation checkpoints: stop when nothing improved since the previous checkpoint
            // (never abort run 0 before one full adaptation window has completed).
            while cp_idx < checkpoints.len() && obj.n_evals >= checkpoints[cp_idx] {
                cp_idx += 1;
                if (restart > 0 || generation > window)
                    && obj.best_f >= last_cp_best - 1e-12 * last_cp_best.abs().max(1.0)
                {
                    let bx = obj.best_x.clone();
                    polish(obj, &bx)?;
                    return Ok(());
                }
                last_cp_best = obj.best_f;
            }
            if hist.len() > window
                && hist[hist.len() - 1 - window] - hist[hist.len() - 1]
                    <= 1e-9 * hist[hist.len() - 1].abs().max(1.0)
                && width > HANDOFF_SIGMA
            {
                stagnated = true;
                break;
            }
            if width < HANDOFF_SIGMA || dmax > 1e7 * dmin || !width.is_finite() {
                break;
            }
        }
        let bx = obj.best_x.clone();
        polish(obj, &bx)?;
        if !stagnated {
            return Ok(());
        }
        restart += 1;
    }
}

// ---------------------------------------------------------------------------
// Certified branch-and-bound
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
enum BoundMode {
    Interval,
    Lipschitz(f64),
}

#[derive(Debug)]
struct BoxNode {
    lb: f64,
    tie: u64,
    lo: Vec<f64>,
    hi: Vec<f64>,
}

impl PartialEq for BoxNode {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for BoxNode {}
impl PartialOrd for BoxNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for BoxNode {
    /// Reversed so that [`BinaryHeap`] pops the smallest lower bound first.
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .lb
            .total_cmp(&self.lb)
            .then_with(|| other.tie.cmp(&self.tie))
    }
}

/// Best-first B&B state; the active, frozen and pruned leaves always partition the root box.
struct BranchAndBound {
    mode: BoundMode,
    heap: BinaryHeap<BoxNode>,
    root_span: Vec<f64>,
    frozen_lb: f64,
    pruned_lb: f64,
    /// Best valid upper bound on the global minimum from interval enclosures.
    ub: f64,
    tie: u64,
    failed: bool,
}

impl BranchAndBound {
    /// Lower bound of one box (`None` when the oracle refuses / the budget is spent).
    fn bound<O: OptOracle + ?Sized>(
        &mut self,
        obj: &mut Objective<'_, O>,
        lo: &[f64],
        hi: &[f64],
    ) -> Option<f64> {
        match self.mode {
            BoundMode::Interval => {
                let (l, u) = obj.interval(lo, hi)?;
                if u.is_finite() && u >= l {
                    self.ub = self.ub.min(u);
                }
                Some(l)
            }
            BoundMode::Lipschitz(lc) => {
                let mid: Vec<f64> = lo.iter().zip(hi).map(|(a, b)| 0.5 * (a + b)).collect();
                if obj.n_evals >= obj.max_evals {
                    return None;
                }
                // Bypass the gap stop: a bound evaluation must always complete.
                obj.n_evals += 1;
                let f = obj.oracle.eval_f(&mid);
                if !f.is_finite() {
                    return None;
                }
                obj.track(&mid, f);
                // Outward-rounded IEEE-754 upper bound on max_{x in [lo, hi]} ||x - mid||_2.
                let mut r2 = 0.0_f64;
                for i in 0..lo.len() {
                    let half = (hi[i] - mid[i]).abs().max((mid[i] - lo[i]).abs()).next_up();
                    r2 = (r2 + (half * half).next_up()).next_up();
                }
                let radius = r2.sqrt().next_up();
                let margin = (lc * radius).next_up();
                Some((f - margin).next_down())
            }
        }
    }

    fn new<O: OptOracle + ?Sized>(mode: BoundMode, obj: &mut Objective<'_, O>) -> Self {
        let lo = obj.lo.clone();
        let hi = obj.hi.clone();
        let mut bnb = Self {
            mode,
            heap: BinaryHeap::new(),
            root_span: (0..lo.len()).map(|i| hi[i] - lo[i]).collect(),
            frozen_lb: f64::INFINITY,
            pruned_lb: f64::INFINITY,
            ub: f64::INFINITY,
            tie: 0,
            failed: false,
        };
        match bnb.bound(obj, &lo, &hi) {
            Some(lb) => {
                if matches!(mode, BoundMode::Interval) && obj.remaining() >= 1 && !obj.gap_reached()
                {
                    let mid: Vec<f64> = lo.iter().zip(&hi).map(|(a, b)| 0.5 * (a + b)).collect();
                    let _ = obj.v(&mid);
                }
                bnb.heap.push(BoxNode { lb, tie: 0, lo, hi });
            }
            None => bnb.failed = true,
        }
        bnb
    }

    fn upper(&self, best_f: f64) -> f64 {
        best_f.min(self.ub)
    }

    /// Sound lower bound over all leaves (`-inf` if the root could not be bounded).
    fn lower_bound(&self, best_f: f64) -> f64 {
        if self.failed {
            return f64::NEG_INFINITY;
        }
        let active = self.heap.peek().map_or(f64::INFINITY, |b| b.lb);
        // Leaves (active U frozen U pruned) always partition the root box; never fabricate
        // a certificate solely from `best_f` without a finite leaf partition bound.
        let leaf_lb = active.min(self.frozen_lb).min(self.pruned_lb);
        if !leaf_lb.is_finite() {
            return f64::NEG_INFINITY;
        }
        let lb = leaf_lb.min(best_f).min(self.ub);
        if lb.is_finite() {
            lb.next_down().next_down()
        } else {
            f64::NEG_INFINITY
        }
    }

    /// Expand up to `max_steps` boxes; publishes the bound into `obj.lower_bound`.
    fn run<O: OptOracle + ?Sized>(&mut self, obj: &mut Objective<'_, O>, max_steps: usize) {
        if self.failed {
            return;
        }
        for _ in 0..max_steps {
            let ub = self.upper(obj.best_f);
            let Some(top) = self.heap.peek() else {
                break;
            };
            if top.lb > ub {
                let b = self.heap.pop().map_or(f64::INFINITY, |b| b.lb);
                self.pruned_lb = self.pruned_lb.min(b);
                continue;
            }
            if obj.target_gap.is_finite()
                && obj.best_f.is_finite()
                && top.lb.is_finite()
                && upper_gap(obj.best_f, top.lb) <= obj.target_gap
            {
                break;
            }
            let Some(node) = self.heap.pop() else {
                break;
            };
            let width: Vec<f64> = (0..node.lo.len())
                .map(|i| node.hi[i] - node.lo[i])
                .collect();
            if width.iter().copied().fold(0.0, f64::max) <= 1e-12 {
                self.frozen_lb = self.frozen_lb.min(node.lb);
                continue;
            }
            let k = (0..width.len())
                .max_by(|&a, &b| {
                    (width[a] / self.root_span[a]).total_cmp(&(width[b] / self.root_span[b]))
                })
                .unwrap_or(0);
            let mid = 0.5 * (node.lo[k] + node.hi[k]);
            if !(node.lo[k] < mid && mid < node.hi[k]) {
                self.frozen_lb = self.frozen_lb.min(node.lb);
                continue;
            }
            let mut l_hi = node.hi.clone();
            l_hi[k] = mid;
            let mut r_lo = node.lo.clone();
            r_lo[k] = mid;
            let lb_l = self.bound(obj, &node.lo, &l_hi);
            let lb_r = lb_l.and_then(|_| self.bound(obj, &r_lo, &node.hi));
            let (Some(lb_l), Some(lb_r)) = (lb_l, lb_r) else {
                // Keep the parent: its bound stays valid until both children have one.
                self.frozen_lb = self.frozen_lb.min(node.lb);
                break;
            };
            for (c_lo, c_hi, c_lb) in [(node.lo.clone(), l_hi, lb_l), (r_lo, node.hi.clone(), lb_r)]
            {
                let c_lb = c_lb.max(node.lb);
                if c_lb > self.upper(obj.best_f) {
                    self.pruned_lb = self.pruned_lb.min(c_lb);
                    continue;
                }
                if matches!(self.mode, BoundMode::Interval)
                    && obj.remaining() >= 1
                    && !obj.gap_reached()
                    && (!obj.best_f.is_finite() || self.tie.is_multiple_of(16))
                {
                    let mid: Vec<f64> =
                        c_lo.iter().zip(&c_hi).map(|(a, b)| 0.5 * (a + b)).collect();
                    let _ = obj.v(&mid);
                }
                self.tie += 1;
                self.heap.push(BoxNode {
                    lb: c_lb,
                    tie: self.tie,
                    lo: c_lo,
                    hi: c_hi,
                });
            }
        }
        obj.lower_bound = obj.lower_bound.max(self.lower_bound(obj.best_f));
    }
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

fn validate(config: &CascadeOptConfig) -> Result<(), OptError> {
    let d = config.dim;
    if d == 0 || config.lower.len() != d || config.upper.len() != d {
        return Err(OptError::InvalidConfig(
            "dim must be positive and match lower / upper".into(),
        ));
    }
    if config
        .lower
        .iter()
        .zip(&config.upper)
        .any(|(a, b)| !(a.is_finite() && b.is_finite() && b > a))
    {
        return Err(OptError::InvalidConfig(
            "bounds must be finite with upper > lower".into(),
        ));
    }
    if config.max_evals == 0 {
        return Err(OptError::InvalidConfig("max_evals must be positive".into()));
    }
    if let Some(l) = config.lipschitz_constant
        && !(l.is_finite() && l >= 0.0)
    {
        return Err(OptError::InvalidConfig(
            "lipschitz_constant must be finite and non-negative".into(),
        ));
    }
    if !(config.target_gap >= 0.0) {
        return Err(OptError::InvalidConfig(
            "target_gap must be non-negative".into(),
        ));
    }
    if let Some(ref x0) = config.initial_x
        && (x0.len() != d || x0.iter().any(|v| !v.is_finite()))
    {
        return Err(OptError::InvalidConfig(
            "initial_x must have length dim with finite entries".into(),
        ));
    }
    Ok(())
}

fn search<O: OptOracle + ?Sized>(
    obj: &mut Objective<'_, O>,
    rng: &mut Substream,
    search_budget: usize,
) -> R<()> {
    let mut settled = false;
    if obj.mode == GradMode::Exact {
        settled = basin_search(obj, rng, search_budget)?;
    }
    if !settled {
        let start = if obj.best_f.is_finite() {
            obj.best_x.clone()
        } else {
            (0..obj.dim())
                .map(|i| 0.5 * (obj.lo[i] + obj.hi[i]))
                .collect()
        };
        cmaes_ipop(obj, rng, &start, search_budget)?;
    }
    let bx = obj.best_x.clone();
    polish(obj, &bx)?;
    Ok(())
}

/// Certified global minimization of `oracle` over the box in `config`.
///
/// `lower_bound <= global_min` holds whenever the interval enclosures / Lipschitz constant supplied
/// are valid; `best_f` is always an achieved objective value, so `lower_bound <= f* <= best_f`.
///
/// # Errors
/// [`OptError::InvalidConfig`] for inconsistent bounds, a zero budget, or an invalid Lipschitz
/// constant / target gap.
pub fn cascade_minimize<O: OptOracle + ?Sized>(
    oracle: &mut O,
    config: &CascadeOptConfig,
) -> Result<CascadeOptResult, OptError> {
    validate(config)?;
    let d = config.dim;
    let lo = config.lower.clone();
    let hi = config.upper.clone();
    let max_span = (0..d).map(|i| hi[i] - lo[i]).fold(0.0, f64::max);
    let mut rng = Substream::new(config.seed, PhaseDomain::Production, 0x0C0F_FEE5, 0);
    let mut obj = Objective {
        oracle,
        best_x: (0..d).map(|i| 0.5 * (lo[i] + hi[i])).collect(),
        lo,
        hi,
        n_evals: 0,
        max_evals: config.max_evals,
        best_f: f64::INFINITY,
        mode: if config.use_gradient {
            GradMode::Exact
        } else {
            GradMode::FiniteDiff
        },
        fd_h: 6e-6 * max_span,
        lower_bound: f64::NEG_INFINITY,
        target_gap: config.target_gap,
        n_interval: 0,
        max_interval: config.max_interval_evals,
        exhausted: false,
    };

    // Seed incumbent from optional initial_x before B&B warm-up so pruning starts immediately.
    if let Some(ref x0) = config.initial_x {
        let mut init = x0.clone();
        obj.clip(&mut init);
        let _ = obj.v(&init);
    }

    // Certificate warm-up (sound bound before the search; never relied on unless finite).
    let mode = if config.has_interval_oracle {
        Some(BoundMode::Interval)
    } else {
        config.lipschitz_constant.map(BoundMode::Lipschitz)
    };
    // Lipschitz bounds spend objective evaluations: reserve half the budget for them.
    let reserve = if matches!(mode, Some(BoundMode::Lipschitz(_))) {
        config.max_evals / 2
    } else {
        0
    };
    let mut bnb = mode.map(|m| BranchAndBound::new(m, &mut obj));
    if obj.remaining() > 0 {
        if let Some(b) = bnb.as_mut() {
            b.run(&mut obj, 64);
        }

        // Gradient availability / trust.
        if obj.mode == GradMode::Exact && !obj.gap_reached() {
            let trusted = if config.check_gradient {
                matches!(obj.check_gradient(&mut rng), Ok(true))
            } else {
                let mut g = vec![0.0; d];
                let x = obj.best_x.clone();
                matches!(obj.raw_vg(&x, &mut g), Ok(Some(_)))
            };
            if !trusted {
                obj.mode = GradMode::FiniteDiff;
            }
        }

        // Primal search inside the non-reserved budget.
        let full_budget = obj.max_evals;
        obj.max_evals = full_budget - reserve;
        let search_budget = obj.max_evals;
        let _ = search(&mut obj, &mut rng, search_budget);
        obj.max_evals = full_budget;
        obj.exhausted = false;
    }

    // Certificate continuation.
    if let Some(b) = bnb.as_mut() {
        let before = obj.best_f;
        b.run(&mut obj, usize::MAX);
        if obj.best_f < before && !obj.gap_reached() {
            let bx = obj.best_x.clone();
            let _ = polish(&mut obj, &bx);
        }
        obj.lower_bound = obj.lower_bound.max(b.lower_bound(obj.best_f));
    }
    let mut best_x = obj.best_x.clone();
    obj.clip(&mut best_x);
    let best_f = obj.best_f;
    let lower_bound = if obj.lower_bound.is_finite() && best_f.is_finite() {
        obj.lower_bound.min(best_f.next_down().next_down())
    } else if obj.lower_bound.is_finite() {
        obj.lower_bound
    } else {
        f64::NEG_INFINITY
    };
    let gap = upper_gap(best_f, lower_bound);
    let certified = best_f.is_finite()
        && lower_bound.is_finite()
        && config.target_gap.is_finite()
        && gap <= config.target_gap;
    Ok(CascadeOptResult {
        best_x,
        best_f,
        lower_bound,
        gap,
        certified,
        n_evals: obj.n_evals,
        n_interval_evals: obj.n_interval,
        used_exact_gradient: obj.mode == GradMode::Exact,
    })
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Random orthogonal matrix (Gram–Schmidt on Philox normals), row-major.
    fn rotation(d: usize, seed: u64) -> Vec<f64> {
        let mut r = Substream::new(seed, PhaseDomain::Pilot, 1, 0);
        let mut q = vec![0.0; d * d];
        for i in 0..d {
            let mut v = vec![0.0; d];
            r.fill_normal_f64(&mut v);
            for k in 0..i {
                let p: f64 = (0..d).map(|j| v[j] * q[k * d + j]).sum();
                for j in 0..d {
                    v[j] -= p * q[k * d + j];
                }
            }
            let nv = norm(&v);
            for j in 0..d {
                q[i * d + j] = v[j] / nv;
            }
        }
        q
    }

    /// `f(x) = F(R (x - o))` with exact chain-rule gradient.
    struct Rotated<F: Fn(&[f64], &mut [f64]) -> f64> {
        r: Vec<f64>,
        o: Vec<f64>,
        f: F,
    }

    impl<F: Fn(&[f64], &mut [f64]) -> f64> OptOracle for Rotated<F> {
        fn eval_f(&mut self, x: &[f64]) -> f64 {
            let mut g = vec![0.0; x.len()];
            self.eval_grad(x, &mut g).unwrap_or(f64::INFINITY)
        }
        fn eval_grad(&mut self, x: &[f64], grad: &mut [f64]) -> Option<f64> {
            let d = x.len();
            let y: Vec<f64> = (0..d)
                .map(|i| (0..d).map(|j| self.r[i * d + j] * (x[j] - self.o[j])).sum())
                .collect();
            let mut gy = vec![0.0; d];
            let f = (self.f)(&y, &mut gy);
            for j in 0..d {
                grad[j] = (0..d).map(|i| self.r[i * d + j] * gy[i]).sum();
            }
            Some(f)
        }
    }

    fn rastrigin(y: &[f64], g: &mut [f64]) -> f64 {
        let tau = 2.0 * core::f64::consts::PI;
        let mut f = 10.0 * y.len() as f64;
        for i in 0..y.len() {
            f += y[i] * y[i] - 10.0 * (tau * y[i]).cos();
            g[i] = 2.0 * y[i] + 10.0 * tau * (tau * y[i]).sin();
        }
        f
    }

    fn ackley(y: &[f64], g: &mut [f64]) -> f64 {
        let tau = 2.0 * core::f64::consts::PI;
        let d = y.len() as f64;
        let r = (y.iter().map(|v| v * v).sum::<f64>() / d).sqrt();
        let c = y.iter().map(|v| (tau * v).cos()).sum::<f64>() / d;
        let e1 = (-0.2 * r).exp();
        let e2 = c.exp();
        for i in 0..y.len() {
            let dr = if r > 0.0 { y[i] / (d * r) } else { 0.0 };
            g[i] = 4.0 * e1 * dr + e2 * tau * (tau * y[i]).sin() / d;
        }
        -20.0 * e1 - e2 + 20.0 + core::f64::consts::E
    }

    fn rosenbrock(y: &[f64], g: &mut [f64]) -> f64 {
        // Shifted so the minimum sits at y = 0: z = y + 1.
        let n = y.len();
        g.fill(0.0);
        let mut f = 0.0;
        for i in 0..n - 1 {
            let (a, b) = (y[i] + 1.0, y[i + 1] + 1.0);
            f += 100.0 * (b - a * a).powi(2) + (1.0 - a).powi(2);
            g[i] += -400.0 * a * (b - a * a) - 2.0 * (1.0 - a);
            g[i + 1] += 200.0 * (b - a * a);
        }
        f
    }

    fn sphere(y: &[f64], g: &mut [f64]) -> f64 {
        for i in 0..y.len() {
            g[i] = 2.0 * y[i];
        }
        y.iter().map(|v| v * v).sum()
    }

    fn run_rotated(
        f: fn(&[f64], &mut [f64]) -> f64,
        half: f64,
        seed: u64,
        max_evals: usize,
    ) -> CascadeOptResult {
        let d = 20;
        let mut r = Substream::new(seed, PhaseDomain::Pilot, 2, 0);
        let o: Vec<f64> = (0..d)
            .map(|_| 0.2 * half * (2.0 * r.uniform_f64() - 1.0))
            .collect();
        let mut oracle = Rotated {
            r: rotation(d, seed),
            o,
            f,
        };
        let mut cfg = CascadeOptConfig::new(vec![-half; d], vec![half; d], max_evals);
        cfg.seed = seed;
        cascade_minimize(&mut oracle, &cfg).unwrap()
    }

    #[test]
    fn sphere_and_rosenbrock_20d_rotated() {
        let res = run_rotated(sphere, 5.0, 1, 50_000);
        assert!(res.best_f < 1e-10, "{res:?}");
        let res = run_rotated(rosenbrock, 5.0, 2, 200_000);
        assert!(res.best_f < 1e-4, "{res:?}");
        assert!(res.n_evals <= 200_000);
    }

    #[test]
    fn rastrigin_20d_rotated() {
        let res = run_rotated(rastrigin, 5.12, 3, 400_000);
        assert!(res.best_f < 1e-4, "{} {}", res.best_f, res.n_evals);
        assert!(res.n_evals <= 400_000);
    }

    #[test]
    fn ackley_20d_rotated() {
        let res = run_rotated(ackley, 32.768, 4, 400_000);
        assert!(res.best_f < 1e-4, "{} {}", res.best_f, res.n_evals);
        assert!(res.n_evals <= 400_000);
    }

    #[test]
    fn value_only_mode_respects_budget() {
        let d = 5;
        let mut calls = 0usize;
        let mut oracle = FnOracle(|x: &[f64]| {
            calls += 1;
            x.iter().map(|v| (v - 0.3).abs()).sum::<f64>()
        });
        let cfg = CascadeOptConfig::new(vec![-2.0; d], vec![2.0; d], 20_000);
        let res = cascade_minimize(&mut oracle, &cfg).unwrap();
        assert!(res.best_f < 1e-6, "{res:?}");
        assert!(res.n_evals <= 20_000);
        assert!(!res.used_exact_gradient);
        assert_eq!(res.lower_bound, f64::NEG_INFINITY);
        assert!(!res.certified);
        let _ = &oracle;
        assert_eq!(calls, res.n_evals);
    }

    /// Six-hump camel with a natural / mean-value interval extension.
    struct Camel;

    fn sq_range(lo: f64, hi: f64) -> (f64, f64) {
        if lo >= 0.0 {
            (lo * lo, hi * hi)
        } else if hi <= 0.0 {
            (hi * hi, lo * lo)
        } else {
            (0.0, (lo * lo).max(hi * hi))
        }
    }

    fn mul_range(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
        let p = [a.0 * b.0, a.0 * b.1, a.1 * b.0, a.1 * b.1];
        (
            p.iter().copied().fold(f64::INFINITY, f64::min),
            p.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        )
    }

    impl OptOracle for Camel {
        fn eval_f(&mut self, x: &[f64]) -> f64 {
            let (a, b) = (x[0], x[1]);
            (4.0 - 2.1 * a * a + a.powi(4) / 3.0) * a * a + a * b + (-4.0 + 4.0 * b * b) * b * b
        }
        fn eval_grad(&mut self, x: &[f64], g: &mut [f64]) -> Option<f64> {
            let (a, b) = (x[0], x[1]);
            g[0] = 8.0 * a - 8.4 * a.powi(3) + 2.0 * a.powi(5) + b;
            g[1] = a - 8.0 * b + 16.0 * b.powi(3);
            Some(self.eval_f(x))
        }
        fn eval_interval(&mut self, lo: &[f64], hi: &[f64]) -> Option<(f64, f64)> {
            // Rewrite in powers: 4a^2 - 2.1 a^4 + a^6/3 + ab - 4b^2 + 4b^4 with exact even powers.
            let a2 = sq_range(lo[0], hi[0]);
            let b2 = sq_range(lo[1], hi[1]);
            let a4 = (a2.0 * a2.0, a2.1 * a2.1);
            let a6 = (a4.0 * a2.0, a4.1 * a2.1);
            let b4 = (b2.0 * b2.0, b2.1 * b2.1);
            let ab = mul_range((lo[0], hi[0]), (lo[1], hi[1]));
            let mut l = 4.0 * a2.0 - 2.1 * a4.1 + a6.0 / 3.0 + ab.0 - 4.0 * b2.1 + 4.0 * b4.0;
            let mut u = 4.0 * a2.1 - 2.1 * a4.0 + a6.1 / 3.0 + ab.1 - 4.0 * b2.0 + 4.0 * b4.1;
            // Mean-value (centred) form f(c) + G(X) (X - c) with the natural interval gradient
            // (odd powers are monotone): second-order tight near minima. Intersect both enclosures.
            let odd = |lo: f64, hi: f64, k: i32| (lo.powi(k), hi.powi(k));
            let (a1, b1) = ((lo[0], hi[0]), (lo[1], hi[1]));
            let (a3, a5, b3) = (
                odd(lo[0], hi[0], 3),
                odd(lo[0], hi[0], 5),
                odd(lo[1], hi[1], 3),
            );
            let g0 = (
                8.0 * a1.0 - 8.4 * a3.1 + 2.0 * a5.0 + b1.0,
                8.0 * a1.1 - 8.4 * a3.0 + 2.0 * a5.1 + b1.1,
            );
            let g1 = (
                a1.0 - 8.0 * b1.1 + 16.0 * b3.0,
                a1.1 - 8.0 * b1.0 + 16.0 * b3.1,
            );
            let c = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])];
            let fc = self.eval_f(&c);
            let r = [0.5 * (hi[0] - lo[0]), 0.5 * (hi[1] - lo[1])];
            let spread = g0.0.abs().max(g0.1.abs()) * r[0] + g1.0.abs().max(g1.1.abs()) * r[1];
            l = l.max(fc - spread);
            u = u.min(fc + spread);
            // Outward rounding margin.
            let m = 1e-12 * (l.abs() + u.abs() + 1.0);
            Some((l - m, u + m))
        }
    }

    const CAMEL_MIN: f64 = -1.031_628_453_489_877;

    #[test]
    fn interval_branch_and_bound_certifies_without_false_certificates() {
        for seed in 0..4 {
            let mut cfg = CascadeOptConfig::new(vec![-3.0, -2.0], vec![3.0, 2.0], 20_000);
            cfg.has_interval_oracle = true;
            cfg.target_gap = 1e-6;
            cfg.seed = seed;
            let res = cascade_minimize(&mut Camel, &cfg).unwrap();
            assert!(res.lower_bound <= CAMEL_MIN, "false certificate {res:?}");
            assert!(CAMEL_MIN <= res.best_f + 1e-15, "{res:?}");
            assert!(res.certified && res.gap <= 1e-6, "{res:?}");
            assert!(res.best_f - CAMEL_MIN < 1e-9);
        }
        // Tight interval budget: still sound, just not certified to the target.
        let mut cfg = CascadeOptConfig::new(vec![-3.0, -2.0], vec![3.0, 2.0], 5_000);
        cfg.has_interval_oracle = true;
        cfg.target_gap = 1e-12;
        cfg.max_interval_evals = 40;
        let res = cascade_minimize(&mut Camel, &cfg).unwrap();
        assert!(
            res.lower_bound <= CAMEL_MIN && res.lower_bound.is_finite(),
            "{res:?}"
        );
    }

    #[test]
    fn lipschitz_branch_and_bound_is_sound_and_tight() {
        // f(x) = sum sin(3 x_i) + 0.1 |x|^2 on [-2, 2]^2; |grad| <= sqrt(2) * (3 + 0.4).
        let lc = 2.0_f64.sqrt() * 3.4;
        let f = |x: &[f64]| x.iter().map(|v| (3.0 * v).sin() + 0.1 * v * v).sum::<f64>();
        // 1-D minimum by dense scan + golden refinement (separable).
        let h = |v: f64| (3.0 * v).sin() + 0.1 * v * v;
        let mut best = (0.0, f64::INFINITY);
        for k in 0..=400_000 {
            let v = -2.0 + 4.0 * f64::from(k) / 400_000.0;
            if h(v) < best.1 {
                best = (v, h(v));
            }
        }
        let f_true = 2.0 * best.1;
        for seed in 0..3 {
            let mut cfg = CascadeOptConfig::new(vec![-2.0; 2], vec![2.0; 2], 60_000);
            cfg.lipschitz_constant = Some(lc);
            cfg.target_gap = 1e-3;
            cfg.seed = seed;
            let mut oracle = FnOracle(f);
            let res = cascade_minimize(&mut oracle, &cfg).unwrap();
            assert!(
                res.lower_bound <= f_true,
                "false certificate {res:?} vs {f_true}"
            );
            assert!(f_true <= res.best_f + 1e-9, "{res:?}");
            assert!(res.best_f - f_true < 1e-6, "{res:?}");
            assert!(res.gap <= 1e-3, "gap {res:?}");
            assert!(res.n_evals <= 60_000);
        }

        // Non-finite / failing midpoint probes must never fabricate +inf bounds or prune boxes.
        let mut cfg = CascadeOptConfig::new(vec![-1.0], vec![1.0], 500);
        cfg.lipschitz_constant = Some(1.0);
        cfg.target_gap = 1e-4;
        cfg.seed = 7;
        let mut failing_oracle = FnOracle(|x: &[f64]| {
            let v = x[0];
            if (v - (-0.5)).abs() < 1e-12 || (v - (-0.25)).abs() < 1e-12 {
                f64::INFINITY
            } else {
                (v + 0.4).abs()
            }
        });
        let res = cascade_minimize(&mut failing_oracle, &cfg).unwrap();
        assert!(
            res.lower_bound <= 0.0,
            "failing Lipschitz midpoint produced false certificate: {res:?}"
        );
    }

    #[test]
    fn invalid_config_is_rejected() {
        let mut o = FnOracle(|x: &[f64]| x[0]);
        assert!(
            cascade_minimize(&mut o, &CascadeOptConfig::new(vec![1.0], vec![0.0], 10)).is_err()
        );
        assert!(cascade_minimize(&mut o, &CascadeOptConfig::new(vec![0.0], vec![1.0], 0)).is_err());
        let mut cfg = CascadeOptConfig::new(vec![0.0], vec![1.0], 10);
        cfg.lipschitz_constant = Some(f64::NAN);
        assert!(cascade_minimize(&mut o, &cfg).is_err());
        let mut cfg2 = CascadeOptConfig::new(vec![0.0], vec![1.0], 10);
        cfg2.initial_x = Some(vec![0.5, 0.5]);
        assert!(cascade_minimize(&mut o, &cfg2).is_err());
    }

    #[test]
    fn false_certificate_adversarial_edge_cases() {
        // 1. Interval oracle returning +inf must never fabricate a certificate from best_f.
        struct PosInfInterval;
        impl OptOracle for PosInfInterval {
            fn eval_f(&mut self, x: &[f64]) -> f64 {
                (x[0] - 0.3).powi(2)
            }
            fn eval_interval(&mut self, _lo: &[f64], _hi: &[f64]) -> Option<(f64, f64)> {
                Some((f64::INFINITY, f64::INFINITY))
            }
        }
        let mut cfg = CascadeOptConfig::new(vec![-2.0], vec![2.0], 500);
        cfg.has_interval_oracle = true;
        let res = cascade_minimize(&mut PosInfInterval, &cfg).unwrap();
        assert_eq!(res.lower_bound, f64::NEG_INFINITY, "{res:?}");
        assert!(!res.certified);

        // 2. Anisotropic box must not let gradient-check probe leave [lo, hi] and corrupt best_f.
        let mut aniso = FnGradOracle(|x: &[f64], g: &mut [f64]| {
            // Minimum inside [0, 1e-7] x [-100, 100] is 0.0; outside x[0] < 0 it drops to -1e6.
            g[0] = 1.0;
            g[1] = 2.0 * x[1];
            if x[0] < 0.0 { -1e6 } else { x[0] + x[1] * x[1] }
        });
        let cfg_aniso = CascadeOptConfig::new(vec![0.0, -100.0], vec![1e-7, 100.0], 5_000);
        let res_aniso = cascade_minimize(&mut aniso, &cfg_aniso).unwrap();
        assert!(
            res_aniso.best_f >= 0.0,
            "tracked infeasible point: {res_aniso:?}"
        );
        assert!(res_aniso.best_x[0] >= 0.0 && res_aniso.best_x[0] <= 1e-7);

        // 3. initial_x B&B-only certification pass (max_evals = 1) certifies Camel tightly & soundly.
        let mut cfg_seed = CascadeOptConfig::new(vec![-3.0, -2.0], vec![3.0, 2.0], 1);
        cfg_seed.has_interval_oracle = true;
        cfg_seed.target_gap = 1e-6;
        cfg_seed.initial_x = Some(vec![0.089_842_013_100_318, -0.712_656_403_020_740]);
        let res_seed = cascade_minimize(&mut Camel, &cfg_seed).unwrap();
        assert!(
            res_seed.lower_bound <= CAMEL_MIN,
            "false cert: {res_seed:?}"
        );
        assert!(res_seed.certified && res_seed.gap <= 1e-6, "{res_seed:?}");
        assert_eq!(res_seed.n_evals, 1);
    }

    #[test]
    fn upward_rounded_gap_and_inverted_interval_soundness() {
        struct LinOracle;
        impl OptOracle for LinOracle {
            fn eval_f(&mut self, x: &[f64]) -> f64 {
                x[0]
            }
            fn eval_interval(&mut self, lo: &[f64], hi: &[f64]) -> Option<(f64, f64)> {
                Some((lo[0], hi[0]))
            }
        }
        struct InvertedOracle;
        impl OptOracle for InvertedOracle {
            fn eval_f(&mut self, x: &[f64]) -> f64 {
                x[0]
            }
            fn eval_interval(&mut self, _lo: &[f64], _hi: &[f64]) -> Option<(f64, f64)> {
                Some((1.0, 0.0))
            }
        }

        // Upward-rounded gap: f(x) = x on [-2^-55, 1], initial_x = 1, target_gap = 1.0
        // has true gap 1 + 2^-55 > 1.0 and must NOT certify; infinite target_gap with missing
        // bound must also not certify.
        let tiny_neg = -2.0_f64.powi(-55);
        let mut cfg_gap = CascadeOptConfig::new(vec![tiny_neg], vec![1.0], 1);
        cfg_gap.has_interval_oracle = true;
        cfg_gap.max_interval_evals = 1;
        cfg_gap.initial_x = Some(vec![1.0]);
        cfg_gap.target_gap = 1.0;
        let res_gap = cascade_minimize(&mut LinOracle, &cfg_gap).unwrap();
        assert!(
            !res_gap.certified && res_gap.gap > 1.0,
            "downward-rounded gap falsely certified: {res_gap:?}"
        );

        let mut cfg_inf_gap = CascadeOptConfig::new(vec![0.0], vec![1.0], 10);
        cfg_inf_gap.target_gap = f64::INFINITY;
        let res_inf_gap = cascade_minimize(&mut LinOracle, &cfg_inf_gap).unwrap();
        assert!(
            !res_inf_gap.certified,
            "infinite target_gap certified missing bound: {res_inf_gap:?}"
        );

        // Inverted interval (upper < lower) must reject the entire enclosure.
        let mut cfg_inv = CascadeOptConfig::new(vec![0.0], vec![1.0], 1);
        cfg_inv.has_interval_oracle = true;
        cfg_inv.initial_x = Some(vec![1.0]);
        cfg_inv.target_gap = 1e-8;
        let res_inv = cascade_minimize(&mut InvertedOracle, &cfg_inv).unwrap();
        assert!(
            !res_inv.certified && !res_inv.lower_bound.is_finite(),
            "inverted interval falsely certified: {res_inv:?}"
        );
    }

    #[test]
    fn cascade_opt_blas3_unit_parity_and_bad_conditions() {
        faer::set_global_parallelism(faer::Par::Seq);
        let mut rng = Substream::new(1501, PhaseDomain::Production, 1, 0);

        // 1. covariance_trace_and_frob_sq parity for m < d, m == d, m > d, and constant zero grads.
        for &(m, d) in &[(6usize, 24usize), (16, 16), (30, 10), (10, 1)] {
            let mut gc = vec![0.0; m * d];
            rng.fill_normal_f64(&mut gc);
            let (tr, fro) = covariance_trace_and_frob_sq(&gc, m, d);
            // Direct scalar reference C = (1/(m-1)) G_c^T G_c.
            let mut cov = vec![0.0; d * d];
            for k in 0..m {
                for a in 0..d {
                    for b in 0..d {
                        cov[a * d + b] += gc[k * d + a] * gc[k * d + b] / (m - 1) as f64;
                    }
                }
            }
            let tr_ref: f64 = (0..d).map(|i| cov[i * d + i]).sum();
            let fro_ref: f64 = cov.iter().map(|v| v * v).sum();
            assert!((tr - tr_ref).abs() <= 1e-12 * tr_ref.abs().max(1.0));
            assert!((fro - fro_ref).abs() <= 1e-12 * fro_ref.abs().max(1.0));
        }
        // Constant (zero-centered) gradients -> tr == 0, fro == 0, smoothed_gradient significant=true.
        let zeros = vec![0.0; 12 * 10];
        let (tr0, fro0) = covariance_trace_and_frob_sq(&zeros, 12, 10);
        assert_eq!(tr0, 0.0);
        assert_eq!(fro0, 0.0);

        let mut const_grad_oracle = FnGradOracle(|x: &[f64], g: &mut [f64]| {
            g.fill(2.0);
            x.iter().map(|v| 2.0 * v).sum()
        });
        let mut obj = Objective {
            oracle: &mut const_grad_oracle,
            lo: vec![-10.0; 10],
            hi: vec![10.0; 10],
            n_evals: 0,
            max_evals: 1000,
            best_x: vec![0.0; 10],
            best_f: f64::INFINITY,
            mode: GradMode::Exact,
            fd_h: 1e-5,
            lower_bound: f64::NEG_INFINITY,
            target_gap: 1e-8,
            n_interval: 0,
            max_interval: 0,
            exhausted: false,
        };
        let (unit, sig) = smoothed_gradient(&mut obj, &[0.0; 10], 0.1, &mut rng).unwrap();
        assert!(sig);
        let expected_u = 1.0 / (10.0_f64).sqrt();
        for &u in &unit {
            assert!((u - expected_u).abs() < 1e-12);
        }

        // 2. isotropic_centre + solve_spd exact recovery, ill-conditioned & singular fallback.
        let d = 16usize;
        let n = d + 12;
        let center: Vec<f64> = (0..d).map(|i| -0.4 + 0.07 * i as f64).collect();
        let mut xs_owned = Vec::with_capacity(n);
        let mut fs = Vec::with_capacity(n);
        for _ in 0..n {
            let mut v = vec![0.0; d];
            rng.fill_normal_f64(&mut v);
            let f = 3.5 + 2.25 * (0..d).map(|i| (v[i] - center[i]).powi(2)).sum::<f64>();
            xs_owned.push(v);
            fs.push(f);
        }
        let xs: Vec<&Vec<f64>> = xs_owned.iter().collect();
        let fitted = isotropic_centre(&xs, &fs).unwrap();
        for i in 0..d {
            assert!((fitted[i] - center[i]).abs() < 1e-10);
        }

        // Singular / indefinite matrix must return None in solve_spd.
        let mut sing = Mat::<f64>::zeros(4, 4);
        for i in 0..4 {
            for j in 0..4 {
                sing[(i, j)] = 1.0;
            }
        }
        assert!(solve_spd(&sing, &[1.0, 2.0, 3.0, 4.0]).is_none());
        let mut indef = Mat::<f64>::zeros(3, 3);
        indef[(0, 0)] = 2.0;
        indef[(1, 1)] = -1.0;
        indef[(2, 2)] = 3.0;
        assert!(solve_spd(&indef, &[1.0, 1.0, 1.0]).is_none());

        // 3. CMA-ES generation BLAS-3 parity (BD * Z and rank-mu update) + cmaes_ipop across n = 1, 2, 17, 64.
        for &dim in &[1usize, 2, 17, 64] {
            let lam = 4 + (3.0 * (dim as f64).ln()) as usize;
            let mu = lam / 2;
            let mut r = Substream::new(1600 + dim as u64, PhaseDomain::Production, 2, 0);
            let mut bd = vec![0.0; dim * dim];
            r.fill_normal_f64(&mut bd);
            let mut zs = vec![0.0; lam * dim];
            r.fill_normal_f64(&mut zs);

            // BLAS-3 Y = Z * BD^T vs scalar reference.
            let mut ys_blas = vec![0.0; lam * dim];
            let zs_ref = MatRef::from_row_major_slice(&zs, lam, dim);
            let bd_ref = MatRef::from_row_major_slice(&bd, dim, dim);
            let ys_mut = MatMut::from_row_major_slice_mut(&mut ys_blas, lam, dim);
            matmul(
                ys_mut,
                Accum::Replace,
                zs_ref,
                bd_ref.transpose(),
                1.0,
                Par::Seq,
            );
            for k in 0..lam {
                for i in 0..dim {
                    let scalar: f64 = (0..dim).map(|j| bd[i * dim + j] * zs[k * dim + j]).sum();
                    assert!((ys_blas[k * dim + i] - scalar).abs() < 1e-12);
                }
            }

            // BLAS-3 rank-mu covariance update vs scalar reference.
            let cmu = 0.25_f64;
            let mut w: Vec<f64> = (1..=mu)
                .map(|i| (mu as f64 + 0.5).ln() - (i as f64).ln())
                .collect();
            let ws: f64 = w.iter().sum();
            for v in &mut w {
                *v /= ws;
            }
            let mut cov_blas = vec![0.0; dim * dim];
            let mut cov_ref = vec![0.0; dim * dim];
            for i in 0..dim {
                cov_blas[i * dim + i] = 0.7;
                cov_ref[i * dim + i] = 0.7;
            }
            let mut y_w = vec![0.0; mu * dim];
            for r_idx in 0..mu {
                let sw = (cmu * w[r_idx]).sqrt();
                for a in 0..dim {
                    y_w[r_idx * dim + a] = sw * ys_blas[r_idx * dim + a];
                }
            }
            if mu > 0 {
                let yw_ref = MatRef::from_row_major_slice(&y_w, mu, dim);
                let cov_mut = MatMut::from_row_major_slice_mut(&mut cov_blas, dim, dim);
                matmul(
                    cov_mut,
                    Accum::Add,
                    yw_ref.transpose(),
                    yw_ref,
                    1.0,
                    Par::Seq,
                );
            }
            for r_idx in 0..mu {
                let wr = cmu * w[r_idx];
                let yk = &ys_blas[r_idx * dim..(r_idx + 1) * dim];
                for a in 0..dim {
                    for b in 0..dim {
                        cov_ref[a * dim + b] += wr * yk[a] * yk[b];
                    }
                }
            }
            for idx in 0..(dim * dim) {
                assert!((cov_blas[idx] - cov_ref[idx]).abs() < 1e-12);
            }

            // End-to-end cmaes_ipop run stays finite and feasible inside [lo, hi].
            let mut sphere =
                FnOracle(|x: &[f64]| x.iter().map(|&v| (v - 0.25) * (v - 0.25)).sum::<f64>());
            let mut o = Objective {
                oracle: &mut sphere,
                lo: vec![-2.0; dim],
                hi: vec![2.0; dim],
                n_evals: 0,
                max_evals: 400,
                best_x: vec![0.0; dim],
                best_f: f64::INFINITY,
                mode: GradMode::FiniteDiff,
                fd_h: 1e-5,
                lower_bound: f64::NEG_INFINITY,
                target_gap: 1e-12,
                n_interval: 0,
                max_interval: 0,
                exhausted: false,
            };
            let _ = cmaes_ipop(&mut o, &mut r, &vec![0.0; dim], 400);
            assert!(o.best_f.is_finite());
            assert!(o.best_x.iter().all(|&v| (-2.0..=2.0).contains(&v)));
        }
    }
}
