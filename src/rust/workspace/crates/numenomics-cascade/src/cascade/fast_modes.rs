//! Fast approximate & point-estimate inference modes (`optimize`/MAP, `laplace`, `pathfinder`)
//! plus the unified [`InferenceMode`] selector.
//!
//! All modes operate on any [`Target`] (including Pass 3/4/5 reduced posteriors with exact
//! gradients and exact AD HVPs), are 100% deterministic via counter-based `Philox-4x32-10`
//! substreams, and compile cleanly for `wasm32` under `--no-default-features`.

use core::fmt;
use core::str::FromStr;

use numenomics_core::oracle::NormalizationProvenance;
use numenomics_core::result::TailIndexOutcome;
use numenomics_core::rng::PhaseDomain;
use numenomics_core::simd::{axpy, dot};
use numenomics_core::special::{HALF_LN_2PI, log_sum_exp};
use numenomics_diag::psis::{TiedWeightsPolicy, compute_hz_psis};
use numenomics_ir::linalg::cholesky_f64;
use serde::{Deserialize, Serialize};

use crate::error::VNextError;
use crate::linalg;
use crate::par::par_map;
use crate::sampling::{self, StreamTag};
use crate::target::Target;
use crate::tce::pathfinder::{PathfinderConfig, PathfinderResult, pathfinder};
use crate::tce::proposal::Proposal;

/// Unified inference mode / engine choice across CLI, Rust API, FFI, Python, R, and Julia.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum InferenceMode {
    /// Full two-layer Cascade engine (default): adaptive WALNUTS, multi-mode scout/transport,
    /// and Layer-2 structural passes.
    #[default]
    Cascade,
    /// Plain multi-chain Rayon-parallel NUTS (`numenomics-algo::nuts`).
    Nuts,
    /// Multi-path Pathfinder variational approximation with PSIS importance resampling.
    Pathfinder,
    /// Laplace Gaussian approximation at the MAP mode using exact HVP / FD Hessian.
    Laplace,
    /// L-BFGS MAP / penalized-MLE point optimization.
    Optimize,
}

impl InferenceMode {
    /// Parses a mode name (case-insensitive): `cascade`, `nuts`, `pathfinder`, `laplace`,
    /// `optimize`, or `map` (alias for `optimize`).
    ///
    /// # Errors
    /// Returns an error string if `raw` does not match any supported inference mode.
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "cascade" => Ok(Self::Cascade),
            "nuts" => Ok(Self::Nuts),
            "pathfinder" => Ok(Self::Pathfinder),
            "laplace" => Ok(Self::Laplace),
            "optimize" | "map" => Ok(Self::Optimize),
            other => Err(format!(
                "unknown inference mode `{other}` (expected `cascade`, `nuts`, `pathfinder`, `laplace`, or `optimize`)"
            )),
        }
    }

    /// Canonical lowercase mode identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cascade => "cascade",
            Self::Nuts => "nuts",
            Self::Pathfinder => "pathfinder",
            Self::Laplace => "laplace",
            Self::Optimize => "optimize",
        }
    }

    /// Returns `true` for MCMC sampling engines (`Cascade`, `Nuts`).
    #[must_use]
    pub const fn is_mcmc(self) -> bool {
        matches!(self, Self::Cascade | Self::Nuts)
    }
}

impl fmt::Display for InferenceMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for InferenceMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

// ============================================================================
// L-BFGS MAP / Penalized-MLE Optimization (`optimize`)
// ============================================================================

/// Configuration for [`run_optimize`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OptimizeConfig {
    /// Maximum L-BFGS iterations (default `500`).
    pub max_iters: usize,
    /// Euclidean gradient norm convergence tolerance `||∇ log p(q*)||_2 <= grad_tol` (default `1e-8`).
    pub grad_tol: f64,
    /// Relative objective improvement stall tolerance (default `1e-12`).
    pub rel_tol: f64,
    /// Number of L-BFGS curvature pairs retained (default `10`).
    pub history: usize,
    /// Deterministic Philox root seed for fallback initializations (default `42`).
    pub seed: u64,
    /// Optional explicit initial point in unconstrained coordinates.
    pub init: Option<Vec<f64>>,
}

impl Default for OptimizeConfig {
    fn default() -> Self {
        Self {
            max_iters: 500,
            grad_tol: 1e-8,
            rel_tol: 1e-12,
            history: 10,
            seed: 42,
            init: None,
        }
    }
}

/// Output of [`run_optimize`] in unconstrained coordinates.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OptimizeTargetOutput {
    /// Unconstrained mode `q*`.
    pub mode: Vec<f64>,
    /// Target log-density at `q*`.
    pub log_density: f64,
    /// Euclidean gradient norm `||∇ log p(q*)||_2` at `q*`.
    pub grad_norm: f64,
    /// `true` iff `grad_norm <= grad_tol` (and finite).
    pub converged: bool,
    /// Quasi-Newton / Newton iterations taken.
    pub iterations: usize,
    /// Total target value/gradient evaluations used.
    pub n_evals: usize,
}

/// Maximizes `target.log_density(q)` in unconstrained space via L-BFGS ascent with Armijo
/// backtracking and optional Newton polish on modest dimensions.
///
/// # Errors
/// Returns [`VNextError::InvalidInput`] on invalid config or [`VNextError::NoFinitePoint`]
/// when no finite starting point can be located.
pub fn run_optimize(
    target: &dyn Target,
    cfg: &OptimizeConfig,
) -> Result<OptimizeTargetOutput, VNextError> {
    if !(cfg.grad_tol > 0.0 && cfg.grad_tol.is_finite()) {
        return Err(VNextError::InvalidInput(
            "optimize: grad_tol must be finite and > 0".into(),
        ));
    }
    let d = target.dim();
    if d == 0 {
        let lp = target.log_density(&[]);
        return Ok(OptimizeTargetOutput {
            mode: Vec::new(),
            log_density: lp,
            grad_norm: 0.0,
            converged: lp.is_finite(),
            iterations: 0,
            n_evals: 1,
        });
    }
    if let Some(init) = &cfg.init
        && init.len() != d
    {
        return Err(VNextError::InvalidInput(format!(
            "optimize: init length {} != target dim {d}",
            init.len()
        )));
    }

    let mut n_evals = 0usize;
    let mut grad = vec![0.0_f64; d];
    let mut x = cfg.init.clone().unwrap_or_else(|| vec![0.0_f64; d]);
    let mut lp = eval_grad_counted(target, &x, &mut grad, &mut n_evals);

    let mut tries = 0u64;
    let max_init_tries = (d as u64 + 1) * 8;
    while !(lp.is_finite() && grad.iter().all(|g| g.is_finite())) {
        if tries >= max_init_tries {
            return Err(VNextError::NoFinitePoint(
                "optimize: could not find a finite starting point".into(),
            ));
        }
        let mut rng = sampling::stream(cfg.seed, PhaseDomain::Pilot, tries, StreamTag::Fit, 0x0971);
        x = sampling::std_normal_vec(&mut rng, d);
        lp = eval_grad_counted(target, &x, &mut grad, &mut n_evals);
        tries += 1;
    }

    let m_hist = cfg.history.max(1);
    let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(m_hist);
    let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(m_hist);
    let mut rho_hist: Vec<f64> = Vec::with_capacity(m_hist);
    let mut gamma = 1.0_f64;

    let mut dir = vec![0.0_f64; d];
    let mut x_cand = vec![0.0_f64; d];
    let mut g_cand = vec![0.0_f64; d];
    let mut iterations = 0usize;
    let mut stall_count = 0usize;

    for iter in 0..cfg.max_iters {
        let gnorm = dot(&grad, &grad).sqrt();
        if !gnorm.is_finite() {
            break;
        }
        if gnorm <= cfg.grad_tol {
            return Ok(OptimizeTargetOutput {
                mode: x,
                log_density: lp,
                grad_norm: gnorm,
                converged: true,
                iterations,
                n_evals,
            });
        }

        // Two-loop L-BFGS ascent direction: `dir = H_k * grad` where `H_k ≈ (-∇² log p)^{-1}`.
        lbfgs_two_loop(&grad, &s_hist, &y_hist, &rho_hist, gamma, &mut dir);
        let mut slope = dot(&grad, &dir);
        let mut reset_to_steepest = false;
        if !(slope > 0.0 && slope.is_finite()) {
            s_hist.clear();
            y_hist.clear();
            rho_hist.clear();
            let scale = 1.0 / gnorm.max(1.0);
            for i in 0..d {
                dir[i] = grad[i] * scale;
            }
            slope = dot(&grad, &dir);
            reset_to_steepest = true;
        } else if s_hist.is_empty() && gnorm > 1.0 {
            let scale = 1.0 / gnorm;
            for v in &mut dir {
                *v *= scale;
            }
            slope *= scale;
        }

        let mut accepted = armijo_backtrack(
            target,
            &x,
            lp,
            &dir,
            slope,
            &mut x_cand,
            &mut g_cand,
            &mut n_evals,
        );

        // If L-BFGS direction stalled, reset history and retry once with steepest ascent.
        if accepted.is_none() && !reset_to_steepest && !s_hist.is_empty() {
            s_hist.clear();
            y_hist.clear();
            rho_hist.clear();
            gamma = 1.0;
            let scale = 1.0 / gnorm.max(1.0);
            for i in 0..d {
                dir[i] = grad[i] * scale;
            }
            slope = dot(&grad, &dir);
            accepted = armijo_backtrack(
                target,
                &x,
                lp,
                &dir,
                slope,
                &mut x_cand,
                &mut g_cand,
                &mut n_evals,
            );
        }

        let Some(lp_new) = accepted else {
            break;
        };
        iterations = iter + 1;

        let s: Vec<f64> = (0..d).map(|i| x_cand[i] - x[i]).collect();
        // Negative log-density gradient difference: `y = (-g_new) - (-g_old) = g_old - g_new`.
        let y: Vec<f64> = (0..d).map(|i| grad[i] - g_cand[i]).collect();
        let sy = dot(&s, &y);
        let yy = dot(&y, &y);
        let ss = dot(&s, &s);
        if sy > 1e-12 * (ss * yy).sqrt() && yy > 0.0 && sy.is_finite() && yy.is_finite() {
            if s_hist.len() == m_hist {
                s_hist.remove(0);
                y_hist.remove(0);
                rho_hist.remove(0);
            }
            gamma = sy / yy;
            s_hist.push(s);
            y_hist.push(y);
            rho_hist.push(1.0 / sy);
        }

        let rel_imp = (lp_new - lp).abs() / lp.abs().max(1.0);
        x.copy_from_slice(&x_cand);
        grad.copy_from_slice(&g_cand);
        lp = lp_new;

        if rel_imp <= cfg.rel_tol {
            stall_count += 1;
            if stall_count >= 5 {
                break;
            }
        } else {
            stall_count = 0;
        }
    }

    let mut gnorm = dot(&grad, &grad).sqrt();

    // Optional damped Newton polish for modest dimensions if L-BFGS stopped slightly shy of `grad_tol`.
    if gnorm > cfg.grad_tol && gnorm.is_finite() && d <= 64 {
        for _ in 0..8 {
            if gnorm <= cfg.grad_tol {
                break;
            }
            let Some((neg_h, _, hess_evals)) = compute_neg_hessian(target, &x) else {
                break;
            };
            n_evals += hess_evals;
            let mut l_prec = neg_h.clone();
            let step = if cholesky_f64(&mut l_prec, d).is_ok() {
                linalg::chol_solve(&l_prec, d, &grad)
            } else {
                let (vals, vecs) = linalg::sym_eig(&neg_h, d);
                let max_abs = vals.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
                if !(max_abs > 0.0 && max_abs.is_finite()) {
                    break;
                }
                let floor = 1e-6 * max_abs;
                let inv = linalg::eig_rebuild(&vals, &vecs, d, |v| 1.0 / v.max(floor));
                linalg::matvec(&inv, d, d, &grad)
            };
            let slope = dot(&grad, &step);
            if !(slope > 0.0 && slope.is_finite()) {
                break;
            }
            let Some(lp_new) = armijo_backtrack(
                target,
                &x,
                lp,
                &step,
                slope,
                &mut x_cand,
                &mut g_cand,
                &mut n_evals,
            ) else {
                break;
            };
            x.copy_from_slice(&x_cand);
            grad.copy_from_slice(&g_cand);
            lp = lp_new;
            iterations += 1;
            gnorm = dot(&grad, &grad).sqrt();
        }
    }

    Ok(OptimizeTargetOutput {
        mode: x,
        log_density: lp,
        grad_norm: gnorm,
        converged: gnorm.is_finite() && gnorm <= cfg.grad_tol,
        iterations,
        n_evals,
    })
}

fn eval_grad_counted(target: &dyn Target, x: &[f64], grad: &mut [f64], n_evals: &mut usize) -> f64 {
    *n_evals += 1;
    target.log_density_grad(x, grad)
}

fn lbfgs_two_loop(
    grad: &[f64],
    s_hist: &[Vec<f64>],
    y_hist: &[Vec<f64>],
    rho_hist: &[f64],
    gamma: f64,
    out: &mut [f64],
) {
    let k = s_hist.len();
    out.copy_from_slice(grad);
    if k == 0 {
        return;
    }
    let mut alpha = vec![0.0_f64; k];
    for i in (0..k).rev() {
        let a = rho_hist[i] * dot(&s_hist[i], out);
        alpha[i] = a;
        axpy(out, -a, &y_hist[i]);
    }
    for v in out.iter_mut() {
        *v *= gamma;
    }
    for i in 0..k {
        let b = rho_hist[i] * dot(&y_hist[i], out);
        axpy(out, alpha[i] - b, &s_hist[i]);
    }
}

fn armijo_backtrack(
    target: &dyn Target,
    x: &[f64],
    lp: f64,
    dir: &[f64],
    slope: f64,
    x_cand: &mut [f64],
    g_cand: &mut [f64],
    n_evals: &mut usize,
) -> Option<f64> {
    let mut t = 1.0_f64;
    for _ in 0..50 {
        for i in 0..x.len() {
            x_cand[i] = x[i] + t * dir[i];
        }
        if x_cand == x {
            return None;
        }
        let lp_new = eval_grad_counted(target, x_cand, g_cand, n_evals);
        if lp_new.is_finite()
            && g_cand.iter().all(|g| g.is_finite())
            && lp_new >= lp + 1e-4 * t * slope
        {
            return Some(lp_new);
        }
        // Quadratic interpolation safeguard when `lp_new` is finite, else halving.
        let denom = 2.0 * (lp + t * slope - lp_new);
        if lp_new.is_finite() && denom > 0.0 {
            let t_quad = (t * t * slope) / denom;
            t = t_quad.clamp(0.1 * t, 0.5 * t);
        } else {
            t *= 0.5;
        }
    }
    None
}

// ============================================================================
// Laplace Gaussian Approximation (`laplace`)
// ============================================================================

/// Configuration for [`run_laplace`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LaplaceConfig {
    /// Number of independent Gaussian draws in unconstrained space (default `1000`).
    pub n_draws: usize,
    /// Deterministic Philox root seed (default `42`).
    pub seed: u64,
    /// MAP optimization settings.
    pub optimize: OptimizeConfig,
}

impl Default for LaplaceConfig {
    fn default() -> Self {
        Self {
            n_draws: 1000,
            seed: 42,
            optimize: OptimizeConfig::default(),
        }
    }
}

/// Output of [`run_laplace`] in unconstrained coordinates.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LaplaceTargetOutput {
    /// Unconstrained MAP mode `q*`.
    pub mode: Vec<f64>,
    /// Target log-density at `q*`.
    pub log_density_mode: f64,
    /// Euclidean gradient norm at `q*`.
    pub grad_norm: f64,
    /// Whether MAP optimization converged to `grad_tol`.
    pub converged: bool,
    /// Log-determinant `ln det(Σ)` of the Gaussian covariance `Σ = (-H(q*))^{-1}`.
    pub log_det_cov: f64,
    /// Laplace marginal log-evidence estimate `log p(q*) + (d/2) ln(2π) + (1/2) ln det(Σ)`.
    ///
    /// Populated (`Some`) **only** when all three soundness preconditions hold:
    /// 1. `target.normalization() == NormalizationProvenance::Exact`,
    /// 2. MAP optimization converged (`converged == true`), and
    /// 3. the negative Hessian at `q*` is unregularized strictly SPD (`!hessian_regularized`).
    ///
    /// Withheld (`None`) otherwise.
    pub laplace_log_z: Option<f64>,
    /// Hessian method provenance (`"exact_hvp"`, `"central_fd"`, or `"exact_0d"`).
    pub hessian_method: String,
    /// `true` iff `-H(q*)` had non-positive eigenvalues and was spectrally floored to SPD.
    pub hessian_regularized: bool,
    /// Unconstrained draws `q^{(s)} ~ N(q*, Σ)` (length `n_draws`).
    pub draws: Vec<Vec<f64>>,
    /// Total target evaluations (gradient-equivalent units).
    pub n_evals: usize,
}

/// Computes the Laplace Gaussian approximation `N(q*, (-H(q*))^{-1})` around the MAP mode,
/// returning unconstrained draws, `log_det_cov`, and `laplace_log_z`.
///
/// Uses exact AD HVP via [`Target::log_density_hvp`] whenever supported, falling back
/// automatically to central finite differences on [`Target::log_density_grad`].
///
/// # Errors
/// Returns [`VNextError`] if `n_draws == 0`, MAP optimization fails, or the Hessian is
/// non-finite.
pub fn run_laplace(
    target: &dyn Target,
    cfg: &LaplaceConfig,
) -> Result<LaplaceTargetOutput, VNextError> {
    if cfg.n_draws == 0 {
        return Err(VNextError::InvalidInput(
            "laplace: n_draws must be >= 1".into(),
        ));
    }
    let exact_norm = target.normalization() == NormalizationProvenance::Exact;
    let d = target.dim();
    if d == 0 {
        let lp = target.log_density(&[]);
        let converged = lp.is_finite();
        let laplace_log_z = (exact_norm && converged).then_some(lp);
        return Ok(LaplaceTargetOutput {
            mode: Vec::new(),
            log_density_mode: lp,
            grad_norm: 0.0,
            converged,
            log_det_cov: 0.0,
            laplace_log_z,
            hessian_method: "exact_0d".to_owned(),
            hessian_regularized: false,
            draws: vec![Vec::new(); cfg.n_draws],
            n_evals: 1,
        });
    }

    let mut opt_cfg = cfg.optimize.clone();
    opt_cfg.seed = cfg.seed;
    let opt = run_optimize(target, &opt_cfg)?;

    let (neg_h, hessian_method, hess_evals) =
        compute_neg_hessian(target, &opt.mode).ok_or_else(|| {
            VNextError::Numerical("laplace: Hessian evaluation produced non-finite values".into())
        })?;
    let total_evals = opt.n_evals + hess_evals;

    let (chol_cov, log_det_cov, hessian_regularized) = factor_laplace_covariance(&neg_h, d)?;
    let raw_log_z = opt.log_density + (d as f64) * HALF_LN_2PI + 0.5 * log_det_cov;
    let laplace_log_z =
        (exact_norm && opt.converged && !hessian_regularized && raw_log_z.is_finite())
            .then_some(raw_log_z);

    let mut rng = sampling::stream(
        cfg.seed,
        PhaseDomain::Production,
        0,
        StreamTag::Proposal,
        0x1A91,
    );
    let mut draws = Vec::with_capacity(cfg.n_draws);
    let mut lz = vec![0.0_f64; d];
    for _ in 0..cfg.n_draws {
        let z = sampling::std_normal_vec(&mut rng, d);
        linalg::mul_lower_into(&chol_cov, d, &z, &mut lz);
        let q: Vec<f64> = opt.mode.iter().zip(&lz).map(|(m, d)| m + d).collect();
        draws.push(q);
    }

    Ok(LaplaceTargetOutput {
        mode: opt.mode,
        log_density_mode: opt.log_density,
        grad_norm: opt.grad_norm,
        converged: opt.converged,
        log_det_cov,
        laplace_log_z,
        hessian_method: hessian_method.to_owned(),
        hessian_regularized,
        draws,
        n_evals: total_evals,
    })
}

/// Computes the symmetric negative Hessian `P = -∇² log p(x)` via exact AD HVP when
/// supported, falling back to central finite differences on `log_density_grad`.
fn compute_neg_hessian(target: &dyn Target, x: &[f64]) -> Option<(Vec<f64>, &'static str, usize)> {
    let d = x.len();
    // 1. Try exact AD HVP column-by-column.
    let mut p_hvp = vec![0.0_f64; d * d];
    let mut basis = vec![0.0_f64; d];
    let mut col = vec![0.0_f64; d];
    let mut hvp_ok = true;
    let mut hvp_evals = 0usize;
    for j in 0..d {
        basis[j] = 1.0;
        let lp_opt = target.log_density_hvp(x, &basis, &mut col);
        basis[j] = 0.0;
        match lp_opt {
            Some(lp) if lp.is_finite() && col.iter().all(|v| v.is_finite()) => {
                hvp_evals += 2;
                for i in 0..d {
                    p_hvp[i * d + j] = -col[i];
                }
            }
            _ => {
                hvp_ok = false;
                break;
            }
        }
    }
    if hvp_ok {
        symmetrize_in_place(&mut p_hvp, d);
        return Some((p_hvp, "exact_hvp", hvp_evals));
    }

    // 2. Central finite differences on exact gradient.
    let cbrt_eps = f64::EPSILON.cbrt();
    let mut p_fd = vec![0.0_f64; d * d];
    let mut xp = x.to_vec();
    let mut g_hi = vec![0.0_f64; d];
    let mut g_lo = vec![0.0_f64; d];
    let mut fd_evals = 0usize;
    for j in 0..d {
        let step = cbrt_eps * x[j].abs().max(1.0);
        let hi = x[j] + step;
        let lo = x[j] - step;
        let width = hi - lo;
        if !(width > 0.0 && width.is_finite()) {
            return None;
        }
        xp[j] = hi;
        let lp_hi = target.log_density_grad(&xp, &mut g_hi);
        fd_evals += 1;
        xp[j] = lo;
        let lp_lo = target.log_density_grad(&xp, &mut g_lo);
        fd_evals += 1;
        xp[j] = x[j];
        if !(lp_hi.is_finite()
            && lp_lo.is_finite()
            && g_hi.iter().all(|v| v.is_finite())
            && g_lo.iter().all(|v| v.is_finite()))
        {
            return None;
        }
        for i in 0..d {
            p_fd[i * d + j] = -(g_hi[i] - g_lo[i]) / width;
        }
    }
    symmetrize_in_place(&mut p_fd, d);
    p_fd.iter()
        .all(|v| v.is_finite())
        .then_some((p_fd, "central_fd", fd_evals))
}

fn symmetrize_in_place(mat: &mut [f64], d: usize) {
    for i in 0..d {
        for j in 0..i {
            let v = 0.5 * (mat[i * d + j] + mat[j * d + i]);
            mat[i * d + j] = v;
            mat[j * d + i] = v;
        }
    }
}

/// Factors `P = -H(q*)` into `(L_cov, log_det_cov, regularized)` where `L_cov L_cov^T = Σ = P^{-1}`.
fn factor_laplace_covariance(neg_h: &[f64], d: usize) -> Result<(Vec<f64>, f64, bool), VNextError> {
    let mut l_prec = neg_h.to_vec();
    if cholesky_f64(&mut l_prec, d).is_ok() {
        let cov = linalg::chol_inverse(&l_prec, d);
        let mut l_cov = cov;
        if cholesky_f64(&mut l_cov, d).is_ok() {
            let log_det_cov = 2.0 * (0..d).map(|i| l_cov[i * d + i].ln()).sum::<f64>();
            if log_det_cov.is_finite() {
                return Ok((l_cov, log_det_cov, false));
            }
        }
    }

    // Spectral regularization fallback for indefinite or near-singular Hessians.
    let (vals, vecs) = linalg::sym_eig(neg_h, d);
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(VNextError::Numerical(
            "laplace: non-finite eigenvalues in negative Hessian".into(),
        ));
    }
    let max_abs = vals.iter().fold(0.0_f64, |m, v| m.max(v.abs())).max(1.0);
    let floor = 1e-6 * max_abs;
    let clamped: Vec<f64> = vals.iter().map(|&v| v.max(floor)).collect();
    let cov = linalg::eig_rebuild(&clamped, &vecs, d, |v| 1.0 / v);
    let mut l_cov = cov;
    cholesky_f64(&mut l_cov, d).map_err(|_| {
        VNextError::Numerical(
            "laplace: Cholesky failed on spectrally regularized covariance".into(),
        )
    })?;
    let log_det_cov = -clamped.iter().map(|v| v.ln()).sum::<f64>();
    if !log_det_cov.is_finite() {
        return Err(VNextError::Numerical(
            "laplace: non-finite log_det_cov after regularization".into(),
        ));
    }
    Ok((l_cov, log_det_cov, true))
}

// ============================================================================
// Multi-Path Pathfinder with PSIS Resampling (`pathfinder`)
// ============================================================================

/// Configuration for [`run_pathfinder`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PathfinderModeConfig {
    /// Number of independent Pathfinder optimization paths (default `4`).
    pub n_paths: usize,
    /// Number of final PSIS-resampled posterior draws returned (default `1000`).
    pub n_draws: usize,
    /// Importance draws generated per path prior to PSIS resampling (default `250`,
    /// automatically floored to `ceil(n_draws / n_paths)` when `0`).
    pub draws_per_path: usize,
    /// Evaluation budget per path (`0` = automatic `max(4000, 120 * d)`).
    pub max_evals_per_path: usize,
    /// Deterministic Philox root seed (default `42`).
    pub seed: u64,
    /// Error probability `alpha` passed to single-path Pathfinder (default `0.05`).
    pub alpha: f64,
}

impl Default for PathfinderModeConfig {
    fn default() -> Self {
        Self {
            n_paths: 4,
            n_draws: 1000,
            draws_per_path: 0,
            max_evals_per_path: 0,
            seed: 42,
            alpha: 0.05,
        }
    }
}

/// Output of [`run_pathfinder`] in unconstrained coordinates.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PathfinderModeOutput {
    /// PSIS-resampled unconstrained draws (length `n_draws`).
    pub draws: Vec<Vec<f64>>,
    /// Pareto `k_hat` diagnostic from multi-path PSIS importance weights.
    pub pareto_k: f64,
    /// Best single-path ELBO across the completed paths.
    pub elbo: f64,
    /// Number of paths that succeeded.
    pub n_paths_succeeded: usize,
    /// Total target evaluations across path optimization and importance weighting.
    pub n_evals: usize,
}

/// Runs multi-path Pathfinder (Zhang, Carpenter, Gelman & Vehtari 2022) in unconstrained space
/// followed by Hurwitz-Zeta PSIS smoothing and systematic importance resampling.
///
/// # Errors
/// Returns [`VNextError`] if `n_draws == 0` or `n_paths == 0` or every path fails.
pub fn run_pathfinder(
    target: &dyn Target,
    cfg: &PathfinderModeConfig,
) -> Result<PathfinderModeOutput, VNextError> {
    if cfg.n_draws == 0 {
        return Err(VNextError::InvalidInput(
            "pathfinder: n_draws must be >= 1".into(),
        ));
    }
    if cfg.n_paths == 0 {
        return Err(VNextError::InvalidInput(
            "pathfinder: n_paths must be >= 1".into(),
        ));
    }
    let d = target.dim();
    if d == 0 {
        let lp = target.log_density(&[]);
        if !lp.is_finite() {
            return Err(VNextError::Numerical(
                "pathfinder: 0-D target log_density is non-finite".into(),
            ));
        }
        return Ok(PathfinderModeOutput {
            draws: vec![Vec::new(); cfg.n_draws],
            pareto_k: 0.0,
            elbo: lp,
            n_paths_succeeded: 1,
            n_evals: 1,
        });
    }

    let max_evals_per_path = if cfg.max_evals_per_path == 0 {
        (120 * d).max(4000)
    } else {
        cfg.max_evals_per_path
    };
    let n_paths = cfg.n_paths;

    let path_outcomes: Vec<Result<PathfinderResult, VNextError>> = par_map(n_paths, |path_idx| {
        let path_seed = cfg
            .seed
            .wrapping_add((path_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let pf_cfg = PathfinderConfig::new(max_evals_per_path, path_seed, cfg.alpha);
        let init_opt = if path_idx == 0 {
            None
        } else {
            let mut r = sampling::stream(
                cfg.seed,
                PhaseDomain::Pilot,
                path_idx as u64,
                StreamTag::Fit,
                0x9A7F,
            );
            let mut x0 = sampling::std_normal_vec(&mut r, d);
            for v in &mut x0 {
                *v *= 2.0;
            }
            Some(x0)
        };
        pathfinder(target, init_opt.as_deref(), &pf_cfg)
    });

    let mut paths = Vec::with_capacity(n_paths);
    let mut opt_evals = 0usize;
    let mut first_err: Option<VNextError> = None;
    for outcome in path_outcomes {
        match outcome {
            Ok(pf) => {
                opt_evals += pf.n_evals;
                paths.push(pf);
            }
            Err(e) => {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
        }
    }
    if paths.is_empty() {
        return Err(first_err
            .unwrap_or_else(|| VNextError::NoFinitePoint("pathfinder: all paths failed".into())));
    }

    let n_ok = paths.len();
    let best_elbo = paths
        .iter()
        .map(|p| p.elbo)
        .fold(f64::NEG_INFINITY, f64::max);

    let per_path = if cfg.draws_per_path > 0 {
        cfg.draws_per_path
    } else {
        cfg.n_draws.div_ceil(n_ok).max(200)
    };
    let pool_len = n_ok * per_path;

    // Draw `per_path` candidate samples from each path's Gaussian proposal deterministically.
    let mut pool: Vec<Vec<f64>> = Vec::with_capacity(pool_len);
    for (m, pf) in paths.iter().enumerate() {
        let mut rng = sampling::stream(
            cfg.seed,
            PhaseDomain::Production,
            m as u64,
            StreamTag::Proposal,
            0x9A7F,
        );
        for _ in 0..per_path {
            pool.push(pf.q.sample(&mut rng));
        }
    }

    // Evaluate multi-path mixture importance log-weights in parallel.
    let ln_m = (n_ok as f64).ln();
    let log_weights: Vec<f64> = par_map(pool_len, |idx| {
        let x = &pool[idx];
        let lp = target.log_density(x);
        if !lp.is_finite() {
            return f64::NEG_INFINITY;
        }
        let mut comp_lqs = Vec::with_capacity(n_ok);
        for pf in &paths {
            comp_lqs.push(pf.q.log_prob(x));
        }
        let mix_lq = log_sum_exp(&comp_lqs) - ln_m;
        if mix_lq.is_finite() {
            lp - mix_lq
        } else {
            f64::NEG_INFINITY
        }
    });
    let total_evals = opt_evals + pool_len;

    // Run PSIS smoothing to obtain Pareto k_hat and stabilized importance weights.
    let psis = compute_hz_psis(&log_weights, TiedWeightsPolicy::Sentinel(0.0));
    let pareto_k = match psis.k_hat {
        Some(k) => k,
        None => match psis.tail_index {
            TailIndexOutcome::TiedWeightsSentinel(v) => v,
            _ => f64::NAN,
        },
    };

    let weights = normalized_weights(&psis.smoothed_log_weights)
        .or_else(|| normalized_weights(&log_weights))
        .ok_or_else(|| {
            VNextError::Numerical(
                "pathfinder: zero finite importance weight mass across all candidate draws".into(),
            )
        })?;

    // Systematic importance resampling of `cfg.n_draws` equally-weighted posterior draws.
    let mut resamp_rng = sampling::stream(
        cfg.seed,
        PhaseDomain::Production,
        0,
        StreamTag::Resample,
        0x5152,
    );
    let u0 = resamp_rng.uniform_f64() / (cfg.n_draws as f64);
    let mut draws = Vec::with_capacity(cfg.n_draws);
    let mut cdf = weights[0];
    let mut j = 0usize;
    for i in 0..cfg.n_draws {
        let u = u0 + (i as f64) / (cfg.n_draws as f64);
        while cdf < u && j + 1 < pool_len {
            j += 1;
            cdf += weights[j];
        }
        draws.push(pool[j].clone());
    }

    Ok(PathfinderModeOutput {
        draws,
        pareto_k,
        elbo: best_elbo,
        n_paths_succeeded: n_ok,
        n_evals: total_evals,
    })
}

fn normalized_weights(log_w: &[f64]) -> Option<Vec<f64>> {
    let max_lw = log_w
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f64::NEG_INFINITY, f64::max);
    if !max_lw.is_finite() {
        return None;
    }
    let mut w: Vec<f64> = log_w
        .iter()
        .map(|&lw| {
            if lw.is_finite() {
                (lw - max_lw).exp()
            } else {
                0.0
            }
        })
        .collect();
    let sum: f64 = w.iter().sum();
    if !(sum > 0.0 && sum.is_finite()) {
        return None;
    }
    for wi in &mut w {
        *wi /= sum;
    }
    Some(w)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct CustomNormTarget {
        dim: usize,
        prov: NormalizationProvenance,
        val_fn: fn(&[f64]) -> f64,
        grad_fn: fn(&[f64], &mut [f64]) -> f64,
    }

    impl Target for CustomNormTarget {
        fn dim(&self) -> usize {
            self.dim
        }

        fn log_density(&self, x: &[f64]) -> f64 {
            (self.val_fn)(x)
        }

        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            (self.grad_fn)(x, grad)
        }

        fn normalization(&self) -> NormalizationProvenance {
            self.prov.clone()
        }
    }

    fn std_norm_val(x: &[f64]) -> f64 {
        let d = x.len() as f64;
        -0.5 * x.iter().map(|v| v * v).sum::<f64>() - d * HALF_LN_2PI
    }

    fn std_norm_grad(x: &[f64], g: &mut [f64]) -> f64 {
        for (gi, &xi) in g.iter_mut().zip(x) {
            *gi = -xi;
        }
        std_norm_val(x)
    }

    fn zero_d_const(_x: &[f64]) -> f64 {
        -3.25
    }

    fn zero_d_neg_inf(_x: &[f64]) -> f64 {
        f64::NEG_INFINITY
    }

    fn zero_d_nan(_x: &[f64]) -> f64 {
        f64::NAN
    }

    fn zero_d_grad(x: &[f64], _g: &mut [f64]) -> f64 {
        zero_d_const(x)
    }

    fn saddle_val(x: &[f64]) -> f64 {
        -0.5 * x[0] * x[0] + 0.5 * x[1] * x[1]
    }

    fn saddle_grad(x: &[f64], g: &mut [f64]) -> f64 {
        g[0] = -x[0];
        g[1] = x[1];
        saddle_val(x)
    }

    fn always_outside_val(_x: &[f64]) -> f64 {
        f64::NEG_INFINITY
    }

    #[test]
    fn laplace_gates_log_z_on_provenance_convergence_and_spd_hessian() {
        let base_cfg = LaplaceConfig {
            n_draws: 32,
            seed: 42,
            optimize: OptimizeConfig::default(),
        };

        // (a1) d > 0: Exact -> Some(0.0); Unknown / Unnormalized / KnownRelative -> None
        let exact_t = CustomNormTarget {
            dim: 2,
            prov: NormalizationProvenance::Exact,
            val_fn: std_norm_val,
            grad_fn: std_norm_grad,
        };
        let exact_out = run_laplace(&exact_t, &base_cfg).expect("exact laplace");
        assert!(exact_out.converged);
        assert!(!exact_out.hessian_regularized);
        assert_eq!(exact_out.hessian_method, "central_fd");
        assert!(exact_out.laplace_log_z.unwrap().abs() < 1e-6);

        for prov in [
            NormalizationProvenance::Unknown,
            NormalizationProvenance::Unnormalized,
            NormalizationProvenance::KnownRelative {
                ref_id: "rel".to_owned(),
            },
        ] {
            let t = CustomNormTarget {
                dim: 2,
                prov,
                val_fn: std_norm_val,
                grad_fn: std_norm_grad,
            };
            let out = run_laplace(&t, &base_cfg).expect("non-exact laplace");
            assert!(out.converged);
            assert!(!out.hessian_regularized);
            assert!(
                out.laplace_log_z.is_none(),
                "laplace_log_z must be withheld on non-Exact provenance"
            );
        }

        // (a2) d == 0: Exact -> Some(-3.25); Unknown / Unnormalized -> None
        let exact_0d = CustomNormTarget {
            dim: 0,
            prov: NormalizationProvenance::Exact,
            val_fn: zero_d_const,
            grad_fn: zero_d_grad,
        };
        let out_0d_exact = run_laplace(&exact_0d, &base_cfg).expect("0d exact");
        assert_eq!(out_0d_exact.hessian_method, "exact_0d");
        assert!(!out_0d_exact.hessian_regularized);
        assert_eq!(out_0d_exact.laplace_log_z, Some(-3.25));

        for prov in [
            NormalizationProvenance::Unknown,
            NormalizationProvenance::Unnormalized,
        ] {
            let t0 = CustomNormTarget {
                dim: 0,
                prov,
                val_fn: zero_d_const,
                grad_fn: zero_d_grad,
            };
            let out0 = run_laplace(&t0, &base_cfg).expect("0d non-exact");
            assert!(out0.laplace_log_z.is_none());
        }

        // (b) Unconverged mode (d = 65 skips Newton polish; max_iters = 0 keeps grad_norm > tol)
        let unconv_t = CustomNormTarget {
            dim: 65,
            prov: NormalizationProvenance::Exact,
            val_fn: std_norm_val,
            grad_fn: std_norm_grad,
        };
        let unconv_cfg = LaplaceConfig {
            n_draws: 16,
            seed: 42,
            optimize: OptimizeConfig {
                max_iters: 0,
                grad_tol: 1e-8,
                init: Some(vec![5.0; 65]),
                ..OptimizeConfig::default()
            },
        };
        let unconv_out = run_laplace(&unconv_t, &unconv_cfg).expect("unconverged laplace");
        assert!(!unconv_out.converged);
        assert!(unconv_out.laplace_log_z.is_none());

        // (c) Non-PSD / regularized Hessian at exact stationary saddle point (0, 0)
        let saddle_t = CustomNormTarget {
            dim: 2,
            prov: NormalizationProvenance::Exact,
            val_fn: saddle_val,
            grad_fn: saddle_grad,
        };
        let saddle_out = run_laplace(&saddle_t, &base_cfg).expect("saddle laplace");
        assert!(saddle_out.converged);
        assert!(saddle_out.hessian_regularized);
        assert!(
            saddle_out.laplace_log_z.is_none(),
            "laplace_log_z must be withheld when Hessian required spectral regularization"
        );
    }

    #[test]
    fn pathfinder_fails_closed_on_zero_importance_mass_and_nonfinite_0d() {
        let cfg = PathfinderModeConfig {
            n_paths: 2,
            n_draws: 16,
            draws_per_path: 16,
            seed: 42,
            ..PathfinderModeConfig::default()
        };

        // 0-D target with -inf or NaN fails closed
        for bad_fn in [zero_d_neg_inf as fn(&[f64]) -> f64, zero_d_nan] {
            let t0 = CustomNormTarget {
                dim: 0,
                prov: NormalizationProvenance::Exact,
                val_fn: bad_fn,
                grad_fn: zero_d_grad,
            };
            let err = run_pathfinder(&t0, &cfg).expect_err("non-finite 0-D must fail closed");
            assert!(
                matches!(err, VNextError::Numerical(_)),
                "expected Numerical error, got {err:?}"
            );
        }

        // d > 0 target where importance weighting yields zero finite mass fails closed
        let zero_mass_t = CustomNormTarget {
            dim: 2,
            prov: NormalizationProvenance::Exact,
            val_fn: always_outside_val,
            grad_fn: std_norm_grad,
        };
        let err = run_pathfinder(&zero_mass_t, &cfg)
            .expect_err("zero finite importance mass must fail closed");
        assert!(
            matches!(err, VNextError::Numerical(_)),
            "expected Numerical error, got {err:?}"
        );
    }
}
