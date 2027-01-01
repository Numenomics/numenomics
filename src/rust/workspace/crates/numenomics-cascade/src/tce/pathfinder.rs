//! Pathfinder (Zhang, Carpenter, Gelman & Vehtari 2022) with dense BFGS curvature and the
//! zero-magic-number stopping law `ELBO gain < sqrt(d / 2)` nats.
//!
//! Along the quasi-Newton optimization path each iterate `x_k` with inverse-Hessian
//! estimate `H_k` defines the Gaussian `q_k = N(x_k + H_k grad ln p(x_k), H_k)`; its ELBO is
//! estimated with common random numbers and the best `q_k` is returned.
//!
//! **Hessian certificate.** At the end of every quasi-Newton segment the symmetric
//! central-difference Hessian `H` of `ln p` is formed (`2 d` gradients, the cost of about
//! two Pathfinder iterations, each of which already pays `>= d + 1` ELBO evaluations and a
//! `d x d` Cholesky). If `-H` is positive definite the endpoint is a certified local
//! maximum and the Laplace Gaussian `N(x* + (-H)^{-1} g, (-H)^{-1})` competes with the path
//! Gaussians on the same common-random-number ELBO (fixes the rank-deficient covariance of
//! a two-iteration path on curved ridges). If `-H` has a non-positive eigenvalue at a
//! critical point (a saddle, e.g. the symmetric point of a label-switching mixture), the
//! path steps along the negative-curvature eigenvector and restarts L-BFGS.
//!
//! [`multipath_basins`] launches antithetic Pathfinder starts until the Good–Turing
//! estimate of the unseen-basin mass `n_1 / K` (at its upper `1 - alpha` bound) falls to
//! the contract's `alpha`, identifies
//! basins by the symmetric Jeffreys divergence of their Gaussians, and returns the
//! normalized mixture reference used by the TCE: a single path covers one mode, and
//! tempering cannot move mass between separated modes.

use numenomics_core::rng::PhaseDomain;
use numenomics_core::simd;

use crate::error::VNextError;
use crate::linalg;
use crate::sampling::{self, StreamTag};
use crate::target::Target;
use crate::tce::proposal::{GaussianProposal, MixtureProposal, Proposal, StudentTProposal};
use numenomics_core::simd::dot;
use numenomics_core::special::HALF_LN_2PI;
use numenomics_ir::linalg::cholesky_f64;

/// Pathfinder settings.
#[derive(Clone, Debug, PartialEq)]
pub struct PathfinderConfig {
    /// Evaluation budget (values + gradients).
    pub max_evals: usize,
    /// Root seed.
    pub seed: u64,
    /// Error probability `alpha` of the user contract (sizes the ELBO draws).
    pub alpha: f64,
}

impl PathfinderConfig {
    /// Settings from a budget, seed and the contract's `alpha`.
    pub const fn new(max_evals: usize, seed: u64, alpha: f64) -> Self {
        Self {
            max_evals,
            seed,
            alpha,
        }
    }

    /// Common-random-number ELBO draws `K = max(ceil(ln(2 / alpha)), MIN_CURVATURE_PAIRS)`:
    /// `ln(2 / alpha)` draws make a Hoeffding-type comparison of two candidate ELBOs
    /// fail with probability at most `alpha` per unit of log-density spread, independently
    /// of `d` (the former `d + 1` draws made every iteration cost `O(d)` evaluations).
    pub fn elbo_draws(&self) -> usize {
        let k = (2.0 / self.alpha).ln().ceil();
        if k.is_finite() && k > 0.0 {
            (k as usize).max(MIN_CURVATURE_PAIRS)
        } else {
            MIN_CURVATURE_PAIRS
        }
    }
}

/// Minimum curvature history before the ELBO stopping law may fire (the classical L-BFGS
/// history length): with fewer secant pairs the inverse-Hessian estimate spans fewer
/// than `min(d, 8)` directions and its Gaussian is not yet a usable reference. Also the
/// floor of [`PathfinderConfig::elbo_draws`].
pub const MIN_CURVATURE_PAIRS: usize = 8;

/// ELBO evaluation stride: `1` (evaluate every BFGS iterate that moved, matching
/// Zhang et al. 2022) so the peak-ELBO iterate along the quasi-Newton path is never
/// skipped on curved or ill-conditioned geometries.
pub const fn elbo_stride(_d: usize) -> usize {
    1
}

/// Pathfinder output.
#[derive(Clone, Debug, PartialEq)]
pub struct PathfinderResult {
    /// Best Gaussian approximation.
    pub q: GaussianProposal,
    /// Its ELBO estimate.
    pub elbo: f64,
    /// Final optimizer iterate (approximate mode).
    pub mode: Vec<f64>,
    /// Quasi-Newton iterations.
    pub iterations: usize,
    /// Target evaluations used.
    pub n_evals: usize,
    /// Hessian-certified Laplace Gaussian `N(x*, (-H)^{-1})` at [`Self::mode`] when the
    /// finite-difference `-H` there is positive definite (a certified local maximum);
    /// `None` when the certificate was unaffordable or the endpoint is not a maximum.
    pub laplace: Option<GaussianProposal>,
    /// Negative-curvature saddle escapes taken (each restarted L-BFGS uphill).
    pub saddle_escapes: usize,
}

struct Eval<'a> {
    target: &'a dyn Target,
    n: usize,
}

impl Eval<'_> {
    fn grad(&mut self, x: &[f64]) -> (f64, Vec<f64>) {
        self.n += 1;
        let mut g = vec![0.0; x.len()];
        let v = self.target.log_density_grad(x, &mut g);
        (v, g)
    }
    fn value(&mut self, x: &[f64]) -> f64 {
        self.n += 1;
        self.target.log_density(x)
    }
}

/// Symmetric Jeffreys divergence `D_J(a, b) = KL(a || b) + KL(b || a)` of two Gaussians:
///
/// `D_J = (tr(S_b^{-1} S_a) + tr(S_a^{-1} S_b) - 2 d) / 2 + dm^T (S_a^{-1} + S_b^{-1}) dm / 2`.
///
/// Unlike a Mahalanobis gate in one basin's metric or a chord barrier test, it sees scale:
/// a broad slab and a sharp spike at the same centre have `D_J ~ d s^2 / 2` for scale
/// ratio `s`, while two estimates of one basin have `D_J ~ 0`.
pub fn jeffreys_divergence(a: &GaussianProposal, b: &GaussianProposal) -> f64 {
    let (scale, location) = jeffreys_parts(a, b);
    let dj = scale + location;
    if dj.is_nan() {
        f64::INFINITY
    } else {
        dj.max(0.0)
    }
}

/// The scale part `(tr(S_b^{-1} S_a) + tr(S_a^{-1} S_b) - 2 d) / 2` and the location part
/// `dm^T (S_a^{-1} + S_b^{-1}) dm / 2` of [`jeffreys_divergence`].
fn jeffreys_parts(a: &GaussianProposal, b: &GaussianProposal) -> (f64, f64) {
    let d = a.mean.len();
    if d == 0 || b.mean.len() != d {
        return if d == b.mean.len() {
            (0.0, 0.0)
        } else {
            (f64::INFINITY, f64::INFINITY)
        };
    }
    // ||L_y^{-1} L_x||_F^2 = tr(S_y^{-1} S_x), column by column of the lower factor L_x.
    let trace = |lx: &[f64], ly: &[f64]| {
        let mut acc = 0.0;
        let mut col = vec![0.0; d];
        for j in 0..d {
            for (i, c) in col.iter_mut().enumerate() {
                *c = lx[i * d + j];
            }
            linalg::solve_lower(ly, d, &mut col);
            acc += col.iter().map(|v| v * v).sum::<f64>();
        }
        acc
    };
    let maha = |l: &[f64]| {
        let mut dm: Vec<f64> = a.mean.iter().zip(&b.mean).map(|(x, y)| x - y).collect();
        linalg::solve_lower(l, d, &mut dm);
        dm.iter().map(|v| v * v).sum::<f64>()
    };
    (
        (0.5 * (trace(&a.chol, &b.chol) + trace(&b.chol, &a.chol) - 2.0 * d as f64)).max(0.0),
        f64::midpoint(maha(&a.chol), maha(&b.chol)),
    )
}

/// Squared Mahalanobis distance between the centres in the metric of the broader
/// Gaussian (larger `det S`).
fn broad_mahalanobis(a: &GaussianProposal, b: &GaussianProposal) -> f64 {
    let d = a.mean.len();
    let log_det = |q: &GaussianProposal| linalg::chol_log_det(&q.chol, d);
    let broad = if log_det(a) >= log_det(b) { a } else { b };
    let mut dm: Vec<f64> = a.mean.iter().zip(&b.mean).map(|(x, y)| x - y).collect();
    linalg::solve_lower(&broad.chol, d, &mut dm);
    dm.iter().map(|v| v * v).sum()
}

/// Basin identity threshold: the upper-`alpha` quantile of `chi^2_d`.
///
/// For two basins with a common covariance `D_J` is the squared Mahalanobis distance of
/// their centres, which is `chi^2_d` distributed when one centre is a draw from the
/// other basin's Gaussian; `D_J` above this quantile rejects "same basin" at the
/// contract's level `alpha`. Solved by bisection on [`crate::num::chi2_sf`] to machine
/// precision (`f64::MANTISSA_DIGITS` halvings).
pub fn basin_identity_threshold(d: usize, alpha: f64) -> f64 {
    let d = d.max(1);
    let mut hi = d as f64;
    while crate::num::chi2_sf(hi, d) > alpha && hi.is_finite() {
        hi *= 2.0;
    }
    if !hi.is_finite() {
        return f64::MAX;
    }
    let mut lo = 0.0;
    for _ in 0..f64::MANTISSA_DIGITS {
        let mid = f64::midpoint(lo, hi);
        if crate::num::chi2_sf(mid, d) > alpha {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    hi
}

/// Two Gaussians are the same mixture component iff their symmetric Jeffreys divergence
/// is within [`basin_identity_threshold`].
pub fn same_component(a: &GaussianProposal, b: &GaussianProposal, alpha: f64) -> bool {
    jeffreys_divergence(a, b) <= basin_identity_threshold(a.mean.len(), alpha)
}

/// Scale-aware basin identity of two Pathfinder results (threshold `tau` =
/// [`basin_identity_threshold`]):
///
/// * both endpoints Hessian-certified maxima: distinct maxima (`D_J` of their Laplace
///   Gaussians `> tau`) are distinct basins; one maximum is one basin **unless** the two
///   Gaussians are nested scale components of it — centres within `tau` in the broader
///   one's metric, scale part of `D_J` above `tau`, and both carrying mass: ELBOs within
///   `ln(1 / alpha)` (for disjoint components `ELBO_k ~ ln Z + ln w_k`, so this keeps a
///   component holding at least `alpha` of the other's mass; lighter ones are the
///   defensive tail's job). A sharp spike inside a broad slab is never merged; pieces of
///   one curved ridge approximated at different points (non-nested) climb to the same
///   certified maximum and are merged;
/// * otherwise (no certificate): `D_J` of the two path Gaussians `<= tau`.
pub fn same_basin(a: &PathfinderResult, b: &PathfinderResult, alpha: f64) -> bool {
    let tau = basin_identity_threshold(a.q.mean.len(), alpha);
    match (&a.laplace, &b.laplace) {
        (Some(la), Some(lb)) => {
            if jeffreys_divergence(la, lb) > tau {
                return false;
            }
            let nested = broad_mahalanobis(&a.q, &b.q) <= tau;
            let (scale, _) = jeffreys_parts(&a.q, &b.q);
            let both_carry_mass = (a.elbo - b.elbo).abs() <= -alpha.ln();
            !(nested && scale > tau && both_carry_mass)
        }
        _ => jeffreys_divergence(&a.q, &b.q) <= tau,
    }
}

/// Launch cap of the mode discovery: the smallest `K` with `(1 - alpha)^K <= alpha`.
///
/// After `K` independent launches a basin whose attraction mass is at least `alpha` has
/// been missed with probability at most `alpha`, so further launches cannot change the
/// `alpha`-level conclusion; the Good–Turing rule usually stops long before.
pub fn discovery_launch_cap(alpha: f64) -> usize {
    let k = alpha.ln() / (1.0 - alpha).ln();
    if k.is_finite() && k >= 1.0 {
        k.ceil() as usize
    } else {
        1
    }
}

/// Good–Turing estimate `n_1 / K` of the attraction mass of still-unseen basins, from the
/// launch counts per discovered basin (`n_1` = basins seen exactly once, `K` = launches).
pub fn good_turing_unseen_mass(hits: &[usize]) -> f64 {
    let k: usize = hits.iter().sum();
    if k == 0 {
        return 1.0;
    }
    hits.iter().filter(|&&h| h == 1).count() as f64 / k as f64
}

/// One-sided upper `1 - alpha` confidence bound on the unseen-basin mass: the Good–Turing
/// estimate `n_1 / K` plus `z_{1 - alpha}` standard errors from Esty's (1983) variance
/// `Var ~ (n_1 (1 - n_1 / K) + 2 n_2) / K^2` (`n_2` = basins seen exactly twice). With
/// few launches the point estimate is `0` as soon as every basin was re-seen once, which
/// stops too early when launches are correlated (antithetic pairs land in mirrored basins
/// together); the `n_2` term keeps launching until the counts are stable.
pub fn good_turing_unseen_upper(hits: &[usize], alpha: f64) -> f64 {
    let k: usize = hits.iter().sum();
    if k == 0 {
        return 1.0;
    }
    let kf = k as f64;
    let n1 = hits.iter().filter(|&&h| h == 1).count() as f64;
    let n2 = hits.iter().filter(|&&h| h == 2).count() as f64;
    let var = (n1 * (1.0 - n1 / kf) + 2.0 * n2).max(0.0) / (kf * kf);
    n1 / kf + numenomics_core::special::normal_quantile(1.0 - alpha) * var.sqrt()
}

/// Probability that an undiscovered `(B + 1)`-th basin of equal attraction share
/// `1 / (B + 1)` was missed by all `K` independent launches: `(1 - 1 / (B + 1))^K`.
///
/// Complements [`good_turing_unseen_upper`], whose Esty variance vanishes whenever
/// `n_1 = n_2 = 0` (e.g. `hits = [3, 3]` after 6 launches on a 4- or 8-mode posterior):
/// stopping requires this equal-share miss probability to also fall to `alpha`.
pub fn equal_share_miss_prob(n_basins: usize, launches: usize) -> f64 {
    if n_basins == 0 || launches == 0 {
        return 1.0;
    }
    let p_miss = 1.0 - 1.0 / (n_basins as f64 + 1.0);
    p_miss.powi(launches.min(i32::MAX as usize) as i32)
}

/// Compact `O(r d)` square-root representation of an L-BFGS Gaussian `N(mean, H_k)` where
/// `H_k = alpha (I_d - Q Q^T) + Q B Q^T`, `Q` has `r <= min(d, 2 m)` orthonormal columns
/// (`Q^T Q = I_r`), and `B = L_B L_B^T` (`r x r` SPD).
///
/// The square-root factor `F = sqrt(alpha) (I_d - Q Q^T) + Q L_B Q^T` satisfies `F F^T = H_k`
/// (`Cascade.Bridges.BudgetLeaseAndPathfinder.compact_lbfgs_factor_mul_transpose`), so draws
/// `y = mean + F z` cost `O(r d)` and their exact log-density needs zero triangular solves.
#[derive(Clone)]
struct CompactGaussian {
    mean: Vec<f64>,
    alpha: f64,
    sqrt_alpha: f64,
    /// Orthonormal columns `q_0, ..., q_{r-1}` (each length `d`).
    q_cols: Vec<Vec<f64>>,
    /// Symmetric square root `S_B = B^{1/2}` of `B = Q^T H_k Q` (row-major `r x r`), making
    /// `F = sqrt(alpha) (I_d - Q Q^T) + Q S_B Q^T = H_k^{1/2}` basis-independent so CRN ELBO
    /// draws stay smoothly paired across L-BFGS iterations even when `Q` changes basis.
    s_b: Vec<f64>,
    /// `B - alpha I_r` (row-major `r x r`) for one-shot dense materialization at the end.
    b_minus_alpha: Vec<f64>,
    log_det_half: f64,
}

impl CompactGaussian {
    fn isotropic(mean: Vec<f64>, alpha: f64) -> Option<Self> {
        if !(alpha.is_finite() && alpha > 0.0) {
            return None;
        }
        let d = mean.len();
        let sqrt_alpha = alpha.sqrt();
        let log_det_half = 0.5 * d as f64 * alpha.ln();
        log_det_half.is_finite().then_some(Self {
            mean,
            alpha,
            sqrt_alpha,
            q_cols: Vec::new(),
            s_b: Vec::new(),
            b_minus_alpha: Vec::new(),
            log_det_half,
        })
    }

    /// Compute `out = H_k^{1/2} z = sqrt(alpha) z + Q (S_B - sqrt(alpha) I_r) (Q^T z)` in `O(r d)`.
    fn apply_factor_into(&self, z: &[f64], out: &mut [f64]) {
        let sa = self.sqrt_alpha;
        for (o, &zi) in out.iter_mut().zip(z) {
            *o = sa * zi;
        }
        let r = self.q_cols.len();
        if r == 0 {
            return;
        }
        let mut t = [0.0_f64; 2 * MIN_CURVATURE_PAIRS];
        for (i, qi) in self.q_cols.iter().enumerate() {
            t[i] = dot(qi, z);
        }
        for i in 0..r {
            let row = &self.s_b[(i * r)..(i * r + r)];
            let sbt: f64 = row.iter().zip(&t[..r]).map(|(a, b)| a * b).sum();
            let coeff = sbt - sa * t[i];
            if coeff != 0.0 {
                simd::axpy(out, coeff, &self.q_cols[i]);
            }
        }
    }

    /// Materialize the dense `GaussianProposal` (`H = alpha I_d + Q (B - alpha I_r) Q^T`)
    /// via `O(r d^2)` SIMD rank-`r` updates (`r <= 16`).
    fn to_dense_proposal(&self) -> Result<GaussianProposal, VNextError> {
        let d = self.mean.len();
        let r = self.q_cols.len();
        if r == 0 {
            return Ok(GaussianProposal::isotropic(
                self.mean.clone(),
                self.sqrt_alpha,
            ));
        }
        // `W_p = sum_l (B - alpha I)_{p, l} q_l` (each length `d`), then `H += sum_p q_p W_p^T`.
        let mut w_cols = vec![vec![0.0; d]; r];
        for p in 0..r {
            for l in 0..r {
                let c = self.b_minus_alpha[p * r + l];
                if c != 0.0 {
                    simd::axpy(&mut w_cols[p], c, &self.q_cols[l]);
                }
            }
        }
        let mut h = vec![0.0; d * d];
        for i in 0..d {
            let row = &mut h[i * d..(i + 1) * d];
            row[i] = self.alpha;
            for p in 0..r {
                let qip = self.q_cols[p][i];
                if qip != 0.0 {
                    simd::axpy(row, qip, &w_cols[p]);
                }
            }
        }
        for i in 0..d {
            for j in 0..i {
                let v = f64::midpoint(h[i * d + j], h[j * d + i]);
                h[i * d + j] = v;
                h[j * d + i] = v;
            }
        }
        GaussianProposal::from_cov(self.mean.clone(), &h)
    }
}

/// Candidate Gaussian held during a Pathfinder run: compact `O(m d)` for L-BFGS iterates
/// (materialized to dense `GaussianProposal` at most once at the end when `exclude` is empty),
/// or dense for Hessian-certified Laplace candidates.
#[derive(Clone)]
enum Candidate {
    Compact(CompactGaussian),
    Dense(GaussianProposal),
}

impl Candidate {
    fn into_dense(self) -> Result<GaussianProposal, VNextError> {
        match self {
            Self::Compact(c) => c.to_dense_proposal(),
            Self::Dense(q) => Ok(q),
        }
    }
}

/// Limited-memory BFGS inverse-Hessian history (`m = MIN_CURVATURE_PAIRS = 8`).
struct LbfgsHistory {
    d: usize,
    m: usize,
    s: Vec<Vec<f64>>,
    y: Vec<Vec<f64>>,
    rho: Vec<f64>,
    alpha: f64,
}

impl LbfgsHistory {
    fn new(d: usize, init_alpha: f64) -> Self {
        Self {
            d,
            m: MIN_CURVATURE_PAIRS,
            s: Vec::with_capacity(MIN_CURVATURE_PAIRS),
            y: Vec::with_capacity(MIN_CURVATURE_PAIRS),
            rho: Vec::with_capacity(MIN_CURVATURE_PAIRS),
            alpha: init_alpha,
        }
    }

    /// Push a secant pair `(s, y)` (`y = grad(-ln p)_new - grad(-ln p)_old`) if curvature is
    /// strictly positive. Returns `true` iff accepted.
    fn push(&mut self, s_vec: Vec<f64>, y_vec: Vec<f64>) -> bool {
        let s2 = dot(&s_vec, &s_vec);
        let y2 = dot(&y_vec, &y_vec);
        let sy = dot(&s_vec, &y_vec);
        if !(sy > f64::EPSILON * s2.sqrt() && sy.is_finite() && y2 > 0.0 && y2.is_finite()) {
            return false;
        }
        let new_alpha = sy / y2;
        if !(new_alpha.is_finite() && new_alpha > 0.0) {
            return false;
        }
        if self.s.len() == self.m {
            self.s.remove(0);
            self.y.remove(0);
            self.rho.remove(0);
        }
        self.s.push(s_vec);
        self.y.push(y_vec);
        self.rho.push(1.0 / sy);
        self.alpha = new_alpha;
        true
    }

    /// Two-loop L-BFGS recursion `H_k g` in `O(m d)` time.
    fn apply(&self, g: &[f64]) -> Vec<f64> {
        let k = self.s.len();
        let mut q = g.to_vec();
        let mut a = [0.0_f64; MIN_CURVATURE_PAIRS];
        for j in (0..k).rev() {
            let aj = self.rho[j] * dot(&self.s[j], &q);
            a[j] = aj;
            simd::axpy(&mut q, -aj, &self.y[j]);
        }
        for v in &mut q {
            *v *= self.alpha;
        }
        for j in 0..k {
            let bj = self.rho[j] * dot(&self.y[j], &q);
            simd::axpy(&mut q, a[j] - bj, &self.s[j]);
        }
        q
    }

    /// Compact `O(m^2 d)` thin-QR / Woodbury factor of the local Gaussian
    /// `N(x + H_k g, H_k)` (Byrd, Nocedal & Schnabel 1994, Eq. 2.26; Zhang et al. 2022).
    fn compact_gaussian(&self, x: &[f64], g: &[f64]) -> Option<CompactGaussian> {
        let d = self.d;
        let hg = self.apply(g);
        let mean: Vec<f64> = x.iter().zip(&hg).map(|(a, b)| a + b).collect();
        let k = self.s.len();
        if k == 0 {
            return CompactGaussian::isotropic(mean, self.alpha);
        }
        let alpha = self.alpha;
        if !(alpha.is_finite() && alpha > 0.0) {
            return None;
        }

        // 1. Upper-triangular `R` (`R_{ij} = s_i . y_j` for `i <= j`) and its inverse `R_inv`.
        let mut r_mat = vec![0.0; k * k];
        for i in 0..k {
            for j in i..k {
                r_mat[i * k + j] = dot(&self.s[i], &self.y[j]);
            }
        }
        let mut r_inv = vec![0.0; k * k];
        for col in 0..k {
            let diag = r_mat[col * k + col];
            if !(diag > 0.0 && diag.is_finite()) {
                return None;
            }
            r_inv[col * k + col] = 1.0 / diag;
            for i in (0..col).rev() {
                let mut sum = 0.0;
                for j in (i + 1)..=col {
                    sum += r_mat[i * k + j] * r_inv[j * k + col];
                }
                r_inv[i * k + col] = -sum / r_mat[i * k + i];
            }
        }

        // 2. `T = D + alpha Y^T Y` (`k x k` symmetric) and `M` (`2k x 2k` symmetric).
        let mut t_mat = vec![0.0; k * k];
        for i in 0..k {
            for j in 0..=i {
                let v = alpha * dot(&self.y[i], &self.y[j]);
                t_mat[i * k + j] = v;
                t_mat[j * k + i] = v;
            }
            t_mat[i * k + i] += r_mat[i * k + i];
        }
        // `M00 = R_inv^T * T * R_inv` (`k x k`).
        let mut tr = vec![0.0; k * k];
        for i in 0..k {
            for j in 0..k {
                let mut s = 0.0;
                for p in 0..=j {
                    s += t_mat[i * k + p] * r_inv[p * k + j];
                }
                tr[i * k + j] = s;
            }
        }
        let p = 2 * k;
        let mut m_mat = vec![0.0; p * p];
        for i in 0..k {
            for j in 0..k {
                let mut s = 0.0;
                for l in 0..=i {
                    s += r_inv[l * k + i] * tr[l * k + j];
                }
                m_mat[i * p + j] = s;
                // `-R_inv^T` in top-right and `-R_inv` in bottom-left.
                m_mat[i * p + (k + j)] = -r_inv[j * k + i];
                m_mat[(k + i) * p + j] = -r_inv[i * k + j];
            }
        }

        // 3. Thin QR of `W = [S, alpha Y]` (`d x 2k`) via two-pass Modified Gram-Schmidt,
        //    automatically handling `2k > d` and near-collinear secant pairs (`r <= min(d, 2k)`).
        let mut q_cols: Vec<Vec<f64>> = Vec::with_capacity(p.min(d));
        let mut r_w: Vec<Vec<f64>> = Vec::with_capacity(p.min(d));
        let mut v = vec![0.0; d];
        for j in 0..p {
            if j < k {
                v.copy_from_slice(&self.s[j]);
            } else {
                for (vi, &yi) in v.iter_mut().zip(&self.y[j - k]) {
                    *vi = alpha * yi;
                }
            }
            let orig_norm = dot(&v, &v).sqrt();
            if !(orig_norm > 0.0 && orig_norm.is_finite()) {
                continue;
            }
            let r_cur = q_cols.len();
            // Two-pass MGS reorthogonalization for machine-precision `Q^T Q = I_r`.
            for _pass in 0..2 {
                for i in 0..r_cur {
                    let h = dot(&q_cols[i], &v);
                    r_w[i][j] += h;
                    simd::axpy(&mut v, -h, &q_cols[i]);
                }
            }
            let v_norm = dot(&v, &v).sqrt();
            if r_cur < d && v_norm > 1e-12 * orig_norm {
                let inv = 1.0 / v_norm;
                let q_new: Vec<f64> = v.iter().map(|&x| x * inv).collect();
                let mut rw_row = vec![0.0; p];
                rw_row[j] = v_norm;
                q_cols.push(q_new);
                r_w.push(rw_row);
            }
        }

        let r = q_cols.len();
        if r == 0 {
            return CompactGaussian::isotropic(mean, alpha);
        }

        // 4. `B_delta = R_w M R_w^T` (`r x r`) and `B = alpha I_r + B_delta`, then `r x r` Cholesky.
        let mut rw_m = vec![0.0; r * p];
        for i in 0..r {
            for j in 0..p {
                let mut s = 0.0;
                for l in 0..p {
                    s += r_w[i][l] * m_mat[l * p + j];
                }
                rw_m[i * p + j] = s;
            }
        }
        let mut b_minus_alpha = vec![0.0; r * r];
        for i in 0..r {
            for j in 0..=i {
                let mut s = 0.0;
                for l in 0..p {
                    s += rw_m[i * p + l] * r_w[j][l];
                }
                b_minus_alpha[i * r + j] = s;
                b_minus_alpha[j * r + i] = s;
            }
        }
        let mut b_mat = b_minus_alpha.clone();
        for i in 0..r {
            b_mat[i * r + i] += alpha;
        }
        // Symmetric square root `S_B = B^{1/2}` (`r <= 16`) so `F = H_k^{1/2}` is
        // basis-independent and keeps CRN ELBO estimates smoothly coupled across iterations.
        let (vals, vecs) = linalg::sym_eig(&b_mat, r);
        if vals.iter().any(|&v| !(v > 0.0 && v.is_finite())) {
            return None;
        }
        let s_b = linalg::eig_rebuild(&vals, &vecs, r, f64::sqrt);
        let log_det_half =
            0.5 * (d - r) as f64 * alpha.ln() + 0.5 * vals.iter().map(|v| v.ln()).sum::<f64>();
        log_det_half.is_finite().then_some(CompactGaussian {
            mean,
            alpha,
            sqrt_alpha: alpha.sqrt(),
            q_cols,
            s_b,
            b_minus_alpha,
            log_det_half,
        })
    }
}

/// Shared state of one Pathfinder run (one or more L-BFGS segments joined by saddle
/// escapes): evaluation counter, common random numbers and the best candidates.
struct PathState<'a, 'b> {
    ev: Eval<'a>,
    d: usize,
    max_evals: usize,
    zs: Vec<Vec<f64>>,
    /// Precomputed `(1 / K) sum_k ||z_k||^2` for zero-solve ELBO evaluation.
    mean_z_norm2: f64,
    y: Vec<f64>,
    lz: Vec<f64>,
    /// Gaussians a candidate must differ from (Jeffreys identity) to count as novel.
    exclude: &'b [GaussianProposal],
    alpha: f64,
    best: Option<(f64, Candidate)>,
    best_dense: Option<(f64, GaussianProposal)>,
    best_novel: Option<(f64, GaussianProposal)>,
}

impl PathState<'_, '_> {
    fn can_afford(&self, n: usize) -> bool {
        self.ev.n + n <= self.max_evals
    }

    /// Zero-solve ELBO for a dense `GaussianProposal`: since `y = mean + L z`, `L^{-1}(y - mean) = z`,
    /// so `ln q(y) = -0.5 ||z||^2 - q.log_det_half() - d * HALF_LN_2PI` identically without
    /// calling `solve_lower` (`Cascade.Bridges.BudgetLeaseAndPathfinder.gaussian_log_prob_zero_solve`).
    fn elbo(&mut self, q: &GaussianProposal) -> f64 {
        let d = self.d;
        let mut lp_sum = 0.0;
        for z in &self.zs {
            linalg::mul_lower_into(&q.chol, d, z, &mut self.lz);
            for ((yi, m), l) in self.y.iter_mut().zip(&q.mean).zip(self.lz.iter()) {
                *yi = m + l;
            }
            let lp = self.ev.value(&self.y);
            if !lp.is_finite() {
                return f64::NEG_INFINITY;
            }
            lp_sum += lp;
        }
        lp_sum / self.zs.len() as f64
            + 0.5 * self.mean_z_norm2
            + q.log_det_half()
            + d as f64 * HALF_LN_2PI
    }

    /// Zero-solve `O(K r d)` ELBO for a compact L-BFGS Gaussian `N(mean, F F^T)`.
    fn elbo_compact(&mut self, q: &CompactGaussian) -> f64 {
        let d = self.d;
        let mut lp_sum = 0.0;
        for z in &self.zs {
            q.apply_factor_into(z, &mut self.lz);
            for ((yi, m), l) in self.y.iter_mut().zip(&q.mean).zip(self.lz.iter()) {
                *yi = m + l;
            }
            let lp = self.ev.value(&self.y);
            if !lp.is_finite() {
                return f64::NEG_INFINITY;
            }
            lp_sum += lp;
        }
        lp_sum / self.zs.len() as f64
            + 0.5 * self.mean_z_norm2
            + q.log_det_half
            + d as f64 * HALF_LN_2PI
    }

    /// ELBO of a dense candidate (caller checked the budget), recorded as the best overall,
    /// best materializable dense, and/or best novel candidate.
    fn offer(&mut self, q: GaussianProposal) -> f64 {
        let e = self.elbo(&q);
        if !self.exclude.is_empty() {
            let novel = self
                .exclude
                .iter()
                .all(|b| !same_component(&q, b, self.alpha));
            if novel && self.best_novel.as_ref().is_none_or(|(b, _)| e > *b) {
                self.best_novel = Some((e, q.clone()));
            }
        }
        if self.best_dense.as_ref().is_none_or(|(b, _)| e > *b) {
            self.best_dense = Some((e, q.clone()));
        }
        if self.best.as_ref().is_none_or(|(b, _)| e > *b) {
            self.best = Some((e, Candidate::Dense(q)));
        }
        e
    }

    /// ELBO of a compact L-BFGS candidate: avoids dense `d x d` materialization unless
    /// `exclude` requires a Jeffreys novelty check. When `exclude` is non-empty and dense
    /// materialization fails, the unmaterializable candidate is NOT retained in `best`.
    fn offer_compact(&mut self, q: CompactGaussian) -> f64 {
        let e = self.elbo_compact(&q);
        if !self.exclude.is_empty() {
            if let Ok(dense) = q.to_dense_proposal() {
                let novel = self
                    .exclude
                    .iter()
                    .all(|b| !same_component(&dense, b, self.alpha));
                if novel && self.best_novel.as_ref().is_none_or(|(b, _)| e > *b) {
                    self.best_novel = Some((e, dense.clone()));
                }
                if self.best_dense.as_ref().is_none_or(|(b, _)| e > *b) {
                    self.best_dense = Some((e, dense.clone()));
                }
                if self.best.as_ref().is_none_or(|(b, _)| e > *b) {
                    self.best = Some((e, Candidate::Dense(dense)));
                }
            }
            return e;
        }
        if self.best.as_ref().is_none_or(|(b, _)| e > *b) {
            self.best = Some((e, Candidate::Compact(q)));
        }
        e
    }

    /// Resolve the winning `(elbo, GaussianProposal)` without ever transferring an ELBO across
    /// distinct proposals: if compact materialization fails, fall back to `best_dense` (with
    /// its own ELBO) or explicitly rescore the fallback proposal.
    fn finish(&mut self, x: &[f64], g: &[f64], last_bfgs: &BfgsEngine) -> (f64, GaussianProposal) {
        if let Some(b) = self.best_novel.take() {
            return b;
        }
        if let Some((e, cand)) = self.best.take() {
            if let Ok(q) = cand.into_dense() {
                return (e, q);
            }
            if let Some(b) = self.best_dense.take() {
                return b;
            }
        }
        let q = last_bfgs
            .fallback_proposal(x, g)
            .unwrap_or_else(|| GaussianProposal::isotropic(x.to_vec(), 1.0));
        let e = if self.can_afford(self.zs.len()) {
            self.elbo(&q)
        } else {
            f64::NEG_INFINITY
        };
        (e, q)
    }
}

/// Quasi-Newton curvature representation: exact dense BFGS when `d <= 2 * MIN_CURVATURE_PAIRS`
/// (where `2 m >= d`, so dense `d x d` is both faster and exact) and compact `m = 8` L-BFGS
/// (`O(m^2 d)` thin-QR/Woodbury) for all `d > 2 * MIN_CURVATURE_PAIRS`.
enum BfgsEngine {
    Dense { d: usize, h: Vec<f64> },
    Compact(LbfgsHistory),
}

impl BfgsEngine {
    fn new(d: usize, init_alpha: f64) -> Self {
        if d <= 2 * MIN_CURVATURE_PAIRS {
            let mut h = vec![0.0; d * d];
            for i in 0..d {
                h[i * d + i] = init_alpha;
            }
            Self::Dense { d, h }
        } else {
            Self::Compact(LbfgsHistory::new(d, init_alpha))
        }
    }

    fn apply(&self, g: &[f64]) -> Vec<f64> {
        match self {
            Self::Dense { d, h } => linalg::matvec(h, *d, *d, g),
            Self::Compact(lbfgs) => lbfgs.apply(g),
        }
    }

    fn push(&mut self, s: Vec<f64>, yv: Vec<f64>, first_iter: bool) -> bool {
        match self {
            Self::Dense { d, h } => {
                let d = *d;
                let s_norm2 = dot(&s, &s);
                let sy = dot(&s, &yv);
                if first_iter && sy > 0.0 {
                    let yy = dot(&yv, &yv);
                    if yy > 0.0 && yy.is_finite() {
                        h.fill(0.0);
                        let scale = sy / yy;
                        for i in 0..d {
                            h[i * d + i] = scale;
                        }
                    }
                }
                if !(sy > f64::EPSILON * s_norm2.sqrt()) {
                    return false;
                }
                let rho = 1.0 / sy;
                let hy = linalg::matvec(h, d, d, &yv);
                let yhy = dot(&yv, &hy);
                let c = rho * rho * yhy + rho;
                for i in 0..d {
                    let row = &mut h[i * d..(i + 1) * d];
                    let (si, hyi) = (s[i], hy[i]);
                    for j in 0..d {
                        row[j] += -rho * (si * hy[j] + hyi * s[j]) + c * si * s[j];
                    }
                }
                for i in 0..d {
                    for j in 0..i {
                        let v = f64::midpoint(h[i * d + j], h[j * d + i]);
                        h[i * d + j] = v;
                        h[j * d + i] = v;
                    }
                }
                true
            }
            Self::Compact(lbfgs) => lbfgs.push(s, yv),
        }
    }

    fn offer_to(&self, st: &mut PathState<'_, '_>, x: &[f64], g: &[f64]) -> Option<f64> {
        match self {
            Self::Dense { d, h, .. } => {
                let hg = linalg::matvec(h, *d, *d, g);
                let mean: Vec<f64> = x.iter().zip(&hg).map(|(a, b)| a + b).collect();
                let q = GaussianProposal::from_cov(mean, h).ok()?;
                Some(st.offer(q))
            }
            Self::Compact(lbfgs) => {
                let q = lbfgs.compact_gaussian(x, g)?;
                Some(st.offer_compact(q))
            }
        }
    }

    fn fallback_proposal(&self, x: &[f64], g: &[f64]) -> Option<GaussianProposal> {
        match self {
            Self::Dense { d, h, .. } => {
                let hg = linalg::matvec(h, *d, *d, g);
                let mean: Vec<f64> = x.iter().zip(&hg).map(|(a, b)| a + b).collect();
                GaussianProposal::from_cov(mean, h).ok()
            }
            Self::Compact(lbfgs) => lbfgs
                .compact_gaussian(x, g)
                .and_then(|c| c.to_dense_proposal().ok()),
        }
    }
}

/// Endpoint of one quasi-Newton segment.
struct Segment {
    x: Vec<f64>,
    lp: f64,
    g: Vec<f64>,
    bfgs: BfgsEngine,
    iterations: usize,
}

/// One quasi-Newton ascent segment from `(x, lp, g)` with the ELBO stopping law: exact dense
/// BFGS for `d <= 16` and compact `m = 8` L-BFGS (`O(m^2 d)`) for `d > 16`.
fn segment(st: &mut PathState<'_, '_>, mut x: Vec<f64>, mut lp: f64, mut g: Vec<f64>) -> Segment {
    let d = st.d;
    let gnorm = g
        .iter()
        .map(|v| v * v)
        .sum::<f64>()
        .sqrt()
        .max(f64::MIN_POSITIVE);
    let mut bfgs = BfgsEngine::new(d, 1.0 / gnorm.max(1.0));
    let mut prev_best = f64::NEG_INFINITY;
    let mut iterations = 0;
    let mut n_pairs = 0usize;
    let mut small_streak = 0usize;
    let mut evaluated_last = false;
    let stride = if crate::tce::hmc::dense_cov_dof(d).is_none_or(|p_cov| p_cov > st.max_evals) {
        MIN_CURVATURE_PAIRS
    } else {
        elbo_stride(d)
    };
    let min_pairs = d.clamp(1, MIN_CURVATURE_PAIRS);
    loop {
        iterations += 1;
        if !st.can_afford(1) {
            break;
        }
        let dir = bfgs.apply(&g);
        let slope: f64 = dir.iter().zip(&g).map(|(a, b)| a * b).sum();
        if !(slope > 0.0) {
            break;
        }
        let Some((xn, lpn, gn)) = armijo_step(st, &x, lp, &dir, slope) else {
            break;
        };
        let s: Vec<f64> = xn.iter().zip(&x).map(|(a, b)| a - b).collect();
        let s_norm2: f64 = s.iter().map(|v| v * v).sum();
        // y = grad f(new) - grad f(old) with f = -ln p.
        let yv: Vec<f64> = g.iter().zip(&gn).map(|(a, b)| a - b).collect();
        if bfgs.push(s, yv, iterations == 1) {
            n_pairs += 1;
        }
        x = xn;
        lp = lpn;
        g = gn;
        evaluated_last = false;
        // ELBO only after a real move, on the stride schedule.
        if !(s_norm2 > 0.0) || (iterations - 1) % stride != 0 {
            continue;
        }
        if !st.can_afford(st.zs.len()) {
            break;
        }
        let Some(elbo) = bfgs.offer_to(st, &x, &g) else {
            continue;
        };
        evaluated_last = true;
        let gain = elbo - prev_best;
        let small = !(gain >= (d as f64 / 2.0).sqrt());
        small_streak = if small { small_streak + 1 } else { 0 };
        // The stopping law fires only once the curvature history spans min(d, 8)
        // directions, or after two consecutive small gains (no premature step-2 stop).
        if small && iterations > 1 && (n_pairs >= min_pairs || small_streak >= 2) {
            break;
        }
        prev_best = prev_best.max(elbo);
    }
    // The final iterate competes too when the stride skipped it.
    if !evaluated_last && st.can_afford(st.zs.len()) {
        let _ = bfgs.offer_to(st, &x, &g);
    }
    Segment {
        x,
        lp,
        g,
        bfgs,
        iterations,
    }
}

/// Backtracking Armijo step along the ascent direction `dir` (`slope = g . dir > 0`).
fn armijo_step(
    st: &mut PathState<'_, '_>,
    x: &[f64],
    lp: f64,
    dir: &[f64],
    slope: f64,
) -> Option<(Vec<f64>, f64, Vec<f64>)> {
    let mut t = 1.0;
    for _ in 0..60 {
        if !st.can_afford(1) {
            return None;
        }
        let xn: Vec<f64> = x.iter().zip(dir).map(|(a, b)| a + t * b).collect();
        // The sufficient increase can round to zero at a stationary point.
        // Once the step itself rounds away, further halving cannot move x.
        // Preserve the remaining evaluations for curvature certification.
        if xn == x {
            return None;
        }
        let (lpn, gn) = st.ev.grad(&xn);
        // Armijo sufficient-increase condition.
        if lpn.is_finite() && lpn >= lp + 1e-4 * t * slope {
            return Some((xn, lpn, gn));
        }
        t *= 0.5;
    }
    None
}

/// Attractor polish: continue cheap quasi-Newton ascent from a segment endpoint **without**
/// ELBO evaluations until the quasi-Newton decrement `g^T H g` reaches `resolved = eps^(2/3)`,
/// the line search stalls, or `cap` evaluations are spent. Tight polishing costs `1` gradient
/// per step and brings the iterate directly into the quadratic basin so the subsequent
/// `2 d`-gradient finite-difference Hessian certificate succeeds in a single shot.
fn polish(st: &mut PathState<'_, '_>, seg: Segment, cap: usize) -> Segment {
    let Segment {
        mut x,
        mut lp,
        mut g,
        mut bfgs,
        mut iterations,
    } = seg;
    let tol = if st.d <= 2 * MIN_CURVATURE_PAIRS {
        1.0
    } else {
        f64::EPSILON.cbrt().powi(2)
    };
    let stop_at = st.ev.n.saturating_add(cap);
    while st.ev.n < stop_at {
        let dir = bfgs.apply(&g);
        let slope: f64 = dir.iter().zip(&g).map(|(a, b)| a * b).sum();
        if !(slope > tol) {
            break;
        }
        let Some((xn, lpn, gn)) = armijo_step(st, &x, lp, &dir, slope) else {
            break;
        };
        let s: Vec<f64> = xn.iter().zip(&x).map(|(a, b)| a - b).collect();
        let yv: Vec<f64> = g.iter().zip(&gn).map(|(a, b)| a - b).collect();
        bfgs.push(s, yv, false);
        (x, lp, g) = (xn, lpn, gn);
        iterations += 1;
    }
    Segment {
        x,
        lp,
        g,
        bfgs,
        iterations,
    }
}

/// Symmetric central-difference `-H` (negative Hessian of `ln p`) at `x` from `2 d`
/// gradients, with the truncation/round-off-balancing step `eps^(1/3) max(1, |x_i|)`
/// (Nocedal & Wright, Sec. 8.1). `None` on a non-finite gradient.
fn fd_neg_hessian(ev: &mut Eval<'_>, x: &[f64]) -> Option<Vec<f64>> {
    let d = x.len();
    let cbrt_eps = f64::EPSILON.cbrt();
    let mut h = vec![0.0; d * d];
    let mut xp = x.to_vec();
    for i in 0..d {
        let step = cbrt_eps * x[i].abs().max(1.0);
        let (hi, lo) = (x[i] + step, x[i] - step);
        xp[i] = hi;
        let (lp_hi, g_hi) = ev.grad(&xp);
        xp[i] = lo;
        let (lp_lo, g_lo) = ev.grad(&xp);
        xp[i] = x[i];
        let width = hi - lo;
        if !(lp_hi.is_finite() && lp_lo.is_finite() && width > 0.0) {
            return None;
        }
        for j in 0..d {
            h[j * d + i] = -(g_hi[j] - g_lo[j]) / width;
        }
    }
    for i in 0..d {
        for j in 0..i {
            let v = f64::midpoint(h[i * d + j], h[j * d + i]);
            h[i * d + j] = v;
            h[j * d + i] = v;
        }
    }
    h.iter().all(|v| v.is_finite()).then_some(h)
}

/// Outcome of the endpoint curvature certificate.
enum Certificate {
    /// `-H` positive definite: the Laplace Gaussian at the Newton point, optional Cholesky
    /// factor `L_prec` of `-H` (for zero-Hessian chord-Newton refinement), the Newton step
    /// `(-H)^{-1} g`, and the squared Newton decrement `g^T (-H)^{-1} g`.
    Maximum {
        laplace: GaussianProposal,
        l_prec: Option<Vec<f64>>,
        step: Vec<f64>,
        decrement2: f64,
    },
    /// A critical point with a non-positive curvature direction (unit eigenvector) and
    /// the step length at which the quadratic model gains half a nat.
    Saddle { direction: Vec<f64>, scale: f64 },
    /// Unaffordable, non-finite, or a non-critical indefinite point (left to the ELBO).
    None,
}

/// Row-sum infinity norm `||A||_inf = max_i sum_j |A_ij|` of a row-major `d x d` matrix.
fn matrix_norm_inf(a: &[f64], d: usize) -> f64 {
    let mut max_row = 0.0_f64;
    for i in 0..d {
        let row_sum: f64 = a[i * d..(i + 1) * d].iter().map(|v| v.abs()).sum();
        if !row_sum.is_finite() {
            return f64::INFINITY;
        }
        max_row = max_row.max(row_sum);
    }
    max_row
}

/// Curvature certificate for a given symmetric `-H` at `(x, g)`.
///
/// * Fast path: direct Cholesky on `-H`, accepted ONLY when the conservative infinity-norm
///   condition bound `2 * fd_floor * ||-H||_inf * ||(-H)^{-1}||_inf < 1.0` strictly guarantees
///   `lambda_min(-H) > fd_floor * lambda_max(-H)` (since `lambda_max <= ||-H||_inf` and
///   `1 / lambda_min <= ||(-H)^{-1}||_inf` for symmetric positive definite `-H`).
/// * Fallback (`sym_eig`): handles indefinite, near-singular, and borderline-conditioned
///   matrices identically to the exact spectral criterion.
fn certify_neg_hessian(neg_h: &[f64], x: &[f64], g: &[f64]) -> Certificate {
    let d = x.len();
    if d == 0 {
        return Certificate::None;
    }
    let fd_floor = f64::EPSILON.cbrt().powi(2);
    let norm_inf_a = matrix_norm_inf(neg_h, d);
    let mut l_prec = neg_h.to_vec();
    if norm_inf_a > 0.0 && norm_inf_a.is_finite() && cholesky_f64(&mut l_prec, d).is_ok() {
        let cov = linalg::chol_inverse(&l_prec, d);
        let norm_inf_inv = matrix_norm_inf(&cov, d);
        // Conservative spectral-floor guarantee: `lambda_max / lambda_min <= ||A||_inf ||A^{-1}||_inf`.
        // Factor `2.0` leaves margin for IEEE-754 rounding in `chol_inverse`, deferring borderline
        // matrices near `cond ~ 1 / fd_floor` to exact `sym_eig`.
        if norm_inf_inv > 0.0
            && norm_inf_inv.is_finite()
            && 2.0 * fd_floor * norm_inf_a * norm_inf_inv < 1.0
        {
            let step = linalg::chol_solve(&l_prec, d, g);
            let decrement2 = dot(&step, g);
            if decrement2.is_finite() && decrement2 >= 0.0 {
                let mean: Vec<f64> = x.iter().zip(&step).map(|(a, b)| a + b).collect();
                if let Ok(laplace) = GaussianProposal::from_cov(mean, &cov) {
                    return Certificate::Maximum {
                        laplace,
                        l_prec: Some(l_prec),
                        step,
                        decrement2,
                    };
                }
            }
        }
    }
    // Fallback: `-H` is not provably well-conditioned SPD (indefinite, saddle, flat, or borderline).
    let (vals, vecs) = linalg::sym_eig(neg_h, d);
    if vals.iter().any(|v| !v.is_finite()) {
        return Certificate::None;
    }
    let l_abs = vals.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    if !(l_abs > 0.0) {
        return Certificate::None;
    }
    let (k_min, l_min) = vals
        .iter()
        .copied()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap_or((0, 0.0));
    if l_min > fd_floor * l_abs {
        let cov = linalg::eig_rebuild(&vals, &vecs, d, |l| 1.0 / l);
        let step = linalg::matvec(&cov, d, d, g);
        let decrement2 = simd::dot(&step, g);
        let mean: Vec<f64> = x.iter().zip(&step).map(|(a, b)| a + b).collect();
        return GaussianProposal::from_cov(mean, &cov).map_or(Certificate::None, |laplace| {
            Certificate::Maximum {
                laplace,
                l_prec: None,
                step,
                decrement2,
            }
        });
    }
    let column = |k: usize| (0..d).map(|i| vecs[i * d + k]).collect::<Vec<f64>>();
    let decrement2: f64 = (0..d)
        .map(|k| {
            let gv = simd::dot(&column(k), g);
            if gv == 0.0 {
                0.0
            } else {
                gv * gv / vals[k].abs().max(fd_floor * l_abs)
            }
        })
        .sum();
    if !(decrement2 <= 1.0) {
        return Certificate::None;
    }
    let scale = if l_min < -fd_floor * l_abs {
        1.0 / (-l_min).sqrt()
    } else {
        1.0 / l_abs.sqrt()
    };
    Certificate::Saddle {
        direction: column(k_min),
        scale,
    }
}

/// Curvature certificate at a segment endpoint `x` with gradient `g` (`2 d` gradients).
fn certify(st: &mut PathState<'_, '_>, x: &[f64], g: &[f64]) -> Certificate {
    let d = st.d;
    if d == 0 || !st.can_afford(2 * d) {
        return Certificate::None;
    }
    let Some(neg_h) = fd_neg_hessian(&mut st.ev, x) else {
        return Certificate::None;
    };
    certify_neg_hessian(&neg_h, x, g)
}

/// Saddle escape: from `x` step along `+/- direction` (ascent side first), halving from
/// `scale` down to the finite-difference resolution `eps^(1/3) max(1, |x|)`, and accept
/// the first strict increase of `ln p`.
fn escape(
    st: &mut PathState<'_, '_>,
    x: &[f64],
    lp: f64,
    g: &[f64],
    direction: &[f64],
    scale: f64,
) -> Option<(Vec<f64>, f64, Vec<f64>)> {
    let gv = simd::dot(g, direction);
    let signs = if gv < 0.0 { [-1.0, 1.0] } else { [1.0, -1.0] };
    let x_norm = x.iter().map(|v| v * v).sum::<f64>().sqrt();
    let floor = f64::EPSILON.cbrt() * x_norm.max(1.0);
    let mut t = scale;
    while t > floor && t.is_finite() {
        for s in signs {
            if !st.can_afford(1) {
                return None;
            }
            let xn: Vec<f64> = x
                .iter()
                .zip(direction)
                .map(|(a, v)| a + s * t * v)
                .collect();
            let (lpn, gn) = st.ev.grad(&xn);
            if lpn.is_finite() && lpn > lp {
                return Some((xn, lpn, gn));
            }
        }
        t *= 0.5;
    }
    None
}

/// Run Pathfinder from `init`.
///
/// Every L-BFGS segment ends with the Hessian certificate (see the module docs): a
/// certified maximum adds the Laplace candidate, a saddle is escaped along its
/// negative-curvature direction and L-BFGS restarts (at most `d` escapes: the Morse index
/// of a critical point is at most `d`). The best-ELBO Gaussian over all segments is
/// returned.
///
/// # Errors
/// Returns [`VNextError::NoFinitePoint`] if no finite starting point is found and
/// [`VNextError::Numerical`] if no valid Gaussian approximation could be formed.
pub fn pathfinder(
    target: &dyn Target,
    init: Option<&[f64]>,
    cfg: &PathfinderConfig,
) -> Result<PathfinderResult, VNextError> {
    pathfinder_excluding(target, init, cfg, &[])
}

/// [`pathfinder`] that prefers candidates **novel** with respect to `exclude`: the
/// returned Gaussian is the best-ELBO candidate whose Jeffreys identity
/// ([`same_basin`]) differs from every excluded Gaussian, or the overall best when no
/// candidate is novel. Used by pilot-tail restarts, whose purpose is to cover mass the
/// known basins miss (e.g. the slab around an already-found spike at the same centre).
///
/// # Errors
/// As [`pathfinder`].
pub fn pathfinder_excluding(
    target: &dyn Target,
    init: Option<&[f64]>,
    cfg: &PathfinderConfig,
    exclude: &[GaussianProposal],
) -> Result<PathfinderResult, VNextError> {
    let d = target.dim();
    if cfg.max_evals == 0 {
        return Err(VNextError::NoFinitePoint(
            "pathfinder: evaluation budget exhausted".into(),
        ));
    }
    let mut ev = Eval { target, n: 0 };
    // Starting point: the supplied init, the origin, then overdispersed N(0, I) draws.
    let mut x: Vec<f64> = init.map_or_else(|| vec![0.0; d], <[f64]>::to_vec);
    let (mut lp, mut g) = ev.grad(&x);
    let mut tries = 0u64;
    while !lp.is_finite() {
        if tries > (d as u64 + 1) * 8 || ev.n >= cfg.max_evals {
            return Err(VNextError::NoFinitePoint(
                "pathfinder: no finite initial point".into(),
            ));
        }
        let mut r = sampling::stream(cfg.seed, PhaseDomain::Pilot, tries, StreamTag::Fit, 0);
        x = sampling::std_normal_vec(&mut r, d);
        (lp, g) = ev.grad(&x);
        tries += 1;
    }
    // Common random numbers for ELBO estimates: `cfg.elbo_draws()` (`d`-independent).
    let m_draws = cfg.elbo_draws();
    let mut crn = sampling::stream(cfg.seed, PhaseDomain::Pilot, 0, StreamTag::Fit, 1);
    let zs: Vec<Vec<f64>> = (0..m_draws)
        .map(|_| sampling::std_normal_vec(&mut crn, d))
        .collect();
    let mean_z_norm2 = zs.iter().map(|z| dot(z, z)).sum::<f64>() / zs.len().max(1) as f64;
    let mut st = PathState {
        ev,
        d,
        max_evals: cfg.max_evals,
        zs,
        mean_z_norm2,
        y: vec![0.0; d],
        lz: vec![0.0; d],
        exclude,
        alpha: cfg.alpha,
        best: None,
        best_dense: None,
        best_novel: None,
    };
    let mut iterations = 0;
    let mut escapes = 0;
    let mut laplace = None;
    let mut last_bfgs;
    'paths: loop {
        let spent_before = st.ev.n;
        let seg = segment(&mut st, x, lp, g);
        let seg_cost = st.ev.n - spent_before;
        // Polish tightly with cheap quasi-Newton steps (1 grad/step) while reserving `2 d`
        // evaluations for the 1-shot finite-difference Hessian certificate when affordable.
        // Easy targets exit immediately once `slope <= resolved`; curved ridges (e.g. sharp
        // bananas) get enough 1-grad steps to reach the mode so 1-shot certify succeeds.
        let rem_after_seg = st.max_evals.saturating_sub(st.ev.n);
        let cert_reserve = if rem_after_seg > 2 * d { 2 * d } else { 0 };
        let polish_cap = if d <= 2 * MIN_CURVATURE_PAIRS {
            seg_cost
        } else {
            seg_cost
                .max(16 * MIN_CURVATURE_PAIRS)
                .min(rem_after_seg - cert_reserve)
        };
        let seg = polish(&mut st, seg, polish_cap);
        iterations += seg.iterations;
        (x, lp, g) = (seg.x, seg.lp, seg.g);
        last_bfgs = seg.bfgs;
        // One-shot curvature certificate: because L-BFGS already polished tightly into the
        // mode, direct Cholesky on `-H` certifies the local maximum in a single FD Hessian.
        // If `decrement2 > resolved`, take the damped Newton step and up to 4 zero-Hessian
        // chord-Newton steps reusing the Cholesky factor `l_prec`; fall back to a second
        // FD Hessian at most once if `decrement2 > 1.0`.
        let resolved = f64::EPSILON.cbrt().powi(2);
        let max_cert_shots = if d <= 2 * MIN_CURVATURE_PAIRS {
            usize::MAX
        } else {
            2
        };
        let mut cert_shots = 0usize;
        loop {
            cert_shots += 1;
            match certify(&mut st, &x, &g) {
                Certificate::Maximum {
                    laplace: mut q,
                    l_prec,
                    step,
                    decrement2,
                } => {
                    let mut critical = decrement2 <= resolved;
                    if !critical {
                        if let Some((xn, lpn, gn)) = armijo_step(&mut st, &x, lp, &step, decrement2)
                        {
                            (x, lp, g) = (xn, lpn, gn);
                            iterations += 1;
                            if d > 2 * MIN_CURVATURE_PAIRS
                                && decrement2 <= 1.0
                                && let Some(ref lp_chol) = l_prec
                            {
                                let mut s_cur = linalg::chol_solve(lp_chol, d, &g);
                                let mut dec2 = dot(&s_cur, &g);
                                for _ in 0..4 {
                                    if !(dec2 > resolved && dec2.is_finite()) {
                                        break;
                                    }
                                    let Some((x2, lp2, g2)) =
                                        armijo_step(&mut st, &x, lp, &s_cur, dec2)
                                    else {
                                        break;
                                    };
                                    (x, lp, g) = (x2, lp2, g2);
                                    iterations += 1;
                                    s_cur = linalg::chol_solve(lp_chol, d, &g);
                                    dec2 = dot(&s_cur, &g);
                                }
                                q.mean.clone_from(&x);
                            }
                            // Never certify `laplace` at a moved point using curvature from an
                            // earlier iterate: re-certify the FD Hessian at the new `x` when
                            // shots and budget allow; otherwise keep `q` only as an ordinary
                            // candidate (`critical = false`, `laplace = None`).
                            if cert_shots < max_cert_shots && st.can_afford(2 * d) {
                                continue;
                            }
                            critical = false;
                        } else {
                            // `x` did not move; curvature was certified at `x`.
                            critical = decrement2 <= 1.0;
                        }
                    }
                    if st.can_afford(st.zs.len()) {
                        st.offer(q.clone());
                    }
                    if critical {
                        laplace = Some(q);
                    }
                    break 'paths;
                }
                Certificate::Saddle { direction, scale } if escapes < d => {
                    let Some((xn, lpn, gn)) = escape(&mut st, &x, lp, &g, &direction, scale) else {
                        break 'paths;
                    };
                    (x, lp, g) = (xn, lpn, gn);
                    escapes += 1;
                    continue 'paths;
                }
                Certificate::Saddle { .. } | Certificate::None => break 'paths,
            }
        }
    }
    let (elbo, q) = st.finish(&x, &g, &last_bfgs);
    Ok(PathfinderResult {
        q,
        elbo,
        mode: x,
        iterations,
        n_evals: st.ev.n,
        laplace,
        saddle_escapes: escapes,
    })
}

/// Multi-path Pathfinder reference (Zhang et al. 2022, Sec. 3) for tempering.
///
/// See [`multipath_basins`]; this returns only the mixture.
///
/// # Errors
/// Fails only when every path fails (no finite starting point).
pub fn multipath_reference(
    target: &dyn Target,
    init: Option<&[f64]>,
    cfg: &PathfinderConfig,
    lambda: f64,
) -> Result<MixtureProposal, VNextError> {
    multipath_basins(target, init, cfg, lambda).map(|r| r.mixture)
}

/// [`multipath_basins`] output: the reference mixture, its distinct basins, and the
/// discovery bookkeeping that pilot-tail restarts ([`Self::restart_from`]) continue.
#[derive(Debug)]
pub struct MultipathReference {
    /// The normalized defensive basin mixture.
    pub mixture: MixtureProposal,
    /// One Pathfinder result per distinct basin, best ELBO first.
    pub basins: Vec<PathfinderResult>,
    /// Launches that landed in each basin (aligned with [`Self::basins`]).
    pub hits: Vec<usize>,
    /// Successful launches so far (`K` of the Good–Turing rule).
    pub launches: usize,
    /// Target evaluations spent by the discovery so far.
    pub n_evals: usize,
    /// Discovery settings: total evaluation pool, root seed and the contract's `alpha`.
    pub config: PathfinderConfig,
    /// Defensive weight of the mixture.
    pub lambda: f64,
}

impl MultipathReference {
    /// A reference from known basins (one launch each), with the standard mixture
    /// ([`basin_mixture`]).
    ///
    /// # Errors
    /// Propagates mixture construction errors (no basin, invalid `lambda`).
    pub fn from_basins(
        basins: Vec<PathfinderResult>,
        config: PathfinderConfig,
        lambda: f64,
    ) -> Result<Self, VNextError> {
        let mixture = basin_mixture(&basins, lambda)?;
        let hits = vec![1; basins.len()];
        Ok(Self {
            mixture,
            launches: basins.len(),
            basins,
            hits,
            n_evals: 0,
            config,
            lambda,
        })
    }

    /// Index of the known basin `pf` belongs to ([`same_basin`]; closest Jeffreys first).
    pub fn basin_of(&self, pf: &PathfinderResult) -> Option<usize> {
        let alpha = self.config.alpha;
        self.basins
            .iter()
            .enumerate()
            .filter(|(_, b)| same_basin(b, pf, alpha))
            .map(|(i, b)| (i, jeffreys_divergence(&b.q, &pf.q)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i)
    }

    /// Record a launch result: a known basin gains a hit (and the higher-ELBO
    /// representative), a new one is appended. Return any displaced representative.
    fn record(&mut self, pf: PathfinderResult) -> Option<(usize, PathfinderResult)> {
        self.launches += 1;
        self.n_evals += pf.n_evals;
        if let Some(i) = self.basin_of(&pf) {
            self.hits[i] += 1;
            if pf.elbo > self.basins[i].elbo {
                return Some((i, std::mem::replace(&mut self.basins[i], pf)));
            }
        } else {
            self.basins.push(pf);
            self.hits.push(1);
        }
        None
    }

    /// Order basins best-ELBO first (hits follow) and rebuild the mixture.
    fn rebuild(&mut self) -> Result<(), VNextError> {
        let mut order: Vec<usize> = (0..self.basins.len()).collect();
        order.sort_by(|&a, &b| self.basins[b].elbo.total_cmp(&self.basins[a].elbo));
        let basins: Vec<_> = order.iter().map(|&i| self.basins[i].clone()).collect();
        let mixture = basin_mixture(&basins, self.lambda)?;
        self.hits = order.iter().map(|&i| self.hits[i]).collect();
        self.basins = basins;
        self.mixture = mixture;
        Ok(())
    }

    /// Good–Turing unseen-basin mass of the launches so far (point estimate).
    pub fn unseen_mass(&self) -> f64 {
        good_turing_unseen_mass(&self.hits)
    }

    /// Upper `1 - alpha` bound on the unseen-basin mass ([`good_turing_unseen_upper`]).
    pub fn unseen_mass_upper(&self) -> f64 {
        good_turing_unseen_upper(&self.hits, self.config.alpha)
    }

    /// Distinct chain starts in descending ELBO order. A noisy ELBO can
    /// make a genuine basin's mixture weight round to zero. Only use the
    /// geometry of the centers to reject near-duplicates here.
    pub(crate) fn dispersed_starts(&self, count: usize) -> Vec<&[f64]> {
        let mut starts = Vec::new();
        for b in &self.basins {
            if starts.len() == count {
                break;
            }
            if starts.iter().all(|&x| {
                let z = b.q.whiten(x);
                simd::dot(&z, &z) > 1.0
            }) {
                starts.push(b.q.mean.as_slice());
            }
        }
        starts
    }

    /// Pilot-tail-guided restart: one Pathfinder launch from `start` (typically the
    /// highest-weight pilot draw of a pilot whose Pareto `k_hat` failed), preferring a
    /// Gaussian novel with respect to the known basins ([`pathfinder_excluding`]). Draws
    /// on the remaining discovery pool and launch cap ([`discovery_launch_cap`]). Returns
    /// `true` iff a new basin was found. An improved representative of a
    /// known basin also refreshes the mixture and the ELBO ordering.
    pub fn restart_from(&mut self, target: &dyn Target, start: &[f64]) -> bool {
        if self.launches >= discovery_launch_cap(self.config.alpha) {
            return false;
        }
        self.restart_directed(target, start)
    }

    /// The launch cap bounds the miss probability for random starts. A
    /// spatial probe with direct evidence of another well can still use the
    /// remaining evaluation pool after the random search has stopped.
    pub(crate) fn restart_directed(&mut self, target: &dyn Target, start: &[f64]) -> bool {
        let remaining = self.config.max_evals.saturating_sub(self.n_evals);
        if remaining == 0 {
            return false;
        }
        let sub = PathfinderConfig {
            max_evals: remaining,
            seed: self.config.seed.wrapping_add(self.launches as u64),
            alpha: self.config.alpha,
        };
        let exclude: Vec<GaussianProposal> = self.basins.iter().map(|b| b.q.clone()).collect();
        let Ok(pf) = pathfinder_excluding(target, Some(start), &sub, &exclude) else {
            self.n_evals = self.config.max_evals;
            return false;
        };
        let previous_count = self.basins.len();
        let replaced = self.record(pf);
        if self.basins.len() == previous_count && replaced.is_none() {
            return false;
        }
        if self.rebuild().is_err() {
            if let Some((i, old)) = replaced {
                self.basins[i] = old;
            }
            self.basins.truncate(previous_count);
            self.hits.truncate(previous_count);
            return false;
        }
        self.basins.len() > previous_count
    }
}

/// Defensive basin mixture: basin weights blend the ELBO softmax (an estimate of the
/// basin masses) half-and-half with the uniform weight, so a noisy ELBO cannot starve a
/// basin. The defensive `t_3` component (weight `lambda`) sits on the moment-matched hull
/// of the basins, which covers the space between them. With one basin this is exactly
/// [`MixtureProposal::defensive`].
///
/// # Errors
/// Propagates mixture construction errors (no basin, invalid `lambda`).
pub fn basin_mixture(
    basins: &[PathfinderResult],
    lambda: f64,
) -> Result<MixtureProposal, VNextError> {
    let k = basins.len();
    if k == 0 {
        return Err(VNextError::Numerical("basin mixture: no basin".into()));
    }
    let d = basins[0].q.mean.len();
    let elbos: Vec<f64> = basins
        .iter()
        .map(|b| if b.elbo.is_finite() { b.elbo } else { f64::MIN })
        .collect();
    let top = elbos.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let soft: Vec<f64> = elbos.iter().map(|e| (e - top).exp()).collect();
    let soft_sum: f64 = soft.iter().sum();
    let w: Vec<f64> = soft
        .iter()
        .map(|s| 0.5 * s / soft_sum + 0.5 / k as f64)
        .collect();
    // Moment-matched hull of the basin mixture.
    let mut mean = vec![0.0; d];
    for (b, wk) in basins.iter().zip(&w) {
        for (m, x) in mean.iter_mut().zip(&b.q.mean) {
            *m += wk * x;
        }
    }
    let mut cov = vec![0.0; d * d];
    for (b, wk) in basins.iter().zip(&w) {
        let ck = b.q.cov();
        for i in 0..d {
            for j in 0..d {
                cov[i * d + j] +=
                    wk * (ck[i * d + j] + (b.q.mean[i] - mean[i]) * (b.q.mean[j] - mean[j]));
            }
        }
    }
    let hull = GaussianProposal::from_cov(mean, &cov).unwrap_or_else(|_| basins[0].q.clone());
    let comps: Vec<Box<dyn Proposal>> = basins
        .iter()
        .map(|b| Box::new(b.q.clone()) as Box<dyn Proposal>)
        .collect();
    MixtureProposal::defensive_mixture(
        comps,
        &w,
        Box::new(StudentTProposal::new(hull, 3.0)),
        lambda,
    )
}

/// Overdispersed antithetic start pair `+/- 2 z`, `z ~ N(0, I)` on discovery lane `pair`
/// (the reflection through the origin pairs the two basins of any target symmetric under
/// `x -> -x`, such as label switching after centring).
fn antithetic_pair(seed: u64, pair: u64, d: usize) -> [Vec<f64>; 2] {
    let mut r = sampling::stream(seed, PhaseDomain::Pilot, pair, StreamTag::Fit, 2);
    let z = sampling::std_normal_vec(&mut r, d);
    [
        z.iter().map(|v| 2.0 * v).collect(),
        z.iter().map(|v| -2.0 * v).collect(),
    ]
}

/// Good–Turing adaptive multi-path Pathfinder: the mixture **and** its basins.
///
/// Launches Pathfinder paths in rounds — first the `init` (or the origin) together with
/// its origin reflection when `init` is asymmetric and one antithetic pair `+/- 2 z`,
/// then one antithetic pair per round — and assigns each path to a basin by the
/// symmetric Jeffreys identity ([`same_basin`]: never merges a broad slab with a sharp
/// spike at the same centre, and never splits two paths that climbed one curved basin).
/// Discovery stops as soon as the Good–Turing estimate of the unseen-basin mass `n_1 / K`
/// (basins seen exactly once over successful launches), raised to its upper `1 - alpha`
/// bound ([`good_turing_unseen_upper`]), is at most `alpha`, or when the launch cap
/// ([`discovery_launch_cap`]) or the evaluation pool `cfg.max_evals` is reached (a round
/// runs only when the pool still covers its launches at the realized mean path cost).
/// Each launch of a round may use the pool remaining at its start split evenly.
///
/// # Errors
/// Fails only when every path fails (no finite starting point).
pub fn multipath_basins(
    target: &dyn Target,
    init: Option<&[f64]>,
    cfg: &PathfinderConfig,
    lambda: f64,
) -> Result<MultipathReference, VNextError> {
    let d = target.dim();
    let cap = discovery_launch_cap(cfg.alpha);
    let mut r = MultipathReference {
        mixture: MixtureProposal::defensive(
            GaussianProposal::isotropic(vec![0.0; d], 1.0),
            lambda,
        )?,
        basins: Vec::new(),
        hits: Vec::new(),
        launches: 0,
        n_evals: 0,
        config: cfg.clone(),
        lambda,
    };
    let mut first_err = None;
    let mut attempted = 0usize;
    let mut round = 0u64;
    loop {
        let mut starts: Vec<Option<Vec<f64>>> = Vec::new();
        if round == 0 {
            starts.push(init.map(<[f64]>::to_vec));
            if let Some(x0) = init.filter(|x| x.iter().any(|v| *v != 0.0)) {
                starts.push(Some(x0.iter().map(|v| -v).collect()));
            }
        }
        starts.extend(antithetic_pair(cfg.seed, round + 1, d).map(Some));
        let remaining = cfg.max_evals.saturating_sub(r.n_evals);
        let per_path = remaining / starts.len();
        if per_path == 0 && round > 0 {
            break;
        }
        // The first round always runs (each path gets at least its starting evaluation).
        let per_path = per_path.max(1);
        let base = attempted;
        let runs = crate::par::par_map(starts.len(), |k| {
            let sub = PathfinderConfig {
                max_evals: per_path,
                seed: cfg.seed.wrapping_add((base + k) as u64),
                alpha: cfg.alpha,
            };
            pathfinder(target, starts[k].as_deref(), &sub)
        });
        attempted += starts.len();
        for run in runs {
            match run {
                Ok(pf) => {
                    r.record(pf);
                }
                Err(e) => {
                    // A failed launch spent (at most) its share and observed no basin.
                    r.n_evals += per_path;
                    first_err = first_err.or(Some(e));
                }
            }
        }
        round += 1;
        if r.launches > 0
            && r.unseen_mass_upper() <= cfg.alpha
            && equal_share_miss_prob(r.basins.len(), r.launches) <= cfg.alpha
        {
            break;
        }
        if attempted >= cap {
            break;
        }
        // The next round (one antithetic pair) runs only if the pool covers it at the
        // realized mean cost per launch.
        let mean_cost = r.n_evals.div_ceil(attempted.max(1));
        if cfg.max_evals.saturating_sub(r.n_evals) < 2 * mean_cost.max(1) {
            break;
        }
    }
    if r.basins.is_empty() {
        return Err(
            first_err.unwrap_or_else(|| VNextError::NoFinitePoint("multipath: no path".into()))
        );
    }
    r.rebuild()?;
    Ok(r)
}

/// Responsibilities `r_ic` of the finite-weight draws and their `ln w_i^2` (shifted by
/// `2 max ln w`, which every second-moment ratio cancels), plus that shift.
fn pilot_moments(
    q0: &MixtureProposal,
    draws: &[Vec<f64>],
    log_weights: &[f64],
) -> (Vec<Vec<f64>>, Vec<f64>, f64) {
    let top = log_weights
        .iter()
        .copied()
        .filter(|l| l.is_finite())
        .fold(f64::NEG_INFINITY, f64::max);
    let rows: Vec<usize> = (0..draws.len().min(log_weights.len()))
        .filter(|&i| log_weights[i].is_finite())
        .collect();
    let resp = crate::par::par_map(rows.len(), |j| q0.responsibilities(&draws[rows[j]]));
    let lw2 = rows.iter().map(|&i| 2.0 * (log_weights[i] - top)).collect();
    (resp, lw2, 2.0 * top)
}

/// Empirical `ln F(lambda)` with `F(lambda) = int pi^2 / q_lambda = Z^2 (1 + chi^2(pi ||
/// q_lambda))`, from draws `x_i ~ q0` (the mixture at its current weights `lambda^0`) with
/// `log_weights = ln pi - ln q0`: `F_hat(lambda) = mean_i w_i^2 q0(x_i) / q_lambda(x_i)`
/// and `q_lambda / q0 = sum_c r_ic lambda_c / lambda_c^0` (proposal evaluations only).
pub fn second_moment_log_objective(
    q0: &MixtureProposal,
    draws: &[Vec<f64>],
    log_weights: &[f64],
    weights: &[f64],
) -> f64 {
    let (resp, lw2, shift) = pilot_moments(q0, draws, log_weights);
    let s: f64 = weights.iter().sum();
    let ratio: Vec<f64> = q0
        .weights()
        .iter()
        .zip(weights)
        .map(|(l0, l)| l / s / l0)
        .collect();
    let terms: Vec<f64> = resp
        .iter()
        .zip(&lw2)
        .map(|(r, l)| l - r.iter().zip(&ratio).map(|(a, b)| a * b).sum::<f64>().ln())
        .collect();
    shift + numenomics_core::special::log_sum_exp(&terms) - (log_weights.len().max(1) as f64).ln()
}

/// Monotone second-moment basin reweighting (one majorize–minimize step on `F(lambda) =
/// int pi^2 / q_lambda`; `Phase3Cascade.second_moment_reweight_monotone`).
///
/// From draws `x_i ~ q0` with `log_weights = ln pi - ln q0` and responsibilities `r_ic =
/// lambda_c^0 q_c(x_i) / q0(x_i)`, convexity of `1 / t` gives the majorizer
/// `F(lambda) <= sum_c (lambda_c^0 / lambda_c) E_q0[w^2 r_c]` (tight at `lambda^0`), whose
/// minimizer over the core simplex is
/// `lambda_c^+ ∝ sqrt(lambda_c^0 E_q0[w^2 r_c])`. Hence `F(lambda^+) <= F(lambda^0)` for
/// the empirical measure exactly (every draw, no sampling error in the inequality) and
/// for the population in expectation of the majorizer. On disjoint basins with masses
/// `mu_k` and per-basin `chi^2_k` it lands in one step on the optimum `lambda_k ∝ mu_k
/// sqrt(1 + chi^2_k)`.
///
/// Only the core (basin) weights move; the defensive weight `lambda` (the user's price for
/// tail insurance) and therefore its certificates stay fixed. Uses proposal evaluations
/// only (no target evaluations). Returns the full new weight vector, or `None` when fewer
/// than two core components exist or a basin received no second-moment mass (the update
/// would delete it).
pub fn second_moment_reweight(
    q0: &MixtureProposal,
    draws: &[Vec<f64>],
    log_weights: &[f64],
) -> Option<Vec<f64>> {
    let core = q0.core_components();
    if core.len() < 2 {
        return None;
    }
    let (resp, lw2, _) = pilot_moments(q0, draws, log_weights);
    let lam0 = q0.weights();
    let mut a = vec![0.0; lam0.len()];
    for (r, l) in resp.iter().zip(&lw2) {
        let w2 = l.exp();
        for (ac, rc) in a.iter_mut().zip(r) {
            *ac += w2 * rc;
        }
    }
    let raw: Vec<f64> = core.clone().map(|c| (lam0[c] * a[c]).sqrt()).collect();
    let raw_sum: f64 = raw.iter().sum();
    if raw.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
        return None;
    }
    let core_mass: f64 = core.clone().map(|c| lam0[c]).sum();
    let mut out = lam0;
    for (c, v) in core.zip(&raw) {
        out[c] = core_mass * v / raw_sum;
    }
    Some(out)
}

/// Exact Generalized Pareto finite-variance boundary `xi = 1 / 2` (Vehtari et al. 2024):
/// when Half-A Pareto `k_hat >= 1 / 2`, importance weights have elevated spread and trigger
/// semi-discrete OT / Laguerre power-cell refinement before `second_moment_reweight`.
pub const PARETO_K_FINITE_VAR: f64 = 0.5;

/// Result of solving the semi-discrete OT Kantorovich dual on an empirical target measure
/// `sum_i p_i delta_{x_i}` against discrete sites `{c_k}` with target masses `{nu_k}`.
#[derive(Clone, Debug, PartialEq)]
pub struct KantorovichDualResult {
    /// Optimal dual potentials `psi_k` (zero-mean normalized).
    pub psi: Vec<f64>,
    /// Laguerre power-cell index `argmin_k (0.5 ||x_i - c_k||^2 - psi_k)` for each draw.
    pub cell_of: Vec<usize>,
    /// Realized empirical target mass `m_k(psi) = sum_{i in V_k(psi)} p_i` per cell.
    pub cell_mass: Vec<f64>,
    /// Concave Kantorovich dual objective value `g(psi)`.
    pub dual_value: f64,
}

fn eval_kantorovich_dual(
    costs: &[Vec<f64>],
    weights: &[f64],
    target_mass: &[f64],
    psi: &[f64],
) -> (f64, Vec<usize>, Vec<f64>) {
    let k = psi.len();
    let mut cell_of = Vec::with_capacity(costs.len());
    let mut cell_mass = vec![0.0; k];
    let mut obj = 0.0;
    for (c_row, &p) in costs.iter().zip(weights) {
        let mut best_k = 0;
        let mut best_val = f64::INFINITY;
        for (j, (&cij, &pj)) in c_row.iter().zip(psi).enumerate() {
            let v = cij - pj;
            if v < best_val {
                best_val = v;
                best_k = j;
            }
        }
        cell_of.push(best_k);
        if p > 0.0 && p.is_finite() {
            cell_mass[best_k] += p;
            obj += p * best_val;
        }
    }
    for (&nu, &pj) in target_mass.iter().zip(psi) {
        obj += nu * pj;
    }
    (obj, cell_of, cell_mass)
}

/// Maximize the concave semi-discrete OT Kantorovich dual
/// `g(psi) = sum_i p_i min_k (0.5 ||x_i - c_k||^2 - psi_k) + sum_k nu_k psi_k`
/// via monotone Armijo-like supergradient ascent (supergradient `nu_k - m_k(psi)`).
///
/// Returns `None` on empty/degenerate inputs.
pub fn kantorovich_dual_solve(
    draws: &[Vec<f64>],
    weights: &[f64],
    centers: &[Vec<f64>],
    target_mass: &[f64],
) -> Option<KantorovichDualResult> {
    let n = draws.len();
    let k = centers.len();
    if n == 0 || k < 2 || weights.len() != n || target_mass.len() != k {
        return None;
    }
    let w_sum: f64 = weights.iter().filter(|w| w.is_finite() && **w > 0.0).sum();
    let nu_sum: f64 = target_mass
        .iter()
        .filter(|m| m.is_finite() && **m > 0.0)
        .sum();
    if !(w_sum > 0.0 && nu_sum > 0.0) {
        return None;
    }
    let p: Vec<f64> = weights
        .iter()
        .map(|w| {
            if w.is_finite() && *w > 0.0 {
                *w / w_sum
            } else {
                0.0
            }
        })
        .collect();
    let nu: Vec<f64> = target_mass
        .iter()
        .map(|m| {
            if m.is_finite() && *m > 0.0 {
                *m / nu_sum
            } else {
                0.0
            }
        })
        .collect();
    let costs: Vec<Vec<f64>> = draws
        .iter()
        .map(|x| {
            centers
                .iter()
                .map(|c| 0.5 * x.iter().zip(c).map(|(a, b)| (a - b) * (a - b)).sum::<f64>())
                .collect()
        })
        .collect();
    let mut psi = vec![0.0; k];
    let (mut obj, mut cell_of, mut cell_mass) = eval_kantorovich_dual(&costs, &p, &nu, &psi);
    let mut c_min = f64::INFINITY;
    let mut c_max = f64::NEG_INFINITY;
    for row in &costs {
        for &c in row {
            if c.is_finite() {
                c_min = c_min.min(c);
                c_max = c_max.max(c);
            }
        }
    }
    let cost_span = if c_max.is_finite() && c_min.is_finite() {
        (c_max - c_min).max(1.0)
    } else {
        1.0
    };
    let init_scale = cost_span.max(obj.abs()).max(1.0);
    let min_step = f64::EPSILON.sqrt() * init_scale;
    let max_step = 64.0 * init_scale;
    let max_iters = (k * draws.len()).clamp(64, 512);
    let mut step_hint = init_scale;
    for _ in 0..max_iters {
        let grad: Vec<f64> = nu
            .iter()
            .zip(&cell_mass)
            .map(|(nuk, mk)| nuk - mk)
            .collect();
        let g2: f64 = grad.iter().map(|g| g * g).sum();
        if g2 <= f64::EPSILON {
            break;
        }
        let g_norm = g2.sqrt();
        let eval_at = |s: f64| {
            let mut cand: Vec<f64> = psi.iter().zip(&grad).map(|(p0, g)| p0 + s * g).collect();
            let mean_p = cand.iter().sum::<f64>() / k as f64;
            for v in &mut cand {
                *v -= mean_p;
            }
            let (c_obj, c_of, c_mass) = eval_kantorovich_dual(&costs, &p, &nu, &cand);
            (cand, c_obj, c_of, c_mass)
        };
        let mut step = (step_hint / g_norm).clamp(min_step, max_step);
        let mut best: Option<(Vec<f64>, f64, Vec<usize>, Vec<f64>, f64)> = None;
        let (cand, c_obj, c_of, c_mass) = eval_at(step);
        if c_obj > obj {
            best = Some((cand, c_obj, c_of, c_mass, step));
            // Expand across cell boundaries while the concave dual strictly rises.
            let mut s_hi = step * 2.0;
            while s_hi <= max_step {
                let (c2, o2, of2, m2) = eval_at(s_hi);
                if o2 > best.as_ref().unwrap().1 {
                    best = Some((c2, o2, of2, m2, s_hi));
                    s_hi *= 2.0;
                } else {
                    break;
                }
            }
        } else {
            step *= 0.5;
            while step >= min_step {
                let (c2, o2, of2, m2) = eval_at(step);
                if o2 > obj {
                    best = Some((c2, o2, of2, m2, step));
                    break;
                }
                step *= 0.5;
            }
        }
        if let Some((b_psi, b_obj, b_of, b_mass, b_step)) = best {
            psi = b_psi;
            obj = b_obj;
            cell_of = b_of;
            cell_mass = b_mass;
            step_hint = (b_step * g_norm).clamp(min_step, max_step);
        } else {
            break;
        }
    }
    Some(KantorovichDualResult {
        psi,
        cell_of,
        cell_mass,
        dual_value: obj,
    })
}

/// Half-A empirical log second-moment `ln mean_i (w_i^2 q_old(x_i) / q_new(x_i))` from
/// draws `x_i ~ q_old` with `log_weights = ln pi(x_i) - ln q_old(x_i)`. Uses proposal
/// evaluations only (zero target evaluations).
pub fn empirical_second_moment_log_ratio(
    q_old: &MixtureProposal,
    q_new: &MixtureProposal,
    draws: &[Vec<f64>],
    log_weights: &[f64],
) -> f64 {
    let top = log_weights
        .iter()
        .copied()
        .filter(|l| l.is_finite())
        .fold(f64::NEG_INFINITY, f64::max);
    if !top.is_finite() {
        return f64::INFINITY;
    }
    let terms: Vec<f64> = draws
        .iter()
        .zip(log_weights)
        .filter(|(_, lw)| lw.is_finite())
        .map(|(x, &lw)| {
            let lq_old = q_old.log_prob(x);
            let lq_new = q_new.log_prob(x);
            2.0 * (lw - top) + (lq_old - lq_new)
        })
        .filter(|v| v.is_finite())
        .collect();
    if terms.is_empty() {
        return f64::INFINITY;
    }
    2.0 * top + numenomics_core::special::log_sum_exp(&terms)
        - (log_weights.len().max(1) as f64).ln()
}

/// Semi-discrete OT / Laguerre power-cell refinement of a multi-basin `MixtureProposal`
/// on a Half-A weighted sample `(draws, log_weights)`.
///
/// Solves the Kantorovich dual on the Half-A empirical target measure, updates each
/// non-empty Laguerre cell to its Lloyd barycenter and weighted cell covariance (falling
/// back to the existing Cholesky factor if the cell covariance is singular), and gates
/// acceptance strictly on Half-A empirical second-moment improvement
/// (`empirical_second_moment_log_ratio` strictly decreases, using proposal evaluations only).
///
/// Returns `None` when fewer than two Gaussian basin charts exist, the sample weights are
/// degenerate, or the candidate does not strictly improve Half-A empirical overlap.
pub fn semi_discrete_ot_refine(
    q0: &MixtureProposal,
    draws: &[Vec<f64>],
    log_weights: &[f64],
) -> Option<MixtureProposal> {
    let basins = q0.basin_charts();
    let k = basins.len();
    if k < 2 || draws.len() < k || draws.len() != log_weights.len() {
        return None;
    }
    let d = q0.dim();
    let p = crate::num::normalize_log_weights(log_weights);
    if p.iter().all(|&w| w == 0.0) {
        return None;
    }
    let centers: Vec<Vec<f64>> = basins.iter().map(|(g, _)| g.mean.clone()).collect();
    let raw_w: Vec<f64> = basins.iter().map(|(_, w)| *w).collect();
    let w_sum: f64 = raw_w.iter().sum();
    if !(w_sum > 0.0 && w_sum.is_finite()) {
        return None;
    }
    let nu: Vec<f64> = raw_w.iter().map(|w| w / w_sum).collect();
    let ot = kantorovich_dual_solve(draws, &p, &centers, &nu)?;

    let mut new_cores: Vec<Box<dyn Proposal>> = Vec::with_capacity(k);
    let mut new_weights = Vec::with_capacity(k);
    for (c, &(orig_g, _)) in basins.iter().enumerate() {
        let mc = ot.cell_mass[c];
        if !(mc > 0.0 && mc.is_finite()) {
            new_cores.push(Box::new(orig_g.clone()));
            new_weights.push(nu[c]);
            continue;
        }
        let mut mu = vec![0.0; d];
        for (i, x) in draws.iter().enumerate() {
            if ot.cell_of[i] == c && p[i] > 0.0 {
                for (mj, &xj) in mu.iter_mut().zip(x) {
                    *mj += p[i] * xj;
                }
            }
        }
        for mj in &mut mu {
            *mj /= mc;
        }
        let mut cov = vec![0.0; d * d];
        for (i, x) in draws.iter().enumerate() {
            if ot.cell_of[i] == c && p[i] > 0.0 {
                let wi = p[i] / mc;
                for r in 0..d {
                    let dr = x[r] - mu[r];
                    for col in 0..d {
                        cov[r * d + col] += wi * dr * (x[col] - mu[col]);
                    }
                }
            }
        }
        let g = GaussianProposal::from_cov(mu.clone(), &cov)
            .unwrap_or_else(|_| GaussianProposal::from_chol(mu, orig_g.chol.clone()));
        new_cores.push(Box::new(g));
        new_weights.push(mc);
    }

    let cand = if let Some(lam) = q0.defensive_weight() {
        let mut pooled_mu = vec![0.0; d];
        for (x, &pi) in draws.iter().zip(&p) {
            for (mj, &xj) in pooled_mu.iter_mut().zip(x) {
                *mj += pi * xj;
            }
        }
        let mut pooled_cov = vec![0.0; d * d];
        for (x, &pi) in draws.iter().zip(&p) {
            if pi > 0.0 {
                for r in 0..d {
                    let dr = x[r] - pooled_mu[r];
                    for col in 0..d {
                        pooled_cov[r * d + col] += pi * dr * (x[col] - pooled_mu[col]);
                    }
                }
            }
        }
        let tail_core = GaussianProposal::from_cov(pooled_mu.clone(), &pooled_cov)
            .unwrap_or_else(|_| GaussianProposal::from_chol(pooled_mu, basins[0].0.chol.clone()));
        let tail = StudentTProposal::new(tail_core, 3.0);
        MixtureProposal::defensive_mixture(new_cores, &new_weights, Box::new(tail), lam).ok()?
    } else {
        MixtureProposal::new(new_cores, &new_weights).ok()?
    };

    let old_obj = empirical_second_moment_log_ratio(q0, q0, draws, log_weights);
    let new_obj = empirical_second_moment_log_ratio(q0, &cand, draws, log_weights);
    (new_obj.is_finite() && old_obj.is_finite() && new_obj < old_obj).then_some(cand)
}

#[cfg(test)]
mod tests {
    use numenomics_core::rng::PhaseDomain;

    use super::{second_moment_log_objective, second_moment_reweight};
    use crate::sampling::{self, StreamTag};
    use crate::tce::proposal::{GaussianProposal, MixtureProposal, Proposal, StudentTProposal};
    use numenomics_core::special::{HALF_LN_2PI, log_sum_exp};

    /// `ln sum_k mu_k N(x; m_k, s_k^2)` in 1-D.
    fn log_mix(x: f64, comps: &[(f64, f64, f64)]) -> f64 {
        let t: Vec<f64> = comps
            .iter()
            .map(|&(mu, m, s)| mu.ln() - 0.5 * ((x - m) / s).powi(2) - s.ln() - HALF_LN_2PI)
            .collect();
        log_sum_exp(&t)
    }

    fn gauss(m: f64, s: f64) -> Box<dyn Proposal> {
        Box::new(GaussianProposal::isotropic(vec![m], s))
    }

    /// Quadrature grid `x_i` (step `h`) as weighted pseudo-draws of `q`: with `ln w_i = ln
    /// pi_i - ln q_i / 2 + ln h / 2`, `sum_i w_i^2 g(x_i) = int pi^2 g / q` up to quadrature
    /// error, so the reweighting acts on the *population* objective.
    fn grid(q: &MixtureProposal, log_pi: &dyn Fn(f64) -> f64) -> (Vec<Vec<f64>>, Vec<f64>) {
        let h = 1e-2;
        let xs: Vec<Vec<f64>> = (0..8000).map(|i| vec![-40.0 + h * f64::from(i)]).collect();
        let lw = xs
            .iter()
            .map(|x| log_pi(x[0]) - 0.5 * q.log_prob(x) + 0.5 * h.ln())
            .collect();
        (xs, lw)
    }

    /// Population `ln F(lambda) = ln int pi^2 / q_lambda` by quadrature.
    fn log_f(q: &MixtureProposal, log_pi: &dyn Fn(f64) -> f64) -> f64 {
        let (_, lw) = grid(q, log_pi);
        log_sum_exp(&lw.iter().map(|l| 2.0 * l).collect::<Vec<_>>())
    }

    /// Closed forms behind the basin identity and the discovery laws.
    #[test]
    fn jeffreys_threshold_and_discovery_laws() {
        use super::{
            basin_identity_threshold, discovery_launch_cap, good_turing_unseen_mass,
            good_turing_unseen_upper, jeffreys_divergence,
        };
        // Nested scales: D_J = d (s^2 + 1 / s^2 - 2) / 2; shifted means: dm^T S^{-1} dm.
        let a = GaussianProposal::isotropic(vec![0.0, 0.0], 1.0);
        let s = 0.1_f64;
        let spike = GaussianProposal::isotropic(vec![0.0, 0.0], s);
        let want = (s * s + 1.0 / (s * s) - 2.0) * 2.0 / 2.0;
        assert!((jeffreys_divergence(&a, &spike) - want).abs() < 1e-9 * want);
        let b = GaussianProposal::isotropic(vec![3.0, 4.0], 1.0);
        assert!((jeffreys_divergence(&a, &b) - 25.0).abs() < 1e-12);
        assert!(jeffreys_divergence(&a, &a).abs() < 1e-12);
        // chi^2 upper quantiles: 5.9915 (d = 2), 3.8415 (d = 1) at alpha = 0.05.
        assert!((basin_identity_threshold(2, 0.05) - 5.991_464_547).abs() < 1e-6);
        assert!((basin_identity_threshold(1, 0.05) - 3.841_458_821).abs() < 1e-6);
        // (1 - alpha)^K <= alpha first at K = 59 for alpha = 0.05.
        assert_eq!(discovery_launch_cap(0.05), 59);
        assert!(0.95_f64.powi(59) <= 0.05 && 0.95_f64.powi(58) > 0.05);
        // Good-Turing: two singletons among 10 launches; re-seen basins only.
        assert!((good_turing_unseen_mass(&[1, 1, 3, 5]) - 0.2).abs() < 1e-15);
        assert!(good_turing_unseen_mass(&[2, 3]).abs() < 1e-15);
        // Correlated doubles keep the upper bound open; stable counts close it.
        assert!(good_turing_unseen_upper(&[2, 2, 2], 0.05) > 0.05);
        assert!(good_turing_unseen_upper(&[5, 4, 6], 0.05) <= 0.05);
        // Equal-share miss probability: prevents early stop when n_1 = n_2 = 0 at small K.
        assert!(super::equal_share_miss_prob(1, 4) > 0.05);
        assert!(super::equal_share_miss_prob(1, 5) <= 0.05);
        assert!(super::equal_share_miss_prob(2, 6) > 0.05);
        assert!(super::equal_share_miss_prob(2, 8) <= 0.05);
        assert!(super::equal_share_miss_prob(4, 13) > 0.05);
        assert!(super::equal_share_miss_prob(4, 14) <= 0.05);
    }

    /// `#12`: disjoint basins with masses `mu_k` and per-basin `1 + chi^2_k = s_k^2 /
    /// sqrt(2 s_k^2 - 1)` (unit-variance modes, basin scales `s_k`): one step lands
    /// exactly on `lambda_k \u{221d} mu_k sqrt(1 + chi^2_k)`, and is then a fixed point.
    #[test]
    fn reweight_recovers_the_optimum_on_disjoint_basins() {
        let modes = [(0.7, -20.0, 1.0), (0.3, 20.0, 1.0)];
        let scales = [2.0_f64, 0.75];
        let log_pi = |x: f64| log_mix(x, &modes);
        let mut q = MixtureProposal::new(
            vec![gauss(-20.0, scales[0]), gauss(20.0, scales[1])],
            &[0.5, 0.5],
        )
        .unwrap();
        let (xs, lw) = grid(&q, &log_pi);
        let w = second_moment_reweight(&q, &xs, &lw).expect("two basins");
        let opt: Vec<f64> = modes
            .iter()
            .zip(scales)
            .map(|(&(mu, _, _), s)| mu * (s * s / (2.0 * s * s - 1.0).sqrt()).sqrt())
            .collect();
        let s: f64 = opt.iter().sum();
        for (a, b) in w.iter().zip(&opt) {
            assert!((a - b / s).abs() < 1e-6, "{w:?} vs {opt:?}");
        }
        let f0 = log_f(&q, &log_pi);
        q.set_weights(&w).unwrap();
        assert!(log_f(&q, &log_pi) < f0);
        let (xs, lw) = grid(&q, &log_pi);
        let w2 = second_moment_reweight(&q, &xs, &lw).unwrap();
        for (a, b) in w2.iter().zip(&w) {
            assert!((a - b).abs() < 1e-6, "fixed point: {w2:?} vs {w:?}");
        }
    }

    /// `#12`: on an asymmetric bimodal target with overlapping basins and a defensive tail,
    /// every MM step strictly decreases the population `F(lambda)`, and keeps the defensive
    /// weight fixed.
    #[test]
    fn reweight_strictly_decreases_population_second_moment() {
        let modes = [(0.85, -2.0, 1.0), (0.15, 2.5, 0.6)];
        let log_pi = |x: f64| log_mix(x, &modes);
        let tail = StudentTProposal::new(GaussianProposal::isotropic(vec![0.0], 3.0), 3.0);
        let mut q = MixtureProposal::defensive_mixture(
            vec![gauss(-1.5, 1.3), gauss(2.0, 0.9)],
            &[0.3, 0.7],
            Box::new(tail),
            0.05,
        )
        .unwrap();
        let lam = q.weights()[2];
        let mut f = log_f(&q, &log_pi);
        for _ in 0..4 {
            let (xs, lw) = grid(&q, &log_pi);
            let w = second_moment_reweight(&q, &xs, &lw).unwrap();
            assert!((w[2] - lam).abs() < 1e-15, "defensive weight moved: {w:?}");
            q.set_weights(&w).unwrap();
            let f_new = log_f(&q, &log_pi);
            assert!(f_new < f - 1e-9, "F must strictly decrease: {f_new} vs {f}");
            f = f_new;
        }
        // Mass moved toward the heavy basin (it started under-weighted).
        assert!(q.weights()[0] > 0.3);
    }

    /// `#12`: the MM inequality holds draw by draw, so on a finite pilot batch the empirical
    /// objective `F_hat` strictly decreases too (no sampling error in the inequality).
    #[test]
    fn reweight_strictly_decreases_empirical_second_moment() {
        let modes = [(0.8, -3.0, 1.0), (0.2, 3.0, 0.5)];
        let tail = StudentTProposal::new(GaussianProposal::isotropic(vec![0.0], 3.5), 3.0);
        let q = MixtureProposal::defensive_mixture(
            vec![gauss(-3.0, 1.2), gauss(3.0, 0.7)],
            &[0.5, 0.5],
            Box::new(tail),
            0.05,
        )
        .unwrap();
        let (xs, lw): (Vec<Vec<f64>>, Vec<f64>) = (0..2000)
            .map(|i| {
                let mut r = sampling::stream(9, PhaseDomain::Pilot, i, StreamTag::Proposal, 0);
                let x = q.sample(&mut r);
                let l = log_mix(x[0], &modes) - q.log_prob(&x);
                (x, l)
            })
            .unzip();
        let w = second_moment_reweight(&q, &xs, &lw).unwrap();
        let f0 = second_moment_log_objective(&q, &xs, &lw, &q.weights());
        let f1 = second_moment_log_objective(&q, &xs, &lw, &w);
        assert!(f1 < f0, "{f1} vs {f0}");
        // `F_hat(lambda^0)` is the plain second moment of the batch weights.
        let plain = log_sum_exp(&lw.iter().map(|l| 2.0 * l).collect::<Vec<_>>()) - 2000f64.ln();
        assert!((f0 - plain).abs() < 1e-12);
        // A single basin (plus tail) has nothing to reweight.
        let one =
            MixtureProposal::defensive(GaussianProposal::isotropic(vec![0.0], 1.0), 0.05).unwrap();
        assert!(second_moment_reweight(&one, &xs, &lw).is_none());
    }

    #[test]
    fn kantorovich_dual_achieves_mass_balance_and_monotonicity() {
        // Empirical draws along a 2D semicircle, 2 sites initially imbalanced.
        let n = 200;
        let draws: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                let th = core::f64::consts::PI * (i as f64 + 0.5) / n as f64;
                vec![2.0 * th.cos(), 2.0 * th.sin()]
            })
            .collect();
        let weights = vec![1.0 / n as f64; n];
        // Sites placed asymmetrically so initial cell masses (psi=0) are skewed.
        let centers = vec![vec![1.5, 0.5], vec![-1.5, 0.5]];
        let target_mass = vec![0.5, 0.5];
        let res = super::kantorovich_dual_solve(&draws, &weights, &centers, &target_mass).unwrap();
        for (&m, &nu) in res.cell_mass.iter().zip(&target_mass) {
            assert!((m - nu).abs() < 0.05, "mass balance: {m} vs {nu}");
        }
        // Dual value at optimum must be >= dual value at psi = 0.
        let costs: Vec<Vec<f64>> = draws
            .iter()
            .map(|x| {
                centers
                    .iter()
                    .map(|c| 0.5 * x.iter().zip(c).map(|(a, b)| (a - b) * (a - b)).sum::<f64>())
                    .collect()
            })
            .collect();
        let (obj0, _, _) =
            super::eval_kantorovich_dual(&costs, &weights, &target_mass, &[0.0, 0.0]);
        assert!(
            res.dual_value >= obj0 - 1e-12,
            "dual did not ascend: {} vs {}",
            res.dual_value,
            obj0
        );
    }

    /// S2 regression: heavily imbalanced 2-site cloud (`[-10, 10]`, 18 points near `-10`,
    /// 2 near `10`) requires potentials near `[-99, 99]` to cross cell boundaries and
    /// reach exact `[0.5, 0.5]` mass balance (`dual_value ~ 78.92`).
    #[test]
    fn kantorovich_dual_solves_heavily_imbalanced_two_sites() {
        let mut draws: Vec<Vec<f64>> = (0..18).map(|i| vec![-10.0 + 0.01 * f64::from(i)]).collect();
        draws.push(vec![10.0]);
        draws.push(vec![10.01]);
        let weights = vec![1.0 / draws.len() as f64; draws.len()];
        let centers = vec![vec![-10.0], vec![10.0]];
        let target_mass = vec![0.5, 0.5];
        let res = super::kantorovich_dual_solve(&draws, &weights, &centers, &target_mass).unwrap();
        for (&m, &nu) in res.cell_mass.iter().zip(&target_mass) {
            assert!(
                (m - nu).abs() <= 0.05,
                "imbalanced mass balance failed: got {:?} (dual={})",
                res.cell_mass,
                res.dual_value
            );
        }
        assert!(
            res.dual_value >= 78.0,
            "expected dual_value >= 78.0, got {}",
            res.dual_value
        );
    }

    #[test]
    fn semi_discrete_ot_refines_curved_manifold_overlap() {
        // Curved banana / crescent target in 2D with two off-center initial Gaussians.
        let log_banana = |x: &[f64]| -> f64 {
            let y1 = x[1] - 0.3 * (x[0] * x[0] - 4.0);
            -0.5 * (x[0] / 2.0).powi(2) - 0.5 * (y1 / 0.35).powi(2)
        };
        let tail = StudentTProposal::new(GaussianProposal::isotropic(vec![0.0, 0.0], 4.0), 3.0);
        let q0 = MixtureProposal::defensive_mixture(
            vec![
                Box::new(GaussianProposal::isotropic(vec![-2.5, 1.5], 1.5)),
                Box::new(GaussianProposal::isotropic(vec![2.5, 1.5], 1.5)),
            ],
            &[0.5, 0.5],
            Box::new(tail),
            0.05,
        )
        .unwrap();
        let n = 1500u64;
        let (draws, lw): (Vec<Vec<f64>>, Vec<f64>) = (0..n)
            .map(|i| {
                let mut r = sampling::stream(77, PhaseDomain::Pilot, i, StreamTag::Proposal, 0);
                let x = q0.sample(&mut r);
                let l = log_banana(&x) - q0.log_prob(&x);
                (x, l)
            })
            .unzip();
        let refined = super::semi_discrete_ot_refine(&q0, &draws, &lw)
            .expect("OT refinement should strictly improve empirical second moment");
        let old_obj = super::empirical_second_moment_log_ratio(&q0, &q0, &draws, &lw);
        let new_obj = super::empirical_second_moment_log_ratio(&q0, &refined, &draws, &lw);
        assert!(
            new_obj < old_obj,
            "expected strictly lower empirical second moment: {new_obj} vs {old_obj}"
        );
        assert_eq!(refined.defensive_weight(), q0.defensive_weight());
    }

    /// Verify the compact L-BFGS factor matches the exact two-loop L-BFGS inverse Hessian
    /// column-by-column to `< 1e-11`, and that zero-solve `PathState::elbo` matches direct
    /// `q.log_prob(&y)` to `< 1e-13`.
    #[test]
    fn compact_lbfgs_and_zero_solve_elbo_match_reference() {
        use super::{Eval, LbfgsHistory, PathState};
        use crate::target::{FnTarget, Target};
        use numenomics_core::simd::dot;

        // 1. Build a non-trivial 12D L-BFGS history with 8 secant pairs (including 2k > d!).
        let d = 12;
        let mut r = sampling::stream(314, PhaseDomain::Pilot, 0, StreamTag::Fit, 0);
        let mut lbfgs = LbfgsHistory::new(d, 0.7);
        for _ in 0..8 {
            let s = sampling::std_normal_vec(&mut r, d);
            // SPD map y = A s with distinct eigenvalues so s^T y > 0.
            let y: Vec<f64> = s
                .iter()
                .enumerate()
                .map(|(i, &v)| (1.0 + 0.5 * i as f64) * v)
                .collect();
            assert!(lbfgs.push(s, y));
        }
        let x: Vec<f64> = (0..d).map(|i| 0.1 * i as f64).collect();
        let g: Vec<f64> = (0..d).map(|i| -0.2 * (i as f64 + 1.0)).collect();
        let compact = lbfgs.compact_gaussian(&x, &g).expect("compact factor");
        let dense = compact.to_dense_proposal().expect("dense materialization");
        let cov = dense.cov();
        // Compare each column of `cov` against exact two-loop `H_k e_j`.
        for j in 0..d {
            let mut ej = vec![0.0; d];
            ej[j] = 1.0;
            let col = lbfgs.apply(&ej);
            for i in 0..d {
                let diff = (cov[i * d + j] - col[i]).abs();
                assert!(
                    diff < 1e-11,
                    "L-BFGS compact cov mismatch at ({i},{j}): {} vs {} (diff={diff})",
                    cov[i * d + j],
                    col[i]
                );
            }
        }
        assert!(
            (compact.log_det_half - dense.log_det_half()).abs() < 1e-11,
            "log_det_half mismatch: {} vs {}",
            compact.log_det_half,
            dense.log_det_half()
        );

        // 2. Zero-solve `PathState::elbo(&dense)` matches explicit `lp - dense.log_prob(&y)` to < 1e-13.
        let target = FnTarget::new(
            d,
            |v: &[f64]| -0.5 * dot(v, v),
            |v: &[f64], gr: &mut [f64]| {
                for (o, &vi) in gr.iter_mut().zip(v) {
                    *o = -vi;
                }
                -0.5 * dot(v, v)
            },
        );
        let zs: Vec<Vec<f64>> = (0..12)
            .map(|_| sampling::std_normal_vec(&mut r, d))
            .collect();
        let mean_z_norm2 = zs.iter().map(|z| dot(z, z)).sum::<f64>() / zs.len() as f64;
        let mut explicit_acc = 0.0;
        for z in &zs {
            let y = dense.unwhiten(z);
            let lp = target.log_density(&y);
            explicit_acc += lp - dense.log_prob(&y);
        }
        let explicit_elbo = explicit_acc / zs.len() as f64;
        let mut st = PathState {
            ev: Eval {
                target: &target,
                n: 0,
            },
            d,
            max_evals: 1000,
            zs,
            mean_z_norm2,
            y: vec![0.0; d],
            lz: vec![0.0; d],
            exclude: &[],
            alpha: 0.05,
            best: None,
            best_dense: None,
            best_novel: None,
        };
        let zero_solve_elbo = st.elbo(&dense);
        assert!(
            (zero_solve_elbo - explicit_elbo).abs() < 1e-13,
            "zero-solve ELBO parity failed: {zero_solve_elbo} vs {explicit_elbo}"
        );
    }

    /// Direct numerical verification for `d > 16` (`d = 24`): compact factor `F` satisfies
    /// `F F^T = H_k` (matching two-loop L-BFGS `H_k e_j`), and `PathState::elbo_compact` matches
    /// explicit `lp - dense.log_prob(&y)` on `y = mean + F z` to `< 1e-11`.
    #[test]
    fn compact_lbfgs_factor_and_elbo_compact_match_reference_above_16d() {
        use super::{Eval, LbfgsHistory, PathState};
        use crate::target::{FnTarget, Target};
        use numenomics_core::simd::dot;

        let d = 24;
        let mut r = sampling::stream(2718, PhaseDomain::Pilot, 0, StreamTag::Fit, 0);
        let mut lbfgs = LbfgsHistory::new(d, 0.6);
        for step in 0..8 {
            let s = sampling::std_normal_vec(&mut r, d);
            let y: Vec<f64> = s
                .iter()
                .enumerate()
                .map(|(i, &v)| (0.5 + 0.25 * ((i + step) % 7) as f64) * v)
                .collect();
            assert!(lbfgs.push(s, y));
        }
        let x: Vec<f64> = (0..d).map(|i| -0.05 * i as f64).collect();
        let g: Vec<f64> = (0..d).map(|i| 0.1 * ((i % 5) as f64 - 2.0)).collect();
        let compact = lbfgs.compact_gaussian(&x, &g).expect("compact factor");
        let dense = compact.to_dense_proposal().expect("dense materialization");

        // Form `F` column-by-column via `apply_factor_into(e_j)` and verify `F F^T == H_k`.
        let mut f_cols = vec![vec![0.0; d]; d];
        let mut ej = vec![0.0; d];
        for j in 0..d {
            ej[j] = 1.0;
            compact.apply_factor_into(&ej, &mut f_cols[j]);
            ej[j] = 0.0;
        }
        for j in 0..d {
            ej[j] = 1.0;
            let h_col = lbfgs.apply(&ej);
            ej[j] = 0.0;
            for i in 0..d {
                let fft_ij: f64 = (0..d).map(|k| f_cols[k][i] * f_cols[k][j]).sum();
                let diff = (fft_ij - h_col[i]).abs();
                assert!(
                    diff < 1e-11,
                    "F F^T mismatch at ({i},{j}): {fft_ij} vs {} (diff={diff})",
                    h_col[i]
                );
            }
        }
        assert!(
            (compact.log_det_half - dense.log_det_half()).abs() < 1e-11,
            "d=24 log_det_half mismatch: {} vs {}",
            compact.log_det_half,
            dense.log_det_half()
        );

        // Verify `elbo_compact` matches explicit `mean(lp(y_k) - dense.log_prob(y_k))` where
        // `y_k = mean + F z_k` (since `F F^T = L L^T`, `y_k ~ N(mean, H_k)` has identical
        // log-density under `dense` and under the zero-solve compact formula).
        let target = FnTarget::new(
            d,
            |v: &[f64]| {
                -0.5 * v
                    .iter()
                    .enumerate()
                    .map(|(i, &vi)| (1.0 + 0.1 * i as f64) * vi * vi)
                    .sum::<f64>()
            },
            |v: &[f64], gr: &mut [f64]| {
                for (i, (o, &vi)) in gr.iter_mut().zip(v).enumerate() {
                    *o = -(1.0 + 0.1 * i as f64) * vi;
                }
                -0.5 * v
                    .iter()
                    .enumerate()
                    .map(|(i, &vi)| (1.0 + 0.1 * i as f64) * vi * vi)
                    .sum::<f64>()
            },
        );
        let zs: Vec<Vec<f64>> = (0..16)
            .map(|_| sampling::std_normal_vec(&mut r, d))
            .collect();
        let mean_z_norm2 = zs.iter().map(|z| dot(z, z)).sum::<f64>() / zs.len() as f64;
        let mut explicit_acc = 0.0;
        let mut fz = vec![0.0; d];
        let mut y = vec![0.0; d];
        for z in &zs {
            compact.apply_factor_into(z, &mut fz);
            for ((yi, &m), &l) in y.iter_mut().zip(&compact.mean).zip(&fz) {
                *yi = m + l;
            }
            explicit_acc += target.log_density(&y) - dense.log_prob(&y);
        }
        let explicit_elbo = explicit_acc / zs.len() as f64;
        let mut st = PathState {
            ev: Eval {
                target: &target,
                n: 0,
            },
            d,
            max_evals: 1000,
            zs,
            mean_z_norm2,
            y: vec![0.0; d],
            lz: vec![0.0; d],
            exclude: &[],
            alpha: 0.05,
            best: None,
            best_dense: None,
            best_novel: None,
        };
        let compact_elbo = st.elbo_compact(&compact);
        assert!(
            (compact_elbo - explicit_elbo).abs() < 1e-11,
            "d=24 elbo_compact mismatch: {compact_elbo} vs {explicit_elbo}"
        );
    }

    /// P1 #4 regression: Cholesky pivots alone accept `A = [[0.50000000001, 0.49999999999],
    /// [0.49999999999, 0.50000000001]]` (`l_ii^2 = 4e-11 > fd_floor * max_diag = 1.83e-11`),
    /// even though `lambda_min = 2e-11 < fd_floor * lambda_max = 3.67e-11`. The conservative
    /// infinity-norm condition bound MUST defer to `sym_eig` and reject `Maximum`.
    #[test]
    fn certify_cholesky_defers_to_sym_eig_on_ill_conditioned_2x2() {
        use super::{Certificate, certify_neg_hessian};

        let a = [
            0.50000000001_f64,
            0.49999999999,
            0.49999999999,
            0.50000000001,
        ];
        let x = [0.0, 0.0];
        let g = [0.0, 0.0];
        let cert = certify_neg_hessian(&a, &x, &g);
        assert!(
            !matches!(cert, Certificate::Maximum { .. }),
            "ill-conditioned 2x2 matrix below fd_floor * lambda_max must NOT be certified Maximum"
        );
        assert!(
            matches!(cert, Certificate::Saddle { .. }),
            "at critical point g=0, matrix below spectral floor should defer to Saddle/flat"
        );

        // Well-conditioned SPD matrix still takes the direct Cholesky fast path (`l_prec.is_some()`).
        let well_cond = [2.0_f64, 0.5, 0.5, 1.5];
        let cert_good = certify_neg_hessian(&well_cond, &x, &g);
        assert!(
            matches!(
                cert_good,
                Certificate::Maximum {
                    l_prec: Some(_),
                    ..
                }
            ),
            "well-conditioned SPD matrix should take the direct Cholesky fast path"
        );
    }

    /// P1 #5 regression: Astra's 17D saddle counterexample where chord-Newton jumps from a
    /// negative-definite iterate (`u = 0`) to a stationary saddle (`u = 1`, `f'(1) = 0`,
    /// `f''(1) = +1 > 0`). Pathfinder must NEVER certify `laplace = Some(...)` at the saddle.
    #[test]
    fn chord_newton_does_not_certify_17d_saddle() {
        use super::{PathfinderConfig, pathfinder};
        use crate::target::FnTarget;

        let d = 17;
        let f_and_df = |u: f64| -> (f64, f64) {
            let f =
                u - 0.5 * u * u - u.powi(3) + (7.0 / 8.0) * u.powi(4) - (1.0 / 12.0) * u.powi(6);
            let df = 1.0 - u - 3.0 * u * u + 3.5 * u.powi(3) - 0.5 * u.powi(5);
            (f, df)
        };
        let f_d2 = |u: f64| -> f64 { -1.0 - 6.0 * u + 10.5 * u * u - 2.5 * u.powi(4) };
        let target = FnTarget::new(
            d,
            move |x: &[f64]| {
                let u = (x[0] - 1.0) / 1e6;
                let (f, _) = f_and_df(u);
                let rest: f64 = x[1..].iter().map(|v| v * v).sum();
                1e-10 * f - 0.5e-22 * rest
            },
            move |x: &[f64], g: &mut [f64]| {
                let u = (x[0] - 1.0) / 1e6;
                let (f, df) = f_and_df(u);
                g[0] = 1e-16 * df;
                let mut rest = 0.0;
                for i in 1..d {
                    g[i] = -1e-22 * x[i];
                    rest += x[i] * x[i];
                }
                1e-10 * f - 0.5e-22 * rest
            },
        );
        let mut init = vec![0.0; d];
        init[0] = 1.0;

        // 1. Tight budget: allows 1 FD Hessian (34 evals) + Armijo step to the saddle at u = 1,
        //    but NOT a second FD Hessian -> MUST leave `laplace = None` rather than certifying
        //    the saddle with curvature from u = 0.
        let pf_tight = pathfinder(&target, Some(&init), &PathfinderConfig::new(55, 11, 0.05))
            .expect("tight pathfinder");
        assert!(
            ((pf_tight.mode[0] - 1.0) / 1e6 - 1.0).abs() < 1e-3,
            "tight pathfinder should have stepped to the u=1 saddle: mode[0]={}",
            pf_tight.mode[0]
        );
        assert!(
            pf_tight.laplace.is_none(),
            "tight budget falsely certified saddle at u=1 without re-certifying curvature: {:?}",
            pf_tight.laplace
        );

        // 2. Generous budget: re-certifying at u = 1 detects the saddle and escapes; any
        //    certified Laplace proposal MUST sit at a genuine local maximum (`f''(u) < 0`).
        let pf_full = pathfinder(
            &target,
            Some(&init),
            &PathfinderConfig::new(4_000, 11, 0.05),
        )
        .expect("full pathfinder");
        assert!(
            pf_full.saddle_escapes >= 1,
            "generous budget should detect and escape the u=1 saddle: {pf_full:?}"
        );
        if let Some(ref lap) = pf_full.laplace {
            let u = (lap.mean[0] - 1.0) / 1e6;
            assert!(
                f_d2(u) < 0.0 && (u - 1.0).abs() > 0.05,
                "full budget falsely certified saddle at u={u} (f''={}): {:?}",
                f_d2(u),
                lap.mean
            );
        }
    }

    /// P1 #6 regression: failed compact materialization must NEVER return a fallback Gaussian
    /// stamped with the unmaterializable compact candidate's ELBO, and `offer_compact` with
    /// non-empty `exclude` must not retain an unmaterializable compact candidate in `best`.
    #[test]
    fn failed_compact_materialization_never_transfers_elbo() {
        use super::{BfgsEngine, CompactGaussian, Eval, PathState};
        use crate::target::FnTarget;
        use numenomics_core::simd::dot;

        let d = 2;
        let target = FnTarget::new(
            d,
            |v: &[f64]| -50.0 * (v[0] * v[0] + v[1] * v[1]),
            |v: &[f64], gr: &mut [f64]| {
                gr[0] = -100.0 * v[0];
                gr[1] = -100.0 * v[1];
                -50.0 * (v[0] * v[0] + v[1] * v[1])
            },
        );
        let zs = vec![vec![0.5, -0.5], vec![-0.5, 0.5]];
        let mean_z_norm2 = zs.iter().map(|z| dot(z, z)).sum::<f64>() / zs.len() as f64;
        // Craft a `CompactGaussian` whose `elbo_compact` succeeds (small `s_b`) while
        // `to_dense_proposal` fails (non-SPD `b_minus_alpha = [[-10.0]]` makes `H` indefinite).
        let unmaterializable = CompactGaussian {
            mean: vec![0.0, 0.0],
            alpha: 1.0,
            sqrt_alpha: 1.0,
            q_cols: vec![vec![1.0, 0.0]],
            s_b: vec![0.01],
            b_minus_alpha: vec![-10.0],
            log_det_half: 0.0,
        };
        assert!(unmaterializable.to_dense_proposal().is_err());

        let x = vec![0.0, 0.0];
        let g = vec![0.0, 0.0];
        let bfgs = BfgsEngine::new(d, 1.0);
        let iso = GaussianProposal::isotropic(x.clone(), 1.0);

        // 1. Main path (`exclude` empty) with no prior dense candidate: fallback isotropic
        //    proposal must be rescored with its OWN ELBO, not the compact candidate's ELBO.
        let mut st1 = PathState {
            ev: Eval {
                target: &target,
                n: 0,
            },
            d,
            max_evals: 100,
            zs: zs.clone(),
            mean_z_norm2,
            y: vec![0.0; d],
            lz: vec![0.0; d],
            exclude: &[],
            alpha: 0.05,
            best: None,
            best_dense: None,
            best_novel: None,
        };
        let compact_elbo = st1.offer_compact(unmaterializable.clone());
        let expected_iso_elbo = st1.elbo(&iso);
        assert!(
            (compact_elbo - expected_iso_elbo).abs() > 1.0,
            "test setup requires distinct compact vs isotropic ELBOs: {compact_elbo} vs {expected_iso_elbo}"
        );
        let (final_elbo, final_q) = st1.finish(&x, &g, &bfgs);
        assert!(
            (final_elbo - expected_iso_elbo).abs() < 1e-12,
            "transferred compact ELBO {compact_elbo} instead of rescored {expected_iso_elbo}, got {final_elbo}"
        );
        assert_eq!(final_q.mean, iso.mean);

        // 2. Main path with a prior valid dense candidate: falls back to `best_dense` with its
        //    own ELBO instead of the failed compact candidate's ELBO.
        let prior_dense = GaussianProposal::isotropic(vec![0.0, 0.0], 0.2);
        let mut st2 = PathState {
            ev: Eval {
                target: &target,
                n: 0,
            },
            d,
            max_evals: 100,
            zs: zs.clone(),
            mean_z_norm2,
            y: vec![0.0; d],
            lz: vec![0.0; d],
            exclude: &[],
            alpha: 0.05,
            best: None,
            best_dense: None,
            best_novel: None,
        };
        let dense_elbo = st2.offer(prior_dense.clone());
        let _ = st2.offer_compact(unmaterializable.clone());
        let (elbo2, q2) = st2.finish(&x, &g, &bfgs);
        assert!((elbo2 - dense_elbo).abs() < 1e-12);
        assert_eq!(q2.chol, prior_dense.chol);

        // 3. Exclusion path (`exclude` non-empty): failed `to_dense_proposal` must NOT store
        //    the unmaterializable compact candidate in `st.best`.
        let excluded = [GaussianProposal::isotropic(vec![10.0, 10.0], 1.0)];
        let mut st3 = PathState {
            ev: Eval {
                target: &target,
                n: 0,
            },
            d,
            max_evals: 100,
            zs,
            mean_z_norm2,
            y: vec![0.0; d],
            lz: vec![0.0; d],
            exclude: &excluded,
            alpha: 0.05,
            best: None,
            best_dense: None,
            best_novel: None,
        };
        let _ = st3.offer_compact(unmaterializable);
        assert!(
            st3.best.is_none() && st3.best_novel.is_none(),
            "exclusion path must not retain an unmaterializable compact candidate"
        );
    }
}
