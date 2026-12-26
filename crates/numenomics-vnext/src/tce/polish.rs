//! Post-ensemble / post-stationary **Empirical Mixture Importance-Sampling Polish**.
//!
//! Given a posterior draw cloud (from `Stationary`, `SMC`, or `IS`) and remaining
//! evaluation budget, fits a defensive multi-component Student-$t$ mixture `q_fit` on
//! the globally whitened cloud, draws a **component-stratified** independent batch
//! (exact balance-heuristic mixture density `N_k / N_is`, strictly unbiased for `Z`
//! under `F-11` on a disjoint Philox substream), certifies finite variance (`k_hat <
//! k_gate`), higher ESS (`ess > prev_ess`), and moment agreement (`moments_agree` at
//! level `alpha`), and performs **spatially-ordered systematic resampling** down to
//! `n_target` draws (minimum `ESS/draw ≈ 1`, zero MCMC autocorrelation).
//!
//! Every threshold and parameter is derived from `UserContract` (`epsilon`, `alpha`,
//! `budget_evals`), dimension `d`, or measured sample statistics — zero magic numbers.

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor::{
    LltRegularization, cholesky_in_place, cholesky_in_place_scratch,
};
use faer::linalg::cholesky::llt::solve::solve_in_place as llt_solve_in_place;
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, Par, Spec};
use numenomics_core::rng::{PhaseDomain, Substream};

use crate::laws::UserContract;
use crate::linalg::{chol_log_det, mul_lower, solve_lower};
use crate::num::{
    kish_ess, mean as vec_mean, normalize_log_weights, van_der_corput, variance as vec_variance,
    weighted_mean_var,
};
use crate::sampling::{self, StreamTag};
use crate::target::{Target, TransformedTarget};
use crate::tce::pathfinder::PathfinderResult;
use crate::tce::proposal::{GaussianProposal, MixtureProposal, Proposal, StudentTProposal};
use crate::tce::stein_zv::{ZvSteinDiagnostics, fit_and_apply_zv_split};
use numenomics_core::special::{gamma_p, gamma_q, lgamma, normal_quantile};

use serde::{Deserialize, Serialize};

const POLISH_STREAM_TAG: u64 = 0x504F_4C49_5348;

/// Provenance and quality diagnostics for a certified stratified IS polish readout.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PolishDiagnostics {
    /// Kish effective sample size of the fresh component-stratified IS batch.
    pub ess: f64,
    /// Pareto `k_hat` tail diagnostic of the fresh IS batch.
    pub k_hat: Option<f64>,
    /// Number of density evaluations in the stratified IS batch.
    pub n_is: usize,
    /// Number of resampled public draws emitted.
    pub n_draws: usize,
    /// Number of active mixture components (including the defensive global tail).
    pub n_components: usize,
    /// Whether the strictly lower-triangular polynomial shear transport map was active.
    pub shear_active: bool,
    /// Zero-variance Stein control-variate diagnostics (`Some` when gated on).
    pub zv_stein: Option<ZvSteinDiagnostics>,
}

/// Result of a certified empirical mixture-IS polish pass.
#[derive(Clone, Debug)]
pub struct PolishResult {
    /// Equally weighted, spatially stratified, Van-der-Corput ordered posterior draws.
    pub draws: Vec<Vec<f64>>,
    /// Kish effective sample size of the underlying fresh IS batch.
    pub ess: f64,
    /// Pareto `k_hat` tail diagnostic of the fresh IS batch.
    pub k_hat: Option<f64>,
    /// Number of density evaluations in the fresh IS batch.
    pub n_is: usize,
    /// Number of active mixture components in the realized balance-heuristic mixture.
    pub n_components: usize,
    /// Whether the strictly lower-triangular polynomial shear transport map was active.
    pub shear_active: bool,
    /// Zero-variance Stein control-variate diagnostics (`Some` when gated on).
    pub zv_stein: Option<ZvSteinDiagnostics>,
    /// Rao-Blackwellized (full IS batch) posterior mean.
    pub mean: Vec<f64>,
    /// Rao-Blackwellized (full IS batch) posterior marginal variances.
    pub var: Vec<f64>,
}

impl PolishResult {
    /// Extract lightweight diagnostics for [`crate::tce::TceOutput::polish`].
    #[must_use]
    pub fn diagnostics(&self) -> PolishDiagnostics {
        PolishDiagnostics {
            ess: self.ess,
            k_hat: self.k_hat,
            n_is: self.n_is,
            n_draws: self.draws.len(),
            n_components: self.n_components,
            shear_active: self.shear_active,
            zv_stein: self.zv_stein,
        }
    }
}

/// Hamilton (largest-remainder) integer apportionment of `total` across `weights`.
///
/// Guarantees `sum(counts) == total` and `|counts[k] - total * p_k| < 1` for every `k`.
pub fn stratified_counts(weights: &[f64], total: usize) -> Vec<usize> {
    let k = weights.len();
    if k == 0 || total == 0 {
        return vec![0; k];
    }
    let sum: f64 = weights
        .iter()
        .copied()
        .filter(|w| *w > 0.0 && w.is_finite())
        .sum();
    if !(sum > 0.0) {
        let base = total / k;
        let rem = total % k;
        return (0..k).map(|i| base + usize::from(i < rem)).collect();
    }
    let mut counts = vec![0usize; k];
    let mut remainders: Vec<(usize, f64)> = Vec::with_capacity(k);
    let mut assigned = 0usize;
    for (i, &w) in weights.iter().enumerate() {
        let exact = if w > 0.0 && w.is_finite() {
            (w / sum) * total as f64
        } else {
            0.0
        };
        let flo = exact.floor() as usize;
        counts[i] = flo;
        assigned += flo;
        remainders.push((i, exact - flo as f64));
    }
    remainders.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    for &(idx, _) in remainders.iter().take(total.saturating_sub(assigned)) {
        counts[idx] += 1;
    }
    counts
}

fn sample_mean_cov(pts: &[&[f64]], d: usize) -> Option<(Vec<f64>, Vec<f64>)> {
    let n = pts.len();
    if n < 2 || d == 0 {
        return None;
    }
    let nf = n as f64;
    let mut mean = vec![0.0_f64; d];
    for &p in pts {
        for j in 0..d {
            mean[j] += p[j];
        }
    }
    for m in &mut mean {
        *m /= nf;
    }
    let mut cov = vec![0.0_f64; d * d];
    for &p in pts {
        for i in 0..d {
            let di = p[i] - mean[i];
            for j in 0..=i {
                cov[i * d + j] += di * (p[j] - mean[j]);
            }
        }
    }
    let denom = (nf - 1.0).max(1.0);
    let mut trace = 0.0_f64;
    for i in 0..d {
        for j in 0..=i {
            let v = cov[i * d + j] / denom;
            cov[i * d + j] = v;
            cov[j * d + i] = v;
        }
        trace += cov[i * d + i].max(0.0);
    }
    let jitter = (trace / d as f64).max(1.0) * f64::EPSILON.sqrt();
    for i in 0..d {
        cov[i * d + i] = cov[i * d + i].max(jitter) + jitter;
    }
    Some((mean, cov))
}

fn sq_dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

/// Deterministic `k`-th prime (0-indexed: 2, 3, 5, 7, ...).
fn nth_prime(k: usize) -> usize {
    let mut primes = Vec::with_capacity(k + 1);
    let mut cand = 2usize;
    while primes.len() <= k {
        if primes
            .iter()
            .take_while(|&&p| p * p <= cand)
            .all(|&p| !cand.is_multiple_of(p))
        {
            primes.push(cand);
        }
        cand += 1;
    }
    primes[k]
}

/// Base-`base` radical-inverse (Halton) coordinate in `[0, 1)` for 1-based index `idx`.
pub(crate) fn halton_value(mut idx: usize, base: usize) -> f64 {
    let mut f = 1.0_f64;
    let mut r = 0.0_f64;
    let b = base as f64;
    while idx > 0 {
        f /= b;
        r += f * (idx % base) as f64;
        idx /= base;
    }
    r
}

/// Exact inverse CDF of `chi^2_nu / nu` at `p in (0, 1)`.
///
/// Uses closed forms for `nu = 1` (squared normal) and `nu = 2` (exponential), and
/// safeguarded Newton-Raphson + bisection on `gamma_p(nu/2, nu*x/2) = p` otherwise,
/// preserving exact marginal `t_nu` distribution under Cranley-Patterson RQMC shifts.
pub fn chi2_over_nu_quantile(p: f64, nu: f64) -> f64 {
    let p = p.clamp(f64::EPSILON, 1.0 - f64::EPSILON);
    if (nu - 2.0).abs() <= f64::EPSILON {
        let q = if p <= 0.5 {
            -(-p).ln_1p()
        } else {
            -(1.0 - p).ln()
        };
        return q.max(f64::MIN_POSITIVE);
    }
    let a = 0.5 * nu;
    let gln = lgamma(a);
    let upper = p > 0.5;
    let target = if upper { 1.0 - p } else { p };

    let mut y = if !upper && p < 1e-2 {
        // Exact small-x asymptotic inversion of P(a, y) ≈ y^a / (a * Gamma(a)).
        let log_y = (p.ln() + a.ln() + gln) / a;
        if log_y > -700.0 {
            log_y.exp().max(f64::MIN_POSITIVE)
        } else {
            f64::MIN_POSITIVE
        }
    } else {
        let z = normal_quantile(p);
        let wh = 1.0 - 1.0 / (9.0 * a) + z / (9.0 * a).sqrt();
        (a * wh.max(0.05).powi(3)).max(f64::MIN_POSITIVE)
    };

    // Signed monotone residual: negative when y is too small, positive when y is too large.
    let residual = |yv: f64| -> f64 {
        if upper {
            target - gamma_q(a, yv)
        } else {
            gamma_p(a, yv) - target
        }
    };

    let mut lo = y;
    while residual(lo) > 0.0 && lo > f64::MIN_POSITIVE * 16.0 {
        lo *= 0.5;
    }
    let mut hi = y.max(lo * 2.0);
    while residual(hi) < 0.0 && hi < 1e100 {
        hi *= 2.0;
    }
    y = y.clamp(lo, hi);

    let tol_prob = 1e-13 * target;
    for _ in 0..128 {
        let f = residual(y);
        if f.abs() <= tol_prob || (hi - lo) <= 4.0 * f64::EPSILON * y.max(f64::MIN_POSITIVE) {
            break;
        }
        if f < 0.0 {
            lo = y;
        } else {
            hi = y;
        }
        let log_pdf = (a - 1.0) * y.ln() - y - gln;
        let step = if log_pdf > -700.0 {
            f / log_pdf.exp()
        } else {
            f64::NAN
        };
        let cand = y - step;
        y = if cand > lo && cand < hi && cand.is_finite() {
            cand
        } else if lo > 0.0 && hi > 4.0 * lo {
            (lo * hi).sqrt()
        } else {
            f64::midpoint(lo, hi)
        };
    }
    (2.0 * y / nu).max(f64::MIN_POSITIVE)
}

/// Draw one Cranley-Patterson randomized Halton sample from `StudentTProposal` `comp`.
///
/// For any fixed `idx` and `shift ~ Uniform[0, 1)^{d+1}`, the shifted point
/// `(halton(idx+1) + shift) mod 1` is marginally `Uniform[0, 1)^{d+1}`, so the
/// transformed variate has the **exact** marginal distribution `comp` (F-11 unbiased).
fn rqmc_student_t_sample(
    comp: &StudentTProposal,
    idx: usize,
    shift: &[f64],
    primes: &[usize],
) -> Vec<f64> {
    let d = comp.core.mean.len();
    let mut z = Vec::with_capacity(d);
    for j in 0..d {
        let u = (halton_value(idx + 1, primes[j]) + shift[j])
            .fract()
            .clamp(f64::EPSILON, 1.0 - f64::EPSILON);
        z.push(normal_quantile(u));
    }
    let u_rad = (halton_value(idx + 1, primes[d]) + shift[d])
        .fract()
        .clamp(f64::EPSILON, 1.0 - f64::EPSILON);
    let s = 1.0 / chi2_over_nu_quantile(u_rad, comp.nu).sqrt();
    let lz = mul_lower(&comp.core.chol, d, &z);
    comp.core
        .mean
        .iter()
        .zip(lz)
        .map(|(m, v)| m + s * v)
        .collect()
}

/// Weighted, translation-invariant Hill tail-index estimator on median-centered radial
/// norms `||x_i - median(x)||_2`.
///
/// Uses normalized `weights` so importance-weighted draws from a heavy-tailed proposal
/// measure the target's tail rather than the proposal's tail.
pub(crate) fn estimate_tail_nu_weighted(cloud: &[Vec<f64>], weights: &[f64]) -> f64 {
    let n_pts = cloud.len();
    let d = cloud.first().map_or(0, Vec::len);
    if n_pts < 4 || d == 0 || weights.len() != n_pts {
        return 3.0;
    }
    let mut med = vec![0.0_f64; d];
    let mut col: Vec<(f64, f64)> = Vec::with_capacity(n_pts);
    for j in 0..d {
        col.clear();
        let mut total_w = 0.0_f64;
        for (x, &w) in cloud.iter().zip(weights) {
            if w > 0.0 && w.is_finite() && x.len() == d && x[j].is_finite() {
                col.push((x[j], w));
                total_w += w;
            }
        }
        if col.is_empty() || !(total_w > 0.0 && total_w.is_finite()) {
            return 3.0;
        }
        col.sort_by(|a, b| a.0.total_cmp(&b.0));
        let half_w = 0.5 * total_w;
        let mut cum = 0.0_f64;
        let mut wmed = col.last().unwrap().0;
        for &(val, w) in &col {
            cum += w;
            if cum >= half_w {
                wmed = val;
                break;
            }
        }
        med[j] = wmed;
    }

    let mut pairs: Vec<(f64, f64)> = cloud
        .iter()
        .zip(weights)
        .filter(|(x, w)| **w > 0.0 && w.is_finite() && x.len() == d)
        .map(|(x, &w)| {
            let r = x
                .iter()
                .zip(&med)
                .map(|(&v, &m)| {
                    let df = v - m;
                    df * df
                })
                .sum::<f64>()
                .sqrt();
            (r, w)
        })
        .filter(|(r, _)| r.is_finite() && *r > 0.0)
        .collect();
    let n = pairs.len();
    if n < 4 {
        return 3.0;
    }
    let w_sum: f64 = pairs.iter().map(|&(_, w)| w).sum();
    if !(w_sum > 0.0 && w_sum.is_finite()) {
        return 3.0;
    }
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));

    let ess = crate::num::kish_ess(&pairs.iter().map(|&(_, w)| w / w_sum).collect::<Vec<f64>>());
    let tail_mass = (1.0 / ess.max(4.0).sqrt()).clamp(2.0 / n as f64, 0.5) * w_sum;

    let mut cum_w = 0.0_f64;
    let mut thresh_idx = 0usize;
    for (idx, &(_, w)) in pairs.iter().enumerate() {
        cum_w += w;
        thresh_idx = idx;
        if cum_w >= tail_mass && idx >= 1 {
            break;
        }
    }
    if thresh_idx >= n - 1 {
        thresh_idx = n - 2;
    }
    let r_thresh = pairs[thresh_idx].0;
    if !(r_thresh > 0.0) {
        return 3.0;
    }

    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for &(r, w) in &pairs[..thresh_idx] {
        num += w * (r / r_thresh).ln().max(0.0);
        den += w;
    }
    if !(den > 0.0 && num > 0.0 && num.is_finite()) {
        return 3.0;
    }
    let hill_inv = num / den;
    if !(hill_inv > 0.0 && hill_inv.is_finite()) {
        return 3.0;
    }
    (1.0 / hill_inv).max(1.0)
}

/// Unclamped, translation-invariant Hill tail-index estimator on median-centered radial
/// norms `||x_i - median(x)||_2`.
///
/// Returns `1.0 / hill_inv` (lower-bounded by `1.0`), or `3.0` when fewer than 4 finite
/// positive norms are available.
pub(crate) fn estimate_tail_nu_unclamped(cloud: &[Vec<f64>]) -> f64 {
    if cloud.is_empty() {
        return 3.0;
    }
    let w = vec![1.0 / cloud.len() as f64; cloud.len()];
    estimate_tail_nu_weighted(cloud, &w)
}

/// Scale-invariant Hill tail-index estimator on radial norms,
/// clamped to `[1.0, 3.0]` (Cauchy `nu = 1` up to finite-variance boundary `nu = 3`).
pub fn estimate_tail_nu(z_cloud: &[Vec<f64>]) -> f64 {
    estimate_tail_nu_unclamped(z_cloud).clamp(1.0, 3.0)
}

/// Power-iteration leading eigenvector of a `d x d` symmetric matrix (deterministic).
///
/// Stops upon Rayleigh-direction convergence (`1 - |v · v_next| <= f64::EPSILON`),
/// bounded by an explicit `O(d)` work cap (`(8 * d).min(64)`).
fn leading_axis(cov: &[f64], d: usize) -> Vec<f64> {
    if d == 0 {
        return Vec::new();
    }
    let mut v = vec![0.0_f64; d];
    let mut best_i = 0usize;
    let mut best_var = f64::NEG_INFINITY;
    for i in 0..d {
        if cov[i * d + i] > best_var {
            best_var = cov[i * d + i];
            best_i = i;
        }
    }
    v[best_i] = 1.0;
    let mut next = vec![0.0_f64; d];
    let max_iter = d.saturating_mul(8).clamp(1, 64);
    for _ in 0..max_iter {
        for i in 0..d {
            let mut s = 0.0;
            for j in 0..d {
                s += cov[i * d + j] * v[j];
            }
            next[i] = s;
        }
        let norm: f64 = next.iter().map(|x| x * x).sum::<f64>().sqrt();
        if !(norm > 0.0 && norm.is_finite()) {
            break;
        }
        let mut dot = 0.0;
        for i in 0..d {
            let u = next[i] / norm;
            dot += v[i] * u;
            v[i] = u;
        }
        if (1.0 - dot.abs()) <= f64::EPSILON {
            break;
        }
    }
    v
}

/// `O(p^3)` Cholesky compute bound per coordinate for [`TriangularShear::fit`]
/// (matching `stein_zv::MAX_ZV_CHOLESKY_BASIS`): full degree-3 + pairwise cross-terms
/// are preserved whenever `p_cross <= MAX_SHEAR_BASIS`, dropping gracefully to additive
/// degree-3/2/1 features beyond the cap.
const MAX_SHEAR_BASIS: usize = 256;

/// Strictly lower-triangular polynomial shear `T(u)_k = u_k - p_k(u_{0:k-1})`
/// with exact `O(d)` forward-substitution inverse and unit Jacobian (`det DT === 1`).
///
/// ## Algebraic Exactness vs. Floating-Point Policy
///
/// Algebraically, `T` is a global bijection with `det DT === 1`. In IEEE-754 `f64`,
/// degree-3 polynomial evaluation can overflow (`|u_j|^3 > f64::MAX`) or lose precision
/// when `|p_k| >> |u_k|`. Rather than silently substituting `0.0` for an overflowing
/// coordinate, `try_forward` and `try_inverse` return `None` on non-finite evaluation,
/// while `forward` and `inverse` fall back to the full identity map.
#[derive(Clone, Debug)]
pub struct TriangularShear {
    /// Dimension `d`.
    pub dim: usize,
    coords: Vec<CoordShear>,
}

#[derive(Clone, Debug)]
struct CoordShear {
    max_deg: usize,
    include_cross: bool,
    feat_mean: Vec<f64>,
    feat_inv_std: Vec<f64>,
    coeffs: Vec<f64>,
}

impl CoordShear {
    fn identity() -> Self {
        Self {
            max_deg: 0,
            include_cross: false,
            feat_mean: Vec::new(),
            feat_inv_std: Vec::new(),
            coeffs: Vec::new(),
        }
    }

    fn eval(&self, prefix: &[f64], scratch: &mut Vec<f64>) -> Option<f64> {
        if self.max_deg == 0 || self.coeffs.is_empty() {
            return Some(0.0);
        }
        eval_coord_features(prefix, self.max_deg, self.include_cross, scratch);
        let mut s = 0.0_f64;
        for ((&phi, &m), (&inv_sd, &c)) in scratch
            .iter()
            .zip(&self.feat_mean)
            .zip(self.feat_inv_std.iter().zip(&self.coeffs))
        {
            if inv_sd > 0.0 {
                if !phi.is_finite() {
                    return None;
                }
                s += c * (phi - m) * inv_sd;
            }
        }
        s.is_finite().then_some(s)
    }
}

fn eval_coord_features(prefix: &[f64], max_deg: usize, include_cross: bool, out: &mut Vec<f64>) {
    out.clear();
    let k = prefix.len();
    if max_deg == 0 || k == 0 {
        return;
    }
    for &v in prefix {
        out.push(v);
    }
    if max_deg >= 2 {
        for &v in prefix {
            out.push(v * v);
        }
    }
    if max_deg >= 3 {
        for &v in prefix {
            out.push(v * v * v);
        }
    }
    if include_cross {
        for i in 0..k {
            for j in (i + 1)..k {
                out.push(prefix[i] * prefix[j]);
            }
        }
    }
}

impl TriangularShear {
    /// Identity shear `T(u) = u`.
    pub fn identity(dim: usize) -> Self {
        Self {
            dim,
            coords: (0..dim).map(|_| CoordShear::identity()).collect(),
        }
    }

    /// True if at least one coordinate has a non-zero polynomial shear.
    pub fn is_nontrivial(&self) -> bool {
        self.coords
            .iter()
            .any(|c| c.max_deg > 0 && c.coeffs.iter().any(|&v| v.abs() > 0.0))
    }

    /// Forward map `z = T(u)` in `O(d * p)`, returning `None` on non-finite/overflowing evaluation.
    pub fn try_forward(&self, u: &[f64]) -> Option<Vec<f64>> {
        if u.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let mut z = u.to_vec();
        let mut scratch = Vec::new();
        for k in 1..self.dim.min(u.len()) {
            let pk = self.coords[k].eval(&u[..k], &mut scratch)?;
            let zk = u[k] - pk;
            if !zk.is_finite() {
                return None;
            }
            z[k] = zk;
        }
        Some(z)
    }

    /// Forward map `z = T(u)` in `O(d * p)`, falling back to the identity map on overflow.
    pub fn forward(&self, u: &[f64]) -> Vec<f64> {
        self.try_forward(u).unwrap_or_else(|| u.to_vec())
    }

    /// Exact `O(d)` forward-substitution inverse `u = T^{-1}(z)`, returning `None` on
    /// non-finite/overflowing evaluation.
    pub fn try_inverse(&self, z: &[f64]) -> Option<Vec<f64>> {
        if z.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let mut u = z.to_vec();
        let mut scratch = Vec::new();
        for k in 1..self.dim.min(z.len()) {
            let pk = self.coords[k].eval(&u[..k], &mut scratch)?;
            let uk = z[k] + pk;
            if !uk.is_finite() {
                return None;
            }
            u[k] = uk;
        }
        Some(u)
    }

    /// Exact `O(d)` forward-substitution inverse `u = T^{-1}(z)`, falling back to the
    /// identity map on overflow.
    pub fn inverse(&self, z: &[f64]) -> Vec<f64> {
        self.try_inverse(z).unwrap_or_else(|| z.to_vec())
    }

    /// Apply `try_forward` to a batch of vectors, returning `None` if any point overflows.
    pub fn try_forward_batch(&self, us: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
        us.iter().map(|u| self.try_forward(u)).collect()
    }

    /// Apply `forward` to a batch of vectors.
    pub fn forward_batch(&self, us: &[Vec<f64>]) -> Vec<Vec<f64>> {
        us.iter().map(|u| self.forward(u)).collect()
    }

    /// Fit a ridge-regularized (`lambda = p / N_eff`) strictly lower-triangular
    /// polynomial shear on whitened Half-A draws `u_cloud`.
    ///
    /// Uses contiguous column-major `faer::Mat` assembly, `faer` `Par::Seq` BLAS-3 GEMM +
    /// Cholesky solve per coordinate, and deterministic `crate::par::par_map` over `1..d`
    /// (bit-identical between serial and parallel builds).
    pub fn fit(u_cloud: &[Vec<f64>], n_eff: f64) -> Self {
        let d = u_cloud.first().map_or(0, Vec::len);
        let n = u_cloud.len();
        if d < 2 || n < 4 {
            return Self::identity(d);
        }
        let n_eff_safe = n_eff.max(1.0);
        // Bound feature count by statistical DoF (n_eff / 2), sample count (n / 2),
        // and the O(p^3) Cholesky cap MAX_SHEAR_BASIS (preserving exact cross-terms for p <= 256).
        let max_p = ((n_eff_safe * 0.5).floor() as usize)
            .min(n / 2)
            .clamp(1, MAX_SHEAR_BASIS);
        let nf = n as f64;
        let denom_var = (nf - 1.0).max(1.0);

        // Precompute contiguous column slices u_cols, u2_cols, u3_cols once in O(n * d).
        let mut u_cols = vec![vec![0.0_f64; n]; d];
        let mut u2_cols = vec![vec![0.0_f64; n]; d];
        let mut u3_cols = vec![vec![0.0_f64; n]; d];
        for (i, row) in u_cloud.iter().enumerate() {
            for j in 0..d {
                let v = row[j];
                let v2 = v * v;
                u_cols[j][i] = v;
                u2_cols[j][i] = v2;
                u3_cols[j][i] = v2 * v;
            }
        }

        // Standardize one raw feature column directly into column `col_idx` of `z_mat`.
        let standardize_col = |raw: &[f64],
                               z_mat: &mut Mat<f64>,
                               col_idx: usize,
                               feat_mean: &mut [f64],
                               feat_inv_std: &mut [f64]| {
            let mut sum = 0.0_f64;
            for &v in raw {
                sum += v;
            }
            let mean = sum / nf;
            let mut var_sum = 0.0_f64;
            for &v in raw {
                let df = v - mean;
                var_sum += df * df;
            }
            let s2 = var_sum / denom_var;
            let inv_sd = if mean.is_finite() && s2.is_finite() && s2 > f64::MIN_POSITIVE {
                1.0 / s2.sqrt()
            } else {
                0.0
            };
            feat_mean[col_idx] = mean;
            feat_inv_std[col_idx] = inv_sd;
            if inv_sd > 0.0 {
                let mut col = z_mat.col_mut(col_idx);
                for i in 0..n {
                    col[i] = (raw[i] - mean) * inv_sd;
                }
            }
        };

        let fitted_tail = crate::par::par_map(d - 1, |idx| {
            let k = idx + 1;
            let p_cross = 3 * k + k * (k - 1) / 2;
            let (max_deg, include_cross) = if p_cross <= max_p {
                (3, true)
            } else if 3 * k <= max_p {
                (3, false)
            } else if 2 * k <= max_p {
                (2, false)
            } else if k <= max_p {
                (1, false)
            } else {
                return CoordShear::identity();
            };

            let p = if include_cross { p_cross } else { max_deg * k };
            if p == 0 {
                return CoordShear::identity();
            }

            let mut z_mat = Mat::<f64>::zeros(n, p);
            let mut feat_mean = vec![0.0_f64; p];
            let mut feat_inv_std = vec![0.0_f64; p];
            let mut col_idx = 0usize;

            for j in 0..k {
                standardize_col(
                    &u_cols[j],
                    &mut z_mat,
                    col_idx,
                    &mut feat_mean,
                    &mut feat_inv_std,
                );
                col_idx += 1;
            }
            if max_deg >= 2 {
                for j in 0..k {
                    standardize_col(
                        &u2_cols[j],
                        &mut z_mat,
                        col_idx,
                        &mut feat_mean,
                        &mut feat_inv_std,
                    );
                    col_idx += 1;
                }
            }
            if max_deg >= 3 {
                for j in 0..k {
                    standardize_col(
                        &u3_cols[j],
                        &mut z_mat,
                        col_idx,
                        &mut feat_mean,
                        &mut feat_inv_std,
                    );
                    col_idx += 1;
                }
            }
            if include_cross {
                let mut cross_buf = vec![0.0_f64; n];
                for a in 0..k {
                    let ua = &u_cols[a];
                    for b in (a + 1)..k {
                        let ub = &u_cols[b];
                        for i in 0..n {
                            cross_buf[i] = ua[i] * ub[i];
                        }
                        standardize_col(
                            &cross_buf,
                            &mut z_mat,
                            col_idx,
                            &mut feat_mean,
                            &mut feat_inv_std,
                        );
                        col_idx += 1;
                    }
                }
            }

            let y_col = &u_cols[k];
            let y_mean = y_col.iter().sum::<f64>() / nf;
            if !y_mean.is_finite() {
                return CoordShear::identity();
            }
            let mut dy = Mat::<f64>::zeros(n, 1);
            {
                let mut dy_c = dy.col_mut(0);
                for i in 0..n {
                    let v = y_col[i] - y_mean;
                    if !v.is_finite() {
                        return CoordShear::identity();
                    }
                    dy_c[i] = v;
                }
            }

            // BLAS-3 Gram G = (1/n) Z^T Z + lambda I and RHS = (1/n) Z^T dy (explicit Par::Seq).
            let inv_nf = 1.0 / nf;
            let mut gram = Mat::<f64>::zeros(p, p);
            matmul(
                gram.as_mut(),
                Accum::Replace,
                z_mat.as_ref().transpose(),
                z_mat.as_ref(),
                inv_nf,
                Par::Seq,
            );
            let lam = p as f64 / n_eff_safe;
            for a in 0..p {
                gram[(a, a)] += lam;
            }

            let mut rhs = Mat::<f64>::zeros(p, 1);
            matmul(
                rhs.as_mut(),
                Accum::Replace,
                z_mat.as_ref().transpose(),
                dy.as_ref(),
                inv_nf,
                Par::Seq,
            );

            let req = cholesky_in_place_scratch::<f64>(p, Par::Seq, Spec::default());
            let mut mem = MemBuffer::new(req);
            if cholesky_in_place(
                gram.as_mut(),
                LltRegularization::default(),
                Par::Seq,
                MemStack::new(&mut mem),
                Spec::default(),
            )
            .is_err()
            {
                return CoordShear::identity();
            }
            for a in 0..p {
                let d_a = gram[(a, a)];
                if !(d_a.is_finite() && d_a > 0.0) {
                    return CoordShear::identity();
                }
            }
            llt_solve_in_place(
                gram.as_ref(),
                rhs.as_mut(),
                Par::Seq,
                MemStack::new(&mut mem),
            );

            let rhs_col = rhs.col(0);
            let mut coeffs = Vec::with_capacity(p);
            for a in 0..p {
                let c = rhs_col[a];
                if !c.is_finite() {
                    return CoordShear::identity();
                }
                coeffs.push(c);
            }

            CoordShear {
                max_deg,
                include_cross,
                feat_mean,
                feat_inv_std,
                coeffs,
            }
        });

        let mut coords = Vec::with_capacity(d);
        coords.push(CoordShear::identity());
        coords.extend(fitted_tail);
        Self { dim: d, coords }
    }
}

struct FittedMixture {
    mixture: MixtureProposal,
    /// Component probabilities (summing to 1) before defensive tail.
    core_weights: Vec<f64>,
    /// Leading principal axis of each active component (for intra-component spatial ordering).
    axes: Vec<Vec<f64>>,
    /// Components kept separately for direct stratified sampling.
    components: Vec<StudentTProposal>,
}

fn fit_defensive_student_mixture_with_centers(
    cloud: &[Vec<f64>],
    basin_centers: &[Vec<f64>],
    alpha: f64,
) -> Option<FittedMixture> {
    let d = cloud.first()?.len();
    let n = cloud.len();
    let n_min = 2 * (d + 1);
    if d == 0 || n < n_min {
        return None;
    }
    let refs: Vec<&[f64]> = cloud.iter().map(Vec::as_slice).collect();
    let (mu_g, cov_g) = sample_mean_cov(&refs, d)?;
    let mut chol_g = cov_g.clone();
    numenomics_ir::linalg::cholesky_f64(&mut chol_g, d).ok()?;

    let whiten = |x: &[f64]| -> Vec<f64> {
        let mut z: Vec<f64> = x.iter().zip(&mu_g).map(|(a, b)| a - b).collect();
        solve_lower(&chol_g, d, &mut z);
        z
    };
    let z_cloud: Vec<Vec<f64>> = cloud.iter().map(|x| whiten(x)).collect();

    let n_basins = basin_centers.len();
    let mut k_max = ((n / n_min) as f64).powf(2.0 / 3.0).floor().max(1.0) as usize;
    if n_basins >= 2 && n >= n_basins * n_min {
        k_max = k_max.max(n_basins);
    }
    k_max = k_max.min(n / n_min).max(1);

    // Seed centers in whitened space: Pathfinder basins first, then farthest-point seeding.
    let mut centers: Vec<Vec<f64>> = Vec::with_capacity(k_max);
    for bc in basin_centers {
        if bc.len() == d && bc.iter().all(|v| v.is_finite()) {
            let z = whiten(bc);
            if centers.iter().all(|c| sq_dist(c, &z) > f64::EPSILON) {
                centers.push(z);
                if centers.len() >= k_max {
                    break;
                }
            }
        }
    }
    if centers.is_empty() {
        centers.push(z_cloud[0].clone());
    }
    let mut min_d2: Vec<f64> = z_cloud
        .iter()
        .map(|z| {
            centers
                .iter()
                .map(|c| sq_dist(z, c))
                .fold(f64::INFINITY, f64::min)
        })
        .collect();
    while centers.len() < k_max {
        let mut best_i = 0usize;
        let mut best_d2 = -1.0_f64;
        for (i, &d2) in min_d2.iter().enumerate() {
            if d2 > best_d2 {
                best_d2 = d2;
                best_i = i;
            }
        }
        if !(best_d2 > f64::EPSILON) {
            break;
        }
        let next_c = z_cloud[best_i].clone();
        for (i, z) in z_cloud.iter().enumerate() {
            min_d2[i] = min_d2[i].min(sq_dist(z, &next_c));
        }
        centers.push(next_c);
    }

    // Convergence-based Lloyd iterations in whitened space, bounded by an O(k * d) work cap.
    let mut assign = vec![0usize; n];
    let max_lloyd = k_max.saturating_mul(d).clamp(1, 64);
    for _ in 0..max_lloyd {
        let mut changed = false;
        for (i, z) in z_cloud.iter().enumerate() {
            let mut best_c = 0usize;
            let mut best_d = f64::INFINITY;
            for (c, cen) in centers.iter().enumerate() {
                let d2 = sq_dist(z, cen);
                if d2 < best_d {
                    best_d = d2;
                    best_c = c;
                }
            }
            if assign[i] != best_c {
                assign[i] = best_c;
                changed = true;
            }
        }
        let k = centers.len();
        let mut sums = vec![vec![0.0_f64; d]; k];
        let mut cnts = vec![0usize; k];
        for (i, z) in z_cloud.iter().enumerate() {
            let c = assign[i];
            cnts[c] += 1;
            for j in 0..d {
                sums[c][j] += z[j];
            }
        }
        for c in 0..k {
            if cnts[c] > 0 {
                let inv = 1.0 / cnts[c] as f64;
                for j in 0..d {
                    centers[c][j] = sums[c][j] * inv;
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Group points by cluster and merge clusters smaller than n_min into nearest surviving cluster.
    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); centers.len()];
    for (i, &c) in assign.iter().enumerate() {
        groups[c].push(i);
    }
    let big: Vec<usize> = (0..groups.len())
        .filter(|&c| groups[c].len() >= n_min)
        .collect();
    if !big.is_empty() {
        let small: Vec<usize> = (0..groups.len())
            .filter(|&c| !groups[c].is_empty() && groups[c].len() < n_min)
            .collect();
        for sc in small {
            let pts = core::mem::take(&mut groups[sc]);
            for idx in pts {
                let z = &z_cloud[idx];
                let target = *big
                    .iter()
                    .min_by(|&&a, &&b| sq_dist(z, &centers[a]).total_cmp(&sq_dist(z, &centers[b])))
                    .unwrap();
                groups[target].push(idx);
            }
        }
    }

    // Estimate empirical tail heaviness from whitened radial norms (Hill estimator).
    let nu_tail = estimate_tail_nu(&z_cloud);

    // Theorem boundary: nu = 3 is the smallest integer degree of freedom with finite
    // proposal variance; when the empirical cloud is heavier-tailed (nu_tail < 3), match it.
    let nu_local = nu_tail;
    let mut components: Vec<StudentTProposal> = Vec::new();
    let mut core_weights: Vec<f64> = Vec::new();
    let mut axes: Vec<Vec<f64>> = Vec::new();

    for grp in groups {
        if grp.len() < n_min {
            continue;
        }
        let pts: Vec<&[f64]> = grp.iter().map(|&i| cloud[i].as_slice()).collect();
        let Some((mu_c, cov_c)) = sample_mean_cov(&pts, d) else {
            continue;
        };
        // Scale-invariant shrinkage toward the component's own diagonal covariance,
        // preserving sharp narrow spikes and thin comb teeth (PD & trace-preserving).
        let shrink = (d + 1) as f64 / (grp.len() + d + 1) as f64;
        let mut cov_reg = vec![0.0_f64; d * d];
        for r in 0..d {
            for c in 0..d {
                let idx = r * d + c;
                let diag_rc = if r == c { cov_c[idx] } else { 0.0 };
                cov_reg[idx] = (1.0 - shrink) * cov_c[idx] + shrink * diag_rc;
            }
        }
        let Ok(g_prop) = GaussianProposal::from_cov(mu_c, &cov_reg) else {
            continue;
        };
        axes.push(leading_axis(&cov_reg, d));
        components.push(StudentTProposal::new(g_prop, nu_local));
        core_weights.push(grp.len() as f64 / n as f64);
    }

    // Fallback to single global Student-t if no local cluster survived.
    let global_gauss = GaussianProposal::from_cov(mu_g, &cov_g).ok()?;
    let global_tail = StudentTProposal::new(global_gauss.clone(), nu_tail);
    if components.is_empty() {
        axes.push(leading_axis(&cov_g, d));
        components.push(StudentTProposal::new(global_gauss, nu_local));
        core_weights.push(1.0);
    }
    // Append defensive t_3 tail at weight alpha.
    axes.push(leading_axis(&cov_g, d));
    components.push(global_tail);

    let lam = alpha.clamp(f64::MIN_POSITIVE, 1.0 - f64::EPSILON);
    let core_sum: f64 = core_weights.iter().sum();
    let mut weights: Vec<f64> = core_weights
        .iter()
        .map(|w| (1.0 - lam) * w / core_sum)
        .collect();
    weights.push(lam);

    let boxed: Vec<Box<dyn Proposal>> = components
        .iter()
        .cloned()
        .map(|c| Box::new(c) as Box<dyn Proposal>)
        .collect();
    let mixture = MixtureProposal::new(boxed, &weights).ok()?;
    Some(FittedMixture {
        mixture,
        core_weights: weights,
        axes,
        components,
    })
}

/// Select a strictly lower-triangular polynomial shear `T` on Half A and verify that
/// `q_z(T(u))` strictly improves held-out Half-B log-likelihood over `q_u(u)` at level `alpha`.
///
/// Returns `Some((mu_g, chol_g, shear, z_cloud, z_basins))` when `T` is certified beneficial,
/// or `None` to fall back cleanly to identity `T = I`.
fn select_beneficial_shear(
    cloud: &[Vec<f64>],
    basins: Option<&[PathfinderResult]>,
    cloud_ess: f64,
    alpha: f64,
) -> Option<(
    Vec<f64>,
    Vec<f64>,
    TriangularShear,
    Vec<Vec<f64>>,
    Vec<Vec<f64>>,
)> {
    let d = cloud.first()?.len();
    let n = cloud.len();
    let n_min_half = 2 * (d + 1);
    if d < 2 || n < 2 * n_min_half {
        return None;
    }

    // Split raw draws into Half A and Half B BEFORE whitening so Half B never leaks into
    // Half A's (mu_a, L_a), TriangularShear, or candidate mixtures.
    let mut cloud_a = Vec::with_capacity(n.div_ceil(2));
    let mut cloud_b = Vec::with_capacity(n / 2);
    for (i, x) in cloud.iter().enumerate() {
        if i % 2 == 0 {
            cloud_a.push(x.clone());
        } else {
            cloud_b.push(x.clone());
        }
    }

    let refs_a: Vec<&[f64]> = cloud_a.iter().map(Vec::as_slice).collect();
    let (mu_a, cov_a) = sample_mean_cov(&refs_a, d)?;
    let mut chol_a = cov_a;
    numenomics_ir::linalg::cholesky_f64(&mut chol_a, d).ok()?;

    let whiten_with = |mu: &[f64], chol: &[f64], x: &[f64]| -> Vec<f64> {
        let mut u: Vec<f64> = x.iter().zip(mu).map(|(a, b)| a - b).collect();
        solve_lower(chol, d, &mut u);
        u
    };

    let u_half_a: Vec<Vec<f64>> = cloud_a
        .iter()
        .map(|x| whiten_with(&mu_a, &chol_a, x))
        .collect();
    let u_half_b: Vec<Vec<f64>> = cloud_b
        .iter()
        .map(|x| whiten_with(&mu_a, &chol_a, x))
        .collect();
    let valid_basins: Vec<Vec<f64>> = basins
        .unwrap_or(&[])
        .iter()
        .filter(|b| b.q.mean.len() == d && b.q.mean.iter().all(|v| v.is_finite()))
        .map(|b| b.q.mean.clone())
        .collect();
    let u_basins_a: Vec<Vec<f64>> = valid_basins
        .iter()
        .map(|b| whiten_with(&mu_a, &chol_a, b))
        .collect();

    let shear_a = TriangularShear::fit(&u_half_a, cloud_ess * 0.5);
    if !shear_a.is_nontrivial() {
        return None;
    }

    let fitted_u_a = fit_defensive_student_mixture_with_centers(&u_half_a, &u_basins_a, alpha)?;
    let z_half_a = shear_a.try_forward_batch(&u_half_a)?;
    let z_half_b = shear_a.try_forward_batch(&u_half_b)?;
    let z_basins_a = shear_a.try_forward_batch(&u_basins_a)?;
    let fitted_z_a = fit_defensive_student_mixture_with_centers(&z_half_a, &z_basins_a, alpha)?;

    let deltas: Vec<f64> = u_half_b
        .iter()
        .zip(&z_half_b)
        .map(|(u, z)| fitted_z_a.mixture.log_prob(z) - fitted_u_a.mixture.log_prob(u))
        .collect();
    if deltas.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let m_delta = vec_mean(&deltas);
    let v_delta = vec_variance(&deltas);
    let se_delta = (v_delta / deltas.len() as f64).sqrt();
    let z_crit = normal_quantile(1.0 - alpha.clamp(1e-12, 0.5));
    if !(m_delta > 0.0 && m_delta > z_crit * se_delta) {
        return None;
    }

    // Post-selection full-cloud refit: used strictly to construct the IS proposal for
    // fresh, independent IS draws in `try_polish_readout`, never to re-evaluate `cloud`.
    let refs_full: Vec<&[f64]> = cloud.iter().map(Vec::as_slice).collect();
    if let Some((mu_full, cov_full)) = sample_mean_cov(&refs_full, d) {
        let mut chol_full = cov_full;
        if numenomics_ir::linalg::cholesky_f64(&mut chol_full, d).is_ok() {
            let u_cloud: Vec<Vec<f64>> = cloud
                .iter()
                .map(|x| whiten_with(&mu_full, &chol_full, x))
                .collect();
            let u_basins: Vec<Vec<f64>> = valid_basins
                .iter()
                .map(|b| whiten_with(&mu_full, &chol_full, b))
                .collect();
            let shear_full = TriangularShear::fit(&u_cloud, cloud_ess);
            if shear_full.is_nontrivial()
                && let (Some(z_cloud), Some(z_basins)) = (
                    shear_full.try_forward_batch(&u_cloud),
                    shear_full.try_forward_batch(&u_basins),
                )
            {
                return Some((mu_full, chol_full, shear_full, z_cloud, z_basins));
            }
        }
    }

    // Fallback to the Half-A-fitted transform if full-cloud refit fails.
    let u_cloud_a: Vec<Vec<f64>> = cloud
        .iter()
        .map(|x| whiten_with(&mu_a, &chol_a, x))
        .collect();
    let z_cloud_a = shear_a.try_forward_batch(&u_cloud_a)?;
    Some((mu_a, chol_a, shear_a, z_cloud_a, z_basins_a))
}

/// Run the empirical mixture-IS polish on `cloud` if `budget_left` suffices and the
/// fresh batch passes the GPD `k_hat`, ESS-improvement, and moment-agreement gates.
pub fn try_polish_readout<F>(
    tgt: &dyn Target,
    cloud: &[Vec<f64>],
    cloud_ess: f64,
    basins: Option<&[PathfinderResult]>,
    contract: &UserContract,
    budget_left: usize,
    moments_agree_fn: F,
) -> Option<PolishResult>
where
    F: Fn(&[Vec<f64>], f64, &[Vec<f64>], f64, f64, u64) -> bool,
{
    try_polish_readout_with_transform(
        tgt,
        None,
        cloud,
        cloud_ess,
        basins,
        contract,
        budget_left,
        moments_agree_fn,
    )
}

/// Run the empirical mixture-IS polish on `cloud` (in `tgt`'s coordinates `z`), optionally
/// pushing each sampled particle forward through `frozen_tgt` (`theta = T(z)`) so returned
/// `draws`, Rao-Blackwellized `mean` / `var`, and ZV-Stein control variates (evaluated using
/// the exact target-space score `grad_theta log pi_Theta(theta)`) all live in target
/// `theta`-space without discarding polished moments.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn try_polish_readout_with_transform<F>(
    tgt: &dyn Target,
    frozen_tgt: Option<&TransformedTarget<'_>>,
    cloud: &[Vec<f64>],
    cloud_ess: f64,
    basins: Option<&[PathfinderResult]>,
    contract: &UserContract,
    budget_left: usize,
    moments_agree_fn: F,
) -> Option<PolishResult>
where
    F: Fn(&[Vec<f64>], f64, &[Vec<f64>], f64, f64, u64) -> bool,
{
    #[cfg(feature = "benchmark")]
    if !super::experiment::refinement_enabled() {
        return None;
    }
    let d = tgt.dim();
    let n_req = contract.n_req();
    let n_target = contract.n_req_quantile(d).max(n_req);
    let n_is = (budget_left / 2).min(2 * n_target);
    if d == 0 || cloud.len() < 2 * (d + 1) || n_is < n_req || budget_left < 2 * n_req {
        return None;
    }

    let shear_state = select_beneficial_shear(cloud, basins, cloud_ess, contract.alpha);
    let shear_active = shear_state.is_some();

    let fitted = if let Some((_, _, _, ref z_cloud, ref z_basins)) = shear_state {
        fit_defensive_student_mixture_with_centers(z_cloud, z_basins, contract.alpha)?
    } else {
        let x_basins: Vec<Vec<f64>> = basins
            .unwrap_or(&[])
            .iter()
            .filter(|b| b.q.mean.len() == d && b.q.mean.iter().all(|v| v.is_finite()))
            .map(|b| b.q.mean.clone())
            .collect();
        fit_defensive_student_mixture_with_centers(cloud, &x_basins, contract.alpha)?
    };

    // `chol_log_det` returns log det(L L^T) = 2 * log |det L|; subtract 0.5 * chol_log_det
    // so log q_X(x) = log q_Z(z) - log |det L|.
    let log_det_chol_g = shear_state
        .as_ref()
        .map_or(0.0, |(_, chol_g, _, _, _)| 0.5 * chol_log_det(chol_g, d));

    // Partition `n_is` into R = 2 independently Cranley–Patterson shifted full-proposal
    // RQMC replicates so ZV-Stein cross-fitting never splits a single Halton shift by parity.
    let n_rep_0 = n_is / 2;
    let n_rep_1 = n_is - n_rep_0;
    let rep_sizes = [n_rep_0, n_rep_1];

    let mut xs_z: Vec<Vec<f64>> = Vec::with_capacity(n_is);
    let mut thetas: Vec<Vec<f64>> = Vec::with_capacity(n_is);
    let mut comp_of: Vec<usize> = Vec::with_capacity(n_is);
    let mut proj_of: Vec<f64> = Vec::with_capacity(n_is);
    let mut lw: Vec<f64> = Vec::with_capacity(n_is);

    let mut rep_thetas: [Vec<Vec<f64>>; 2] =
        [Vec::with_capacity(n_rep_0), Vec::with_capacity(n_rep_1)];
    let mut rep_grads: [Vec<Vec<f64>>; 2] =
        [Vec::with_capacity(n_rep_0), Vec::with_capacity(n_rep_1)];
    let mut rep_lw: [Vec<f64>; 2] = [Vec::with_capacity(n_rep_0), Vec::with_capacity(n_rep_1)];
    let mut n_active_components = 0usize;

    let primes: Vec<usize> = (0..=d).map(nth_prime).collect();
    let n_comp_total = fitted.components.len();

    for (r, &n_rep) in rep_sizes.iter().enumerate() {
        if n_rep == 0 {
            continue;
        }
        let counts_r = stratified_counts_with_tail_floor(
            &fitted.core_weights,
            n_rep,
            contract.alpha > 0.0 && fitted.core_weights.len() >= 2,
        );
        let mut active_comps_r: Vec<Box<dyn Proposal>> = Vec::new();
        let mut active_weights_r: Vec<f64> = Vec::new();
        let mut active_src_r: Vec<(usize, usize)> = Vec::new();
        for (k, &cnt) in counts_r.iter().enumerate() {
            if cnt > 0 {
                active_comps_r.push(Box::new(fitted.components[k].clone()));
                active_weights_r.push(cnt as f64 / n_rep as f64);
                active_src_r.push((k, cnt));
            }
        }
        if r == 0 {
            n_active_components = active_src_r.len();
        } else {
            n_active_components = n_active_components.max(active_src_r.len());
        }
        let exact_mix_r = MixtureProposal::new(active_comps_r, &active_weights_r).ok()?;

        for (active_idx, &(orig_k, cnt)) in active_src_r.iter().enumerate() {
            let mut rng: Substream = sampling::stream(
                contract.seed,
                PhaseDomain::Resampling,
                (r * n_comp_total + orig_k) as u64,
                StreamTag::Proposal,
                POLISH_STREAM_TAG,
            );
            let shift: Vec<f64> = (0..=d).map(|_| rng.uniform_f64()).collect();
            let axis = &fitted.axes[orig_k];
            let comp = &fitted.components[orig_k];
            for i in 0..cnt {
                let draw = rqmc_student_t_sample(comp, i, &shift, &primes);
                let (x_z, lq, proj, valid) =
                    if let Some((ref mu_g, ref chol_g, ref shear, _, _)) = shear_state {
                        if let Some(u) = shear.try_inverse(&draw) {
                            let lu = mul_lower(chol_g, d, &u);
                            let x: Vec<f64> = mu_g.iter().zip(lu).map(|(m, v)| m + v).collect();
                            let lq = exact_mix_r.log_prob(&draw) - log_det_chol_g;
                            let proj: f64 = draw.iter().zip(axis).map(|(a, b)| a * b).sum();
                            (x, lq, proj, true)
                        } else {
                            (draw, f64::NAN, 0.0, false)
                        }
                    } else {
                        let lq = exact_mix_r.log_prob(&draw);
                        let proj: f64 = draw.iter().zip(axis).map(|(a, b)| a * b).sum();
                        (draw, lq, proj, true)
                    };
                let mut grad_theta = vec![0.0_f64; d];
                let mut theta = Vec::new();
                let w = if valid && lq.is_finite() {
                    let lp = if let Some(t_tgt) = frozen_tgt {
                        t_tgt.eval_pushforward_and_target_grad(&x_z, &mut theta, &mut grad_theta)
                    } else {
                        theta.clone_from(&x_z);
                        tgt.log_density_grad(&x_z, &mut grad_theta)
                    };
                    if lp.is_finite() && theta.len() == d && theta.iter().all(|v| v.is_finite()) {
                        lp - lq
                    } else {
                        theta.resize(d, 0.0);
                        grad_theta.fill(0.0);
                        f64::NEG_INFINITY
                    }
                } else {
                    theta.resize(d, 0.0);
                    f64::NEG_INFINITY
                };
                rep_thetas[r].push(theta.clone());
                rep_grads[r].push(grad_theta);
                rep_lw[r].push(w);
                xs_z.push(x_z);
                thetas.push(theta);
                comp_of.push(active_idx);
                proj_of.push(proj);
                lw.push(w);
            }
        }
    }

    if !lw.iter().any(|w| w.is_finite()) {
        return None;
    }
    let k_hat = crate::tce::batch_k_hat_from_lw(&lw);
    let k_gate = 0.5_f64.min(1.0 - 1.0 / (n_is as f64).log10().max(1.0 + f64::EPSILON));
    if !matches!(k_hat, Some(k) if k < k_gate) {
        return None;
    }

    let weights = normalize_log_weights(&lw);
    let ess = kish_ess(&weights);
    let baseline_ess = cloud_ess.max(n_req as f64);
    if !(ess.is_finite() && ess > baseline_ess) {
        return None;
    }

    // Spatially-ordered systematic resampling (component index, then intra-component axis).
    let mut order: Vec<usize> = (0..n_is).collect();
    order.sort_by(|&a, &b| {
        comp_of[a]
            .cmp(&comp_of[b])
            .then_with(|| proj_of[a].total_cmp(&proj_of[b]))
    });
    let ordered_w: Vec<f64> = order.iter().map(|&i| weights[i]).collect();

    let m_out = n_is.min(n_target);
    let mut res_rng = sampling::stream(
        contract.seed,
        PhaseDomain::Resampling,
        1,
        StreamTag::Resample,
        POLISH_STREAM_TAG,
    );
    let picked = sampling::systematic_resample(&mut res_rng, &ordered_w, m_out);
    let resampled_z: Vec<Vec<f64>> = picked.iter().map(|&idx| xs_z[order[idx]].clone()).collect();
    let resampled_theta: Vec<Vec<f64>> = picked
        .into_iter()
        .map(|idx| thetas[order[idx]].clone())
        .collect();

    // Verify moment agreement against the input cloud so no mode is silently dropped
    // (checked in both latent z-space and, when transformed, pushed-forward theta-space).
    if !moments_agree_fn(
        cloud,
        cloud_ess,
        &resampled_z,
        ess,
        contract.alpha,
        contract.seed,
    ) {
        return None;
    }
    if let Some(t_tgt) = frozen_tgt {
        let theta_cloud = t_tgt.push_forward_batch(cloud);
        if !moments_agree_fn(
            &theta_cloud,
            cloud_ess,
            &resampled_theta,
            ess,
            contract.alpha,
            contract.seed,
        ) {
            return None;
        }
    }

    // Low-discrepancy van der Corput permutation so every prefix is evenly stratified
    // across all mixture components and along each component's principal axis.
    let mut vdc_order: Vec<usize> = (0..resampled_theta.len()).collect();
    vdc_order
        .sort_by(|&a, &b| van_der_corput(a as u64 + 1).total_cmp(&van_der_corput(b as u64 + 1)));
    let resampled: Vec<Vec<f64>> = vdc_order
        .into_iter()
        .map(|i| resampled_theta[i].clone())
        .collect();

    let mut mean = Vec::with_capacity(d);
    let mut var = Vec::with_capacity(d);
    for j in 0..d {
        let col: Vec<f64> = thetas.iter().map(|x| x[j]).collect();
        let (m, v) = weighted_mean_var(&col, &weights);
        mean.push(m);
        var.push(v);
    }

    let mut zv_stein = None;
    if rep_lw[0].iter().any(|w| w.is_finite()) && rep_lw[1].iter().any(|w| w.is_finite()) {
        let w_0 = normalize_log_weights(&rep_lw[0]);
        let w_1 = normalize_log_weights(&rep_lw[1]);
        let ess_0 = kish_ess(&w_0);
        let ess_1 = kish_ess(&w_1);
        let k_hat_0 = crate::tce::batch_k_hat_from_lw(&rep_lw[0]);
        let k_hat_1 = crate::tce::batch_k_hat_from_lw(&rep_lw[1]);

        let max_lw = lw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let sum_0: f64 = rep_lw[0]
            .iter()
            .filter(|w| w.is_finite())
            .map(|&w| (w - max_lw).exp())
            .sum();
        let sum_1: f64 = rep_lw[1]
            .iter()
            .filter(|w| w.is_finite())
            .map(|&w| (w - max_lw).exp())
            .sum();
        let total_sum = sum_0 + sum_1;
        if total_sum > 0.0 {
            let frac_0 = sum_0 / total_sum;
            let frac_1 = sum_1 / total_sum;

            let zv_on_1 = fit_and_apply_zv_split(
                &rep_thetas[0],
                &rep_grads[0],
                &w_0,
                ess_0,
                &rep_thetas[1],
                &rep_grads[1],
                &w_1,
                ess_1,
                k_hat_0,
                contract.alpha,
            );
            let zv_on_0 = fit_and_apply_zv_split(
                &rep_thetas[1],
                &rep_grads[1],
                &w_1,
                ess_1,
                &rep_thetas[0],
                &rep_grads[0],
                &w_0,
                ess_0,
                k_hat_1,
                contract.alpha,
            );

            if zv_on_0.is_some() || zv_on_1.is_some() {
                let raw_rep = |rep_x: &[Vec<f64>], rep_w: &[f64]| -> (Vec<f64>, Vec<f64>) {
                    let mut rm = Vec::with_capacity(d);
                    let mut rv = Vec::with_capacity(d);
                    for j in 0..d {
                        let col: Vec<f64> = rep_x.iter().map(|x| x[j]).collect();
                        let (m, v) = weighted_mean_var(&col, rep_w);
                        rm.push(m);
                        rv.push(v);
                    }
                    (rm, rv)
                };
                let (m0, v0) = match &zv_on_0 {
                    Some(r) => (r.mean.clone(), r.var.clone()),
                    None => raw_rep(&rep_thetas[0], &w_0),
                };
                let (m1, v1) = match &zv_on_1 {
                    Some(r) => (r.mean.clone(), r.var.clone()),
                    None => raw_rep(&rep_thetas[1], &w_1),
                };

                let mut comb_mean = Vec::with_capacity(d);
                let mut comb_var = Vec::with_capacity(d);
                for j in 0..d {
                    let mj = frac_0 * m0[j] + frac_1 * m1[j];
                    let m2_0 = v0[j] + m0[j] * m0[j];
                    let m2_1 = v1[j] + m1[j] * m1[j];
                    let vj = frac_0 * m2_0 + frac_1 * m2_1 - mj * mj;
                    comb_mean.push(mj);
                    comb_var.push(if vj.is_finite() && vj > 0.0 {
                        vj
                    } else {
                        var[j]
                    });
                }
                mean = comb_mean;
                var = comb_var;

                zv_stein = Some(match (zv_on_0, zv_on_1) {
                    (Some(a), Some(b)) => ZvSteinDiagnostics {
                        degree: a.diagnostics.degree.max(b.diagnostics.degree),
                        n_basis: a.diagnostics.n_basis.max(b.diagnostics.n_basis),
                        mean_var_reduction_ratio: (a.diagnostics.mean_var_reduction_ratio
                            * b.diagnostics.mean_var_reduction_ratio)
                            .sqrt(),
                        n_coords_improved: a
                            .diagnostics
                            .n_coords_improved
                            .max(b.diagnostics.n_coords_improved),
                    },
                    (Some(r), None) | (None, Some(r)) => r.diagnostics,
                    (None, None) => unreachable!(),
                });
            }
        }
    }

    let _ = &fitted.mixture;
    Some(PolishResult {
        draws: resampled,
        ess,
        k_hat,
        n_is,
        n_components: n_active_components,
        shear_active,
        zv_stein,
        mean,
        var,
    })
}

/// Hamilton apportionment with an optional 1-draw floor on the last (defensive global tail)
/// component so small `alpha > 0` never loses its tail insurance while keeping
/// `sum(counts) == total` and exact realized balance-heuristic weights `N_k / N_is`.
pub fn stratified_counts_with_tail_floor(
    weights: &[f64],
    total: usize,
    reserve_last: bool,
) -> Vec<usize> {
    if !reserve_last || weights.len() < 2 || total < 2 {
        return stratified_counts(weights, total);
    }
    let last = weights.len() - 1;
    let mut counts = stratified_counts(weights, total);
    if counts[last] == 0
        && let Some((donor, _)) = counts[..last]
            .iter()
            .enumerate()
            .filter(|&(_, &c)| c >= 1)
            .max_by_key(|&(_, &c)| c)
    {
        counts[donor] -= 1;
        counts[last] = 1;
    }
    counts
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tce::moments_agree;

    #[test]
    fn stratified_counts_exact_sum() {
        let w = [0.1, 0.25, 0.65];
        let c = stratified_counts(&w, 100);
        assert_eq!(c.iter().sum::<usize>(), 100);
        assert_eq!(c, vec![10, 25, 65]);

        let c2 = stratified_counts(&[0.333, 0.333, 0.334], 10);
        assert_eq!(c2.iter().sum::<usize>(), 10);

        let c_tail = stratified_counts_with_tail_floor(&[0.99999, 0.00001], 1000, true);
        assert_eq!(c_tail, vec![999, 1]);

        let c_small = stratified_counts_with_tail_floor(&[0.499_995, 0.499_995, 0.000_01], 2, true);
        assert_eq!(c_small.iter().sum::<usize>(), 2);
        assert_eq!(c_small[2], 1);
    }

    struct Bimodal2D;
    impl Target for Bimodal2D {
        fn dim(&self) -> usize {
            2
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            let lp1 = -0.5 * ((x[0] + 3.0).powi(2) + x[1].powi(2));
            let lp2 = -0.5 * ((x[0] - 3.0).powi(2) + x[1].powi(2));
            let m = lp1.max(lp2);
            m + ((lp1 - m).exp() + (lp2 - m).exp()).ln() - 2.0_f64.ln()
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let lp1 = -0.5 * ((x[0] + 3.0).powi(2) + x[1].powi(2));
            let lp2 = -0.5 * ((x[0] - 3.0).powi(2) + x[1].powi(2));
            let m = lp1.max(lp2);
            let w1 = (lp1 - m).exp();
            let w2 = (lp2 - m).exp();
            let s = w1 + w2;
            grad[0] = (w1 * (-(x[0] + 3.0)) + w2 * (-(x[0] - 3.0))) / s;
            grad[1] = -x[1];
            m + s.ln() - 2.0_f64.ln()
        }
    }

    #[test]
    fn polish_improves_ess_on_bimodal_cloud() {
        let mut rng = sampling::stream(42, PhaseDomain::Pilot, 0, StreamTag::Proposal, 1);
        let mut cloud = Vec::new();
        for i in 0..400 {
            let z = sampling::std_normal_vec(&mut rng, 2);
            let shift = if i % 2 == 0 { -3.0 } else { 3.0 };
            cloud.push(vec![z[0] + shift, z[1]]);
        }
        let contract = UserContract {
            epsilon: 0.05,
            alpha: 0.05,
            budget_evals: 50_000,
            seed: 42,
            ..UserContract::default()
        };
        let res = try_polish_readout(
            &Bimodal2D,
            &cloud,
            400.0,
            None,
            &contract,
            30_000,
            moments_agree,
        )
        .expect("polish should succeed on bimodal Gaussian mixture");
        assert!(res.ess > 400.0, "expected ESS > 400, got {}", res.ess);
        assert!(res.draws.len() >= 1500);
        assert!(res.mean[0].abs() < 0.2);
    }

    #[test]
    fn chi2_over_nu_quantile_inverts_gamma_p() {
        for nu in [1.0, 1.000_001, 1.5, 1.8, 2.0, 3.0] {
            for p in [
                1e-12,
                1e-9,
                1e-6,
                0.01,
                0.1,
                0.5,
                0.9,
                0.99,
                1.0 - 1e-6,
                1.0 - 1e-12,
                1.0 - f64::EPSILON,
            ] {
                let x = chi2_over_nu_quantile(p, nu);
                if p <= 0.5 {
                    let cdf = gamma_p(0.5 * nu, 0.5 * nu * x);
                    let rel = (cdf - p).abs() / p;
                    assert!(
                        rel < 1e-10,
                        "nu={nu}, p={p:e}: x={x:e}, cdf={cdf:e}, rel={rel:e}"
                    );
                } else {
                    let q = 1.0 - p;
                    let sf = gamma_q(0.5 * nu, 0.5 * nu * x);
                    let rel = (sf - q).abs() / q;
                    assert!(
                        rel < 1e-9,
                        "nu={nu}, p={p}: x={x:e}, sf={sf:e}, q={q:e}, rel={rel:e}"
                    );
                }
            }
        }
    }

    #[test]
    fn estimate_tail_nu_distinguishes_heavy_and_light_tails() {
        let mut rng = sampling::stream(7, PhaseDomain::Pilot, 0, StreamTag::Proposal, 2);
        let mut gauss_cloud = Vec::with_capacity(400);
        let mut cauchy_cloud = Vec::with_capacity(400);
        for _ in 0..400 {
            gauss_cloud.push(sampling::std_normal_vec(&mut rng, 2));
            let z = sampling::std_normal_vec(&mut rng, 2);
            let s = 1.0 / sampling::chi2_over_nu(&mut rng, 1.0).sqrt();
            cauchy_cloud.push(vec![z[0] * s, z[1] * s]);
        }
        let nu_g = estimate_tail_nu(&gauss_cloud);
        let nu_c = estimate_tail_nu(&cauchy_cloud);
        assert!(
            (nu_g - 3.0).abs() < 1e-12,
            "Gaussian should clamp to 3.0, got {nu_g}"
        );
        assert!(nu_c < 2.0, "Cauchy should estimate nu < 2.0, got {nu_c}");
    }

    #[test]
    fn shear_round_trip_exact() {
        let mut rng = sampling::stream(314, PhaseDomain::Pilot, 0, StreamTag::Proposal, 7);
        let d = 5;
        let mut cloud = Vec::with_capacity(200);
        for _ in 0..200 {
            let z = sampling::std_normal_vec(&mut rng, d);
            let mut u = z.clone();
            u[1] += 0.6 * u[0] * u[0];
            u[2] += 0.3 * u[0] * u[1] - 0.2 * u[1].powi(3);
            u[3] += 0.4 * u[2] * u[2];
            u[4] += 0.25 * u[0] * u[3];
            cloud.push(u);
        }
        let shear = TriangularShear::fit(&cloud, 200.0);
        assert!(shear.is_nontrivial());
        for u in &cloud[..25] {
            let z = shear.forward(u);
            let u_back = shear.inverse(&z);
            for j in 0..d {
                assert!(
                    (u[j] - u_back[j]).abs() < 1e-11,
                    "round-trip mismatch at coord {j}: {} vs {}",
                    u[j],
                    u_back[j]
                );
            }
        }
    }

    #[test]
    fn shear_finite_difference_unit_jacobian() {
        let mut rng = sampling::stream(271, PhaseDomain::Pilot, 0, StreamTag::Proposal, 8);
        let d = 4;
        let mut cloud = Vec::with_capacity(160);
        for _ in 0..160 {
            let mut u = sampling::std_normal_vec(&mut rng, d);
            u[1] += 0.5 * u[0] * u[0];
            u[2] += 0.3 * u[0].powi(3) + 0.2 * u[0] * u[1];
            u[3] += 0.4 * u[1] * u[2];
            cloud.push(u);
        }
        let shear = TriangularShear::fit(&cloud, 160.0);
        let u0 = vec![0.4, -0.7, 0.2, 0.9];
        let h = 1e-6;
        let mut jac = vec![vec![0.0_f64; d]; d];
        for j in 0..d {
            let mut up = u0.clone();
            let mut um = u0.clone();
            up[j] += h;
            um[j] -= h;
            let zp = shear.forward(&up);
            let zm = shear.forward(&um);
            for i in 0..d {
                jac[i][j] = (zp[i] - zm[i]) / (2.0 * h);
            }
        }
        // Strictly unit lower-triangular: diagonal == 1, upper triangle == 0.
        for i in 0..d {
            assert!(
                (jac[i][i] - 1.0).abs() < 1e-8,
                "diagonal ({i},{i}) = {}",
                jac[i][i]
            );
            for j in (i + 1)..d {
                assert!(jac[i][j].abs() < 1e-8, "upper ({i},{j}) = {}", jac[i][j]);
            }
        }
    }

    struct CurvedBanana2D;
    impl Target for CurvedBanana2D {
        fn dim(&self) -> usize {
            2
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            let s1 = 0.2_f64;
            let r1 = x[1] - (x[0] * x[0] - 1.0);
            -0.5 * (x[0] * x[0] + (r1 / s1).powi(2))
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let s1 = 0.2_f64;
            let r1 = x[1] - (x[0] * x[0] - 1.0);
            let g1 = -r1 / (s1 * s1);
            grad[0] = -x[0] - g1 * 2.0 * x[0];
            grad[1] = g1;
            -0.5 * (x[0] * x[0] + (r1 / s1).powi(2))
        }
    }

    #[test]
    fn polish_improves_curved_banana_with_shear_and_zv() {
        let mut rng = sampling::stream(99, PhaseDomain::Pilot, 0, StreamTag::Proposal, 9);
        let mut cloud = Vec::with_capacity(400);
        for _ in 0..400 {
            let z = sampling::std_normal_vec(&mut rng, 2);
            let x0 = z[0];
            let x1 = (x0 * x0 - 1.0) + 0.2 * z[1];
            cloud.push(vec![x0, x1]);
        }
        let contract = UserContract {
            epsilon: 0.05,
            alpha: 0.05,
            budget_evals: 50_000,
            seed: 99,
            ..UserContract::default()
        };
        let res = try_polish_readout(
            &CurvedBanana2D,
            &cloud,
            400.0,
            None,
            &contract,
            20_000,
            moments_agree,
        )
        .expect("polish should succeed on curved banana");
        assert!(res.shear_active, "shear should activate on curved banana");
        assert!(
            res.zv_stein.is_some(),
            "ZV Stein should activate on curved banana"
        );
        assert!(
            res.ess > 1000.0,
            "expected high ESS with shear, got {}",
            res.ess
        );
        assert!(res.mean[0].abs() < 0.05, "mean[0]={}", res.mean[0]);
        assert!(res.mean[1].abs() < 0.05, "mean[1]={}", res.mean[1]);
    }

    #[test]
    fn shear_gate_falls_back_to_identity_on_gaussian() {
        let mut rng = sampling::stream(55, PhaseDomain::Pilot, 0, StreamTag::Proposal, 10);
        let mut cloud = Vec::with_capacity(300);
        for _ in 0..300 {
            cloud.push(sampling::std_normal_vec(&mut rng, 3));
        }
        let res = select_beneficial_shear(&cloud, None, 300.0, 0.05);
        assert!(
            res.is_none(),
            "held-out Half-B gate must reject shear on isotropic Gaussian"
        );
    }

    #[test]
    fn chol_log_det_half_jacobian_diag_2_3() {
        // L = diag(2, 3) => det(L) = 6, log q_X(x) = log q_Z(z) - ln(6), not - ln(36).
        let l = [2.0_f64, 0.0, 0.0, 3.0];
        let log_det_l = 0.5 * chol_log_det(&l, 2);
        assert!(
            (log_det_l - 6.0_f64.ln()).abs() < 1e-12,
            "expected ln(6) = {}, got {log_det_l}",
            6.0_f64.ln()
        );
        let q_z = 1.0_f64;
        let q_x = (q_z.ln() - log_det_l).exp();
        assert!(
            (q_x - 1.0 / 6.0).abs() < 1e-12,
            "expected q_Z / 6 = {}, got {q_x}",
            1.0 / 6.0
        );
    }

    #[test]
    fn rqmc_shifted_halton_gamma_zv_no_persistent_bias() {
        // S3 regression: Gamma(3, 1) with Student-t_2 importance weights using two
        // independent Cranley-Patterson shifts (never parity-splitting a single shift).
        let halton = |mut i: usize, b: usize| -> f64 {
            let (mut f, mut v) = (1.0, 0.0);
            while i > 0 {
                f /= b as f64;
                v += f * (i % b) as f64;
                i /= b;
            }
            v
        };
        let gen_batch =
            |shift: [f64; 2], n: usize| -> (Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<f64>, f64) {
                let mut x = Vec::with_capacity(n);
                let mut g = Vec::with_capacity(n);
                let mut lw = Vec::with_capacity(n);
                for i in 0..n {
                    let u = (halton(i + 1, 2) + shift[0])
                        .fract()
                        .clamp(1e-12, 1.0 - 1e-12);
                    let ur = (halton(i + 1, 3) + shift[1])
                        .fract()
                        .clamp(1e-12, 1.0 - 1e-12);
                    let y = 3.0 + 2.0 * normal_quantile(u) / (-(-ur).ln_1p()).sqrt();
                    x.push(vec![y]);
                    if y > 0.0 {
                        g.push(vec![2.0 / y - 1.0]);
                        lw.push(2.0 * y.ln() - y + 1.5 * (1.0 + (y - 3.0).powi(2) / 8.0).ln());
                    } else {
                        g.push(vec![0.0]);
                        lw.push(f64::NEG_INFINITY);
                    }
                }
                let w = normalize_log_weights(&lw);
                let ess = kish_ess(&w);
                (x, g, w, ess)
            };

        let shift_pairs = [
            ([0.173, 0.371], [0.61, 0.23]),
            ([0.03, 0.77], [0.41, 0.89]),
            ([0.52, 0.19], [0.83, 0.64]),
        ];
        for (sa, sb) in shift_pairs {
            let (xa, ga, wa, essa) = gen_batch(sa, 2048);
            let (xb, gb, wb, essb) = gen_batch(sb, 2048);
            let res_b =
                fit_and_apply_zv_split(&xa, &ga, &wa, essa, &xb, &gb, &wb, essb, Some(0.0), 0.05)
                    .expect("ZV should activate on Gamma(3,1) independent RQMC batch");
            let res_a =
                fit_and_apply_zv_split(&xb, &gb, &wb, essb, &xa, &ga, &wa, essa, Some(0.0), 0.05)
                    .expect("ZV should activate on Gamma(3,1) independent RQMC batch");
            let est = f64::midpoint(res_a.mean[0], res_b.mean[0]);
            assert!(
                (est - 3.0).abs() < 0.02,
                "independent RQMC cross-fit ZV mean {est} drifted from 3.0 for shifts {sa:?}/{sb:?}"
            );
        }
    }

    #[test]
    fn select_beneficial_shear_splits_before_whitening() {
        // S5 regression: mutating Half B (odd indices) must not alter Half-A whitening/shear.
        let mut rng = sampling::stream(88, PhaseDomain::Pilot, 0, StreamTag::Proposal, 12);
        let mut cloud_1 = Vec::with_capacity(200);
        for _ in 0..200 {
            let z = sampling::std_normal_vec(&mut rng, 2);
            cloud_1.push(vec![z[0], z[0] * z[0] - 1.0 + 0.2 * z[1]]);
        }
        let mut cloud_2 = cloud_1.clone();
        // Corrupt only Half B (odd indices) with huge isotropic noise so Half-B gate rejects,
        // and verify Half-A's fitted whitening + shear are bit-identical.
        for i in (1..200).step_by(2) {
            cloud_2[i] = vec![100.0 * (i as f64), -100.0 * (i as f64)];
        }
        let half_a_1: Vec<Vec<f64>> = cloud_1.iter().step_by(2).cloned().collect();
        let half_a_2: Vec<Vec<f64>> = cloud_2.iter().step_by(2).cloned().collect();
        let refs_1: Vec<&[f64]> = half_a_1.iter().map(Vec::as_slice).collect();
        let refs_2: Vec<&[f64]> = half_a_2.iter().map(Vec::as_slice).collect();
        assert_eq!(sample_mean_cov(&refs_1, 2), sample_mean_cov(&refs_2, 2));
        assert!(select_beneficial_shear(&cloud_1, None, 200.0, 0.05).is_some());
        assert!(select_beneficial_shear(&cloud_2, None, 200.0, 0.05).is_none());
    }

    #[test]
    fn shear_overflow_returns_none_not_zero() {
        // S6 regression: overflowing polynomial evaluation must return None from try_inverse
        // and fall back to the full identity map in inverse, never substituting 0.0 for one coord.
        let cloud: Vec<Vec<f64>> = (0..200)
            .map(|i| {
                let v = (f64::from(i) - 99.5) / 30.0;
                vec![v, v * v, v * v * v]
            })
            .collect();
        let s = TriangularShear::fit(&cloud, 200.0);
        let z_overflow = vec![1e103, 0.25, 0.75];
        assert!(
            s.try_inverse(&z_overflow).is_none(),
            "try_inverse must return None on overflowing evaluation"
        );
        assert_eq!(
            s.inverse(&z_overflow),
            z_overflow,
            "inverse must fall back to full identity on overflow"
        );
    }

    #[test]
    fn polish_with_nontrivial_frozen_transform_preserves_theta_moments_and_zv() {
        use crate::target::{FnTarget, TransformedTarget};
        use numenomics_algo::transform::{
            AffineOperator, AffineWhitening, FrozenTransform, FunnelChild, FunnelTransform,
            LocalChart, QuadraticShear,
        };

        // 3D nonlinear target in theta-space:
        //   theta_0 ~ N(2.0, 1.0^2)
        //   theta_1 | theta_0 ~ N(-1.5 + 0.4*(theta_2 + 1.0), exp(0.6*(theta_0 - 2.0)))
        //   theta_2 ~ N(-1.0, 1.5^2)
        // Exact analytical moments in theta-space:
        //   E[theta]   = [2.0, -1.5, -1.0]
        //   Var(theta_0) = 1.0
        //   Var(theta_2) = 2.25
        //   Var(theta_1) = 0.16 * 2.25 + E[exp(0.6*(theta_0 - 2.0))]
        //                = 0.36 + exp(0.5 * 0.36) = 0.36 + exp(0.18)
        let theta_target = FnTarget::new(
            3,
            |th: &[f64]| {
                let d0 = th[0] - 2.0;
                let d2 = th[2] + 1.0;
                let log_var1 = 0.6 * d0;
                let var1 = log_var1.exp();
                let mu1 = -1.5 + 0.4 * d2;
                let r1 = th[1] - mu1;
                -0.5 * d0 * d0
                    - 0.5 * (d2 / 1.5).powi(2)
                    - 1.5_f64.ln()
                    - 0.5 * log_var1
                    - 0.5 * r1 * r1 / var1
            },
            |th: &[f64], g: &mut [f64]| {
                let d0 = th[0] - 2.0;
                let d2 = th[2] + 1.0;
                let log_var1 = 0.6 * d0;
                let var1 = log_var1.exp();
                let mu1 = -1.5 + 0.4 * d2;
                let r1 = th[1] - mu1;
                let inv_var1 = 1.0 / var1;
                g[0] = -d0 - 0.3 + 0.3 * r1 * r1 * inv_var1;
                g[1] = -r1 * inv_var1;
                g[2] = -d2 / 2.25 + 0.4 * r1 * inv_var1;
                -0.5 * d0 * d0
                    - 0.5 * (d2 / 1.5).powi(2)
                    - 1.5_f64.ln()
                    - 0.5 * log_var1
                    - 0.5 * r1 * r1 / var1
            },
        );

        // Non-trivial FrozenTransform T = T_nc o T_aff o T_qtm with funnel + affine + shear
        // (deliberately NOT exact whitening, so latent z-space moments are near 0 while
        // theta-space moments are [2.0, -1.5, -1.0]).
        let funnel = FunnelTransform::from_parts(
            3,
            vec![0, 2, 1],
            vec![FunnelChild {
                child_idx: 1,
                parent_idx: 0,
                alpha: 0.3,
                anchor_c: 2.0,
                log_a: 0.0,
                log_b: None,
                fit_r2: 1.0,
                loc_offset: -1.5,
                loc_parents: vec![(2, 0.4, -1.0)],
            }],
        );
        let affine = AffineWhitening {
            dim: 3,
            shift: vec![2.0, 0.0, -1.0],
            op: AffineOperator::Diagonal {
                scale: vec![1.0, 1.0, 1.5],
                log_det: 1.5_f64.ln(),
            },
        };
        let shear = QuadraticShear {
            dim: 3,
            free_indices: vec![0, 2],
            basis: vec![vec![1.0, 0.0], vec![0.0, 1.0]],
            coeffs: vec![(1, 0, 0, 0.15)],
            rho_before: 0.4,
            rho_after: 0.1,
        };
        let tf = FrozenTransform {
            dim: 3,
            funnel,
            affine,
            shear,
            charts: vec![LocalChart {
                center: vec![0.0; 3],
                scale: AffineWhitening::identity(3),
                weight: 1.0,
                mode_lp: 0.0,
            }],
            pathfinder_starts: Vec::new(),
            mode_converged: true,
            phase1_evals: 0,
            phase1_nonfinite: 0,
        };
        assert_eq!(tf.validate(), Ok(()));

        let t_tgt = TransformedTarget::new(&theta_target, tf.clone());
        // Generate true latent z-draws by pushing exact theta-draws through T^{-1}.
        let mut rng = sampling::stream(31415, PhaseDomain::Pilot, 0, StreamTag::Proposal, 77);
        let mut z_cloud = Vec::with_capacity(400);
        for _ in 0..400 {
            let e = sampling::std_normal_vec(&mut rng, 3);
            let th0 = 2.0 + e[0];
            let th2 = -1.0 + 1.5 * e[2];
            let th1 = -1.5 + 0.4 * (th2 + 1.0) + (0.3 * (th0 - 2.0)).exp() * e[1];
            z_cloud.push(tf.inverse(&[th0, th1, th2]));
        }

        let contract = UserContract {
            epsilon: 0.05,
            alpha: 0.05,
            budget_evals: 50_000,
            seed: 31415,
            ..UserContract::default()
        };
        let pol = try_polish_readout_with_transform(
            &t_tgt,
            Some(&t_tgt),
            &z_cloud,
            300.0,
            None,
            &contract,
            24_000,
            moments_agree,
        )
        .expect("polish on TransformedTarget should succeed");

        let true_mean = [2.0, -1.5, -1.0];
        let true_var = [1.0, 0.36 + 0.18_f64.exp(), 2.25];
        for j in 0..3 {
            assert!(
                (pol.mean[j] - true_mean[j]).abs() < 0.05,
                "theta polished mean[{j}] = {} vs true {}",
                pol.mean[j],
                true_mean[j]
            );
            assert!(
                (pol.var[j] - true_var[j]).abs() < 0.10,
                "theta polished var[{j}] = {} vs true {}",
                pol.var[j],
                true_var[j]
            );
        }
        // Verify returned pol.draws are also in theta-space (mean ~ [2.0, -1.5, -1.0], not ~0).
        let (draw_mean, _) = crate::tce::moments(&pol.draws);
        for j in 0..3 {
            assert!(
                (draw_mean[j] - true_mean[j]).abs() < 0.08,
                "theta resampled draw mean[{j}] = {} vs true {}",
                draw_mean[j],
                true_mean[j]
            );
        }

        // Also verify ZV-Stein activates soundly in theta-space on a smooth light-tailed
        // target under a non-trivial affine + shear FrozenTransform:
        //   theta ~ N([3.5, -2.0, 1.25], diag(1.0, 4.0, 0.25))
        let gauss_theta = FnTarget::new(
            3,
            |th: &[f64]| {
                let d0 = th[0] - 3.5;
                let d1 = (th[1] + 2.0) / 2.0;
                let d2 = (th[2] - 1.25) / 0.5;
                -0.5 * (d0 * d0 + d1 * d1 + d2 * d2) - (2.0_f64 * 0.5).ln()
            },
            |th: &[f64], g: &mut [f64]| {
                let d0 = th[0] - 3.5;
                let d1 = th[1] + 2.0;
                let d2 = th[2] - 1.25;
                g[0] = -d0;
                g[1] = -d1 / 4.0;
                g[2] = -d2 / 0.25;
                -0.5 * (d0 * d0 + (d1 / 2.0).powi(2) + (d2 / 0.5).powi(2))
            },
        );
        let tf_zv = FrozenTransform {
            dim: 3,
            funnel: FunnelTransform::identity(3),
            affine: AffineWhitening {
                dim: 3,
                shift: vec![3.5, -2.0, 1.25],
                op: AffineOperator::Diagonal {
                    scale: vec![1.0, 2.0, 0.5],
                    log_det: 0.0,
                },
            },
            shear: QuadraticShear {
                dim: 3,
                free_indices: vec![0, 1, 2],
                basis: vec![
                    vec![1.0, 0.0, 0.0],
                    vec![0.0, 1.0, 0.0],
                    vec![0.0, 0.0, 1.0],
                ],
                coeffs: vec![(1, 0, 0, 0.25), (2, 0, 1, -0.2)],
                rho_before: 0.5,
                rho_after: 0.1,
            },
            charts: vec![LocalChart {
                center: vec![0.0; 3],
                scale: AffineWhitening::identity(3),
                weight: 1.0,
                mode_lp: 0.0,
            }],
            pathfinder_starts: Vec::new(),
            mode_converged: true,
            phase1_evals: 0,
            phase1_nonfinite: 0,
        };
        assert_eq!(tf_zv.validate(), Ok(()));
        let t_zv = TransformedTarget::new(&gauss_theta, tf_zv.clone());
        let mut z_zv_cloud = Vec::with_capacity(400);
        for _ in 0..400 {
            let e = sampling::std_normal_vec(&mut rng, 3);
            let th = [3.5 + e[0], -2.0 + 2.0 * e[1], 1.25 + 0.5 * e[2]];
            z_zv_cloud.push(tf_zv.inverse(&th));
        }
        let pol_zv = try_polish_readout_with_transform(
            &t_zv,
            Some(&t_zv),
            &z_zv_cloud,
            250.0,
            None,
            &contract,
            24_000,
            moments_agree,
        )
        .expect("polish with ZV-Stein on TransformedTarget should succeed");
        assert!(
            pol_zv.zv_stein.is_some(),
            "ZV-Stein should activate soundly in theta-space"
        );
        let zv_true_mean = [3.5, -2.0, 1.25];
        let zv_true_var = [1.0, 4.0, 0.25];
        for j in 0..3 {
            assert!(
                (pol_zv.mean[j] - zv_true_mean[j]).abs() < 1e-3,
                "ZV-polished theta mean[{j}] = {} vs true {}",
                pol_zv.mean[j],
                zv_true_mean[j]
            );
            assert!(
                (pol_zv.var[j] - zv_true_var[j]).abs() < 0.05,
                "ZV-polished theta var[{j}] = {} vs true {}",
                pol_zv.var[j],
                zv_true_var[j]
            );
        }
    }
}
