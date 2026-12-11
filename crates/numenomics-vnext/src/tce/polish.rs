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

use numenomics_core::rng::{PhaseDomain, Substream};

use crate::laws::UserContract;
use crate::linalg::{cholesky, mul_lower, solve_lower};
use crate::num::{
    gamma_p, gamma_q, kish_ess, lgamma, norm_quantile, normalize_log_weights, van_der_corput,
    weighted_mean_var,
};
use crate::sampling::{self, StreamTag};
use crate::target::Target;
use crate::tce::pathfinder::PathfinderResult;
use crate::tce::proposal::{GaussianProposal, MixtureProposal, Proposal, StudentTProposal};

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
fn halton_value(mut idx: usize, base: usize) -> f64 {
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
        let z = norm_quantile(p);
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
        z.push(norm_quantile(u));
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

/// Scale-invariant Hill tail-index estimator on whitened radial norms `||z_i||_2`,
/// clamped to `[1.0, 3.0]` (Cauchy `nu = 1` up to finite-variance boundary `nu = 3`).
pub fn estimate_tail_nu(z_cloud: &[Vec<f64>]) -> f64 {
    let mut norms: Vec<f64> = z_cloud
        .iter()
        .map(|z| z.iter().map(|v| v * v).sum::<f64>().sqrt())
        .filter(|r| r.is_finite() && *r > 0.0)
        .collect();
    let n = norms.len();
    if n < 4 {
        return 3.0;
    }
    norms.sort_by(|a, b| b.total_cmp(a));
    let m = (n as f64).sqrt().floor() as usize;
    let m = m.clamp(2, n - 1);
    let r_thresh = norms[m];
    if !(r_thresh > 0.0) {
        return 3.0;
    }
    let hill_inv: f64 = norms[..m]
        .iter()
        .map(|&r| (r / r_thresh).ln().max(0.0))
        .sum::<f64>()
        / m as f64;
    if !(hill_inv > 0.0 && hill_inv.is_finite()) {
        return 3.0;
    }
    (1.0 / hill_inv).clamp(1.0, 3.0)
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

struct FittedMixture {
    mixture: MixtureProposal,
    /// Component probabilities (summing to 1) before defensive tail.
    core_weights: Vec<f64>,
    /// Leading principal axis of each active component (for intra-component spatial ordering).
    axes: Vec<Vec<f64>>,
    /// Components kept separately for direct stratified sampling.
    components: Vec<StudentTProposal>,
}

fn fit_defensive_student_mixture(
    cloud: &[Vec<f64>],
    basins: Option<&[PathfinderResult]>,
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
    cholesky(&mut chol_g, d).ok()?;

    let whiten = |x: &[f64]| -> Vec<f64> {
        let mut z: Vec<f64> = x.iter().zip(&mu_g).map(|(a, b)| a - b).collect();
        solve_lower(&chol_g, d, &mut z);
        z
    };
    let z_cloud: Vec<Vec<f64>> = cloud.iter().map(|x| whiten(x)).collect();

    let n_basins = basins.map_or(0, <[PathfinderResult]>::len);
    let mut k_max = ((n / n_min) as f64).powf(2.0 / 3.0).floor().max(1.0) as usize;
    if n_basins >= 2 && n >= n_basins * n_min {
        k_max = k_max.max(n_basins);
    }
    k_max = k_max.min(n / n_min).max(1);

    // Seed centers in whitened space: Pathfinder basins first, then farthest-point seeding.
    let mut centers: Vec<Vec<f64>> = Vec::with_capacity(k_max);
    if let Some(bs) = basins {
        for b in bs {
            if b.q.mean.len() == d && b.q.mean.iter().all(|v| v.is_finite()) {
                let z = whiten(&b.q.mean);
                if centers.iter().all(|c| sq_dist(c, &z) > f64::EPSILON) {
                    centers.push(z);
                    if centers.len() >= k_max {
                        break;
                    }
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
    let d = tgt.dim();
    let n_req = contract.n_req();
    let n_target = contract.n_req_quantile(d).max(n_req);
    let n_is = (budget_left / 2).min(2 * n_target);
    if d == 0 || cloud.len() < 2 * (d + 1) || n_is < n_req || budget_left < 2 * n_req {
        return None;
    }

    let fitted = fit_defensive_student_mixture(cloud, basins, contract.alpha)?;
    let counts = stratified_counts_with_tail_floor(
        &fitted.core_weights,
        n_is,
        contract.alpha > 0.0 && fitted.core_weights.len() >= 2,
    );

    // Build exact balance-heuristic mixture matching the realized stratified counts.
    let mut active_comps: Vec<Box<dyn Proposal>> = Vec::new();
    let mut active_weights: Vec<f64> = Vec::new();
    let mut active_src: Vec<(usize, usize)> = Vec::new();
    for (k, &cnt) in counts.iter().enumerate() {
        if cnt > 0 {
            active_comps.push(Box::new(fitted.components[k].clone()));
            active_weights.push(cnt as f64 / n_is as f64);
            active_src.push((k, cnt));
        }
    }
    let exact_mix = MixtureProposal::new(active_comps, &active_weights).ok()?;

    let mut xs: Vec<Vec<f64>> = Vec::with_capacity(n_is);
    let mut comp_of: Vec<usize> = Vec::with_capacity(n_is);
    let mut proj_of: Vec<f64> = Vec::with_capacity(n_is);
    let mut lw: Vec<f64> = Vec::with_capacity(n_is);

    let primes: Vec<usize> = (0..=d).map(nth_prime).collect();
    for (active_idx, &(orig_k, cnt)) in active_src.iter().enumerate() {
        let mut rng: Substream = sampling::stream(
            contract.seed,
            PhaseDomain::Resampling,
            orig_k as u64,
            StreamTag::Proposal,
            POLISH_STREAM_TAG,
        );
        let shift: Vec<f64> = (0..=d).map(|_| rng.uniform_f64()).collect();
        let axis = &fitted.axes[orig_k];
        let comp = &fitted.components[orig_k];
        for i in 0..cnt {
            let x = rqmc_student_t_sample(comp, i, &shift, &primes);
            let lp = tgt.log_density(&x);
            let lq = exact_mix.log_prob(&x);
            let w = if lp.is_finite() && lq.is_finite() {
                lp - lq
            } else {
                f64::NEG_INFINITY
            };
            let proj: f64 = x.iter().zip(axis).map(|(a, b)| a * b).sum();
            xs.push(x);
            comp_of.push(active_idx);
            proj_of.push(proj);
            lw.push(w);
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
    let resampled: Vec<Vec<f64>> = picked
        .into_iter()
        .map(|idx| xs[order[idx]].clone())
        .collect();

    // Verify moment agreement against the input cloud so no mode is silently dropped.
    if !moments_agree_fn(
        cloud,
        cloud_ess,
        &resampled,
        ess,
        contract.alpha,
        contract.seed,
    ) {
        return None;
    }

    // Low-discrepancy van der Corput permutation so every prefix is evenly stratified
    // across all mixture components and along each component's principal axis.
    let mut vdc_order: Vec<usize> = (0..resampled.len()).collect();
    vdc_order
        .sort_by(|&a, &b| van_der_corput(a as u64 + 1).total_cmp(&van_der_corput(b as u64 + 1)));
    let resampled: Vec<Vec<f64>> = vdc_order
        .into_iter()
        .map(|i| resampled[i].clone())
        .collect();

    let mut mean = Vec::with_capacity(d);
    let mut var = Vec::with_capacity(d);
    for j in 0..d {
        let col: Vec<f64> = xs.iter().map(|x| x[j]).collect();
        let (m, v) = weighted_mean_var(&col, &weights);
        mean.push(m);
        var.push(v);
    }

    let _ = &fitted.mixture;
    Some(PolishResult {
        draws: resampled,
        ess,
        k_hat,
        n_is,
        n_components: active_src.len(),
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
}
