//! Pathfinder (Zhang, Carpenter, Gelman & Vehtari 2022) with dense BFGS curvature and the
//! zero-magic-number stopping law `ELBO gain < sqrt(d / 2)` nats
//! ([`crate::laws::pathfinder_should_stop`]).
//!
//! Along the quasi-Newton optimization path each iterate `x_k` with inverse-Hessian
//! estimate `H_k` defines the Gaussian `q_k = N(x_k + H_k grad ln p(x_k), H_k)`; its ELBO is
//! estimated with common random numbers and the best `q_k` is returned.
//!
//! [`multipath_reference`] runs several paths from overdispersed starts, merges paths that
//! landed in the same basin and returns the normalized mixture reference used by the TCE:
//! a single path covers one mode, and tempering cannot move mass between separated modes.

use numenomics_core::rng::PhaseDomain;

use crate::error::VNextError;
use crate::laws;
use crate::linalg;
use crate::sampling::{self, StreamTag};
use crate::target::Target;
use crate::tce::proposal::{GaussianProposal, MixtureProposal, Proposal, StudentTProposal};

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

/// Run Pathfinder from `init`.
///
/// # Errors
/// Returns [`VNextError::NoFinitePoint`] if no finite starting point is found and
/// [`VNextError::Numerical`] if no valid Gaussian approximation could be formed.
pub fn pathfinder(
    target: &dyn Target,
    init: Option<&[f64]>,
    cfg: &PathfinderConfig,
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
    // Common random numbers for ELBO estimates: at least `d + 1` draws so the CRN sample
    // spans all `d` directions of the local Gaussian covariance (fewer than `d` draws are
    // blind to a `(d - K)`-dimensional subspace of `H_k` and cause premature BFGS stops on
    // rotated ill-conditioned targets).
    let m_draws = (d + 1).max(cfg.elbo_draws());
    let mut crn = sampling::stream(cfg.seed, PhaseDomain::Pilot, 0, StreamTag::Fit, 1);
    let zs: Vec<Vec<f64>> = (0..m_draws)
        .map(|_| sampling::std_normal_vec(&mut crn, d))
        .collect();
    let mut h = vec![0.0; d * d];
    let gnorm = g
        .iter()
        .map(|v| v * v)
        .sum::<f64>()
        .sqrt()
        .max(f64::MIN_POSITIVE);
    for i in 0..d {
        h[i * d + i] = 1.0 / gnorm.max(1.0);
    }
    let mut best: Option<(f64, GaussianProposal)> = None;
    let mut prev_best = f64::NEG_INFINITY;
    let mut iterations = 0;
    let mut n_pairs = 0usize;
    let mut small_streak = 0usize;
    let mut evaluated_last = false;
    let stride = elbo_stride(d);
    let min_pairs = d.clamp(1, MIN_CURVATURE_PAIRS);
    let mut y = vec![0.0; d];
    let mut lz = vec![0.0; d];
    let elbo_of = |ev: &mut Eval<'_>, q: &GaussianProposal, y: &mut [f64], lz: &mut [f64]| {
        let mut acc = 0.0;
        for z in &zs {
            linalg::mul_lower_into(&q.chol, d, z, lz);
            for ((yi, m), l) in y.iter_mut().zip(&q.mean).zip(lz.iter()) {
                *yi = m + l;
            }
            let lp = ev.value(y);
            if !lp.is_finite() {
                return f64::NEG_INFINITY;
            }
            acc += lp - q.log_prob(y);
        }
        acc / zs.len() as f64
    };
    let local_q = |x: &[f64], h: &[f64], g: &[f64]| {
        let hg = linalg::matvec(h, d, d, g);
        let mean: Vec<f64> = x.iter().zip(&hg).map(|(a, b)| a + b).collect();
        GaussianProposal::from_cov(mean, h)
    };
    loop {
        iterations += 1;
        if ev.n >= cfg.max_evals {
            break;
        }
        // Search direction (ascent on ln p).
        let dir = linalg::matvec(&h, d, d, &g);
        let slope: f64 = dir.iter().zip(&g).map(|(a, b)| a * b).sum();
        if !(slope > 0.0) {
            break;
        }
        let mut t = 1.0;
        let mut accepted = None;
        for _ in 0..60 {
            if ev.n >= cfg.max_evals {
                break;
            }
            let xn: Vec<f64> = x.iter().zip(&dir).map(|(a, b)| a + t * b).collect();
            let (lpn, gn) = ev.grad(&xn);
            // Armijo sufficient-increase condition.
            if lpn.is_finite() && lpn >= lp + 1e-4 * t * slope {
                accepted = Some((xn, lpn, gn));
                break;
            }
            t *= 0.5;
        }
        let Some((xn, lpn, gn)) = accepted else {
            break;
        };
        let s: Vec<f64> = xn.iter().zip(&x).map(|(a, b)| a - b).collect();
        let s_norm2: f64 = s.iter().map(|v| v * v).sum();
        // y = grad f(new) - grad f(old) with f = -ln p.
        let yv: Vec<f64> = g.iter().zip(&gn).map(|(a, b)| a - b).collect();
        let sy: f64 = s.iter().zip(&yv).map(|(a, b)| a * b).sum();
        if iterations == 1 && sy > 0.0 {
            let yy: f64 = yv.iter().map(|v| v * v).sum();
            for i in 0..d {
                for j in 0..d {
                    h[i * d + j] = if i == j { sy / yy } else { 0.0 };
                }
            }
        }
        if sy > f64::EPSILON * s_norm2.sqrt() {
            n_pairs += 1;
            let rho = 1.0 / sy;
            let hy = linalg::matvec(&h, d, d, &yv);
            let yhy: f64 = yv.iter().zip(&hy).map(|(a, b)| a * b).sum();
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
        }
        x = xn;
        lp = lpn;
        g = gn;
        evaluated_last = false;
        // ELBO only after a real move, on the stride schedule (the dense Gaussian and its
        // Cholesky are formed only here).
        if !(s_norm2 > 0.0) || (iterations - 1) % stride != 0 {
            continue;
        }
        let Ok(q) = local_q(&x, &h, &g) else {
            continue;
        };
        if ev.n + zs.len() > cfg.max_evals {
            break;
        }
        let elbo = elbo_of(&mut ev, &q, &mut y, &mut lz);
        evaluated_last = true;
        let gain = elbo - prev_best;
        if best.as_ref().is_none_or(|(e, _)| elbo > *e) {
            best = Some((elbo, q));
        }
        let small = laws::pathfinder_should_stop(gain, d);
        small_streak = if small { small_streak + 1 } else { 0 };
        // The stopping law fires only once the curvature history spans min(d, 8)
        // directions, or after two consecutive small gains (no premature step-2 stop).
        if small && iterations > 1 && (n_pairs >= min_pairs || small_streak >= 2) {
            break;
        }
        prev_best = prev_best.max(elbo);
    }
    // The final iterate competes too when the stride skipped it.
    if !evaluated_last
        && ev.n + zs.len() <= cfg.max_evals
        && let Ok(q) = local_q(&x, &h, &g)
    {
        let elbo = elbo_of(&mut ev, &q, &mut y, &mut lz);
        if best.as_ref().is_none_or(|(e, _)| elbo > *e) {
            best = Some((elbo, q));
        }
    }
    let (elbo, q) = if let Some(b) = best {
        b
    } else {
        // Fall back to the local Gaussian at the last iterate.
        let q = local_q(&x, &h, &g).unwrap_or_else(|_| GaussianProposal::isotropic(x.clone(), 1.0));
        let e = if ev.n + zs.len() <= cfg.max_evals {
            elbo_of(&mut ev, &q, &mut y, &mut lz)
        } else {
            f64::NEG_INFINITY
        };
        (e, q)
    };
    Ok(PathfinderResult {
        q,
        elbo,
        mode: x,
        iterations,
        n_evals: ev.n,
    })
}

/// Multi-path Pathfinder reference (Zhang et al. 2022, Sec. 3) for tempering.
///
/// Runs `paths` Pathfinder paths: path 0 from `init` (or the origin), the rest from
/// overdispersed `N(0, 2^2 I)` starts, each with `cfg.max_evals / paths` evaluations.
/// Paths whose means fall inside an accepted path's `chi^2_d` ellipsoid (Mahalanobis
/// `d + 3 sqrt(2 d)`) are the same basin and are dropped (higher ELBO wins). Basin weights
/// blend the ELBO softmax (an estimate of the basin masses) half-and-half with the uniform
/// weight, so a noisy ELBO cannot starve a basin. The defensive `t_3` component (weight
/// `lambda`) sits on the moment-matched hull of the basins, which covers the space between
/// them. With one basin this is exactly [`MixtureProposal::defensive`].
///
/// # Errors
/// Fails only when every path fails (no finite starting point).
pub fn multipath_reference(
    target: &dyn Target,
    init: Option<&[f64]>,
    cfg: &PathfinderConfig,
    paths: usize,
    lambda: f64,
) -> Result<MixtureProposal, VNextError> {
    multipath_basins(target, init, cfg, paths, lambda).map(|r| r.mixture)
}

/// [`multipath_reference`] together with the distinct basins it located.
#[derive(Debug)]
pub struct MultipathReference {
    /// The normalized defensive basin mixture.
    pub mixture: MixtureProposal,
    /// One Pathfinder result per distinct basin, best ELBO first.
    pub basins: Vec<PathfinderResult>,
}

/// Multi-path Pathfinder returning the mixture **and** its basins (see
/// [`multipath_reference`]); the TCE uses the basin count to gate its unimodal fast path
/// and the basin Gaussians as pre-trained stationary metrics.
///
/// # Errors
/// Fails only when every path fails (no finite starting point).
pub fn multipath_basins(
    target: &dyn Target,
    init: Option<&[f64]>,
    cfg: &PathfinderConfig,
    paths: usize,
    lambda: f64,
) -> Result<MultipathReference, VNextError> {
    let d = target.dim();
    let paths = paths.max(1);
    let runs = crate::par::par_map(paths, |k| {
        let start = if k == 0 {
            init.map(<[f64]>::to_vec)
        } else {
            let mut r = sampling::stream(cfg.seed, PhaseDomain::Pilot, k as u64, StreamTag::Fit, 2);
            Some(
                sampling::std_normal_vec(&mut r, d)
                    .into_iter()
                    .map(|z| 2.0 * z)
                    .collect(),
            )
        };
        let sub = PathfinderConfig {
            max_evals: (cfg.max_evals / paths).max(1),
            seed: cfg.seed.wrapping_add(k as u64),
            alpha: cfg.alpha,
        };
        pathfinder(target, start.as_deref(), &sub)
    });
    let mut ok: Vec<PathfinderResult> = Vec::new();
    let mut first_err = None;
    for r in runs {
        match r {
            Ok(pf) => ok.push(pf),
            Err(e) => first_err = first_err.or(Some(e)),
        }
    }
    if ok.is_empty() {
        return Err(
            first_err.unwrap_or_else(|| VNextError::NoFinitePoint("multipath: no path".into()))
        );
    }
    ok.sort_by(|a, b| b.elbo.total_cmp(&a.elbo));
    let radius = d as f64 + 3.0 * (2.0 * d as f64).sqrt();
    // Log-concavity / Morse valley gate: on any log-concave unimodal ridge (such as an
    // ill-conditioned Gaussian), every interior chord point satisfies
    // `ln p((1-t)a + t b) >= min(ln p(a), ln p(b))`. A dip deeper than `0.5` nats (one
    // quadratic sigma-inflection unit) certifies a genuine energy barrier between distinct
    // modes (including moderate 4-sigma mixtures while still merging all unimodal ridges).
    let barrier_nats = 0.5_f64;
    let mut basins: Vec<PathfinderResult> = Vec::new();
    let mut basin_lps: Vec<f64> = Vec::new();
    let mut mid = vec![0.0_f64; d];
    for pf in ok {
        let lp_pf = target.log_density(&pf.q.mean);
        let same = basins.iter().zip(&basin_lps).any(|(b, &lp_b)| {
            let mut diff: Vec<f64> =
                pf.q.mean
                    .iter()
                    .zip(&b.q.mean)
                    .map(|(x, m)| x - m)
                    .collect();
            linalg::solve_lower(&b.q.chol, d, &mut diff);
            if diff.iter().map(|v| v * v).sum::<f64>() <= radius {
                return true;
            }
            if !(lp_pf.is_finite() && lp_b.is_finite()) {
                return false;
            }
            let floor = lp_pf.min(lp_b) - barrier_nats;
            // Check 3 interior chord points: any dip below `floor` proves a genuine barrier.
            let has_barrier = [0.25_f64, 0.5, 0.75].iter().any(|&t| {
                for j in 0..d {
                    mid[j] = (1.0 - t) * b.q.mean[j] + t * pf.q.mean[j];
                }
                let lp_m = target.log_density(&mid);
                !lp_m.is_finite() || lp_m < floor
            });
            !has_barrier
        });
        if !same {
            basins.push(pf);
            basin_lps.push(lp_pf);
        }
    }
    let k = basins.len();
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
    Ok(MultipathReference {
        mixture: MixtureProposal::defensive_mixture(
            comps,
            &w,
            Box::new(StudentTProposal::new(hull, 3.0)),
            lambda,
        )?,
        basins,
    })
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
    shift + crate::num::logsumexp(&terms) - (log_weights.len().max(1) as f64).ln()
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

#[cfg(test)]
mod tests {
    use numenomics_core::rng::PhaseDomain;

    use super::{second_moment_log_objective, second_moment_reweight};
    use crate::num::{HALF_LN_2PI, logsumexp};
    use crate::sampling::{self, StreamTag};
    use crate::tce::proposal::{GaussianProposal, MixtureProposal, Proposal, StudentTProposal};

    /// `ln sum_k mu_k N(x; m_k, s_k^2)` in 1-D.
    fn log_mix(x: f64, comps: &[(f64, f64, f64)]) -> f64 {
        let t: Vec<f64> = comps
            .iter()
            .map(|&(mu, m, s)| mu.ln() - 0.5 * ((x - m) / s).powi(2) - s.ln() - HALF_LN_2PI)
            .collect();
        logsumexp(&t)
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
        logsumexp(&lw.iter().map(|l| 2.0 * l).collect::<Vec<_>>())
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
        let plain = logsumexp(&lw.iter().map(|l| 2.0 * l).collect::<Vec<_>>()) - 2000f64.ln();
        assert!((f0 - plain).abs() < 1e-12);
        // A single basin (plus tail) has nothing to reweight.
        let one =
            MixtureProposal::defensive(GaussianProposal::isotropic(vec![0.0], 1.0), 0.05).unwrap();
        assert!(second_moment_reweight(&one, &xs, &lw).is_none());
    }
}
