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
    let lam = lambda.clamp(f64::MIN_POSITIVE, 1.0 - f64::EPSILON);
    let mut comps: Vec<Box<dyn Proposal>> = Vec::with_capacity(k + 1);
    let mut weights = Vec::with_capacity(k + 1);
    for (b, wk) in basins.iter().zip(&w) {
        comps.push(Box::new(b.q.clone()));
        weights.push((1.0 - lam) * wk);
    }
    comps.push(Box::new(StudentTProposal::new(hull, 3.0)));
    weights.push(lam);
    Ok(MultipathReference {
        mixture: MixtureProposal::new(comps, &weights)?,
        basins,
    })
}
