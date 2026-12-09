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
    // Common random numbers for ELBO estimates: M = d + 1 draws (spans the Gaussian).
    let m_draws = d + 1;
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
    let elbo_of = |ev: &mut Eval<'_>, q: &GaussianProposal| -> f64 {
        let mut acc = 0.0;
        for z in &zs {
            let lz = linalg::mul_lower(&q.chol, d, z);
            let y: Vec<f64> = q.mean.iter().zip(&lz).map(|(a, b)| a + b).collect();
            let lp = ev.value(&y);
            if !lp.is_finite() {
                return f64::NEG_INFINITY;
            }
            acc += lp - q.log_prob(&y);
        }
        acc / zs.len() as f64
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
        // y = grad f(new) - grad f(old) with f = -ln p.
        let y: Vec<f64> = g.iter().zip(&gn).map(|(a, b)| a - b).collect();
        let sy: f64 = s.iter().zip(&y).map(|(a, b)| a * b).sum();
        if iterations == 1 && sy > 0.0 {
            let yy: f64 = y.iter().map(|v| v * v).sum();
            for i in 0..d {
                for j in 0..d {
                    h[i * d + j] = if i == j { sy / yy } else { 0.0 };
                }
            }
        }
        if sy > f64::EPSILON * s.iter().map(|v| v * v).sum::<f64>().sqrt() {
            let rho = 1.0 / sy;
            let hy = linalg::matvec(&h, d, d, &y);
            let yhy: f64 = y.iter().zip(&hy).map(|(a, b)| a * b).sum();
            for i in 0..d {
                for j in 0..d {
                    h[i * d + j] += -rho * (s[i] * hy[j] + hy[i] * s[j])
                        + (rho * rho * yhy + rho) * s[i] * s[j];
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
        // Gaussian approximation at this iterate.
        let hg = linalg::matvec(&h, d, d, &g);
        let mean: Vec<f64> = x.iter().zip(&hg).map(|(a, b)| a + b).collect();
        let Ok(q) = GaussianProposal::from_cov(mean, &h) else {
            continue;
        };
        if ev.n + zs.len() > cfg.max_evals {
            break;
        }
        let elbo = elbo_of(&mut ev, &q);
        let gain = elbo - prev_best;
        if best.as_ref().is_none_or(|(e, _)| elbo > *e) {
            best = Some((elbo, q));
        }
        if laws::pathfinder_should_stop(gain, d) && iterations > 1 {
            break;
        }
        prev_best = prev_best.max(elbo);
    }
    let (elbo, q) = if let Some(b) = best {
        b
    } else {
        // Fall back to the local Gaussian at the last iterate.
        let hg = linalg::matvec(&h, d, d, &g);
        let mean: Vec<f64> = x.iter().zip(&hg).map(|(a, b)| a + b).collect();
        let q = GaussianProposal::from_cov(mean, &h)
            .unwrap_or_else(|_| GaussianProposal::isotropic(x.clone(), 1.0));
        let e = if ev.n + zs.len() <= cfg.max_evals {
            elbo_of(&mut ev, &q)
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
    let mut basins: Vec<PathfinderResult> = Vec::new();
    for pf in ok {
        let same = basins.iter().any(|b| {
            let mut diff: Vec<f64> =
                pf.q.mean
                    .iter()
                    .zip(&b.q.mean)
                    .map(|(x, m)| x - m)
                    .collect();
            linalg::solve_lower(&b.q.chol, d, &mut diff);
            diff.iter().map(|v| v * v).sum::<f64>() <= radius
        });
        if !same {
            basins.push(pf);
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
    for (b, wk) in basins.into_iter().zip(&w) {
        comps.push(Box::new(b.q));
        weights.push((1.0 - lam) * wk);
    }
    comps.push(Box::new(StudentTProposal::new(hull, 3.0)));
    weights.push(lam);
    MixtureProposal::new(comps, &weights)
}
