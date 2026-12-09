//! Feynman-PoE-Bridge (N5): unbiased evidence through a product of Student-t experts.
//!
//! Each expert is `A_k(theta)^{-nu_k}` with `A_k = 1 + Q_k / n_k`,
//! `Q_k = (theta - mu_k)^T P_k (theta - mu_k)`, `nu_k = (n_k + d) / 2`. Feynman's
//! parametrization
//! `prod_k A_k^{-nu_k} = Gamma(S) / prod Gamma(nu_k) int_simplex prod alpha_k^{nu_k-1} (sum alpha_k A_k)^{-S} d alpha`
//! (`S = sum nu_k`) turns the product into a mixture over the simplex whose `theta | alpha`
//! slice is a single multivariate `t` with `2S - d` degrees of freedom, because
//! `sum alpha_k A_k` is quadratic in `theta`.
//!
//! * **Rung 0** (proposal): `alpha ~ Dir(nu)`, `theta | alpha ~ t_{2S-d}` — exact sampling.
//! * **Rung 1** (target): `pi(theta) p(alpha | theta)` with the closed-form scaled
//!   Dirichlet `p(alpha|theta) = Gamma(S)/prod Gamma(nu_k) prod A_k^{nu_k} alpha_k^{nu_k-1} / (sum alpha_k A_k)^S`.
//!
//! The bridge weight `pi(theta) p(alpha|theta) / (Dir(alpha) t(theta|alpha))` has
//! expectation exactly `Z` (the `theta`-marginal of rung 1 is `pi`), so the estimator is
//! unbiased for any fitted experts; when the experts are exact (e.g. one expert for a
//! multivariate-t target) the weight is constant.
//!
//! Experts are fitted by IRLS **score matching**: for fixed `A_k(theta_s)` the model score
//! `-sum_k (2 nu_k / n_k A_k) (P_k theta - P_k mu_k)` is linear in `(P_k, P_k mu_k)`; each
//! IRLS step is a linear least-squares solve followed by projection of `P_k` onto the PSD
//! cone, and `n_k` is chosen by a one-dimensional search.

use numenomics_core::rng::{PhaseDomain, Substream};

use crate::error::VNextError;
use crate::linalg;
use crate::num::{kish_ess, lgamma, logsumexp, normalize_log_weights, variance};
use crate::par::par_map;
use crate::sampling::{self, StreamTag};
use crate::target::Target;
use crate::tce::proposal::{GaussianProposal, Proposal, StudentTProposal};
use crate::tce::smc::IsRun;

/// One Student-t expert.
#[derive(Clone, Debug, PartialEq)]
pub struct TExpert {
    /// Location `mu_k`.
    pub mu: Vec<f64>,
    /// Precision-like PSD matrix `P_k` (row-major `d x d`).
    pub p: Vec<f64>,
    /// Degrees of freedom `n_k`.
    pub n: f64,
}

impl TExpert {
    fn dim(&self) -> usize {
        self.mu.len()
    }
    fn nu(&self) -> f64 {
        f64::midpoint(self.n, self.dim() as f64)
    }
    fn q(&self, x: &[f64]) -> f64 {
        let d = self.dim();
        let dx: Vec<f64> = x.iter().zip(&self.mu).map(|(a, b)| a - b).collect();
        let pd = linalg::matvec(&self.p, d, d, &dx);
        dx.iter().zip(&pd).map(|(a, b)| a * b).sum()
    }
    fn a(&self, x: &[f64]) -> f64 {
        1.0 + self.q(x) / self.n
    }
}

/// Product of t experts.
#[derive(Clone, Debug, PartialEq)]
pub struct PoeModel {
    /// Experts.
    pub experts: Vec<TExpert>,
}

impl PoeModel {
    /// Dimension.
    pub fn dim(&self) -> usize {
        self.experts.first().map_or(0, TExpert::dim)
    }

    fn s(&self) -> f64 {
        self.experts.iter().map(TExpert::nu).sum()
    }

    /// `t(theta | alpha)` of rung 0.
    ///
    /// # Errors
    /// [`VNextError::Numerical`] if `sum alpha_k P_k` is singular or `2S <= d`.
    pub fn conditional(&self, alpha: &[f64]) -> Result<StudentTProposal, VNextError> {
        let d = self.dim();
        let mut pa = vec![0.0; d * d];
        let mut ba = vec![0.0; d];
        let mut c = 0.0;
        for (e, &al) in self.experts.iter().zip(alpha) {
            let w = al / e.n;
            let pm = linalg::matvec(&e.p, d, d, &e.mu);
            for i in 0..d * d {
                pa[i] += w * e.p[i];
            }
            for i in 0..d {
                ba[i] += w * pm[i];
            }
            c += w * e.mu.iter().zip(&pm).map(|(a, b)| a * b).sum::<f64>();
        }
        let mut l = pa.clone();
        linalg::cholesky(&mut l, d)?;
        let m = linalg::chol_solve(&l, d, &ba);
        let c_alpha = (c - m.iter().zip(&ba).map(|(a, b)| a * b).sum::<f64>()).max(0.0);
        let nu_t = 2.0 * self.s() - d as f64;
        if !(nu_t > 0.0) {
            return Err(VNextError::Numerical("PoE: 2S - d must be positive".into()));
        }
        // 1 + Q_alpha = (1 + c)(1 + delta^T P_alpha delta / (1 + c)); Sigma^{-1} = nu P / (1 + c).
        let inv = linalg::chol_inverse(&l, d);
        let scale = (1.0 + c_alpha) / nu_t;
        let cov: Vec<f64> = inv.iter().map(|v| v * scale).collect();
        Ok(StudentTProposal::new(
            GaussianProposal::from_cov(m, &cov)?,
            nu_t,
        ))
    }

    /// `ln p(alpha | theta) - ln Dir(alpha; nu)` (the Dirichlet normalizers cancel).
    fn log_alpha_ratio(&self, theta: &[f64], alpha: &[f64]) -> f64 {
        let s = self.s();
        let mut sum_a = 0.0;
        let mut lin = 0.0;
        for (e, &al) in self.experts.iter().zip(alpha) {
            let a = e.a(theta);
            lin += e.nu() * a.ln();
            sum_a += al * a;
        }
        lin - s * sum_a.ln()
    }

    /// Bridge log-weight of `(alpha, theta)` against the target value `log_pi`.
    pub fn log_weight(&self, log_pi: f64, theta: &[f64], alpha: &[f64]) -> f64 {
        match self.conditional(alpha) {
            Ok(t) => log_pi + self.log_alpha_ratio(theta, alpha) - t.log_prob(theta),
            Err(_) => f64::NEG_INFINITY,
        }
    }

    /// Draw `(alpha, theta)` from rung 0.
    pub fn sample(&self, rng: &mut Substream) -> Option<(Vec<f64>, Vec<f64>)> {
        let nus: Vec<f64> = self.experts.iter().map(TExpert::nu).collect();
        let alpha = if nus.len() == 1 {
            vec![1.0]
        } else {
            sampling::dirichlet(rng, &nus)
        };
        let t = self.conditional(&alpha).ok()?;
        Some((alpha, t.sample(rng)))
    }
}

/// Bridge importance sampling with `n` draws (unbiased `Z`).
pub fn poe_bridge_is(target: &dyn Target, model: &PoeModel, n: usize, seed: u64) -> IsRun {
    let rows: Vec<(Vec<f64>, f64)> = par_map(n, |i| {
        let mut rng = sampling::stream(
            seed,
            PhaseDomain::Production,
            i as u64,
            StreamTag::Proposal,
            1,
        );
        match model.sample(&mut rng) {
            Some((alpha, theta)) => {
                let lp = target.log_density(&theta);
                let lw = model.log_weight(lp, &theta, &alpha);
                (theta, if lw.is_nan() { f64::NEG_INFINITY } else { lw })
            }
            None => (vec![f64::NAN; model.dim()], f64::NEG_INFINITY),
        }
    });
    let (draws, log_weights): (Vec<_>, Vec<_>) = rows.into_iter().unzip();
    let log_z = logsumexp(&log_weights) - (n as f64).ln();
    let w: Vec<f64> = log_weights.iter().map(|l| (l - log_z).exp()).collect();
    IsRun {
        log_z_se: (variance(&w) / n as f64).sqrt(),
        ess: kish_ess(&normalize_log_weights(&log_weights)),
        draws,
        log_weights,
        log_z,
    }
}

fn vech_index(d: usize) -> Vec<(usize, usize)> {
    let mut v = Vec::with_capacity(d * (d + 1) / 2);
    for a in 0..d {
        for b in a..d {
            v.push((a, b));
        }
    }
    v
}

fn project_psd(p: &mut [f64], d: usize) {
    let (vals, vecs) = linalg::sym_eig(p, d);
    let top = vals.iter().copied().fold(0.0f64, f64::max);
    let floor = top * f64::EPSILON.sqrt();
    let r = linalg::eig_rebuild(&vals, &vecs, d, |l| l.max(floor));
    p.copy_from_slice(&r);
}

/// Weighted least-squares score fit for fixed IRLS weights `rho_s`; returns `(P, b = P mu)`.
fn score_ls(xs: &[Vec<f64>], gs: &[Vec<f64>], rho: &[f64]) -> (Vec<f64>, Vec<f64>, f64) {
    let d = xs[0].len();
    let vi = vech_index(d);
    let np = vi.len() + d;
    let mut xtx = vec![0.0; np * np];
    let mut xty = vec![0.0; np];
    let mut row = vec![0.0; np];
    for ((x, g), &r) in xs.iter().zip(gs).zip(rho) {
        for i in 0..d {
            row.fill(0.0);
            for (c, &(a, b)) in vi.iter().enumerate() {
                if i == a {
                    row[c] += r * x[b];
                }
                if i == b && a != b {
                    row[c] += r * x[a];
                }
            }
            row[vi.len() + i] = -r;
            let y = -g[i];
            for u in 0..np {
                if row[u] == 0.0 {
                    continue;
                }
                xty[u] += row[u] * y;
                for v in 0..np {
                    xtx[u * np + v] += row[u] * row[v];
                }
            }
        }
    }
    let sol = linalg::spd_solve_or_pinv(&xtx, np, &xty);
    let mut p = vec![0.0; d * d];
    for (c, &(a, b)) in vi.iter().enumerate() {
        p[a * d + b] = sol[c];
        p[b * d + a] = sol[c];
    }
    let b = sol[vi.len()..].to_vec();
    // Residual sum of squares.
    let mut rss = 0.0;
    for ((x, g), &r) in xs.iter().zip(gs).zip(rho) {
        let px = linalg::matvec(&p, d, d, x);
        for i in 0..d {
            let e = g[i] + r * (px[i] - b[i]);
            rss += e * e;
        }
    }
    (p, b, rss)
}

/// Fit one t expert to score samples `(x_s, grad ln f(x_s))` for fixed dof `n`.
fn fit_expert_fixed_dof(xs: &[Vec<f64>], gs: &[Vec<f64>], n: f64) -> Option<(TExpert, f64)> {
    let d = xs[0].len();
    let mut rho = vec![1.0; xs.len()];
    let mut best: Option<(TExpert, f64)> = None;
    for _ in 0..50 {
        let (mut p, b, _) = score_ls(xs, gs, &rho);
        project_psd(&mut p, d);
        let mut l = p.clone();
        linalg::cholesky(&mut l, d).ok()?;
        let mu = linalg::chol_solve(&l, d, &b);
        let e = TExpert { mu, p, n };
        let new_rho: Vec<f64> = xs.iter().map(|x| (n + d as f64) / (n * e.a(x))).collect();
        // Residual of the projected model.
        let mut rss = 0.0;
        for ((x, g), &r) in xs.iter().zip(gs).zip(&new_rho) {
            let dx: Vec<f64> = x.iter().zip(&e.mu).map(|(a, b)| a - b).collect();
            let pd = linalg::matvec(&e.p, d, d, &dx);
            for i in 0..d {
                let r_i = g[i] + r * pd[i];
                rss += r_i * r_i;
            }
        }
        let change: f64 = rho
            .iter()
            .zip(&new_rho)
            .map(|(a, b)| ((a - b) / a).abs())
            .fold(0.0, f64::max);
        rho = new_rho;
        if best.as_ref().is_none_or(|(_, r)| rss < *r) {
            best = Some((e, rss));
        }
        if change < f64::EPSILON.sqrt() {
            break;
        }
    }
    best
}

/// Fit one t expert (location, PSD precision and degrees of freedom) by IRLS score matching.
///
/// # Errors
/// [`VNextError::Numerical`] if no degrees of freedom yield a positive-definite fit.
pub fn fit_t_expert(xs: &[Vec<f64>], gs: &[Vec<f64>]) -> Result<TExpert, VNextError> {
    if xs.is_empty() || xs.len() != gs.len() {
        return Err(VNextError::InvalidInput(
            "PoE fit needs paired samples and scores".into(),
        ));
    }
    // Log-spaced dof search from Cauchy-like tails to the Gaussian limit.
    let grid: Vec<f64> = (0..=24).map(|i| 2f64.powf(f64::from(i) / 2.0)).collect();
    grid.iter()
        .filter_map(|&n| fit_expert_fixed_dof(xs, gs, n))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(e, _)| e)
        .ok_or_else(|| VNextError::Numerical("PoE expert fit failed".into()))
}

/// Fit a one-expert PoE to `target` from fitting locations `xs`.
///
/// # Errors
/// See [`fit_t_expert`].
pub fn fit_poe(target: &dyn Target, xs: &[Vec<f64>]) -> Result<PoeModel, VNextError> {
    fit_poe_factors(&[target], xs)
}

/// Fit one expert per factor (`pi = prod_k f_k`), e.g. prior and likelihood blocks.
///
/// # Errors
/// See [`fit_t_expert`].
pub fn fit_poe_factors(factors: &[&dyn Target], xs: &[Vec<f64>]) -> Result<PoeModel, VNextError> {
    let mut experts = Vec::with_capacity(factors.len());
    for f in factors {
        let mut kept_x = Vec::with_capacity(xs.len());
        let mut kept_g = Vec::with_capacity(xs.len());
        for x in xs {
            let mut g = vec![0.0; x.len()];
            if f.log_density_grad(x, &mut g).is_finite() {
                kept_x.push(x.clone());
                kept_g.push(g);
            }
        }
        experts.push(fit_t_expert(&kept_x, &kept_g)?);
    }
    Ok(PoeModel { experts })
}

/// Deterministic fitting locations: `n` draws from `q` (Fit stream).
pub fn fitting_locations(q: &dyn Proposal, n: usize, seed: u64) -> Vec<Vec<f64>> {
    (0..n)
        .map(|i| {
            let mut rng = sampling::stream(seed, PhaseDomain::Pilot, i as u64, StreamTag::Fit, 0);
            q.sample(&mut rng)
        })
        .collect()
}

/// `ln Gamma` re-export used by tests of the Feynman identity.
pub fn feynman_log_norm(nus: &[f64]) -> f64 {
    lgamma(nus.iter().sum()) - nus.iter().map(|&n| lgamma(n)).sum::<f64>()
}
