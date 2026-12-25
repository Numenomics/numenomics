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
//! The conditional `p(alpha | theta)` is sampled exactly in closed form
//! ([`PoeModel::sample_alpha_given_theta`]): the projective (Möbius) map
//! `t_k = alpha_k A_k / sum_j alpha_j A_j` sends it to `Dir(nu)`; for two experts
//! `t = alpha A_1 / (alpha A_1 + (1 - alpha) A_2) ~ Beta(nu_1, nu_2)` (the normalization
//! identity is pudding `Phase3Pilot.feynman_poe_dirichlet_norm_two`).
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

use faer::linalg::matmul::matmul as faer_matmul;
use faer::{Accum, MatMut, MatRef, Par};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::simd;
use thiserror::Error;

use crate::error::VNextError;
use crate::linalg;
use crate::num::{
    ess_max_weight_invariant, kish_ess, lgamma, logsumexp, normalize_log_weights, variance,
};
use crate::par::par_map;
use crate::sampling::{self, StreamTag};
use crate::target::Target;
use crate::tce::proposal::{GaussianProposal, Proposal, StudentTProposal};
use crate::tce::smc::IsRun;

/// Structural failure of a [`PoeModel`] — as opposed to a legitimate **zero-weight region**
/// (`pi(theta) = 0`), which [`PoeModel::log_weight`] reports as `Ok(-inf)`.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum PoeError {
    /// The model has no experts.
    #[error("PoE: the model has no experts")]
    NoExperts,
    /// The rung-0 slice `t(theta | alpha)` has `2S - d <= 0` degrees of freedom (some
    /// `n_k <= 0` or non-finite): the Feynman mixture is improper.
    #[error("PoE: 2S - d = {nu_t} must be positive")]
    NonPositiveDof {
        /// `2S - d`.
        nu_t: f64,
    },
    /// `sum_k alpha_k P_k / n_k` (or the implied `t` scale matrix) failed its Cholesky
    /// factorization: not positive definite at this `alpha`.
    #[error("PoE: sum_k alpha_k P_k / n_k is not positive definite (Cholesky failed)")]
    SingularPrecision,
    /// Some `A_k(theta) = 1 + Q_k / n_k` is not finite and positive, so `p(alpha | theta)`
    /// is undefined at this `theta`.
    #[error("PoE: A_k(theta) = {a} must be finite and positive")]
    NonFiniteScale {
        /// The offending `A_k(theta)`.
        a: f64,
    },
}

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
    /// [`PoeError::NoExperts`] for an empty model, [`PoeError::NonPositiveDof`] if
    /// `2S <= d`, and [`PoeError::SingularPrecision`] if `sum alpha_k P_k / n_k` is singular.
    pub fn conditional(&self, alpha: &[f64]) -> Result<StudentTProposal, PoeError> {
        if self.experts.is_empty() {
            return Err(PoeError::NoExperts);
        }
        let d = self.dim();
        let nu_t = 2.0 * self.s() - d as f64;
        if !(nu_t > 0.0) || !nu_t.is_finite() {
            return Err(PoeError::NonPositiveDof { nu_t });
        }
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
        linalg::cholesky(&mut l, d).map_err(|_| PoeError::SingularPrecision)?;
        let m = linalg::chol_solve(&l, d, &ba);
        let c_alpha = (c - m.iter().zip(&ba).map(|(a, b)| a * b).sum::<f64>()).max(0.0);
        // 1 + Q_alpha = (1 + c)(1 + delta^T P_alpha delta / (1 + c)); Sigma^{-1} = nu P / (1 + c).
        let inv = linalg::chol_inverse(&l, d);
        let scale = (1.0 + c_alpha) / nu_t;
        let cov: Vec<f64> = inv.iter().map(|v| v * scale).collect();
        let gauss = GaussianProposal::from_cov(m, &cov).map_err(|_| PoeError::SingularPrecision)?;
        Ok(StudentTProposal::new(gauss, nu_t))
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

    /// Normalized `ln p(alpha | theta)` of rung 1, as a density in the free coordinates
    /// `(alpha_1, ..., alpha_{K-1})` of the simplex:
    /// `ln Gamma(S) - sum ln Gamma(nu_k) + sum nu_k ln A_k + sum (nu_k - 1) ln alpha_k - S ln sum alpha_k A_k`.
    pub fn log_alpha_conditional(&self, theta: &[f64], alpha: &[f64]) -> f64 {
        let nus: Vec<f64> = self.experts.iter().map(TExpert::nu).collect();
        let log_dir_kernel: f64 = nus
            .iter()
            .zip(alpha)
            .map(|(&nu, &al)| (nu - 1.0) * al.ln())
            .sum();
        feynman_log_norm(&nus) + log_dir_kernel + self.log_alpha_ratio(theta, alpha)
    }

    /// Exact closed-form draw of `alpha ~ p(alpha | theta)` (rung 1's mixing weights).
    ///
    /// With `A_k = A_k(theta)`, the projective (Möbius) change of variables
    /// `t_k = alpha_k A_k / sum_j alpha_j A_j` maps `p(alpha | theta)` onto `Dir(nu)`, with
    /// inverse `alpha_k = (t_k / A_k) / sum_j (t_j / A_j)`. For two experts this is
    /// `t ~ Beta(nu_1, nu_2)`, `alpha = t A_2 / (t A_2 + (1 - t) A_1)`. The Dirichlet
    /// normalizer cancels in the inverse, so `t_k` is drawn as unnormalized `Gamma(nu_k)`
    /// variates and the map is evaluated in log space (no overflow for extreme `A_k`).
    ///
    /// # Errors
    /// [`PoeError::NoExperts`] for an empty model; [`PoeError::NonFiniteScale`] if some
    /// `A_k(theta)` is not finite and positive.
    pub fn sample_alpha_given_theta(
        &self,
        rng: &mut Substream,
        theta: &[f64],
    ) -> Result<Vec<f64>, PoeError> {
        if self.experts.is_empty() {
            return Err(PoeError::NoExperts);
        }
        let mut log_alpha = Vec::with_capacity(self.experts.len());
        for e in &self.experts {
            let a = e.a(theta);
            if !(a > 0.0) || !a.is_finite() {
                return Err(PoeError::NonFiniteScale { a });
            }
            log_alpha.push(sampling::gamma(rng, e.nu()).ln() - a.ln());
        }
        Ok(normalize_log_weights(&log_alpha))
    }

    /// Bridge log-weight of `(alpha, theta)` against the target value `log_pi`.
    ///
    /// A zero-weight region (`log_pi = -inf`) is `Ok(-inf)`; a structurally broken model is
    /// an error, never a silent `-inf`.
    ///
    /// # Errors
    /// See [`PoeModel::conditional`].
    pub fn log_weight(&self, log_pi: f64, theta: &[f64], alpha: &[f64]) -> Result<f64, PoeError> {
        let t = self.conditional(alpha)?;
        Ok(log_pi + self.log_alpha_ratio(theta, alpha) - t.log_prob(theta))
    }

    /// Draw `(alpha, theta)` from rung 0.
    ///
    /// # Errors
    /// See [`PoeModel::conditional`].
    pub fn sample(&self, rng: &mut Substream) -> Result<(Vec<f64>, Vec<f64>), PoeError> {
        let nus: Vec<f64> = self.experts.iter().map(TExpert::nu).collect();
        let alpha = if nus.len() == 1 {
            vec![1.0]
        } else {
            sampling::dirichlet(rng, &nus)
        };
        let t = self.conditional(&alpha)?;
        let theta = t.sample(rng);
        Ok((alpha, theta))
    }
}

/// Bridge importance sampling with `n` draws (unbiased `Z`).
///
/// Draws outside the target's support (`ln pi = -inf` or NaN) get zero weight.
///
/// # Errors
/// [`VNextError::Poe`] if the model is structurally broken at any draw (the first failing
/// draw by index, so the error is deterministic).
pub fn poe_bridge_is(
    target: &dyn Target,
    model: &PoeModel,
    n: usize,
    seed: u64,
) -> Result<IsRun, VNextError> {
    let rows: Vec<Result<(Vec<f64>, f64), PoeError>> = par_map(n, |i| {
        let mut rng = sampling::stream(
            seed,
            PhaseDomain::Production,
            i as u64,
            StreamTag::Proposal,
            1,
        );
        let (alpha, theta) = model.sample(&mut rng)?;
        let lp = target.log_density(&theta);
        let lw = model.log_weight(lp, &theta, &alpha)?;
        Ok((theta, if lw.is_nan() { f64::NEG_INFINITY } else { lw }))
    });
    let (draws, log_weights): (Vec<_>, Vec<_>) = rows
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .unzip();
    let log_z = logsumexp(&log_weights) - (n as f64).ln();
    let w: Vec<f64> = log_weights.iter().map(|l| (l - log_z).exp()).collect();
    let w_norm = normalize_log_weights(&log_weights);
    let ess = kish_ess(&w_norm);
    debug_assert!(
        ess_max_weight_invariant(&w_norm, ess),
        "PoE bridge weights violate max w <= 1 / sqrt(ESS)"
    );
    Ok(IsRun {
        log_z_se: (variance(&w) / n as f64).sqrt(),
        ess,
        draws,
        log_weights,
        log_z,
    })
}

fn project_psd(p: &mut [f64], d: usize) {
    let (vals, vecs) = linalg::sym_eig(p, d);
    let top = vals.iter().copied().fold(0.0f64, f64::max);
    let floor = top * f64::EPSILON.sqrt();
    let r = linalg::eig_rebuild(&vals, &vecs, d, |l| l.max(floor));
    p.copy_from_slice(&r);
}

/// Exact algebraic weighted least-squares score fit for fixed IRLS weights `rho_s`; returns
/// `(P, b = P mu)`.
///
/// Eliminating the optimal intercept `b*(P) = P x_bar + g_bar` reduces the symmetric-`P`
/// weighted least-squares objective `sum_s ||r_s (P x_s - b) + g_s||^2` identically to the
/// `d x d` Lyapunov equation `A P + P A = -(B + B^T)` with `A = sum_s r_s^2 dx_s dx_s^T`
/// and `B = sum_s r_s dx_s dg_s^T` (`DiscoverAndPoeIdentities.scoreLoss_lyapunov_iff_global_min`),
/// solved via one `d x d` symmetric eigendecomposition in `O(N d^2 + d^3)` time.
fn score_ls(xs: &[Vec<f64>], gs: &[Vec<f64>], rho: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = xs.len();
    let d = xs[0].len();
    let mut w_sum = 0.0_f64;
    let mut x_bar = vec![0.0_f64; d];
    let mut g_bar = vec![0.0_f64; d];
    for ((x, g), &r) in xs.iter().zip(gs).zip(rho) {
        let r2 = r * r;
        w_sum += r2;
        simd::axpy(&mut x_bar, r2, x);
        simd::axpy(&mut g_bar, r, g);
    }
    if !(w_sum > 0.0) || !w_sum.is_finite() {
        return (vec![0.0; d * d], vec![0.0; d]);
    }
    let inv_w = 1.0 / w_sum;
    for v in &mut x_bar {
        *v *= inv_w;
    }
    for v in &mut g_bar {
        *v *= inv_w;
    }

    // Build weighted centered matrices X_w (n x d) with rows r_s (x_s - x_bar)
    // and G_w (n x d) with rows (g_s - r_s g_bar).
    let mut xw = vec![0.0_f64; n * d];
    let mut gw = vec![0.0_f64; n * d];
    for (s, ((x, g), &r)) in xs.iter().zip(gs).zip(rho).enumerate() {
        let xrow = &mut xw[s * d..(s + 1) * d];
        let grow = &mut gw[s * d..(s + 1) * d];
        for i in 0..d {
            xrow[i] = r * (x[i] - x_bar[i]);
            grow[i] = g[i] - r * g_bar[i];
        }
    }

    let xw_ref = MatRef::from_row_major_slice(&xw, n, d);
    let gw_ref = MatRef::from_row_major_slice(&gw, n, d);

    // A = X_w^T X_w, B = X_w^T G_w (both d x d, row-major).
    let mut a = vec![0.0_f64; d * d];
    let mut b_mat = vec![0.0_f64; d * d];
    faer_matmul(
        MatMut::from_row_major_slice_mut(&mut a, d, d),
        Accum::Replace,
        xw_ref.transpose(),
        xw_ref,
        1.0,
        Par::Seq,
    );
    faer_matmul(
        MatMut::from_row_major_slice_mut(&mut b_mat, d, d),
        Accum::Replace,
        xw_ref.transpose(),
        gw_ref,
        1.0,
        Par::Seq,
    );

    // Symmetrize C = B + B^T.
    let mut c = vec![0.0_f64; d * d];
    for i in 0..d {
        for j in 0..d {
            c[i * d + j] = b_mat[i * d + j] + b_mat[j * d + i];
        }
    }

    // Solve A P + P A = -C in the eigenbasis of A = U diag(lam) U^T.
    let (lam, u) = linalg::sym_eig(&a, d);
    let u_ref = MatRef::from_row_major_slice(&u, d, d);
    let c_ref = MatRef::from_row_major_slice(&c, d, d);
    let mut cu = vec![0.0_f64; d * d];
    let mut c_tilde = vec![0.0_f64; d * d];
    faer_matmul(
        MatMut::from_row_major_slice_mut(&mut cu, d, d),
        Accum::Replace,
        c_ref,
        u_ref,
        1.0,
        Par::Seq,
    );
    faer_matmul(
        MatMut::from_row_major_slice_mut(&mut c_tilde, d, d),
        Accum::Replace,
        u_ref.transpose(),
        MatRef::from_row_major_slice(&cu, d, d),
        1.0,
        Par::Seq,
    );

    let max_lam = lam.iter().copied().fold(0.0_f64, f64::max);
    let tol = (d as f64) * f64::EPSILON * (2.0 * max_lam).max(0.0);
    let mut p_tilde = vec![0.0_f64; d * d];
    for i in 0..d {
        let li = lam[i].max(0.0);
        for j in i..d {
            let denom = li + lam[j].max(0.0);
            let val = if denom > tol {
                -0.5 * (c_tilde[i * d + j] + c_tilde[j * d + i]) / denom
            } else {
                0.0
            };
            p_tilde[i * d + j] = val;
            p_tilde[j * d + i] = val;
        }
    }

    // Back-transform P = U P_tilde U^T.
    let mut up = vec![0.0_f64; d * d];
    let mut p = vec![0.0_f64; d * d];
    faer_matmul(
        MatMut::from_row_major_slice_mut(&mut up, d, d),
        Accum::Replace,
        u_ref,
        MatRef::from_row_major_slice(&p_tilde, d, d),
        1.0,
        Par::Seq,
    );
    faer_matmul(
        MatMut::from_row_major_slice_mut(&mut p, d, d),
        Accum::Replace,
        MatRef::from_row_major_slice(&up, d, d),
        u_ref.transpose(),
        1.0,
        Par::Seq,
    );
    for i in 0..d {
        for j in (i + 1)..d {
            let s = 0.5 * (p[i * d + j] + p[j * d + i]);
            p[i * d + j] = s;
            p[j * d + i] = s;
        }
    }

    // Recover exact optimal intercept b = P x_bar + g_bar.
    let mut b = linalg::matvec(&p, d, d, &x_bar);
    for i in 0..d {
        b[i] += g_bar[i];
    }
    (p, b)
}

/// Fit one t expert to score samples `(x_s, grad ln f(x_s))` for fixed dof `n`.
fn fit_expert_fixed_dof(xs: &[Vec<f64>], gs: &[Vec<f64>], n: f64) -> Option<(TExpert, f64)> {
    let d = xs[0].len();
    let mut rho = vec![1.0; xs.len()];
    let mut new_rho = vec![0.0; xs.len()];
    let mut dx = vec![0.0; d];
    let mut pd = vec![0.0; d];
    let mut best: Option<(TExpert, f64)> = None;
    for _ in 0..50 {
        let (mut p, b) = score_ls(xs, gs, &rho);
        project_psd(&mut p, d);
        let mut l = p.clone();
        linalg::cholesky(&mut l, d).ok()?;
        let mu = linalg::chol_solve(&l, d, &b);
        let mut rss = 0.0;
        let mut change = 0.0_f64;
        for (s, (x, g)) in xs.iter().zip(gs).enumerate() {
            for i in 0..d {
                dx[i] = x[i] - mu[i];
            }
            simd::gemv_row_major(&p, d, d, &dx, &mut pd);
            let q = simd::dot(&dx, &pd);
            let a_val = 1.0 + q / n;
            let r_new = (n + d as f64) / (n * a_val);
            new_rho[s] = r_new;
            change = change.max(((rho[s] - r_new) / rho[s]).abs());
            for i in 0..d {
                let r_i = g[i] + r_new * pd[i];
                rss += r_i * r_i;
            }
        }
        core::mem::swap(&mut rho, &mut new_rho);
        let e = TExpert { mu, p, n };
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
    // Log-spaced dof search from Cauchy-like tails to the Gaussian limit, parallelized
    // deterministically across the 25 grid points.
    let grid: Vec<f64> = (0..=24).map(|i| 2f64.powf(f64::from(i) / 2.0)).collect();
    let fits = par_map(grid.len(), |idx| fit_expert_fixed_dof(xs, gs, grid[idx]));
    fits.into_iter()
        .flatten()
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

/// Feynman / Dirichlet log-normalizer `ln Gamma(sum nu_k) - sum ln Gamma(nu_k)`.
pub fn feynman_log_norm(nus: &[f64]) -> f64 {
    lgamma(nus.iter().sum()) - nus.iter().map(|&n| lgamma(n)).sum::<f64>()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_score_ls(xs: &[Vec<f64>], gs: &[Vec<f64>], rho: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let d = xs[0].len();
        let mut vi = Vec::with_capacity(d * (d + 1) / 2);
        for a in 0..d {
            for b in a..d {
                vi.push((a, b));
            }
        }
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
        (p, sol[vi.len()..].to_vec())
    }

    #[test]
    fn score_ls_matches_dense_reference_exactly() {
        for &d in &[1_usize, 2, 8, 12] {
            let n = (2 * d * d).max(20);
            let mut rng = Substream::new(1337 + d as u64, PhaseDomain::Pilot, d as u32, 0);
            let xs: Vec<Vec<f64>> = (0..n)
                .map(|_| (0..d).map(|_| rng.normal_f64() + 0.5).collect())
                .collect();
            let gs: Vec<Vec<f64>> = (0..n)
                .map(|_| (0..d).map(|_| rng.normal_f64() - 0.3).collect())
                .collect();
            let rho: Vec<f64> = (0..n).map(|_| 0.2 + rng.uniform_f64() * 2.5).collect();

            let (p_fast, b_fast) = score_ls(&xs, &gs, &rho);
            let (p_ref, b_ref) = reference_score_ls(&xs, &gs, &rho);

            let diff_p = p_fast
                .iter()
                .zip(&p_ref)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let diff_b = b_fast
                .iter()
                .zip(&b_ref)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                diff_p < 1e-12,
                "d={d}: Lyapunov P differs from O(d^6) reference by {diff_p:.3e}"
            );
            assert!(
                diff_b < 1e-12,
                "d={d}: Lyapunov b differs from O(d^6) reference by {diff_b:.3e}"
            );
        }
    }

    #[test]
    fn score_ls_handles_zero_extreme_weights_and_collinear_data() {
        // Zero weights
        let xs = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
        let gs = vec![vec![-1.0, 0.5], vec![0.2, -0.7]];
        let (p0, b0) = score_ls(&xs, &gs, &[0.0, 0.0]);
        assert!(p0.iter().all(|&v| v == 0.0));
        assert!(b0.iter().all(|&v| v == 0.0));

        // Extreme weight ratios
        let (pe, be) = score_ls(
            &[
                vec![1.0, 0.0],
                vec![0.0, 1.0],
                vec![1.0, 1.0],
                vec![-1.0, 2.0],
            ],
            &[
                vec![-1.0, 0.0],
                vec![0.0, -2.0],
                vec![-1.0, -2.0],
                vec![1.0, -4.0],
            ],
            &[1e-6, 1.0, 1e6, 1.0],
        );
        assert!(pe.iter().all(|v| v.is_finite()));
        assert!(be.iter().all(|v| v.is_finite()));

        // Rank-deficient / collinear data (lambda_i + lambda_j == 0 in null-null subspace)
        let mut rng = Substream::new(2025, PhaseDomain::Pilot, 0, 0);
        let xs_col: Vec<Vec<f64>> = (0..24)
            .map(|_| {
                let a = rng.normal_f64();
                let b = rng.normal_f64();
                vec![a, b, a + b, 2.0 * a - b]
            })
            .collect();
        let gs_col: Vec<Vec<f64>> = xs_col
            .iter()
            .map(|x| vec![-x[0], -2.0 * x[1], -(x[0] + x[1]), -(2.0 * x[0] - x[1])])
            .collect();
        let rho_col = vec![1.0; xs_col.len()];
        let (pc, bc) = score_ls(&xs_col, &gs_col, &rho_col);
        assert!(pc.iter().all(|v| v.is_finite()));
        assert!(bc.iter().all(|v| v.is_finite()));
        // Check first-order residuals are tiny on the observed subspace.
        for (x, g) in xs_col.iter().zip(&gs_col) {
            let px = linalg::matvec(&pc, 4, 4, x);
            for i in 0..4 {
                assert!((g[i] + px[i] - bc[i]).abs() < 1e-10);
            }
        }
    }
}
