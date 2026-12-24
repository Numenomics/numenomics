//! Normalized reference / proposal distributions `q_0` for Depth-1 IS and as the `beta = 0`
//! end of the tempering path: Gaussian (Pathfinder), multivariate Student-t, the adapted
//! defensive mixture, and an adapter for any `numenomics-sbi` `ExternalProposalAdapter`
//! (`CAP`, `TailFlow-SBI`, user proposals).
//!
//! **Certified overlap (population).** A defensive mixture `q = (1 - lambda) q_core +
//! lambda q_tail` with a caller-certified domination constant `C >= 1` (`pi <= C q_core`)
//! carries a [`DominationCertificate`]: `q >= (1 - lambda) pi / C` pointwise, hence
//! `int pi^2 / q <= C / (1 - lambda)`, population `ESS / M >= (1 - lambda) / C`,
//! `TV(pi, q) <= sqrt(C / (1 - lambda) - 1) / 2` and `KL(pi || q) <= ln C - ln(1 - lambda)`.
//! These are statements about the *proposal*, never estimated from draws; the empirical
//! weight diagnostics (Kish ESS, `chi^2 -> TV`, PSIS `k_hat`) live with the IS runs
//! ([`crate::tce::smc::IsRun`], [`crate::num`]).

use numenomics_core::rng::Substream;
use numenomics_sbi::{ExternalProposalAdapter, ProposalContext};

use crate::error::VNextError;
use crate::linalg;
use crate::num::{HALF_LN_2PI, lgamma, logsumexp, normalize_log_weights, tv_from_chi2};
use crate::sampling;

/// A normalized, exactly samplable density with a log-density gradient.
pub trait Proposal: Send + Sync {
    /// Dimension.
    fn dim(&self) -> usize;
    /// Draw one variate.
    fn sample(&self, rng: &mut Substream) -> Vec<f64>;
    /// Normalized `ln q(x)`.
    fn log_prob(&self, x: &[f64]) -> f64;
    /// `ln q(x)` with gradient in `grad`.
    fn log_prob_grad(&self, x: &[f64], grad: &mut [f64]) -> f64;
    /// Centres of the **basin** components of the reference (one per located mode; the
    /// defensive tail components contribute none). Empty when unknown. SMC uses more than
    /// one centre to estimate a within-cluster (local) metric instead of the between-mode
    /// covariance.
    fn basin_centers(&self) -> Vec<Vec<f64>> {
        Vec::new()
    }
    /// Weight `lambda` of the defensive tail component (`None` when the proposal has no
    /// defensive part). Any defensive mixture pays at most `-ln(1 - lambda)` nats of KL for
    /// its insurance: `KL(p || q) <= KL(p || q_core) - ln(1 - lambda)` for every `p`.
    fn defensive_weight(&self) -> Option<f64> {
        None
    }
    /// Population overlap certificate from a caller-certified domination constant (see
    /// [`DominationCertificate`]); `None` when no constant was certified.
    fn domination_certificate(&self) -> Option<DominationCertificate> {
        None
    }
    /// Basin Gaussian charts `(mean, chol)` of the core components, paired with their
    /// positive mixture weights (empty when unknown).
    fn basin_charts(&self) -> Vec<(&GaussianProposal, f64)> {
        Vec::new()
    }
}

/// Population overlap certificate of a reference `q = (1 - lambda) q_core + lambda q_tail`
/// whose core dominates the target, `pi <= C q_core` (`C >= 1`, certified by the caller).
///
/// Pointwise `pi / q <= C / (1 - lambda)`, so every bound below holds for the *population*
/// importance weights, independently of any draws. It is kept apart from the empirical
/// diagnostics ([`crate::num::chi2_hat`], Kish ESS, PSIS) that estimate the same
/// quantities from a finite batch.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DominationCertificate {
    /// Domination constant `C >= 1` with `pi <= C q_core`.
    pub c: f64,
    /// Defensive weight `lambda` in `[0, 1)` (`0` without a defensive tail).
    pub defensive_weight: f64,
}

impl DominationCertificate {
    /// Certificate for `pi <= c q_core` under defensive weight `lambda`.
    ///
    /// # Errors
    /// Returns [`VNextError::InvalidInput`] unless `c >= 1` is finite and `0 <= lambda < 1`.
    pub fn new(c: f64, defensive_weight: f64) -> Result<Self, VNextError> {
        let valid_c = c.is_finite() && c >= 1.0;
        if !valid_c || !(0.0..1.0).contains(&defensive_weight) {
            return Err(VNextError::InvalidInput(
                "domination certificate needs finite C >= 1 and 0 <= lambda < 1".into(),
            ));
        }
        Ok(Self {
            c,
            defensive_weight,
        })
    }

    /// Upper bound `C / (1 - lambda)` on the weight second moment `int pi^2 / q`
    /// (`= 1 + chi^2(pi || q)`), also the sup of `pi / q`.
    pub fn second_moment_upper(&self) -> f64 {
        self.c / (1.0 - self.defensive_weight)
    }

    /// Upper bound `C / (1 - lambda) - 1` on `chi^2(pi || q)`.
    pub fn chi2_upper(&self) -> f64 {
        self.second_moment_upper() - 1.0
    }

    /// Population ESS fraction floor `ESS / M = 1 / int pi^2 / q >= (1 - lambda) / C`.
    pub fn ess_floor(&self) -> f64 {
        (1.0 - self.defensive_weight) / self.c
    }

    /// `TV(pi, q) <= sqrt(chi^2) / 2 = sqrt(C / (1 - lambda) - 1) / 2` (capped at `1`).
    pub fn tv_upper(&self) -> f64 {
        tv_from_chi2(self.chi2_upper())
    }

    /// `KL(pi || q) <= ln sup pi / q = ln C - ln(1 - lambda)`; with `C = 1` (the target is
    /// the core itself) this is the defensive price [`defensive_kl_upper`]`(lambda)`.
    pub fn kl_upper(&self) -> f64 {
        self.c.ln() + defensive_kl_upper(self.defensive_weight)
    }
}

/// Certified KL price of defensive insurance at weight `alpha`:
/// `KL(q_core || q_alpha) <= -ln(1 - alpha)` for `q_alpha = (1 - alpha) q_core + alpha
/// q_tail` (pointwise `q_alpha >= (1 - alpha) q_core`), and more generally
/// `KL(p || q_alpha) <= KL(p || q_core) - ln(1 - alpha)`.
pub fn defensive_kl_upper(alpha: f64) -> f64 {
    -(-alpha).ln_1p()
}

/// Multivariate normal `N(mean, L L^T)`.
#[derive(Clone, Debug, PartialEq)]
pub struct GaussianProposal {
    /// Mean.
    pub mean: Vec<f64>,
    /// Lower Cholesky factor of the covariance (row-major).
    pub chol: Vec<f64>,
    log_det_half: f64,
}

impl GaussianProposal {
    /// From a mean and a covariance matrix.
    ///
    /// # Errors
    /// Returns [`VNextError::Numerical`] if the covariance is not positive definite.
    pub fn from_cov(mean: Vec<f64>, cov: &[f64]) -> Result<Self, VNextError> {
        let d = mean.len();
        let mut l = cov.to_vec();
        linalg::cholesky(&mut l, d)?;
        Ok(Self::from_chol(mean, l))
    }

    /// From a mean and a lower Cholesky factor.
    pub fn from_chol(mean: Vec<f64>, chol: Vec<f64>) -> Self {
        let d = mean.len();
        let log_det_half = (0..d).map(|i| chol[i * d + i].ln()).sum();
        Self {
            mean,
            chol,
            log_det_half,
        }
    }

    /// Isotropic `N(mean, s^2 I)`.
    pub fn isotropic(mean: Vec<f64>, s: f64) -> Self {
        let d = mean.len();
        let mut l = vec![0.0; d * d];
        for i in 0..d {
            l[i * d + i] = s;
        }
        Self::from_chol(mean, l)
    }

    /// Covariance `L L^T`.
    pub fn cov(&self) -> Vec<f64> {
        let d = self.mean.len();
        let mut c = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..d {
                c[i * d + j] = (0..=i.min(j))
                    .map(|k| self.chol[i * d + k] * self.chol[j * d + k])
                    .sum();
            }
        }
        c
    }

    /// `ln |det L|` where `L` is the lower Cholesky factor of the covariance.
    pub const fn log_det_half(&self) -> f64 {
        self.log_det_half
    }

    /// `L^{-1} (x - mean)`.
    pub fn whiten(&self, x: &[f64]) -> Vec<f64> {
        let d = self.mean.len();
        let mut z: Vec<f64> = x.iter().zip(&self.mean).map(|(a, b)| a - b).collect();
        linalg::solve_lower(&self.chol, d, &mut z);
        z
    }

    /// `L z + mean` (exact inverse of [`Self::whiten`]).
    pub fn unwhiten(&self, z: &[f64]) -> Vec<f64> {
        let d = self.mean.len();
        let lz = linalg::mul_lower(&self.chol, d, z);
        self.mean.iter().zip(lz).map(|(m, v)| m + v).collect()
    }
}

impl Proposal for GaussianProposal {
    fn dim(&self) -> usize {
        self.mean.len()
    }
    fn sample(&self, rng: &mut Substream) -> Vec<f64> {
        let d = self.mean.len();
        let z = sampling::std_normal_vec(rng, d);
        let lz = linalg::mul_lower(&self.chol, d, &z);
        self.mean.iter().zip(lz).map(|(m, v)| m + v).collect()
    }
    fn log_prob(&self, x: &[f64]) -> f64 {
        let z = self.whiten(x);
        let q: f64 = z.iter().map(|v| v * v).sum();
        -0.5 * q - self.log_det_half - self.mean.len() as f64 * HALF_LN_2PI
    }
    fn log_prob_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let d = self.mean.len();
        let z = self.whiten(x);
        let mut g = z.clone();
        linalg::solve_upper_t(&self.chol, d, &mut g);
        for (o, v) in grad.iter_mut().zip(&g) {
            *o = -v;
        }
        let q: f64 = z.iter().map(|v| v * v).sum();
        -0.5 * q - self.log_det_half - d as f64 * HALF_LN_2PI
    }
    fn basin_centers(&self) -> Vec<Vec<f64>> {
        vec![self.mean.clone()]
    }
    fn basin_charts(&self) -> Vec<(&GaussianProposal, f64)> {
        vec![(self, 1.0)]
    }
}

/// Multivariate Student-t `t_nu(mean, L L^T)`.
#[derive(Clone, Debug, PartialEq)]
pub struct StudentTProposal {
    /// Location/scale Gaussian core.
    pub core: GaussianProposal,
    /// Degrees of freedom.
    pub nu: f64,
    log_norm: f64,
}

impl StudentTProposal {
    /// Build from a Gaussian core and `nu > 0`.
    pub fn new(core: GaussianProposal, nu: f64) -> Self {
        let d = core.mean.len() as f64;
        let log_norm = lgamma(f64::midpoint(nu, d))
            - lgamma(nu / 2.0)
            - 0.5 * d * (nu * core::f64::consts::PI).ln()
            - core.log_det_half;
        Self { core, nu, log_norm }
    }
}

impl Proposal for StudentTProposal {
    fn dim(&self) -> usize {
        self.core.mean.len()
    }
    fn sample(&self, rng: &mut Substream) -> Vec<f64> {
        let d = self.core.mean.len();
        let z = sampling::std_normal_vec(rng, d);
        let u = sampling::chi2_over_nu(rng, self.nu);
        let s = 1.0 / u.sqrt();
        let lz = linalg::mul_lower(&self.core.chol, d, &z);
        self.core
            .mean
            .iter()
            .zip(lz)
            .map(|(m, v)| m + s * v)
            .collect()
    }
    fn log_prob(&self, x: &[f64]) -> f64 {
        let z = self.core.whiten(x);
        let q: f64 = z.iter().map(|v| v * v).sum();
        let d = z.len() as f64;
        self.log_norm - f64::midpoint(self.nu, d) * (q / self.nu).ln_1p()
    }
    fn log_prob_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let dim = self.core.mean.len();
        let z = self.core.whiten(x);
        let q: f64 = z.iter().map(|v| v * v).sum();
        let d = dim as f64;
        let scale = (self.nu + d) / (self.nu + q);
        let mut g = z;
        linalg::solve_upper_t(&self.core.chol, dim, &mut g);
        for (o, v) in grad.iter_mut().zip(&g) {
            *o = -scale * v;
        }
        self.log_norm - f64::midpoint(self.nu, d) * (q / self.nu).ln_1p()
    }
}

/// Finite mixture `sum_c lambda_c q_c`.
///
/// Its per-component responsibilities `r_c(x) = lambda_c q_c(x) / q(x)`
/// ([`Self::responsibilities`]) are exactly the Veach–Guibas balance-heuristic MIS weights
/// of the components ([`Self::balance_weights`]) and drive the second-moment basin
/// reweighting ([`crate::tce::pathfinder::second_moment_reweight`]).
pub struct MixtureProposal {
    components: Vec<Box<dyn Proposal>>,
    log_weights: Vec<f64>,
    /// The last component is a defensive tail (its weight is the defensive `lambda`).
    defensive_tail: bool,
    /// Caller-certified `C >= 1` with `pi <= C q_core`.
    domination: Option<f64>,
}

impl core::fmt::Debug for MixtureProposal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("MixtureProposal")
            .field("n_components", &self.components.len())
            .field("log_weights", &self.log_weights)
            .field("defensive_tail", &self.defensive_tail)
            .field("domination", &self.domination)
            .finish()
    }
}

impl MixtureProposal {
    /// Mixture of components with (unnormalized) weights.
    ///
    /// # Errors
    /// Returns [`VNextError::InvalidInput`] on empty, mismatched, or non-positive weights.
    pub fn new(components: Vec<Box<dyn Proposal>>, weights: &[f64]) -> Result<Self, VNextError> {
        if components.is_empty() || components.len() != weights.len() {
            return Err(VNextError::InvalidInput("mixture shape".into()));
        }
        let d = components[0].dim();
        if components.iter().any(|c| c.dim() != d) || weights.iter().any(|w| !(*w > 0.0)) {
            return Err(VNextError::InvalidInput("mixture dims / weights".into()));
        }
        Ok(Self {
            components,
            log_weights: normalized_log_weights(weights),
            defensive_tail: false,
            domination: None,
        })
    }

    /// Defensive mixture `(1 - lambda) sum_k c_k q_k + lambda q_tail` of `core` components
    /// with (unnormalized) weights `core_weights` and a defensive `tail` at weight `lambda`.
    ///
    /// # Errors
    /// Propagates [`Self::new`] errors.
    pub fn defensive_mixture(
        core: Vec<Box<dyn Proposal>>,
        core_weights: &[f64],
        tail: Box<dyn Proposal>,
        lambda: f64,
    ) -> Result<Self, VNextError> {
        let lam = lambda.clamp(f64::MIN_POSITIVE, 1.0 - f64::EPSILON);
        let s: f64 = core_weights.iter().sum();
        let mut weights: Vec<f64> = core_weights.iter().map(|w| (1.0 - lam) * w / s).collect();
        weights.push(lam);
        let mut comps = core;
        comps.push(tail);
        let mut m = Self::new(comps, &weights)?;
        m.defensive_tail = true;
        Ok(m)
    }

    /// Defensive mixture `(1 - lambda) N(mu, S) + lambda t_3(mu, S)` with defensive weight
    /// `lambda = alpha` (user price: the probability mass spent on tail insurance). `nu = 3`
    /// is the smallest integer degree of freedom with finite proposal variance (theorem
    /// boundary `nu > 2`), bounding weights by `pi / (lambda t_3)` (Hesterberg 1995).
    ///
    /// # Errors
    /// Propagates [`Self::new`] errors.
    pub fn defensive(core: GaussianProposal, lambda: f64) -> Result<Self, VNextError> {
        let t = StudentTProposal::new(core.clone(), 3.0);
        Self::defensive_mixture(vec![Box::new(core)], &[1.0], Box::new(t), lambda)
    }

    /// Attach a caller-certified domination constant `c >= 1` (`pi <= c q_core`, `q_core`
    /// the non-defensive part), enabling [`Proposal::domination_certificate`].
    ///
    /// # Errors
    /// Returns [`VNextError::InvalidInput`] unless `c >= 1` is finite.
    pub fn with_domination(mut self, c: f64) -> Result<Self, VNextError> {
        DominationCertificate::new(c, 0.0)?;
        self.domination = Some(c);
        Ok(self)
    }

    /// Number of components.
    pub fn n_components(&self) -> usize {
        self.components.len()
    }

    /// Component `c`.
    pub fn component(&self, c: usize) -> &dyn Proposal {
        self.components[c].as_ref()
    }

    /// Normalized mixture weights `lambda_c`.
    pub fn weights(&self) -> Vec<f64> {
        self.log_weights.iter().map(|l| l.exp()).collect()
    }

    /// Indices of the core (non-defensive) components.
    pub fn core_components(&self) -> core::ops::Range<usize> {
        0..self.components.len() - usize::from(self.defensive_tail)
    }

    /// Replace the weights of the same components (unnormalized, positive). A certified
    /// domination constant is carried over exactly: with normalized core weights
    /// `c_k -> c'_k`, `q'_core >= min_k (c'_k / c_k) q_core`, so `pi <= C q_core` implies
    /// `pi <= C max_k (c_k / c'_k) q'_core`.
    ///
    /// # Errors
    /// Returns [`VNextError::InvalidInput`] on a length mismatch or non-positive weights
    /// (the mixture is then unchanged).
    pub fn set_weights(&mut self, weights: &[f64]) -> Result<(), VNextError> {
        if weights.len() != self.components.len()
            || weights.iter().any(|w| !(w.is_finite() && *w > 0.0))
        {
            return Err(VNextError::InvalidInput("mixture weights".into()));
        }
        let new = normalized_log_weights(weights);
        let core = self.core_components();
        let core_mass = |lw: &[f64]| logsumexp(&lw[core.clone()]);
        let (old_core, new_core) = (core_mass(&self.log_weights), core_mass(&new));
        let worst = core
            .clone()
            .map(|k| (self.log_weights[k] - old_core) - (new[k] - new_core))
            .fold(f64::NEG_INFINITY, f64::max);
        self.domination = self
            .domination
            .map(|c| c * worst.exp().max(1.0))
            .filter(|c| c.is_finite());
        self.log_weights = new;
        Ok(())
    }

    /// `ln(lambda_c q_c(x))` for every component.
    pub fn log_joint(&self, x: &[f64]) -> Vec<f64> {
        self.components
            .iter()
            .zip(&self.log_weights)
            .map(|(c, lw)| c.log_prob(x) + lw)
            .collect()
    }

    /// Responsibilities `r_c(x) = lambda_c q_c(x) / q(x)` (sum to `1`; all zero where `q`
    /// vanishes).
    pub fn responsibilities(&self, x: &[f64]) -> Vec<f64> {
        normalize_log_weights(&self.log_joint(x))
    }

    /// Veach–Guibas balance-heuristic MIS weights `w_k(x) = c_k q_k(x) / q_mix(x)` of the
    /// components, with sampling fractions `c_k = lambda_c`. For any allocation of `n_k =
    /// c_k N` draws per component, `sum_k (1 / n_k) sum_i w_k(x_ki) f(x_ki) / q_k(x_ki)` is
    /// unbiased for `int f` (the weights sum to `1` wherever `q_mix > 0`). Identical to
    /// [`Self::responsibilities`].
    pub fn balance_weights(&self, x: &[f64]) -> Vec<f64> {
        self.responsibilities(x)
    }
}

fn normalized_log_weights(weights: &[f64]) -> Vec<f64> {
    let s: f64 = weights.iter().sum();
    weights.iter().map(|w| (w / s).ln()).collect()
}

impl Proposal for MixtureProposal {
    fn dim(&self) -> usize {
        self.components[0].dim()
    }
    fn sample(&self, rng: &mut Substream) -> Vec<f64> {
        let w: Vec<f64> = self.log_weights.iter().map(|l| l.exp()).collect();
        let c = sampling::categorical(rng, &w);
        self.components[c].sample(rng)
    }
    fn log_prob(&self, x: &[f64]) -> f64 {
        logsumexp(&self.log_joint(x))
    }
    fn log_prob_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        // Streaming responsibility-weighted gradient (online log-sum-exp): one component
        // scratch, accumulated straight into `grad`, no per-component gradient vectors.
        let d = x.len();
        let mut g = vec![0.0; d];
        let mut m = f64::NEG_INFINITY;
        let mut sum = 0.0;
        grad[..d].fill(0.0);
        for (c, lw) in self.components.iter().zip(&self.log_weights) {
            let t = c.log_prob_grad(x, &mut g) + lw;
            if !(t > f64::NEG_INFINITY) {
                continue;
            }
            if t > m {
                let r = (m - t).exp();
                sum *= r;
                for gi in &mut grad[..d] {
                    *gi *= r;
                }
                m = t;
            }
            let e = (t - m).exp();
            sum += e;
            for (gi, gc) in grad[..d].iter_mut().zip(&g) {
                *gi += e * gc;
            }
        }
        if !(sum > 0.0) {
            return f64::NEG_INFINITY;
        }
        for gi in &mut grad[..d] {
            *gi /= sum;
        }
        m + sum.ln()
    }
    fn basin_centers(&self) -> Vec<Vec<f64>> {
        self.components
            .iter()
            .flat_map(|c| c.basin_centers())
            .collect()
    }
    fn defensive_weight(&self) -> Option<f64> {
        self.defensive_tail
            .then(|| self.log_weights.last().map(|l| l.exp()))
            .flatten()
    }
    fn domination_certificate(&self) -> Option<DominationCertificate> {
        let c = self.domination?;
        DominationCertificate::new(c, self.defensive_weight().unwrap_or(0.0)).ok()
    }
    fn basin_charts(&self) -> Vec<(&GaussianProposal, f64)> {
        self.core_components()
            .flat_map(|c| {
                let w = self.log_weights[c].exp();
                let mut charts = self.components[c].basin_charts();
                for (_, cw) in &mut charts {
                    *cw *= w;
                }
                charts
            })
            .collect()
    }
}

/// Adapter from a `numenomics-sbi` [`ExternalProposalAdapter`] (global scope) to a
/// [`Proposal`]; the gradient of `ln q` is a central difference of the exact `log_prob`
/// (leapfrog with any position-only force remains volume preserving and reversible, so
/// kernels stay exact).
pub struct ExternalQ0<A> {
    adapter: A,
    data: Vec<f64>,
}

impl<A> core::fmt::Debug for ExternalQ0<A> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ExternalQ0").finish_non_exhaustive()
    }
}

impl<A: ExternalProposalAdapter + Send + Sync> ExternalQ0<A> {
    /// Wrap an adapter conditioned on `data` (empty for unconditional proposals).
    pub const fn new(adapter: A, data: Vec<f64>) -> Self {
        Self { adapter, data }
    }
}

impl<A: ExternalProposalAdapter + Send + Sync> Proposal for ExternalQ0<A> {
    fn dim(&self) -> usize {
        self.adapter.dim()
    }
    fn sample(&self, rng: &mut Substream) -> Vec<f64> {
        self.adapter
            .sample(1, ProposalContext::global(&self.data), rng)
            .ok()
            .and_then(|mut v| v.pop())
            .unwrap_or_else(|| vec![f64::NAN; self.adapter.dim()])
    }
    fn log_prob(&self, x: &[f64]) -> f64 {
        self.adapter
            .log_prob(x, ProposalContext::global(&self.data))
            .unwrap_or(f64::NEG_INFINITY)
    }
    fn log_prob_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let f0 = self.log_prob(x);
        let mut xp = x.to_vec();
        for i in 0..x.len() {
            let h = f64::EPSILON.cbrt() * x[i].abs().max(1.0);
            xp[i] = x[i] + h;
            let fp = self.log_prob(&xp);
            xp[i] = x[i] - h;
            let fm = self.log_prob(&xp);
            xp[i] = x[i];
            grad[i] = (fp - fm) / (2.0 * h);
        }
        f0
    }
}
