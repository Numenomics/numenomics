//! Normalized reference / proposal distributions `q_0` for Depth-1 IS and as the `beta = 0`
//! end of the tempering path: Gaussian (Pathfinder), multivariate Student-t, the adapted
//! defensive mixture, and an adapter for any `numenomics-sbi` `ExternalProposalAdapter`
//! (`CAP`, `TailFlow-SBI`, user proposals).

use numenomics_core::rng::Substream;
use numenomics_sbi::{ExternalProposalAdapter, ProposalContext};

use crate::error::VNextError;
use crate::linalg;
use crate::num::{HALF_LN_2PI, lgamma, logsumexp};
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

    fn whiten(&self, x: &[f64]) -> Vec<f64> {
        let d = self.mean.len();
        let mut z: Vec<f64> = x.iter().zip(&self.mean).map(|(a, b)| a - b).collect();
        linalg::solve_lower(&self.chol, d, &mut z);
        z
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
pub struct MixtureProposal {
    components: Vec<Box<dyn Proposal>>,
    log_weights: Vec<f64>,
}

impl core::fmt::Debug for MixtureProposal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("MixtureProposal")
            .field("n_components", &self.components.len())
            .field("log_weights", &self.log_weights)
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
        let s: f64 = weights.iter().sum();
        Ok(Self {
            components,
            log_weights: weights.iter().map(|w| (w / s).ln()).collect(),
        })
    }

    /// Defensive mixture `(1 - lambda) N(mu, S) + lambda t_3(mu, S)` with defensive weight
    /// `lambda = alpha` (user price: the probability mass spent on tail insurance). `nu = 3`
    /// is the smallest integer degree of freedom with finite proposal variance (theorem
    /// boundary `nu > 2`), bounding weights by `pi / (lambda t_3)` (Hesterberg 1995).
    ///
    /// # Errors
    /// Propagates [`Self::new`] errors.
    pub fn defensive(core: GaussianProposal, lambda: f64) -> Result<Self, VNextError> {
        let lam = lambda.clamp(f64::MIN_POSITIVE, 1.0 - f64::EPSILON);
        let t = StudentTProposal::new(core.clone(), 3.0);
        Self::new(vec![Box::new(core), Box::new(t)], &[1.0 - lam, lam])
    }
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
        let terms: Vec<f64> = self
            .components
            .iter()
            .zip(&self.log_weights)
            .map(|(c, lw)| c.log_prob(x) + lw)
            .collect();
        logsumexp(&terms)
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
