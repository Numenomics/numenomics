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
//! weight diagnostics (Kish ESS, `chi^2 -> TV`, PSIS `k_hat`) live in [`crate::num`].

use core::cell::RefCell;

use numenomics_core::rng::Substream;
use numenomics_sbi::{ExternalProposalAdapter, ProposalContext};

use crate::error::VNextError;
use crate::linalg;
use crate::num::{normalize_log_weights, tv_from_chi2};
use crate::sampling;
use numenomics_core::special::{HALF_LN_2PI, lgamma, log_sum_exp};

/// Dimension / component-count threshold for zero-overhead stack scratch in hot proposal evals.
const STACK_SCRATCH_LEN: usize = 64;

std::thread_local! {
    /// Re-entrant per-thread pool of `f64` scratch buffers for `d > 64` proposal evaluations
    /// (supports arbitrarily nested [`MixtureProposal`]s with zero steady-state allocations).
    static PROPOSAL_SCRATCH_POOL: RefCell<Vec<Vec<f64>>> = const { RefCell::new(Vec::new()) };
}

/// Run `f` with a length-`len` scratch slice: stack-allocated for `len <= 64`, or borrowed
/// from a re-entrant thread-local pool for `len > 64` (0 steady-state heap allocations).
#[inline]
fn with_proposal_scratch<R>(len: usize, f: impl FnOnce(&mut [f64]) -> R) -> R {
    if len <= STACK_SCRATCH_LEN {
        let mut stack = [0.0_f64; STACK_SCRATCH_LEN];
        return f(&mut stack[..len]);
    }
    struct PoolGuard(Vec<f64>);
    impl Drop for PoolGuard {
        fn drop(&mut self) {
            let v = core::mem::take(&mut self.0);
            let _ = PROPOSAL_SCRATCH_POOL.try_with(|pool| {
                if let Ok(mut p) = pool.try_borrow_mut() {
                    p.push(v);
                }
            });
        }
    }
    let mut buf = PROPOSAL_SCRATCH_POOL
        .try_with(|pool| pool.try_borrow_mut().ok().and_then(|mut p| p.pop()))
        .ok()
        .flatten()
        .unwrap_or_default();
    if buf.len() < len {
        buf.resize(len, 0.0);
    }
    let mut guard = PoolGuard(buf);
    f(&mut guard.0[..len])
}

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
        numenomics_ir::linalg::cholesky_f64(&mut l, d)?;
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

    /// `L^{-1} (x - mean)` written into `out` (zero allocation).
    ///
    /// # Panics
    /// Panics if `x.len() != self.mean.len()` or `out.len() < self.mean.len()`.
    pub fn whiten_into(&self, x: &[f64], out: &mut [f64]) {
        let d = self.mean.len();
        assert_eq!(
            x.len(),
            d,
            "GaussianProposal::whiten_into expected x len {d}, got {}",
            x.len()
        );
        assert!(
            out.len() >= d,
            "GaussianProposal::whiten_into expected out len >= {d}, got {}",
            out.len()
        );
        let z = &mut out[..d];
        for ((o, &xi), &mi) in z.iter_mut().zip(x).zip(&self.mean) {
            *o = xi - mi;
        }
        linalg::solve_lower(&self.chol, d, z);
    }

    /// `L^{-1} (x - mean)`.
    pub fn whiten(&self, x: &[f64]) -> Vec<f64> {
        let d = self.mean.len();
        let mut z = vec![0.0; d];
        self.whiten_into(x, &mut z);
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
        let d = self.mean.len();
        with_proposal_scratch(d, |z| {
            self.whiten_into(x, z);
            let q: f64 = z.iter().map(|v| v * v).sum();
            -0.5 * q - self.log_det_half - d as f64 * HALF_LN_2PI
        })
    }
    fn log_prob_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let d = self.mean.len();
        let g = &mut grad[..d];
        self.whiten_into(x, g);
        let q: f64 = g.iter().map(|v| v * v).sum();
        linalg::solve_upper_t(&self.chol, d, g);
        for o in g.iter_mut() {
            *o = -*o;
        }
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
        let dim = self.core.mean.len();
        with_proposal_scratch(dim, |z| {
            self.core.whiten_into(x, z);
            let q: f64 = z.iter().map(|v| v * v).sum();
            let d = dim as f64;
            self.log_norm - f64::midpoint(self.nu, d) * (q / self.nu).ln_1p()
        })
    }
    fn log_prob_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let dim = self.core.mean.len();
        let g = &mut grad[..dim];
        self.core.whiten_into(x, g);
        let q: f64 = g.iter().map(|v| v * v).sum();
        let d = dim as f64;
        let scale = (self.nu + d) / (self.nu + q);
        linalg::solve_upper_t(&self.core.chol, dim, g);
        for o in g.iter_mut() {
            *o *= -scale;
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
        let core_mass = |lw: &[f64]| log_sum_exp(&lw[core.clone()]);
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
        let d = self.dim();
        assert_eq!(
            x.len(),
            d,
            "MixtureProposal::log_prob expected x len {d}, got {}",
            x.len()
        );
        with_proposal_scratch(self.components.len(), |buf| {
            for ((dst, c), lw) in buf.iter_mut().zip(&self.components).zip(&self.log_weights) {
                *dst = c.log_prob(x) + lw;
            }
            log_sum_exp(buf)
        })
    }
    fn log_prob_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        // Streaming responsibility-weighted gradient (online log-sum-exp): one component
        // scratch (stack for d <= 64, re-entrant TLS pool for d > 64), accumulated straight
        // into `grad` with zero steady-state heap allocations.
        let d = self.dim();
        assert_eq!(
            x.len(),
            d,
            "MixtureProposal::log_prob_grad expected x len {d}, got {}",
            x.len()
        );
        assert!(
            grad.len() >= d,
            "MixtureProposal::log_prob_grad expected grad len >= {d}, got {}",
            grad.len()
        );
        with_proposal_scratch(d, |g| {
            let mut m = f64::NEG_INFINITY;
            let mut sum = 0.0;
            grad[..d].fill(0.0);
            for (c, lw) in self.components.iter().zip(&self.log_weights) {
                let t = c.log_prob_grad(x, g) + lw;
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
                for (gi, &gc) in grad[..d].iter_mut().zip(&*g) {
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
        })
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
        let d = self.dim();
        assert_eq!(
            x.len(),
            d,
            "ExternalQ0::log_prob_grad expected x len {d}, got {}",
            x.len()
        );
        assert!(
            grad.len() >= d,
            "ExternalQ0::log_prob_grad expected grad len >= {d}, got {}",
            grad.len()
        );
        let f0 = self.log_prob(x);
        with_proposal_scratch(d, |xp| {
            xp.copy_from_slice(x);
            for i in 0..d {
                let h = f64::EPSILON.cbrt() * x[i].abs().max(1.0);
                xp[i] = x[i] + h;
                let fp = self.log_prob(xp);
                xp[i] = x[i] - h;
                let fm = self.log_prob(xp);
                xp[i] = x[i];
                grad[i] = (fp - fm) / (2.0 * h);
            }
        });
        f0
    }
}

#[cfg(test)]
mod tests {
    use numenomics_core::rng::PhaseDomain;

    use super::{
        DominationCertificate, GaussianProposal, MixtureProposal, Proposal, StudentTProposal,
        defensive_kl_upper,
    };
    use crate::num::{chi2_hat, kish_ess, normalize_log_weights, tv_from_chi2};
    use crate::sampling::{self, StreamTag};

    fn gauss(m: f64, s: f64) -> GaussianProposal {
        GaussianProposal::isotropic(vec![m], s)
    }

    /// `(int p^2 / q, TV(p, q), KL(p || q))` by quadrature on `[-40, 40]`.
    fn overlap(p: &dyn Proposal, q: &dyn Proposal) -> (f64, f64, f64) {
        let h = 1e-3;
        let (mut m2, mut tv, mut kl) = (0.0, 0.0, 0.0);
        for i in 0..80_000 {
            let x = [-40.0 + h * f64::from(i)];
            let (lp, lq) = (p.log_prob(&x), q.log_prob(&x));
            let (pv, qv) = (lp.exp(), lq.exp());
            m2 += h * (2.0 * lp - lq).exp();
            tv += 0.5 * h * (pv - qv).abs();
            if pv > 0.0 {
                kl += h * pv * (lp - lq);
            }
        }
        (m2, tv, kl)
    }

    /// `#14`: closed forms of the certificate and input validation.
    #[test]
    fn domination_certificate_formulas() {
        let c = DominationCertificate::new(2.0, 0.2).unwrap();
        assert!((c.second_moment_upper() - 2.5).abs() < 1e-15);
        assert!((c.chi2_upper() - 1.5).abs() < 1e-15);
        assert!((c.ess_floor() - 0.4).abs() < 1e-15);
        assert!((c.tv_upper() - 0.5 * 1.5_f64.sqrt()).abs() < 1e-15);
        assert!((c.kl_upper() - (2.0_f64.ln() - 0.8_f64.ln())).abs() < 1e-15);
        // C = 1, lambda = 0: the proposal is the target; every bound is tight at zero.
        let exact = DominationCertificate::new(1.0, 0.0).unwrap();
        assert_eq!(
            (exact.ess_floor(), exact.tv_upper(), exact.kl_upper()),
            (1.0, 0.0, 0.0)
        );
        assert!((defensive_kl_upper(0.1) + 0.9_f64.ln()).abs() < 1e-15);
        assert!(tv_from_chi2(1e9) <= 1.0 && tv_from_chi2(f64::NAN) >= 1.0);
        for (c, l) in [(0.5, 0.1), (f64::INFINITY, 0.1), (2.0, 1.0), (2.0, -0.1)] {
            assert!(DominationCertificate::new(c, l).is_err(), "{c} {l}");
        }
    }

    /// `#14` / `#18`: the certificate bounds the true overlap of a defensive mixture whose
    /// core dominates the target with `C = sup p / q_core = 1.5` (`N(0, 1)` under
    /// `N(0, 1.5^2)`), and the defensive tail costs at most `-ln(1 - lambda)` nats of KL.
    #[test]
    fn domination_certificate_bounds_true_overlap() {
        let p = gauss(0.0, 1.0);
        let lam = 0.1;
        let q = MixtureProposal::defensive(gauss(0.0, 1.5), lam)
            .unwrap()
            .with_domination(1.5)
            .unwrap();
        assert!((q.defensive_weight().unwrap() - lam).abs() < 1e-15);
        let cert = q.domination_certificate().expect("certified");
        assert!((cert.defensive_weight - lam).abs() < 1e-15);
        let (m2, tv, kl) = overlap(&p, &q);
        assert!(m2 <= cert.second_moment_upper(), "{m2}");
        assert!(1.0 / m2 >= cert.ess_floor());
        assert!(tv <= cert.tv_upper(), "{tv} vs {}", cert.tv_upper());
        assert!(kl <= cert.kl_upper(), "{kl} vs {}", cert.kl_upper());
        // KL(q_core || q_alpha) <= -ln(1 - alpha) for the defensive mixture itself.
        let (_, _, kl_core) = overlap(&gauss(0.0, 1.5), &q);
        assert!(kl_core <= defensive_kl_upper(lam), "{kl_core}");
        // No certified constant: no certificate (but still a defensive weight).
        let plain = MixtureProposal::defensive(gauss(0.0, 1.5), lam).unwrap();
        assert!(plain.domination_certificate().is_none());
        assert!(gauss(0.0, 1.0).domination_certificate().is_none());
    }

    /// `#14`: reweighting the core carries the domination constant over exactly
    /// (`C' = C max_k c_k / c'_k`), and the transferred certificate stays valid.
    #[test]
    fn set_weights_transfers_the_domination_constant() {
        // p = 0.5 N(-2, 1) + 0.5 N(2, 1) is dominated by the core with these
        // components at weights (1/2, 1/2) with C = 1.
        let core = |w: &[f64]| {
            MixtureProposal::new(
                vec![Box::new(gauss(-2.0, 1.0)), Box::new(gauss(2.0, 1.0))],
                w,
            )
            .unwrap()
        };
        let p = core(&[0.5, 0.5]);
        let tail = StudentTProposal::new(gauss(0.0, 3.0), 3.0);
        let mut q = MixtureProposal::defensive_mixture(
            vec![Box::new(gauss(-2.0, 1.0)), Box::new(gauss(2.0, 1.0))],
            &[0.5, 0.5],
            Box::new(tail),
            0.2,
        )
        .unwrap()
        .with_domination(1.0)
        .unwrap();
        // New core weights (0.2, 0.8), defensive weight unchanged.
        q.set_weights(&[0.16, 0.64, 0.2]).unwrap();
        let cert = q.domination_certificate().unwrap();
        assert!((cert.c - 2.5).abs() < 1e-12, "{}", cert.c);
        let (m2, tv, _) = overlap(&p, &q);
        assert!(m2 <= cert.second_moment_upper() && tv <= cert.tv_upper());
        assert!(q.set_weights(&[1.0, 0.0, 1.0]).is_err());
        assert!(q.set_weights(&[1.0, 1.0]).is_err());
    }

    /// `#14`: empirical `chi^2 -> TV` envelope from the batch weights alone.
    #[test]
    fn empirical_chi2_tv_envelope() {
        assert_eq!(chi2_hat(&[0.25; 4]), 0.0);
        assert!((chi2_hat(&[1.0, 0.0, 0.0, 0.0]) - 3.0).abs() < 1e-15);
        assert!(chi2_hat(&[0.0, 0.0]).is_infinite());
        // N(0, 1) target under N(0, 1.5^2): chi^2 = s^2 / sqrt(2 s^2 - 1) - 1.
        let (p, q) = (gauss(0.0, 1.0), gauss(0.0, 1.5));
        let n = 20_000;
        let lw: Vec<f64> = (0..n)
            .map(|i| {
                let mut r = sampling::stream(5, PhaseDomain::Pilot, i, StreamTag::Proposal, 0);
                let x = q.sample(&mut r);
                p.log_prob(&x) - q.log_prob(&x)
            })
            .collect();
        let w = normalize_log_weights(&lw);
        let chi2 = 2.25 / 3.5_f64.sqrt() - 1.0;
        let est = chi2_hat(&w);
        assert!((est - chi2).abs() < 0.02, "{est} vs {chi2}");
        assert!((est - (n as f64 / kish_ess(&w) - 1.0)).abs() < 1e-9);
        let (_, tv, _) = overlap(&p, &q);
        assert!(tv <= tv_from_chi2(est), "{tv} vs {}", tv_from_chi2(est));
    }

    /// `#18`: balance-heuristic weights sum to one and give an unbiased stratified
    /// multi-proposal estimate of `Z` (`n_k = c_k N` draws per component).
    #[test]
    fn balance_weights_give_unbiased_mis() {
        let q = MixtureProposal::new(
            vec![
                Box::new(gauss(-1.0, 1.0)),
                Box::new(gauss(2.0, 0.7)),
                Box::new(StudentTProposal::new(gauss(0.0, 2.0), 3.0)),
            ],
            &[0.25, 0.25, 0.5],
        )
        .unwrap();
        for x in [-5.0, -1.0, 0.3, 2.0, 7.0] {
            let w = q.balance_weights(&[x]);
            assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-12, "{w:?}");
            assert_eq!(w, q.responsibilities(&[x]));
        }
        // pi = 3 N(1, 0.8^2): Z = 3.
        let log_pi = |x: f64| 3.0_f64.ln() + gauss(1.0, 0.8).log_prob(&[x]);
        let counts = [8usize, 8, 16];
        let reps = 400u64;
        let zs: Vec<f64> = (0..reps)
            .map(|rep| {
                let mut z = 0.0;
                for (k, &nk) in counts.iter().enumerate() {
                    for i in 0..nk {
                        let lane = (rep << 8) + i as u64;
                        let mut r = sampling::stream(
                            7,
                            PhaseDomain::Production,
                            lane,
                            StreamTag::Proposal,
                            k as u64,
                        );
                        let x = q.component(k).sample(&mut r);
                        let wk = q.balance_weights(&x)[k];
                        z += wk * (log_pi(x[0]) - q.component(k).log_prob(&x)).exp() / nk as f64;
                    }
                }
                z
            })
            .collect();
        let m = crate::num::mean(&zs);
        let se = (crate::num::variance(&zs) / reps as f64).sqrt();
        assert!((m - 3.0).abs() < 4.0 * se, "{m} +- {se}");
        assert_eq!(q.n_components(), 3);
    }

    #[test]
    #[should_panic(expected = "GaussianProposal::whiten_into expected x len 80, got 4")]
    fn gaussian_log_prob_rejects_short_input_with_warmed_tls() {
        let d = 80;
        let q = GaussianProposal::isotropic(vec![0.0; d], 1.0);
        // Warm the TLS scratch pool with a valid `d > 64` call containing non-zero values.
        let valid = vec![3.0; d];
        let _ = q.log_prob(&valid);
        // Short input must panic deterministically rather than reading stale TLS entries.
        let _ = q.log_prob(&[1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    #[should_panic(expected = "GaussianProposal::whiten_into expected x len 8, got 3")]
    fn gaussian_log_prob_grad_rejects_short_input_with_prefilled_grad() {
        let q = GaussianProposal::isotropic(vec![0.0; 8], 1.0);
        let mut grad = vec![99.0; 8];
        let _ = q.log_prob_grad(&[1.0, 2.0, 3.0], &mut grad);
    }

    #[test]
    #[should_panic(expected = "MixtureProposal::log_prob_grad expected x len 80, got 4")]
    fn mixture_log_prob_grad_rejects_short_input_with_warmed_tls_and_prefilled_grad() {
        let d = 80;
        let q = MixtureProposal::defensive(GaussianProposal::isotropic(vec![0.0; d], 1.0), 0.1)
            .expect("defensive mixture");
        let valid = vec![2.5; d];
        let mut grad = vec![42.0; d];
        let _ = q.log_prob_grad(&valid, &mut grad);
        let _ = q.log_prob_grad(&[1.0, 2.0, 3.0, 4.0], &mut grad);
    }
}
