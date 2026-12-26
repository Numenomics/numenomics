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
use numenomics_core::simd;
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
    is_diagonal: bool,
    diag: Vec<f64>,
    inv_diag: Vec<f64>,
}

fn detect_diagonal_chol(chol: &[f64], d: usize) -> (bool, Vec<f64>, Vec<f64>) {
    if chol.len() != d * d {
        return (false, Vec::new(), Vec::new());
    }
    for i in 0..d {
        let row = &chol[i * d..(i + 1) * d];
        for (j, &v) in row.iter().enumerate() {
            if j != i && v != 0.0 {
                return (false, Vec::new(), Vec::new());
            }
        }
    }
    let mut diag = Vec::with_capacity(d);
    let mut inv_diag = Vec::with_capacity(d);
    for i in 0..d {
        let s = chol[i * d + i];
        let inv_s = 1.0 / s;
        if !(s.is_finite() && s > 0.0 && inv_s.is_finite()) {
            return (false, Vec::new(), Vec::new());
        }
        diag.push(s);
        inv_diag.push(inv_s);
    }
    (true, diag, inv_diag)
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
        let (is_diagonal, diag, inv_diag) = detect_diagonal_chol(&chol, d);
        Self {
            mean,
            chol,
            log_det_half,
            is_diagonal,
            diag,
            inv_diag,
        }
    }

    /// Isotropic `N(mean, s^2 I)`.
    pub fn isotropic(mean: Vec<f64>, s: f64) -> Self {
        let d = mean.len();
        let mut l = vec![0.0; d * d];
        for i in 0..d {
            l[i * d + i] = s;
        }
        let inv_s = 1.0 / s;
        let is_diagonal = s.is_finite() && s > 0.0 && inv_s.is_finite();
        let (diag, inv_diag) = if is_diagonal {
            (vec![s; d], vec![inv_s; d])
        } else {
            (Vec::new(), Vec::new())
        };
        let log_det_half = (d as f64) * s.ln();
        Self {
            mean,
            chol: l,
            log_det_half,
            is_diagonal,
            diag,
            inv_diag,
        }
    }

    /// Whether the stored Cholesky factor is strictly diagonal (positive finite diagonal with
    /// finite reciprocals), enabling the `O(d)` fast path.
    #[must_use]
    pub const fn is_diagonal(&self) -> bool {
        self.is_diagonal
    }

    /// Covariance `L L^T`.
    pub fn cov(&self) -> Vec<f64> {
        let d = self.mean.len();
        let mut c = vec![0.0; d * d];
        if self.is_diagonal {
            for (i, &s) in self.diag.iter().enumerate() {
                c[i * d + i] = s * s;
            }
            return c;
        }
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
        if self.is_diagonal {
            return x
                .iter()
                .zip(&self.mean)
                .zip(&self.inv_diag)
                .map(|((&xi, &mi), &inv_s)| (xi - mi) * inv_s)
                .collect();
        }
        let d = self.mean.len();
        let mut z: Vec<f64> = x.iter().zip(&self.mean).map(|(a, b)| a - b).collect();
        linalg::solve_lower(&self.chol, d, &mut z);
        z
    }

    /// `L z + mean` (exact inverse of [`Self::whiten`]).
    pub fn unwhiten(&self, z: &[f64]) -> Vec<f64> {
        if self.is_diagonal {
            return self
                .mean
                .iter()
                .zip(&self.diag)
                .zip(z)
                .map(|((&mi, &si), &zi)| mi + si * zi)
                .collect();
        }
        let d = self.mean.len();
        let lz = linalg::mul_lower(&self.chol, d, z);
        self.mean.iter().zip(lz).map(|(m, v)| m + v).collect()
    }
}

/// 4-way unrolled diagonal quadratic form `sum_i ((x[i] - mean[i]) * inv_diag[i])^2`
/// using `as_chunks::<4>()` to eliminate per-element bounds checks and break FP add latency.
#[inline]
fn diag_quad_form(x: &[f64], mean: &[f64], inv_diag: &[f64]) -> f64 {
    let d = mean.len();
    let (xc, xr) = x[..d].as_chunks::<4>();
    let (mc, mr) = mean[..d].as_chunks::<4>();
    let (ic, ir) = inv_diag[..d].as_chunks::<4>();
    let (mut q0, mut q1, mut q2, mut q3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for ((xv, mv), iv) in xc.iter().zip(mc).zip(ic) {
        let z0 = (xv[0] - mv[0]) * iv[0];
        let z1 = (xv[1] - mv[1]) * iv[1];
        let z2 = (xv[2] - mv[2]) * iv[2];
        let z3 = (xv[3] - mv[3]) * iv[3];
        q0 += z0 * z0;
        q1 += z1 * z1;
        q2 += z2 * z2;
        q3 += z3 * z3;
    }
    let mut tail = 0.0_f64;
    for ((&xv, &mv), &iv) in xr.iter().zip(mr).zip(ir) {
        let z = (xv - mv) * iv;
        tail += z * z;
    }
    ((q0 + q1) + (q2 + q3)) + tail
}

/// 4-way unrolled diagonal quadratic form + negated whitened precision gradient:
/// computes `q = sum_i z_i^2` and writes `grad[i] = -z_i * inv_diag[i]`.
#[inline]
fn diag_quad_and_neg_grad(x: &[f64], mean: &[f64], inv_diag: &[f64], grad: &mut [f64]) -> f64 {
    let d = mean.len();
    let (xc, xr) = x[..d].as_chunks::<4>();
    let (mc, mr) = mean[..d].as_chunks::<4>();
    let (ic, ir) = inv_diag[..d].as_chunks::<4>();
    let (gc, gr) = grad[..d].as_chunks_mut::<4>();
    let (mut q0, mut q1, mut q2, mut q3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for (((xv, mv), iv), gv) in xc.iter().zip(mc).zip(ic).zip(gc) {
        let is0 = iv[0];
        let is1 = iv[1];
        let is2 = iv[2];
        let is3 = iv[3];
        let z0 = (xv[0] - mv[0]) * is0;
        let z1 = (xv[1] - mv[1]) * is1;
        let z2 = (xv[2] - mv[2]) * is2;
        let z3 = (xv[3] - mv[3]) * is3;
        q0 += z0 * z0;
        q1 += z1 * z1;
        q2 += z2 * z2;
        q3 += z3 * z3;
        gv[0] = -(z0 * is0);
        gv[1] = -(z1 * is1);
        gv[2] = -(z2 * is2);
        gv[3] = -(z3 * is3);
    }
    let mut tail = 0.0_f64;
    for (((&xv, &mv), &iv), gv) in xr.iter().zip(mr).zip(ir).zip(gr) {
        let z = (xv - mv) * iv;
        tail += z * z;
        *gv = -(z * iv);
    }
    ((q0 + q1) + (q2 + q3)) + tail
}

impl Proposal for GaussianProposal {
    fn dim(&self) -> usize {
        self.mean.len()
    }
    fn sample(&self, rng: &mut Substream) -> Vec<f64> {
        let d = self.mean.len();
        let mut z = sampling::std_normal_vec(rng, d);
        if self.is_diagonal {
            for ((zi, &mi), &si) in z.iter_mut().zip(&self.mean).zip(&self.diag) {
                *zi = mi + si * *zi;
            }
            return z;
        }
        let lz = linalg::mul_lower(&self.chol, d, &z);
        self.mean.iter().zip(lz).map(|(m, v)| m + v).collect()
    }
    fn log_prob(&self, x: &[f64]) -> f64 {
        let d = self.mean.len();
        if self.is_diagonal {
            let q = diag_quad_form(x, &self.mean, &self.inv_diag);
            return -0.5 * q - self.log_det_half - d as f64 * HALF_LN_2PI;
        }
        let z = self.whiten(x);
        let q: f64 = z.iter().map(|v| v * v).sum();
        -0.5 * q - self.log_det_half - d as f64 * HALF_LN_2PI
    }
    fn log_prob_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let d = self.mean.len();
        if self.is_diagonal {
            let q = diag_quad_and_neg_grad(x, &self.mean, &self.inv_diag, grad);
            return -0.5 * q - self.log_det_half - d as f64 * HALF_LN_2PI;
        }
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
        let mut z = sampling::std_normal_vec(rng, d);
        let u = sampling::chi2_over_nu(rng, self.nu);
        let s = 1.0 / u.sqrt();
        if self.core.is_diagonal {
            for ((zi, &mi), &si) in z.iter_mut().zip(&self.core.mean).zip(&self.core.diag) {
                *zi = mi + s * (si * *zi);
            }
            return z;
        }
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
        let q: f64 = if self.core.is_diagonal {
            diag_quad_form(x, &self.core.mean, &self.core.inv_diag)
        } else {
            let z = self.core.whiten(x);
            z.iter().map(|v| v * v).sum()
        };
        let d = dim as f64;
        self.log_norm - f64::midpoint(self.nu, d) * (q / self.nu).ln_1p()
    }
    fn log_prob_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let dim = self.core.mean.len();
        let d = dim as f64;
        if self.core.is_diagonal {
            let q = diag_quad_and_neg_grad(x, &self.core.mean, &self.core.inv_diag, grad);
            let scale = (self.nu + d) / (self.nu + q);
            for gi in &mut grad[..dim] {
                *gi *= scale;
            }
            return self.log_norm - f64::midpoint(self.nu, d) * (q / self.nu).ln_1p();
        }
        let z = self.core.whiten(x);
        let q: f64 = z.iter().map(|v| v * v).sum();
        let scale = (self.nu + d) / (self.nu + q);
        let mut g = z;
        linalg::solve_upper_t(&self.core.chol, dim, &mut g);
        for (o, v) in grad.iter_mut().zip(&g) {
            *o = -scale * v;
        }
        self.log_norm - f64::midpoint(self.nu, d) * (q / self.nu).ln_1p()
    }
}

/// Cached shared-core parameters for the 2-component diagonal defensive mixture
/// `(1 - lambda) N(mu, diag(s^2)) + lambda t_nu(mu, diag(s^2))`, allowing a single
/// `O(d)` pass to compute both component densities and their blended gradient.
#[derive(Clone, Debug)]
struct SharedDiagDefensivePair {
    mean: Vec<f64>,
    inv_diag: Vec<f64>,
    gauss_const: f64,
    t_log_norm: f64,
    t_nu: f64,
}

/// Finite mixture `sum_c lambda_c q_c`.
///
/// Its per-component responsibilities `r_c(x) = lambda_c q_c(x) / q(x)`
/// ([`Self::responsibilities`]) are exactly the Veach–Guibas balance-heuristic MIS weights
/// of the components ([`Self::balance_weights`]) and drive the second-moment basin
/// reweighting ([`crate::tce::pathfinder::second_moment_reweight`]).
pub struct MixtureProposal {
    components: Vec<Box<dyn Proposal>>,
    weights: Box<[f64]>,
    log_weights: Box<[f64]>,
    /// The last component is a defensive tail (its weight is the defensive `lambda`).
    defensive_tail: bool,
    /// Caller-certified `C >= 1` with `pi <= C q_core`.
    domination: Option<f64>,
    /// Fast-path cache for [`Self::defensive`] when the core Gaussian is diagonal.
    diag_defensive_pair: Option<Box<SharedDiagDefensivePair>>,
}

impl core::fmt::Debug for MixtureProposal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("MixtureProposal")
            .field("n_components", &self.components.len())
            .field("weights", &self.weights)
            .field("log_weights", &self.log_weights)
            .field("defensive_tail", &self.defensive_tail)
            .field("domination", &self.domination)
            .field("diag_defensive_pair", &self.diag_defensive_pair.is_some())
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
        let (norm_w, log_w) = normalized_weights_and_logs(weights);
        Ok(Self {
            components,
            weights: norm_w,
            log_weights: log_w,
            defensive_tail: false,
            domination: None,
            diag_defensive_pair: None,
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
        let pair = core.is_diagonal.then(|| {
            Box::new(SharedDiagDefensivePair {
                mean: core.mean.clone(),
                inv_diag: core.inv_diag.clone(),
                gauss_const: -core.log_det_half - (core.mean.len() as f64) * HALF_LN_2PI,
                t_log_norm: t.log_norm,
                t_nu: t.nu,
            })
        });
        let mut m = Self::defensive_mixture(vec![Box::new(core)], &[1.0], Box::new(t), lambda)?;
        m.diag_defensive_pair = pair;
        Ok(m)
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
        self.weights.to_vec()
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
        let (norm_w, new) = normalized_weights_and_logs(weights);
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
        self.weights = norm_w;
        self.log_weights = new;
        Ok(())
    }

    /// `ln(lambda_c q_c(x))` for every component.
    pub fn log_joint(&self, x: &[f64]) -> Vec<f64> {
        self.components
            .iter()
            .zip(self.log_weights.iter())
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

    fn log_prob_grad_with_scratch(&self, x: &[f64], grad: &mut [f64], g: &mut [f64]) -> f64 {
        let d = x.len();
        let mut m = f64::NEG_INFINITY;
        let mut sum = 0.0;
        for (c, &lw) in self.components.iter().zip(self.log_weights.iter()) {
            let t = c.log_prob_grad(x, g) + lw;
            if !(t > f64::NEG_INFINITY) {
                continue;
            }
            if m == f64::NEG_INFINITY {
                m = t;
                sum = 1.0;
                grad[..d].copy_from_slice(&g[..d]);
            } else if t > m {
                let r = (m - t).exp();
                sum = sum * r + 1.0;
                for (gi, &gc) in grad[..d].iter_mut().zip(&g[..d]) {
                    *gi = *gi * r + gc;
                }
                m = t;
            } else {
                let e = (t - m).exp();
                sum += e;
                simd::axpy(&mut grad[..d], e, &g[..d]);
            }
        }
        if !(sum > 0.0) {
            grad[..d].fill(0.0);
            return f64::NEG_INFINITY;
        }
        let inv_sum = 1.0 / sum;
        for gi in &mut grad[..d] {
            *gi *= inv_sum;
        }
        m + sum.ln()
    }
}

fn normalized_weights_and_logs(weights: &[f64]) -> (Box<[f64]>, Box<[f64]>) {
    let s: f64 = weights.iter().sum();
    let norm: Box<[f64]> = weights.iter().map(|w| w / s).collect();
    let logs: Box<[f64]> = norm.iter().map(|w| w.ln()).collect();
    (norm, logs)
}

impl Proposal for MixtureProposal {
    fn dim(&self) -> usize {
        self.components[0].dim()
    }
    fn sample(&self, rng: &mut Substream) -> Vec<f64> {
        let c = sampling::categorical(rng, &self.weights);
        self.components[c].sample(rng)
    }
    fn log_prob(&self, x: &[f64]) -> f64 {
        if let Some(pair) = &self.diag_defensive_pair {
            let d = pair.mean.len() as f64;
            let q = diag_quad_form(x, &pair.mean, &pair.inv_diag);
            let t0 = -0.5 * q + pair.gauss_const + self.log_weights[0];
            let t1 = pair.t_log_norm - f64::midpoint(pair.t_nu, d) * (q / pair.t_nu).ln_1p()
                + self.log_weights[1];
            let m = t0.max(t1);
            if !m.is_finite() {
                return f64::NEG_INFINITY;
            }
            let sum = (t0 - m).exp() + (t1 - m).exp();
            return m + sum.ln();
        }
        let mut m = f64::NEG_INFINITY;
        let mut sum = 0.0_f64;
        for (c, &lw) in self.components.iter().zip(self.log_weights.iter()) {
            let t = c.log_prob(x) + lw;
            if !(t > f64::NEG_INFINITY) {
                continue;
            }
            if m == f64::NEG_INFINITY {
                m = t;
                sum = 1.0;
            } else if t > m {
                sum = sum * (m - t).exp() + 1.0;
                m = t;
            } else {
                sum += (t - m).exp();
            }
        }
        if !(sum > 0.0) {
            f64::NEG_INFINITY
        } else {
            m + sum.ln()
        }
    }
    fn log_prob_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        if let Some(pair) = &self.diag_defensive_pair {
            let dim = pair.mean.len();
            let d = dim as f64;
            let q = diag_quad_and_neg_grad(x, &pair.mean, &pair.inv_diag, grad);
            let t0 = -0.5 * q + pair.gauss_const + self.log_weights[0];
            let t1 = pair.t_log_norm - f64::midpoint(pair.t_nu, d) * (q / pair.t_nu).ln_1p()
                + self.log_weights[1];
            let m = t0.max(t1);
            if !m.is_finite() {
                grad[..dim].fill(0.0);
                return f64::NEG_INFINITY;
            }
            let e0 = (t0 - m).exp();
            let e1 = (t1 - m).exp();
            let sum = e0 + e1;
            let t_scale = (pair.t_nu + d) / (pair.t_nu + q);
            let blend = (e0 + e1 * t_scale) / sum;
            for gi in &mut grad[..dim] {
                *gi *= blend;
            }
            return m + sum.ln();
        }
        // Streaming responsibility-weighted gradient (online log-sum-exp): stack scratch
        // for `d <= 256` (zero heap allocations), heap fallback for larger `d`.
        const STACK_DIM: usize = 256;
        let d = x.len();
        if d <= STACK_DIM {
            let mut stack_g = [0.0_f64; STACK_DIM];
            self.log_prob_grad_with_scratch(x, grad, &mut stack_g[..d])
        } else {
            let mut heap_g = vec![0.0_f64; d];
            self.log_prob_grad_with_scratch(x, grad, &mut heap_g)
        }
    }
    fn basin_centers(&self) -> Vec<Vec<f64>> {
        self.components
            .iter()
            .flat_map(|c| c.basin_centers())
            .collect()
    }
    fn defensive_weight(&self) -> Option<f64> {
        self.defensive_tail
            .then(|| self.weights.last().copied())
            .flatten()
    }
    fn domination_certificate(&self) -> Option<DominationCertificate> {
        let c = self.domination?;
        DominationCertificate::new(c, self.defensive_weight().unwrap_or(0.0)).ok()
    }
    fn basin_charts(&self) -> Vec<(&GaussianProposal, f64)> {
        self.core_components()
            .flat_map(|c| {
                let w = self.weights[c];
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
}
