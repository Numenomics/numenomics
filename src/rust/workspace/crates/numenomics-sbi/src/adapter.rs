//! External proposal adapters, defensive mixtures, strict `T4`/`T5` SBI typestate outputs,
//! and zero-magic-number amortization budget laws.

use core::f64::consts::PI;

use numenomics_core::rng::Substream;
use numenomics_core::special::{HALF_LN_2PI, lgamma, log_add_exp};
use serde::{Deserialize, Serialize};

use crate::SbiError;
use crate::calibration::CalibrationReport;
use crate::nn::sample_chi2;

/// Attachment scope of an [`ExternalProposalAdapter`]: either the full global parameter vector
/// or an individual factor-graph block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ProposalScope {
    /// Proposal over the full parameter vector.
    Global,
    /// Proposal over a specific factor-graph block.
    Block {
        /// Zero-based block identifier.
        block_id: usize,
        /// Parameter dimension of this block.
        dim: usize,
    },
}

/// Zero-copy conditioning context passed to an [`ExternalProposalAdapter`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProposalContext<'a> {
    /// Optional block identifier when attached per-block (`None` for global proposals).
    pub block_id: Option<usize>,
    /// Observed data or summary statistics for this query/block.
    pub data: &'a [f64],
    /// Global hyperparameters `phi` conditioning a block proposal (empty for global proposals).
    pub hyperparams: &'a [f64],
}

impl<'a> ProposalContext<'a> {
    /// Construct a global proposal context from observed data `y_obs`.
    #[must_use]
    pub const fn global(data: &'a [f64]) -> Self {
        Self {
            block_id: None,
            data,
            hyperparams: &[],
        }
    }

    /// Construct a per-block proposal context from block data and global hyperparameters `phi`.
    #[must_use]
    pub const fn block(block_id: usize, data: &'a [f64], hyperparams: &'a [f64]) -> Self {
        Self {
            block_id: Some(block_id),
            data,
            hyperparams,
        }
    }
}

/// Batched candidate draws `[incumbent, fresh_0, ...]` paired with optional exact log-densities.
pub type SampleAndLogProbBatch = (Vec<Vec<f64>>, Option<Vec<f64>>);

/// Uniform interface for external, learned, or defensive proposals supporting BOTH
/// global and per-block attachment.
pub trait ExternalProposalAdapter {
    /// Parameter dimension produced by this proposal.
    fn dim(&self) -> usize;

    /// Scope of this proposal (global vs. per-block).
    fn scope(&self) -> ProposalScope {
        ProposalScope::Global
    }

    /// Draw `n` independent samples from `q(theta | context)` using deterministic `rng`.
    ///
    /// # Errors
    /// Returns [`SbiError`] if context dimensions are invalid or sampling fails.
    fn sample(
        &self,
        n: usize,
        context: ProposalContext<'_>,
        rng: &mut Substream,
    ) -> Result<Vec<Vec<f64>>, SbiError>;

    /// Evaluate exact normalized `log q(theta | context)`, or `None` if unavailable.
    fn log_prob(&self, theta: &[f64], context: ProposalContext<'_>) -> Option<f64>;

    /// Evaluate exact normalized `log q(theta | context)` for a batch of candidates sharing
    /// the same `context`, or `None` if unavailable.
    fn log_prob_batch(
        &self,
        thetas: &[Vec<f64>],
        context: ProposalContext<'_>,
    ) -> Option<Vec<f64>> {
        let mut out = Vec::with_capacity(thetas.len());
        for theta in thetas {
            out.push(self.log_prob(theta, context)?);
        }
        Some(out)
    }

    /// Draw `n_fresh` independent samples from `q(theta | context)` and evaluate exact
    /// normalized `log q(cand | context)` on `[incumbent, fresh_0, ..., fresh_{n_fresh-1}]`
    /// in a single context-conditioned pass.
    ///
    /// # Errors
    /// Returns [`SbiError`] if context dimensions are invalid or sampling fails.
    fn sample_and_log_prob_with_incumbent(
        &self,
        incumbent: &[f64],
        n_fresh: usize,
        context: ProposalContext<'_>,
        rng: &mut Substream,
    ) -> Result<SampleAndLogProbBatch, SbiError> {
        let fresh = self.sample(n_fresh, context, rng)?;
        let mut candidates = Vec::with_capacity(1 + fresh.len());
        candidates.push(incumbent.to_vec());
        candidates.extend(fresh);
        let log_probs = self.log_prob_batch(&candidates, context);
        Ok((candidates, log_probs))
    }

    /// Evaluate the training prior `log p_train(theta)` under which this proposal was trained,
    /// or `None` if prior-free or unspecified.
    fn trained_prior_log_prob(&self, theta: &[f64]) -> Option<f64>;
}

#[derive(Deserialize)]
struct StudentTDefensiveProposalSerde {
    mean: Vec<f64>,
    scale: Vec<f64>,
    df: f64,
    scope: ProposalScope,
}

/// Full-support diagonal multivariate Student-$t_\nu(\mu, \text{diag}(\sigma^2))$ defensive proposal.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "StudentTDefensiveProposalSerde")]
pub struct StudentTDefensiveProposal {
    mean: Vec<f64>,
    scale: Vec<f64>,
    df: f64,
    scope: ProposalScope,
    #[serde(skip)]
    inv_scale: Vec<f64>,
    #[serde(skip)]
    log_norm: f64,
    #[serde(skip)]
    half_df_plus_d: f64,
    #[serde(skip)]
    inv_df: f64,
    #[serde(skip)]
    fast_reciprocals: bool,
}

impl TryFrom<StudentTDefensiveProposalSerde> for StudentTDefensiveProposal {
    type Error = SbiError;

    fn try_from(raw: StudentTDefensiveProposalSerde) -> Result<Self, Self::Error> {
        Self::new(raw.mean, raw.scale, raw.df, raw.scope)
    }
}

impl StudentTDefensiveProposal {
    /// Construct a diagonal multivariate Student-$t_\nu$ defensive proposal.
    ///
    /// # Errors
    /// Returns [`SbiError::InvalidConfig`] if dimensions are empty/mismatched, `df <= 0`,
    /// or any scale is non-positive/non-finite.
    #[allow(clippy::cast_precision_loss)]
    pub fn new(
        mean: Vec<f64>,
        scale: Vec<f64>,
        df: f64,
        scope: ProposalScope,
    ) -> Result<Self, SbiError> {
        if mean.is_empty() || mean.len() != scale.len() {
            return Err(SbiError::InvalidConfig {
                detail: "mean and scale must be non-empty and have matching length".to_owned(),
            });
        }
        if !df.is_finite() || df <= 0.0 {
            return Err(SbiError::InvalidConfig {
                detail: format!("Student-t df must be finite and > 0, got {df}"),
            });
        }
        if mean.iter().any(|x| !x.is_finite()) || scale.iter().any(|s| !s.is_finite() || *s <= 0.0)
        {
            return Err(SbiError::InvalidConfig {
                detail: "mean must be finite and scale must be finite and > 0".to_owned(),
            });
        }
        let d_f = mean.len() as f64;
        let half_df_plus_d = f64::midpoint(df, d_f);
        let mut log_det = 0.0;
        let mut inv_scale = Vec::with_capacity(scale.len());
        let mut fast_reciprocals = (1.0 / df).is_finite();
        for &s in &scale {
            log_det += s.ln();
            let inv = 1.0 / s;
            if !inv.is_finite() {
                fast_reciprocals = false;
            }
            inv_scale.push(inv);
        }
        let log_norm =
            lgamma(half_df_plus_d) - lgamma(0.5 * df) - 0.5 * d_f * (df * PI).ln() - log_det;
        let inv_df = 1.0 / df;
        Ok(Self {
            mean,
            scale,
            df,
            scope,
            inv_scale,
            log_norm,
            half_df_plus_d,
            inv_df,
            fast_reciprocals,
        })
    }

    /// Construct an isotropic centered Student-t(`df`, 0, `scale^2 * I`) proposal.
    ///
    /// # Errors
    /// Returns [`SbiError::InvalidConfig`] if `dim == 0`, `scale <= 0`, or `df <= 0`.
    pub fn isotropic(
        dim: usize,
        scale: f64,
        df: f64,
        scope: ProposalScope,
    ) -> Result<Self, SbiError> {
        Self::new(vec![0.0; dim], vec![scale; dim], df, scope)
    }

    /// Degrees of freedom `nu`.
    #[must_use]
    pub const fn df(&self) -> f64 {
        self.df
    }

    /// Exact log-density of this multivariate Student-$t_\nu$ at `theta`.
    #[must_use]
    pub fn eval_log_prob(&self, theta: &[f64]) -> Option<f64> {
        let d = self.mean.len();
        if theta.len() != d {
            return None;
        }
        if !self.fast_reciprocals {
            if theta.iter().any(|x| !x.is_finite()) {
                return None;
            }
            let mut sq_mahal = 0.0;
            for ((&x, &m), &s) in theta.iter().zip(&self.mean).zip(&self.scale) {
                let z = (x - m) / s;
                sq_mahal += z * z;
            }
            return Some(self.log_norm - self.half_df_plus_d * (sq_mahal / self.df).ln_1p());
        }

        let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
        let (t_chunks, t_rem) = theta.as_chunks::<4>();
        let (m_chunks, m_rem) = self.mean.as_chunks::<4>();
        let (is_chunks, is_rem) = self.inv_scale.as_chunks::<4>();

        for ((tc, mc), ic) in t_chunks.iter().zip(m_chunks).zip(is_chunks) {
            let z0 = (tc[0] - mc[0]) * ic[0];
            let z1 = (tc[1] - mc[1]) * ic[1];
            let z2 = (tc[2] - mc[2]) * ic[2];
            let z3 = (tc[3] - mc[3]) * ic[3];
            s0 += z0 * z0;
            s1 += z1 * z1;
            s2 += z2 * z2;
            s3 += z3 * z3;
        }
        let mut sq_mahal = (s0 + s1) + (s2 + s3);
        for ((&x, &m), &inv) in t_rem.iter().zip(m_rem).zip(is_rem) {
            let z = (x - m) * inv;
            sq_mahal += z * z;
        }
        if !sq_mahal.is_finite() && theta.iter().any(|x| !x.is_finite()) {
            return None;
        }
        Some(self.log_norm - self.half_df_plus_d * (sq_mahal * self.inv_df).ln_1p())
    }
}

impl ExternalProposalAdapter for StudentTDefensiveProposal {
    fn dim(&self) -> usize {
        self.mean.len()
    }

    fn scope(&self) -> ProposalScope {
        self.scope
    }

    fn sample(
        &self,
        n: usize,
        _context: ProposalContext<'_>,
        rng: &mut Substream,
    ) -> Result<Vec<Vec<f64>>, SbiError> {
        let d = self.mean.len();
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let chi2 = sample_chi2(self.df, rng);
            let t_scale = (self.df / chi2).sqrt();
            let mut draw = Vec::with_capacity(d);
            for j in 0..d {
                draw.push(self.mean[j] + self.scale[j] * rng.normal_f64() * t_scale);
            }
            out.push(draw);
        }
        Ok(out)
    }

    fn log_prob(&self, theta: &[f64], _context: ProposalContext<'_>) -> Option<f64> {
        self.eval_log_prob(theta)
    }

    fn trained_prior_log_prob(&self, theta: &[f64]) -> Option<f64> {
        self.eval_log_prob(theta)
    }
}

/// Exact univariate prior marginal for a block coordinate, used by [`PriorDefensiveProposal`].
///
/// Matches standard IR block priors (unconstrained, positive, or bounded) so defensive draws
/// stay strictly inside the target support and unlock Lean's `cap_weight_bounded_likelihood`
/// bound `w(theta) <= L_max / lambda`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum PriorMarginal {
    /// Gaussian `N(mean, sd^2)` on `(-inf, +inf)`.
    Normal {
        /// Location parameter.
        mean: f64,
        /// Scale parameter (`> 0`).
        sd: f64,
    },
    /// Univariate Student-t `t_df(mean, scale^2)` on `(-inf, +inf)`.
    StudentT {
        /// Location parameter.
        mean: f64,
        /// Scale parameter (`> 0`).
        scale: f64,
        /// Degrees of freedom (`> 0`).
        df: f64,
    },
    /// Continuous uniform `Uniform(lo, hi)` on `[lo, hi]` (`lo < hi`).
    Uniform {
        /// Lower support bound.
        lo: f64,
        /// Upper support bound.
        hi: f64,
    },
    /// Log-normal `LogNormal(mu, sigma^2)` on `(0, +inf)`.
    LogNormal {
        /// Mean of `ln(x)`.
        mu: f64,
        /// Standard deviation of `ln(x)` (`> 0`).
        sigma: f64,
    },
    /// Half-normal `HalfNormal(scale)` on `[0, +inf)`.
    HalfNormal {
        /// Scale parameter (`> 0`).
        scale: f64,
    },
    /// Exponential `Exp(rate)` on `[0, +inf)`.
    Exponential {
        /// Rate parameter (`> 0`).
        rate: f64,
    },
}

impl PriorMarginal {
    fn validate(&self) -> Result<(), SbiError> {
        match *self {
            Self::Normal { mean, sd } => {
                if !mean.is_finite() || !sd.is_finite() || sd <= 0.0 {
                    return Err(SbiError::InvalidConfig {
                        detail: format!(
                            "Normal prior requires finite mean and sd > 0, got ({mean}, {sd})"
                        ),
                    });
                }
            }
            Self::StudentT { mean, scale, df } => {
                if !mean.is_finite()
                    || !scale.is_finite()
                    || scale <= 0.0
                    || !df.is_finite()
                    || df <= 0.0
                {
                    return Err(SbiError::InvalidConfig {
                        detail: format!(
                            "StudentT prior requires finite mean, scale > 0, df > 0, got ({mean}, {scale}, {df})"
                        ),
                    });
                }
            }
            Self::Uniform { lo, hi } => {
                if !lo.is_finite() || !hi.is_finite() || lo >= hi {
                    return Err(SbiError::InvalidConfig {
                        detail: format!("Uniform prior requires finite lo < hi, got [{lo}, {hi}]"),
                    });
                }
            }
            Self::LogNormal { mu, sigma } => {
                if !mu.is_finite() || !sigma.is_finite() || sigma <= 0.0 {
                    return Err(SbiError::InvalidConfig {
                        detail: format!(
                            "LogNormal prior requires finite mu and sigma > 0, got ({mu}, {sigma})"
                        ),
                    });
                }
            }
            Self::HalfNormal { scale } => {
                if !scale.is_finite() || scale <= 0.0 {
                    return Err(SbiError::InvalidConfig {
                        detail: format!("HalfNormal prior requires finite scale > 0, got {scale}"),
                    });
                }
            }
            Self::Exponential { rate } => {
                if !rate.is_finite() || rate <= 0.0 {
                    return Err(SbiError::InvalidConfig {
                        detail: format!("Exponential prior requires finite rate > 0, got {rate}"),
                    });
                }
            }
        }
        Ok(())
    }

    /// Exact normalized log-density of this marginal at `x` (`-inf` outside support).
    #[must_use]
    pub fn log_prob(&self, x: f64) -> f64 {
        if !x.is_finite() {
            return f64::NEG_INFINITY;
        }
        match *self {
            Self::Normal { mean, sd } => {
                let z = (x - mean) / sd;
                -0.5 * z * z - sd.ln() - HALF_LN_2PI
            }
            Self::StudentT { mean, scale, df } => {
                let z = (x - mean) / scale;
                let log_norm = lgamma(f64::midpoint(df, 1.0))
                    - lgamma(0.5 * df)
                    - 0.5 * (df * PI).ln()
                    - scale.ln();
                log_norm - f64::midpoint(df, 1.0) * ((z * z) / df).ln_1p()
            }
            Self::Uniform { lo, hi } => {
                if (lo..=hi).contains(&x) {
                    -(hi - lo).ln()
                } else {
                    f64::NEG_INFINITY
                }
            }
            Self::LogNormal { mu, sigma } => {
                if x <= 0.0 {
                    return f64::NEG_INFINITY;
                }
                let lx = x.ln();
                let z = (lx - mu) / sigma;
                -0.5 * z * z - lx - sigma.ln() - HALF_LN_2PI
            }
            Self::HalfNormal { scale } => {
                if x < 0.0 {
                    return f64::NEG_INFINITY;
                }
                let z = x / scale;
                core::f64::consts::LN_2 - 0.5 * z * z - scale.ln() - HALF_LN_2PI
            }
            Self::Exponential { rate } => {
                if x < 0.0 {
                    return f64::NEG_INFINITY;
                }
                rate.ln() - rate * x
            }
        }
    }

    /// Draw one exact independent sample strictly inside the marginal's support.
    pub fn sample(&self, rng: &mut Substream) -> f64 {
        match *self {
            Self::Normal { mean, sd } => mean + sd * rng.normal_f64(),
            Self::StudentT { mean, scale, df } => {
                let chi2 = sample_chi2(df, rng);
                mean + scale * rng.normal_f64() * (df / chi2).sqrt()
            }
            Self::Uniform { lo, hi } => lo + (hi - lo) * rng.uniform_f64(),
            Self::LogNormal { mu, sigma } => (mu + sigma * rng.normal_f64()).exp(),
            Self::HalfNormal { scale } => scale * rng.normal_f64().abs(),
            Self::Exponential { rate } => {
                let u = rng.uniform_f64().max(f64::MIN_POSITIVE);
                -u.ln() / rate
            }
        }
    }
}

/// Product block-prior defensive proposal (`q_def = prior`), unlocking Lean's
/// `cap_weight_bounded_likelihood` (`w <= L_max / lambda`) and eliminating out-of-support
/// defensive draws on constrained blocks (`F-4`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PriorDefensiveProposal {
    marginals: Vec<PriorMarginal>,
    scope: ProposalScope,
}

impl PriorDefensiveProposal {
    /// Construct a product block-prior defensive proposal from per-coordinate marginals.
    ///
    /// # Errors
    /// Returns [`SbiError::InvalidConfig`] if `marginals` is empty or any marginal is invalid.
    pub fn new(marginals: Vec<PriorMarginal>, scope: ProposalScope) -> Result<Self, SbiError> {
        if marginals.is_empty() {
            return Err(SbiError::InvalidConfig {
                detail: "PriorDefensiveProposal requires at least 1 marginal".to_owned(),
            });
        }
        for m in &marginals {
            m.validate()?;
        }
        Ok(Self { marginals, scope })
    }

    /// Reference to the per-coordinate prior marginals.
    #[must_use]
    pub fn marginals(&self) -> &[PriorMarginal] {
        &self.marginals
    }

    /// Exact normalized log-density `log p_prior(theta)` (`-inf` if outside support, `None` on
    /// dimension mismatch or NaN).
    #[must_use]
    pub fn eval_log_prob(&self, theta: &[f64]) -> Option<f64> {
        if theta.len() != self.marginals.len() || theta.iter().any(|x| x.is_nan()) {
            return None;
        }
        let mut lp = 0.0;
        for (m, &x) in self.marginals.iter().zip(theta.iter()) {
            let v = m.log_prob(x);
            if !v.is_finite() {
                return Some(f64::NEG_INFINITY);
            }
            lp += v;
        }
        Some(lp)
    }
}

impl ExternalProposalAdapter for PriorDefensiveProposal {
    fn dim(&self) -> usize {
        self.marginals.len()
    }

    fn scope(&self) -> ProposalScope {
        self.scope
    }

    fn sample(
        &self,
        n: usize,
        _context: ProposalContext<'_>,
        rng: &mut Substream,
    ) -> Result<Vec<Vec<f64>>, SbiError> {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.marginals.iter().map(|m| m.sample(rng)).collect());
        }
        Ok(out)
    }

    fn log_prob(&self, theta: &[f64], _context: ProposalContext<'_>) -> Option<f64> {
        self.eval_log_prob(theta)
    }

    fn trained_prior_log_prob(&self, theta: &[f64]) -> Option<f64> {
        self.eval_log_prob(theta)
    }
}

/// Defensive mixture component used inside [`crate::CapBlockProposal`]: either a heavy-tailed
/// diagonal [`StudentTDefensiveProposal`] (`w <= C / lambda`) or the exact block prior
/// [`PriorDefensiveProposal`] (`w <= L_max / lambda`, zero out-of-support draws).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum DefensiveComponent {
    /// Diagonal multivariate Student-$t_\nu$ defensive component.
    StudentT(StudentTDefensiveProposal),
    /// Exact block-prior defensive component (`F-4` / `cap_weight_bounded_likelihood`).
    Prior(PriorDefensiveProposal),
}

impl DefensiveComponent {
    /// Dimension of this defensive component.
    #[must_use]
    pub fn dim(&self) -> usize {
        match self {
            Self::StudentT(p) => p.dim(),
            Self::Prior(p) => p.dim(),
        }
    }

    /// Evaluate exact normalized `log q_def(theta)`.
    #[must_use]
    pub fn eval_log_prob(&self, theta: &[f64]) -> Option<f64> {
        match self {
            Self::StudentT(p) => p.eval_log_prob(theta),
            Self::Prior(p) => p.eval_log_prob(theta),
        }
    }

    /// Sample `n` independent draws from this defensive component.
    ///
    /// # Errors
    /// Propagates sampling errors from the underlying defensive proposal.
    pub fn sample(
        &self,
        n: usize,
        context: ProposalContext<'_>,
        rng: &mut Substream,
    ) -> Result<Vec<Vec<f64>>, SbiError> {
        match self {
            Self::StudentT(p) => p.sample(n, context, rng),
            Self::Prior(p) => p.sample(n, context, rng),
        }
    }
}

/// Defensive mixture proposal wrapping any primary adapter `A` with a full-support defensive
/// component `D` (prior or heavy-tailed Student-$t$) of weight `lambda in (0, 1]`:
///
/// `q_def(theta | c) = (1 - lambda) * q_primary(theta | c) + lambda * q_defensive(theta | c)`.
#[derive(Clone, Debug)]
pub struct DefensiveMixtureAdapter<A, D> {
    primary: A,
    defensive: D,
    lambda: f64,
}

impl<A: ExternalProposalAdapter, D: ExternalProposalAdapter> DefensiveMixtureAdapter<A, D> {
    /// Construct a defensive mixture with defensive weight `lambda` in `(0.0, 1.0]`.
    ///
    /// # Errors
    /// Returns [`SbiError::InvalidConfig`] if `lambda` is outside `(0, 1]` or dimensions differ.
    pub fn new(primary: A, defensive: D, lambda: f64) -> Result<Self, SbiError> {
        if !lambda.is_finite() || !(0.0..=1.0).contains(&lambda) || lambda == 0.0 {
            return Err(SbiError::InvalidConfig {
                detail: format!("defensive mixture weight lambda must be in (0, 1], got {lambda}"),
            });
        }
        if primary.dim() != defensive.dim() {
            return Err(SbiError::DimensionMismatch {
                expected: primary.dim(),
                actual: defensive.dim(),
            });
        }
        Ok(Self {
            primary,
            defensive,
            lambda,
        })
    }

    /// Defensive component weight `lambda`.
    #[must_use]
    pub const fn lambda(&self) -> f64 {
        self.lambda
    }

    /// Reference to the wrapped primary proposal.
    #[must_use]
    pub const fn primary(&self) -> &A {
        &self.primary
    }

    /// Reference to the defensive component proposal.
    #[must_use]
    pub const fn defensive(&self) -> &D {
        &self.defensive
    }
}

impl<A: ExternalProposalAdapter, D: ExternalProposalAdapter> ExternalProposalAdapter
    for DefensiveMixtureAdapter<A, D>
{
    fn dim(&self) -> usize {
        self.primary.dim()
    }

    fn scope(&self) -> ProposalScope {
        self.primary.scope()
    }

    fn sample(
        &self,
        n: usize,
        context: ProposalContext<'_>,
        rng: &mut Substream,
    ) -> Result<Vec<Vec<f64>>, SbiError> {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let u = rng.uniform_f64();
            let draw = if u < self.lambda {
                self.defensive.sample(1, context, rng)?
            } else {
                self.primary.sample(1, context, rng)?
            };
            out.extend(draw);
        }
        Ok(out)
    }

    fn log_prob(&self, theta: &[f64], context: ProposalContext<'_>) -> Option<f64> {
        let lp_def = self.defensive.log_prob(theta, context)?;
        if (self.lambda - 1.0).abs() <= f64::EPSILON {
            return Some(lp_def);
        }
        let lp_prim = self.primary.log_prob(theta, context)?;
        let term_p = (1.0 - self.lambda).ln() + lp_prim;
        let term_d = self.lambda.ln() + lp_def;
        Some(log_add_exp(term_p, term_d))
    }

    fn log_prob_batch(
        &self,
        thetas: &[Vec<f64>],
        context: ProposalContext<'_>,
    ) -> Option<Vec<f64>> {
        let lp_defs = self.defensive.log_prob_batch(thetas, context)?;
        if (self.lambda - 1.0).abs() <= f64::EPSILON {
            return Some(lp_defs);
        }
        let lp_prims = self.primary.log_prob_batch(thetas, context)?;
        let log_1m_lam = (1.0 - self.lambda).ln();
        let log_lam = self.lambda.ln();
        let mut out = Vec::with_capacity(thetas.len());
        for (lp_p, lp_d) in lp_prims.into_iter().zip(lp_defs) {
            out.push(log_add_exp(log_1m_lam + lp_p, log_lam + lp_d));
        }
        Some(out)
    }

    fn trained_prior_log_prob(&self, theta: &[f64]) -> Option<f64> {
        self.primary
            .trained_prior_log_prob(theta)
            .or_else(|| self.defensive.trained_prior_log_prob(theta))
    }
}

/// Epistemic evidence tier for amortized / likelihood-free SBI outputs (`T4`/`T5`).
///
/// Strictly separated from exact `T0`/`T1`/`T2` [`numenomics_core::result::InferenceResult`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SbiEvidenceTier {
    /// `T4`: Dataset-local `LC2ST` and finite-sample split-conformal calibration passed.
    T4LocalCalibrated,
    /// `T5`: Amortized / unverified posterior draws (calibration failed, OOD detected, or skipped).
    T5AmortizedUnverified,
}

/// Strictly typed amortized SBI result (`T4`/`T5`), non-interchangeable with exact `T2`
/// [`numenomics_core::result::InferenceResult`].
///
/// By construction, `can_report_evidence` is ALWAYS `false`: likelihood-free / amortized
/// surrogates never fabricate normalizing-constant evidence claims.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SbiAmortizedResult {
    /// Posterior draws `[n_draws][dim]`.
    pub draws: Vec<Vec<f64>>,
    /// Epistemic tier (`T4LocalCalibrated` or `T5AmortizedUnverified`).
    pub tier: SbiEvidenceTier,
    /// Dataset-local `LC2ST` discrepancy statistic at `y_obs`.
    pub lc2st_stat: f64,
    /// Dataset-local `LC2ST` permutation $p$-value at `y_obs`.
    pub lc2st_p_value: f64,
    /// Split-conformal nonconformity threshold at level `1 - conformal_alpha`.
    pub conformal_threshold: f64,
    /// Miscoverage level `alpha` in `(0, 1)`.
    pub conformal_alpha: f64,
    /// Variance of `q_psi`-vs-`r_omega` log-ratio discrepancy at `y_obs` (OOD diagnostic).
    pub ood_ratio_var: f64,
    /// Detailed calibration and sharpness report.
    pub calibration: CalibrationReport,
    /// Structured provenance notes.
    pub notes: Vec<String>,
}

impl SbiAmortizedResult {
    /// Construct a validated [`SbiAmortizedResult`], enforcing `can_report_evidence = false`.
    ///
    /// # Errors
    /// Returns [`SbiError::InvalidConfig`] if `draws` is empty, ragged, or `conformal_alpha` is
    /// outside `(0, 1)`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        draws: Vec<Vec<f64>>,
        tier: SbiEvidenceTier,
        lc2st_stat: f64,
        lc2st_p_value: f64,
        conformal_threshold: f64,
        conformal_alpha: f64,
        ood_ratio_var: f64,
        calibration: CalibrationReport,
        notes: Vec<String>,
    ) -> Result<Self, SbiError> {
        let Some(first) = draws.first() else {
            return Err(SbiError::InsufficientData {
                detail: "SbiAmortizedResult requires at least one posterior draw".to_owned(),
            });
        };
        let dim = first.len();
        if dim == 0 || draws.iter().any(|row| row.len() != dim) {
            return Err(SbiError::InvalidConfig {
                detail: "all posterior draws must be non-empty and share the same dimension"
                    .to_owned(),
            });
        }
        if !conformal_alpha.is_finite()
            || !(0.0..1.0).contains(&conformal_alpha)
            || conformal_alpha == 0.0
        {
            return Err(SbiError::InvalidConfig {
                detail: format!("conformal_alpha must lie in (0, 1), got {conformal_alpha}"),
            });
        }
        Ok(Self {
            draws,
            tier,
            lc2st_stat,
            lc2st_p_value,
            conformal_threshold,
            conformal_alpha,
            ood_ratio_var,
            calibration,
            notes,
        })
    }

    /// Always returns `false`: amortized SBI results cannot report marginal evidence.
    #[must_use]
    pub const fn can_report_evidence(&self) -> bool {
        false
    }

    /// Number of posterior draws.
    #[must_use]
    pub fn n_draws(&self) -> usize {
        self.draws.len()
    }

    /// Parameter dimension.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.draws.first().map_or(0, Vec::len)
    }
}

/// Output of the zero-magic-number break-even amortization decision rule.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AmortizationDecision {
    /// `true` iff training an amortizer strictly lowers expected total compute cost.
    pub should_train: bool,
    /// Minimum reuse count `R* = C_train / (C_cold - C_amort)` required to break even
    /// (`f64::INFINITY` if `C_amort >= C_cold`).
    pub break_even_reuse: f64,
    /// Predicted net compute savings `R * C_cold - (C_train + R * C_amort)` (negative if loss).
    pub predicted_savings: f64,
    /// Per-query compute savings `C_cold - C_amort`.
    pub per_query_gain: f64,
}

/// Zero-magic-number break-even amortization budget rule:
///
/// Train an amortizer iff `C_train + R * C_amort < R * C_cold`, i.e.,
/// `R > C_train / (C_cold - C_amort)` with `C_cold > C_amort`.
#[must_use]
pub fn should_train_amortizer(
    c_train: f64,
    c_cold: f64,
    c_amort: f64,
    expected_reuse_r: f64,
) -> AmortizationDecision {
    if !c_train.is_finite()
        || !c_cold.is_finite()
        || !c_amort.is_finite()
        || !expected_reuse_r.is_finite()
        || c_train < 0.0
        || c_cold < 0.0
        || c_amort < 0.0
        || expected_reuse_r <= 0.0
    {
        return AmortizationDecision {
            should_train: false,
            break_even_reuse: f64::INFINITY,
            predicted_savings: 0.0,
            per_query_gain: 0.0,
        };
    }
    let per_query_gain = c_cold - c_amort;
    if per_query_gain <= 0.0 {
        return AmortizationDecision {
            should_train: false,
            break_even_reuse: f64::INFINITY,
            predicted_savings: expected_reuse_r * per_query_gain - c_train,
            per_query_gain,
        };
    }
    let break_even_reuse = c_train / per_query_gain;
    let predicted_savings = expected_reuse_r * per_query_gain - c_train;
    AmortizationDecision {
        should_train: predicted_savings > 0.0,
        break_even_reuse,
        predicted_savings,
        per_query_gain,
    }
}

/// Zero-magic-number marginal training stopping rule:
///
/// Stop training once the expected downstream compute saved by the latest loss reduction
/// (`expected_reuse_r * cost_per_nat_saved * delta_loss`) no longer exceeds `marginal_train_cost`.
#[must_use]
pub fn should_stop_training(
    delta_loss: f64,
    marginal_train_cost: f64,
    expected_reuse_r: f64,
    cost_per_nat_saved: f64,
) -> bool {
    if !delta_loss.is_finite()
        || !marginal_train_cost.is_finite()
        || !expected_reuse_r.is_finite()
        || !cost_per_nat_saved.is_finite()
        || delta_loss <= 0.0
        || expected_reuse_r <= 0.0
        || cost_per_nat_saved <= 0.0
    {
        return true;
    }
    let expected_marginal_savings = expected_reuse_r * cost_per_nat_saved * delta_loss;
    expected_marginal_savings <= marginal_train_cost
}
