//! External proposal adapters, defensive mixtures, strict `T4`/`T5` SBI typestate outputs,
//! and zero-magic-number amortization budget laws.

use core::f64::consts::PI;

use numenomics_core::rng::Substream;
use serde::{Deserialize, Serialize};

use crate::SbiError;
use crate::calibration::CalibrationReport;
use crate::nn::{ln_gamma, log_add_exp, sample_chi2};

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

    /// Evaluate the training prior `log p_train(theta)` under which this proposal was trained,
    /// or `None` if prior-free or unspecified.
    fn trained_prior_log_prob(&self, theta: &[f64]) -> Option<f64>;
}

/// Full-support diagonal multivariate Student-$t_\nu(\mu, \text{diag}(\sigma^2))$ defensive proposal.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StudentTDefensiveProposal {
    mean: Vec<f64>,
    scale: Vec<f64>,
    df: f64,
    scope: ProposalScope,
}

impl StudentTDefensiveProposal {
    /// Construct a diagonal multivariate Student-$t_\nu$ defensive proposal.
    ///
    /// # Errors
    /// Returns [`SbiError::InvalidConfig`] if dimensions are empty/mismatched, `df <= 0`,
    /// or any scale is non-positive/non-finite.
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
        Ok(Self {
            mean,
            scale,
            df,
            scope,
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
    #[allow(clippy::cast_precision_loss)]
    pub fn eval_log_prob(&self, theta: &[f64]) -> Option<f64> {
        let d = self.mean.len();
        if theta.len() != d || theta.iter().any(|x| !x.is_finite()) {
            return None;
        }
        let d_f = d as f64;
        let mut sq_mahal = 0.0;
        let mut log_det = 0.0;
        for j in 0..d {
            let z = (theta[j] - self.mean[j]) / self.scale[j];
            sq_mahal += z * z;
            log_det += self.scale[j].ln();
        }
        let log_norm = ln_gamma(f64::midpoint(self.df, d_f))
            - ln_gamma(0.5 * self.df)
            - 0.5 * d_f * (self.df * PI).ln()
            - log_det;
        Some(log_norm - f64::midpoint(self.df, d_f) * (sq_mahal / self.df).ln_1p())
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
    /// Structurally enforced `false` — amortized SBI outputs cannot report marginal evidence `Z`.
    pub can_report_evidence: bool,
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
            can_report_evidence: false,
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
