//! Pass 4 dense Gaussian Process structural matcher, strict 5-point Lean certifier
//! (`NumenomicsPPL.denseGp_sound`), certified elimination, decline diagnostics, and
//! reference-math verification helpers (`Numenomics/numenomics#186`).
//!
//! # Soundness Gate (`pudding#149`)
//! Certified Pass 4 dense GP elimination is enabled ONLY for models passing all 5 points of
//! Astra+Opus's formally proved `NumenomicsPPL.denseGp_sound` contract:
//! 1. Strictly positive, finite, scalar, `Stage::Data` jitter strictly outside amplitude
//!    (`K = α² R_ℓ + j I`), independent of `θ`.
//! 2. Certified Lean subset: centered RBF kernel, `Stage::Data` inputs `X` (`Real[N]` or
//!    `Real[N, D]`) and observations `y` (`Real[N]`), 1 observation per latent row (`H = I`,
//!    unmodified, no offsets/scales), and scalar observation noise `σ > 0`.
//! 3. Non-deduplicating Matheron conditional draw reconstruction (`NumenomicsPPL.DenseGp.matheron_map`).
//! 4. Jitter `j` and noise `σ` kept strictly separate (never folded into `σ² + j`).
//! 5. Exact amplitude gradient `∂_α C = 2 α R_ℓ = 2 K_signal / α` excluding jitter.
//!
//! Broader structural GP patterns matched by [`analyze_dense_gp`] outside this Lean-proved subset
//! cleanly decline certification with explicit [`DenseGpCertDeclineReason`] diagnostics and never
//! emit an unproved [`numenomics_cert::CertWitness::DenseGp`].

#![forbid(unsafe_code)]

use crate::logquad::{
    collect_expr_vars, expr_uses_var, factor_uses_var, is_positive_expr, is_provably_positive_expr,
    support_bounds_use_var,
};
pub use numenomics_cert::RULE_DENSE_GP_MARGINAL;
use numenomics_cert::{
    CertError, CertWitness, DenseGpWitness, KERNEL_DENSE_GP_MARGINAL, KERNEL_DENSE_GP_MATHERON,
    RewriteCertificate, THEOREM_DENSE_GP_MARGINAL, emit_dense_gp_positivity_cert,
    verify_certificate,
};
use numenomics_model::{
    Atom, Constrained, Decision, DecisionStatus, Density, DimId, DistFamily, DistModifier, Dtype,
    Evidence, ExprId, ExprKind, Factor, FactorId, FactorKind, FactorRole, GpKernel, Kernel,
    KernelId, KernelKind, LinOp, Literal, MapOp, PotentialRole, PsdStatus, Rewrite, RuleId,
    SourceSpan, Stage, Support, VarId,
};
use std::collections::BTreeSet;
use std::fmt;

/// Summary of the covariance structure on a centered `mv_normal(mu, K)` prior.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DenseGpKernelSummary {
    /// Built-in [`GpKernel`] families discovered inside `K` (in AST traversal order).
    pub kernels: Vec<GpKernel>,
    /// `true` iff `K` includes a top-level additive diagonal/white-noise jitter term
    /// whose diagonal entries are algebraically positive (`K_0 = K_theta(X, X) + j * I`).
    pub has_additive_positive_jitter: bool,
    /// Structural PSD/PD status inferred from [`LinOp::structural_psd`] when `K` is a `LinOp`.
    pub psd_status: PsdStatus,
}

/// Recognized latent Gaussian Process prior parameterization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DenseGpPriorForm {
    /// Centered covariance prior `f: real[N] ~ mv_normal(mu, K)`.
    CenteredCovariance {
        /// Prior factor ID in the density.
        prior_factor: FactorId,
        /// Prior mean expression `mu` (scalar or `[N]`).
        mean: ExprId,
        /// Prior covariance matrix / `LinOp` expression `K` of shape `[N, N]`.
        covariance: ExprId,
        /// Structural kernel / jitter / PSD summary of `K`.
        kernel_summary: DenseGpKernelSummary,
    },
    /// Centered Cholesky prior `f: real[N] ~ mv_normal_chol(mu, L)`.
    CenteredCholesky {
        /// Prior factor ID in the density.
        prior_factor: FactorId,
        /// Prior mean expression `mu` (scalar or `[N]`).
        mean: ExprId,
        /// Lower-triangular Cholesky factor expression `L` of shape `[N, N]` (`K = L L^T`).
        chol_factor: ExprId,
    },
    /// Non-centered Cholesky prior `z: real[N] ~ normal(0, 1)` with `f = mu + L @ z` (or `L @ z`).
    NonCenteredCholesky {
        /// Standard-normal prior factor ID on `z`.
        prior_factor: FactorId,
        /// Optional prior mean expression `mu` (`None` means zero mean).
        mean: Option<ExprId>,
        /// Lower-triangular Cholesky factor expression `L` of shape `[N, N]` (`K = L L^T`).
        chol_factor: ExprId,
        /// Optional deterministic variable `f = mu + L @ z` aliasing the GP vector.
        latent_alias: Option<VarId>,
        /// Deterministic variables that depend solely on `z` and can be pruned upon elimination.
        pruned_det_vars: Vec<VarId>,
    },
}

impl DenseGpPriorForm {
    /// Returns the prior factor ID in `pre`.
    #[must_use]
    pub const fn prior_factor(&self) -> FactorId {
        match self {
            Self::CenteredCovariance { prior_factor, .. }
            | Self::CenteredCholesky { prior_factor, .. }
            | Self::NonCenteredCholesky { prior_factor, .. } => *prior_factor,
        }
    }

    /// Returns the covariance (`K`) or Cholesky (`L`) expression defining the GP prior.
    #[must_use]
    pub const fn covariance_or_chol_expr(&self) -> ExprId {
        match self {
            Self::CenteredCovariance { covariance, .. } => *covariance,
            Self::CenteredCholesky { chol_factor, .. }
            | Self::NonCenteredCholesky { chol_factor, .. } => *chol_factor,
        }
    }

    /// Returns the prior mean expression if explicitly present (`None` means zero mean).
    #[must_use]
    pub const fn mean_expr(&self) -> Option<ExprId> {
        match self {
            Self::CenteredCovariance { mean, .. } | Self::CenteredCholesky { mean, .. } => {
                Some(*mean)
            }
            Self::NonCenteredCholesky { mean, .. } => *mean,
        }
    }

    /// Short human-readable label for diagnostics.
    #[must_use]
    pub const fn label(&self) -> &'static str {
        match self {
            Self::CenteredCovariance { .. } => "centered mv_normal(mu, K)",
            Self::CenteredCholesky { .. } => "centered mv_normal_chol(mu, L)",
            Self::NonCenteredCholesky { .. } => "non-centered f = L @ z",
        }
    }
}

/// How a scalar plated `normal(...)` observation indexes or projects the latent GP vector `f`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DenseGpObsIndex {
    /// Direct 1-to-1 plate `y[i] ~ normal(a[i] + s * f[i], sigma)` (`H = s * I`).
    DirectPlate,
    /// Indexed gather `y[i] ~ normal(a[i] + s * f[idx[i]], sigma)` via `idx: index[N][Obs]`.
    IndexedMap {
        /// Observation plate dimension (`Obs`).
        obs_dim: DimId,
        /// Data variable ID of the typed index map `idx`.
        index_map_var: VarId,
    },
    /// General linear observation matrix `y[i] ~ normal(a[i] + s * (H @ f)[i], sigma)`
    /// or `dot(H[i], f)` where `H: real[Obs, N]` is independent of `f`.
    LinearProjection {
        /// Matrix expression `H` of shape `[Obs, N]`.
        design_expr: ExprId,
    },
}

/// Structural classification of a single conjugate Gaussian observation likelihood on `f`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DenseGpObsKind {
    /// Plated scalar Gaussian likelihood `y[i] ~ normal(a[i] + (H f)[i], sigma[i])`,
    /// optionally carrying a `Stage::Data` `| mi(mask)` missingness indicator.
    ScalarNormal {
        /// Observation plate dimension.
        obs_dim: DimId,
        /// Linear observation operator / indexing mode (`H = I`, `f[idx[i]]`, or `H @ f`).
        obs_index: DenseGpObsIndex,
        /// Observation standard deviation expression `sigma` (strictly positive, independent of `f`).
        obs_sd: ExprId,
        /// `true` if `obs_sd` varies across `obs_dim` (heteroscedastic); `false` if shared scalar.
        is_heteroscedastic: bool,
        /// Optional `Stage::Data` missingness mask from `| mi(mask)`.
        missing_mask: Option<ExprId>,
    },
    /// Joint multivariate Gaussian likelihood `y ~ mv_normal(a + H @ f, R)` or
    /// `y ~ mv_normal_chol(a + H @ f, L_R)` with (possibly non-diagonal) noise `R` independent of `f`.
    MultivariateNormal {
        /// Observation vector dimension.
        obs_dim: DimId,
        /// Optional observation matrix `H` of shape `[obs_dim, N]` (`None` means `H = I`).
        design_expr: Option<ExprId>,
        /// Noise covariance `R` or Cholesky factor `L_R` of shape `[obs_dim, obs_dim]`.
        noise_matrix: ExprId,
        /// `true` for `mv_normal_chol`, `false` for `mv_normal`.
        is_cholesky: bool,
    },
}

/// One matched conjugate Gaussian observation factor consuming a latent GP vector `f`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DenseGpObsSite {
    /// Factor ID of the observed Gaussian likelihood in `pre`.
    pub factor_id: FactorId,
    /// Observed response data variable ID (`y`).
    pub obs_var: VarId,
    /// Observed response data variable name.
    pub obs_var_name: String,
    /// Additive offset terms `(negated, expr)` summed into `a` (empty means `a = 0`).
    pub offsets: Vec<(bool, ExprId)>,
    /// Optional multiplicative scalar/row-wise slope `s` (`None` means `s = 1.0`).
    pub scale: Option<ExprId>,
    /// If `true`, the linear contribution of `f` is negated (`-s * (H f)`).
    pub negate_scale: bool,
    /// Observation family, operator `H`, and noise specification.
    pub kind: DenseGpObsKind,
    /// Source span of the observation factor.
    pub span: SourceSpan,
}

/// Structurally matched dense Gaussian Process block ready for future certified elimination.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DenseGpMatch {
    /// Latent state variable ID (`f` for centered, `z` for non-centered).
    pub latent_var: VarId,
    /// User-facing name of `latent_var`.
    pub latent_name: String,
    /// Optional deterministic alias `f = mu + L @ z` for non-centered models.
    pub latent_alias: Option<VarId>,
    /// Dimension `N` of the latent GP vector.
    pub latent_dim: DimId,
    /// User-facing name of `latent_dim`.
    pub latent_dim_name: String,
    /// Recognized prior parameterization (`mv_normal`, `mv_normal_chol`, or non-centered `L @ z`).
    pub prior: DenseGpPriorForm,
    /// Primary covariance (`K`) or Cholesky (`L`) kernel expression.
    pub covariance_expr: ExprId,
    /// Matched conjugate Gaussian observation sites consuming this latent GP.
    pub obs_sites: Vec<DenseGpObsSite>,
    /// All factors captured by this GP block (prior factor + observation factors).
    pub captured_factors: Vec<FactorId>,
    /// All remaining factors in the density (guaranteed independent of `latent_var`).
    pub surviving_factors: Vec<FactorId>,
    /// Exact set of hyperparameter `state_vars` IDs depended upon by prior and observations.
    pub hyperparameter_deps: BTreeSet<VarId>,
    /// Exact set of `data_vars` IDs depended upon by prior and observations (e.g. `x`, `y`, `idx`, `H`).
    pub data_deps: BTreeSet<VarId>,
    /// Merged source span covering the prior and all captured observation sites.
    pub span: SourceSpan,
}

/// Explicit structural reason why a candidate dense GP block was declined.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DenseGpDeclineReason {
    /// Latent GP variable carries a bounded/constrained support (e.g. `positive[N]`, `interval`).
    NonRealLatentSupport {
        /// Declared support that violates unconstrained `R^N` Gaussian marginalization.
        support: Support,
    },
    /// Prior factor carries a distribution modifier (`trunc`, `cens`, `weight`, or `mi`).
    PriorModifierPresent {
        /// Prior factor ID carrying the modifier.
        factor_id: FactorId,
    },
    /// Prior mean `mu` or covariance/Cholesky `K`/`L` depends on the latent GP variable itself (cyclic).
    CyclicPriorDependency {
        /// Prior factor ID with self-referential parameters.
        factor_id: FactorId,
    },
    /// Latent GP variable appears in another variable's support bounds.
    SupportBoundDependency,
    /// Latent GP prior has no observation factors consuming it.
    MissingObservationSite,
    /// Observation factor uses a non-Gaussian likelihood family (e.g. `bernoulli_logit`, `poisson_log`).
    NonGaussianObservation {
        /// Non-Gaussian observation factor ID.
        factor_id: FactorId,
        /// Observed distribution family that broke conjugacy.
        family: DistFamily,
    },
    /// Gaussian observation mean depends nonlinearly on the latent GP vector (e.g. `exp(f)`).
    NonlinearObservationMean {
        /// Observation factor ID with nonlinear mean expression.
        factor_id: FactorId,
    },
    /// Observation noise (`sigma` or noise covariance `R`/`L_R`) depends on the latent GP vector.
    LatentDependentObsNoise {
        /// Observation factor ID with latent-dependent noise.
        factor_id: FactorId,
    },
    /// Observation noise scale `sigma` could not be algebraically proved strictly positive.
    NonPositiveObsNoise {
        /// Observation factor ID with unproved scale positivity.
        factor_id: FactorId,
    },
    /// Observation factor carries a modifier other than a `Stage::Data` `| mi(mask)` independent of `f`.
    UnsupportedObsModifier {
        /// Observation factor ID carrying the unsupported modifier.
        factor_id: FactorId,
    },
    /// Latent GP variable leaks into an uncaptured factor (e.g. custom `potential`, secondary prior,
    /// `LogQuad`/`Table`, or observed response value).
    LeakedIntoUncapturedFactor {
        /// Factor ID where the latent variable leaked.
        factor_id: FactorId,
        /// Short explanation of the leaking factor kind.
        detail: String,
    },
}

impl fmt::Display for DenseGpDeclineReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonRealLatentSupport { support } => {
                write!(
                    f,
                    "latent GP variable has non-Real constrained support ({support:?}); exact marginalization requires unconstrained R^N"
                )
            }
            Self::PriorModifierPresent { factor_id } => {
                write!(
                    f,
                    "prior factor f{} carries a distribution modifier (trunc/cens/weight/mi)",
                    factor_id.0
                )
            }
            Self::CyclicPriorDependency { factor_id } => {
                write!(
                    f,
                    "prior factor f{} covariance/Cholesky/mean depends cyclically on the latent GP vector itself",
                    factor_id.0
                )
            }
            Self::SupportBoundDependency => {
                write!(
                    f,
                    "latent GP variable is referenced in another variable's support bounds"
                )
            }
            Self::MissingObservationSite => {
                write!(f, "latent GP prior has no conjugate observation factor")
            }
            Self::NonGaussianObservation { factor_id, family } => {
                write!(
                    f,
                    "observation factor f{} uses non-Gaussian likelihood `{}`",
                    factor_id.0,
                    family.as_str()
                )
            }
            Self::NonlinearObservationMean { factor_id } => {
                write!(
                    f,
                    "observation factor f{} mean depends nonlinearly on the latent GP vector",
                    factor_id.0
                )
            }
            Self::LatentDependentObsNoise { factor_id } => {
                write!(
                    f,
                    "observation factor f{} noise scale/covariance depends on the latent GP vector",
                    factor_id.0
                )
            }
            Self::NonPositiveObsNoise { factor_id } => {
                write!(
                    f,
                    "observation factor f{} noise scale could not be algebraically proved strictly positive",
                    factor_id.0
                )
            }
            Self::UnsupportedObsModifier { factor_id } => {
                write!(
                    f,
                    "observation factor f{} carries an unsupported modifier (only Stage::Data `| mi(mask)` independent of latent is permitted)",
                    factor_id.0
                )
            }
            Self::LeakedIntoUncapturedFactor { factor_id, detail } => {
                write!(
                    f,
                    "latent GP variable leaks into uncaptured factor f{} ({detail})",
                    factor_id.0
                )
            }
        }
    }
}

/// Diagnostic record for a candidate GP latent block rejected by [`analyze_dense_gp`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DenseGpDecline {
    /// Candidate latent state variable ID.
    pub latent_var: VarId,
    /// Candidate latent state variable name.
    pub latent_name: String,
    /// Dimension `N` of the candidate latent GP vector.
    pub latent_dim: DimId,
    /// Explicit structural reason for declining the candidate.
    pub reason: DenseGpDeclineReason,
    /// Source span of the candidate declaration or offending factor.
    pub span: SourceSpan,
}

/// Aggregate result of read-only Pass 4 dense GP structural discovery on a [`Density<Constrained>`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DenseGpAnalysis {
    /// Cleanly matched dense GP blocks eligible for exact marginalization + Matheron reconstruction.
    pub matches: Vec<DenseGpMatch>,
    /// Candidate GP blocks declined with explicit structural diagnostics.
    pub declines: Vec<DenseGpDecline>,
}

impl DenseGpAnalysis {
    /// Converts discovery findings into Pass 4 [`Decision`] records for `explain()` reporting.
    ///
    /// Declined structural candidates emit [`DecisionStatus::Refused`]; any remaining matched
    /// blocks that were NOT certified under [`THEOREM_DENSE_GP_MARGINAL`] emit explicit
    /// [`DecisionStatus::Refused`] certification-contract diagnostics explaining which of the
    /// 5 `pudding#149` Lean soundness conditions declined certification.
    #[must_use]
    pub fn to_decisions(&self) -> Vec<Decision> {
        let mut out = Vec::with_capacity(self.matches.len() + self.declines.len());
        for m in &self.matches {
            out.push(Decision {
                pass: 4,
                rule: RuleId::new(RULE_DENSE_GP_MARGINAL),
                status: DecisionStatus::Skipped,
                reason: format!(
                    "{}[{}]: matched {} with {} conjugate observation site(s) and {} hyperparameter dep(s) (outside certified NumenomicsPPL.denseGp_sound subset)",
                    m.latent_name,
                    m.latent_dim_name,
                    m.prior.label(),
                    m.obs_sites.len(),
                    m.hyperparameter_deps.len(),
                ),
                spans: vec![m.span],
                predicted_cost: None,
            });
        }
        for dec in &self.declines {
            out.push(Decision {
                pass: 4,
                rule: RuleId::new(RULE_DENSE_GP_MARGINAL),
                status: DecisionStatus::Refused,
                reason: format!("{}: declined: {}", dec.latent_name, dec.reason),
                spans: vec![dec.span],
                predicted_cost: None,
            });
        }
        out
    }
}

/// Explicit reason why a structurally matched dense GP fell outside the Lean-proved
/// `NumenomicsPPL.denseGp_sound` (`pudding#149`) subset and cleanly declined certification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DenseGpCertDeclineReason {
    /// Prior is not a centered covariance `mv_normal(m, K)` (e.g., `mv_normal_chol` or non-centered `L @ z`).
    PriorNotCenteredCovariance {
        /// Human-readable prior form label.
        prior_label: &'static str,
    },
    /// Prior covariance is not top-level `rbf(X, alpha, ell) + diag(j, N)` outside amplitude.
    NonRbfOrMissingOutsideJitter,
    /// Jitter is not strictly positive, finite, scalar, and `Stage::Data` independent of `θ`.
    InvalidJitter {
        /// Specific contract violation detail.
        detail: String,
    },
    /// Kernel inputs `X` are not `Stage::Data` `Real[N]` or `Real[N, D]`.
    NonDataStageInputs,
    /// Prior mean `m` has unsupported shape or contains free plate indices.
    InvalidPriorMean,
    /// RBF hyperparameter (`alpha` or `ell`) is not a plate-free algebraically positive scalar.
    NonPositiveScalarHyperparameter {
        /// Name of the offending hyperparameter (`"alpha"` or `"ell"`).
        param: &'static str,
    },
    /// Multiple observation factors attached to `f` (`DenseGp.lean` certifies 1 observation factor).
    MultipleObservationSites {
        /// Number of observation factors found.
        count: usize,
    },
    /// Observation is not unmodified 1-to-1 `y[i] ~ normal(f[i], sigma)` (`H = I`, zero offset, unit slope).
    NonDirectIdentityObservation {
        /// Specific contract violation detail.
        detail: String,
    },
    /// Observation noise `sigma` is heteroscedastic or non-scalar.
    NonScalarObsNoise,
    /// A deterministic variable references the latent GP vector `f`.
    DeterministicVarLeak,
}

impl fmt::Display for DenseGpCertDeclineReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PriorNotCenteredCovariance { prior_label } => write!(
                f,
                "prior form `{prior_label}` is outside the Lean-proved NumenomicsPPL.denseGp_sound centered RBF subset"
            ),
            Self::NonRbfOrMissingOutsideJitter => write!(
                f,
                "prior covariance must be top-level `rbf(X, alpha, ell) + diag(j, N)` strictly outside amplitude (rejects non-RBF kernels, zero jitter, and α²(R_ℓ + j I))"
            ),
            Self::InvalidJitter { detail } => {
                write!(f, "jitter violates Lean contract: {detail}")
            }
            Self::NonDataStageInputs => {
                write!(
                    f,
                    "kernel inputs X must be Stage::Data Real[N] or Real[N, D]"
                )
            }
            Self::InvalidPriorMean => {
                write!(
                    f,
                    "prior mean m must be plate-free with scalar or [N] shape"
                )
            }
            Self::NonPositiveScalarHyperparameter { param } => {
                write!(
                    f,
                    "RBF hyperparameter `{param}` must be a plate-free algebraically positive scalar"
                )
            }
            Self::MultipleObservationSites { count } => write!(
                f,
                "found {count} observation factors; NumenomicsPPL.denseGp_sound certifies 1 observation factor per latent GP"
            ),
            Self::NonDirectIdentityObservation { detail } => write!(
                f,
                "observation site violates 1-to-1 H = I Lean contract: {detail}"
            ),
            Self::NonScalarObsNoise => write!(
                f,
                "observation noise must be a scalar σ > 0 (heteroscedastic/vector noise is outside NumenomicsPPL.denseGp_sound)"
            ),
            Self::DeterministicVarLeak => {
                write!(
                    f,
                    "latent GP vector is referenced by a deterministic variable"
                )
            }
        }
    }
}

/// Certification-decline diagnostic for a candidate GP block that matched structurally
/// but fell outside the Lean-proved `NumenomicsPPL.denseGp_sound` subset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DenseGpCertDecline {
    /// Candidate latent state variable ID.
    pub latent_var: VarId,
    /// Candidate latent state variable name.
    pub latent_name: String,
    /// Dimension `N` of the candidate latent GP vector.
    pub latent_dim: DimId,
    /// Explicit Lean soundness contract decline reason.
    pub reason: DenseGpCertDeclineReason,
    /// Source span of the candidate GP block.
    pub span: SourceSpan,
}

/// Certified Pass 4 dense RBF GP elimination record backed by [`THEOREM_DENSE_GP_MARGINAL`]
/// and non-deduplicating Matheron reconstruction (`Numenomics/numenomics#186`).
#[derive(Debug, Clone)]
pub struct DenseGpElimination {
    /// Eliminated latent GP variable name (e.g. `"f"`).
    pub eliminated_name: String,
    /// Eliminated latent GP variable ID.
    pub eliminated_var: VarId,
    /// Latent GP dimension name (e.g. `"N"`).
    pub latent_dim_name: String,
    /// Latent GP dimension ID.
    pub latent_dim: DimId,
    /// Prior factor ID in `pre`.
    pub prior_factor_id: FactorId,
    /// Observation factor ID in `pre`.
    pub obs_factor_id: FactorId,
    /// Prior mean expression `m(θ)`.
    pub prior_mean: ExprId,
    /// Prior covariance expression `K`.
    pub prior_covariance: ExprId,
    /// `Stage::Data` input matrix/vector expression `X`.
    pub inputs_expr: ExprId,
    /// Data variable name of `X` in `BoundData::reals`.
    pub inputs_name: String,
    /// Scalar RBF amplitude expression `alpha`.
    pub amplitude_expr: ExprId,
    /// Scalar RBF length-scale expression `ell`.
    pub lengthscale_expr: ExprId,
    /// Strictly positive scalar `Stage::Data` jitter expression `j` (never folded into `obs_sd`).
    pub jitter_expr: ExprId,
    /// Observed response data variable ID `y`.
    pub obs_var: VarId,
    /// Observed response data variable name `y`.
    pub obs_var_name: String,
    /// Scalar observation noise standard deviation expression `sigma`.
    pub obs_sd: ExprId,
    /// Replacement marginal factor ID in `post`.
    pub marginal_factor_id: FactorId,
    /// Certified Matheron reconstruction expression in `post.exprs`.
    pub reconstruct_matheron: ExprId,
    /// Replay-verified rewrite certificate (`CertWitness::DenseGp` + Tono positivity proof).
    pub certificate: RewriteCertificate,
    /// Proof-carrying rewrite (`Density<Constrained> -> Density<Constrained>`).
    pub rewrite: Rewrite<Constrained, Constrained>,
}

struct CertifiedDenseGpSpec {
    prior_factor_id: FactorId,
    obs_factor_id: FactorId,
    prior_mean: ExprId,
    prior_covariance: ExprId,
    inputs_expr: ExprId,
    inputs_name: String,
    amplitude_expr: ExprId,
    lengthscale_expr: ExprId,
    jitter_expr: ExprId,
    obs_var: VarId,
    obs_var_name: String,
    obs_sd: ExprId,
}

/// Checks whether a structurally matched [`DenseGpMatch`] satisfies EVERY point of
/// Astra+Opus's 5-point Lean 4 soundness contract (`NumenomicsPPL.denseGp_sound`).
#[allow(clippy::too_many_lines)]
fn check_lean_cert_contract(
    d: &Density<Constrained>,
    matched: &DenseGpMatch,
) -> Result<CertifiedDenseGpSpec, DenseGpCertDeclineReason> {
    // 1. Centered `mv_normal(m, K)` prior only.
    let DenseGpPriorForm::CenteredCovariance {
        prior_factor,
        mean: prior_mean,
        covariance: prior_covariance,
        ..
    } = &matched.prior
    else {
        return Err(DenseGpCertDeclineReason::PriorNotCenteredCovariance {
            prior_label: matched.prior.label(),
        });
    };

    // 2. No deterministic variable may depend on `f`.
    if d.deterministic_vars.iter().any(|dv| {
        dv.init
            .is_some_and(|e| expr_uses_var(d, e, matched.latent_var))
    }) {
        return Err(DenseGpCertDeclineReason::DeterministicVarLeak);
    }

    // 3. Prior mean `m` must be plate-free, scalar or `[latent_dim]`, and directly bindable by
    //    `runtime/dense_gp.rs::resolve_prior_mean` (constant/fill literal or direct state/data
    //    Real variable — compound expressions or deterministic aliases cleanly decline so
    //    existing models remain uncollapsed and bindable under default `enable_dense_gp = true`).
    if expr_has_any_free_plate_index(d, *prior_mean)
        || !is_bindable_prior_mean(d, *prior_mean, matched.latent_dim)
    {
        return Err(DenseGpCertDeclineReason::InvalidPriorMean);
    }

    // 4. Contract Points 1 & 2: Covariance `K` must resolve to exact top-level
    //    `LinOp::Sum([LinOp::Kernel(Rbf, X, [alpha, ell]), LinOp::Diag(j, N)])`
    //    strictly outside amplitude (NEVER inside `LinOp::Scale`!).
    let cov_resolved = resolve_det_expr(d, *prior_covariance);
    let Some(ExprKind::LinOp(LinOp::Sum(terms))) = d.exprs.get(cov_resolved).map(|n| &n.kind)
    else {
        return Err(DenseGpCertDeclineReason::NonRbfOrMissingOutsideJitter);
    };
    if terms.len() != 2 {
        return Err(DenseGpCertDeclineReason::NonRbfOrMissingOutsideJitter);
    }
    let (inputs_expr, amplitude_expr, lengthscale_expr, jitter_expr) = match (&terms[0], &terms[1])
    {
        (
            LinOp::Kernel {
                dim: k_dim,
                kernel: GpKernel::Rbf,
                inputs,
                params,
            },
            LinOp::Diag { dim: d_dim, diag },
        )
        | (
            LinOp::Diag { dim: d_dim, diag },
            LinOp::Kernel {
                dim: k_dim,
                kernel: GpKernel::Rbf,
                inputs,
                params,
            },
        ) if *k_dim == matched.latent_dim && *d_dim == matched.latent_dim && params.len() == 2 => {
            (*inputs, params[0], params[1], *diag)
        }
        _ => return Err(DenseGpCertDeclineReason::NonRbfOrMissingOutsideJitter),
    };

    // 5. Inputs `X`: strictly `Stage::Data` `Real[N]` or `Real[N, D]`.
    let Some(inputs_name) = extract_data_stage_gp_inputs_name(d, inputs_expr, matched.latent_dim)
    else {
        return Err(DenseGpCertDeclineReason::NonDataStageInputs);
    };

    // 6. Jitter `j`: strictly positive, finite, scalar, `Stage::Data` (independent of θ).
    validate_strictly_positive_scalar_data_jitter(d, jitter_expr)?;

    // 7. Hyperparameters `alpha` and `ell`: plate-free, algebraically positive, directly bindable
    //    scalar constant or state/data variable (no deterministic aliases/derived expressions).
    for &(param, expr) in &[("alpha", amplitude_expr), ("ell", lengthscale_expr)] {
        if expr_has_any_free_plate_index(d, expr) || !is_bindable_positive_scalar_param(d, expr) {
            return Err(DenseGpCertDeclineReason::NonPositiveScalarHyperparameter { param });
        }
    }

    // 8. Observation site: strictly 1 unmodified 1-to-1 `y[i] ~ normal(f[i], sigma)` with scalar `sigma > 0`.
    if matched.obs_sites.len() != 1 {
        return Err(DenseGpCertDeclineReason::MultipleObservationSites {
            count: matched.obs_sites.len(),
        });
    }
    let site = &matched.obs_sites[0];
    if !site.offsets.is_empty() {
        return Err(DenseGpCertDeclineReason::NonDirectIdentityObservation {
            detail: "additive observation offsets are outside NumenomicsPPL.denseGp_sound".into(),
        });
    }
    if site.scale.is_some() || site.negate_scale {
        return Err(DenseGpCertDeclineReason::NonDirectIdentityObservation {
            detail: "non-unit observation slope/negation is outside NumenomicsPPL.denseGp_sound"
                .into(),
        });
    }
    let DenseGpObsKind::ScalarNormal {
        obs_dim,
        obs_index,
        obs_sd,
        is_heteroscedastic,
        missing_mask,
    } = &site.kind
    else {
        return Err(DenseGpCertDeclineReason::NonDirectIdentityObservation {
            detail: "multivariate normal observation is outside NumenomicsPPL.denseGp_sound".into(),
        });
    };
    if *obs_dim != matched.latent_dim || !matches!(obs_index, DenseGpObsIndex::DirectPlate) {
        return Err(DenseGpCertDeclineReason::NonDirectIdentityObservation {
            detail: "observation indexing must be 1-to-1 DirectPlate (H = I)".into(),
        });
    }
    if missing_mask.is_some() {
        return Err(DenseGpCertDeclineReason::NonDirectIdentityObservation {
            detail: "`| mi(mask)` missingness modifier is outside NumenomicsPPL.denseGp_sound"
                .into(),
        });
    }
    if *is_heteroscedastic
        || expr_has_any_free_plate_index(d, *obs_sd)
        || !is_bindable_positive_scalar_param(d, *obs_sd)
    {
        return Err(DenseGpCertDeclineReason::NonScalarObsNoise);
    }

    Ok(CertifiedDenseGpSpec {
        prior_factor_id: *prior_factor,
        obs_factor_id: site.factor_id,
        prior_mean: *prior_mean,
        prior_covariance: *prior_covariance,
        inputs_expr,
        inputs_name,
        amplitude_expr,
        lengthscale_expr,
        jitter_expr,
        obs_var: site.obs_var,
        obs_var_name: site.obs_var_name.clone(),
        obs_sd: *obs_sd,
    })
}

/// Attempts one certified Pass 4 dense RBF GP elimination under [`THEOREM_DENSE_GP_MARGINAL`]
/// (`NumenomicsPPL.denseGp_sound`), immediately replaying the emitted [`RewriteCertificate`]
/// (including the Tono positivity proof) through [`verify_certificate`].
///
/// Any candidate GP block falling outside the Lean-proved 5-point contract cleanly declines
/// certification (returns `Ok(None)` without mutating `pre` or emitting an unproved certificate).
///
/// # Errors
/// Returns [`CertError`] if an emitted certificate fails trusted replay verification.
#[allow(clippy::too_many_lines)]
pub fn eliminate_dense_gp(
    pre: &Density<Constrained>,
) -> Result<Option<DenseGpElimination>, CertError> {
    let analysis = analyze_dense_gp(pre);
    for matched in &analysis.matches {
        let Ok(spec) = check_lean_cert_contract(pre, matched) else {
            continue;
        };

        // Construct post-rewrite `Density<Constrained>`.
        let mut post = pre.clone();
        post.state_vars.retain(|v| v.id != matched.latent_var);
        post.factors
            .retain(|f| f.id != spec.prior_factor_id && f.id != spec.obs_factor_id);

        #[allow(clippy::cast_possible_truncation)]
        let next_factor_id = FactorId(
            pre.factors
                .iter()
                .map(|f| f.id.0)
                .max()
                .map_or(0, |m| m + 1),
        );

        let span = matched.span;
        let obs_var_ref = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(spec.obs_var),
                dims: Vec::new(),
            },
            span,
        );
        let call_args = vec![
            spec.prior_mean,
            spec.inputs_expr,
            spec.amplitude_expr,
            spec.lengthscale_expr,
            spec.jitter_expr,
            obs_var_ref,
            spec.obs_sd,
        ];
        let marg_expr = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_DENSE_GP_MARGINAL),
                args: call_args.clone(),
            },
            span,
        );
        let reconstruct_matheron = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_DENSE_GP_MATHERON),
                args: call_args,
            },
            span,
        );

        let mut scope = Vec::new();
        collect_expr_vars(pre, spec.prior_mean, &mut scope);
        collect_expr_vars(pre, spec.inputs_expr, &mut scope);
        collect_expr_vars(pre, spec.amplitude_expr, &mut scope);
        collect_expr_vars(pre, spec.lengthscale_expr, &mut scope);
        collect_expr_vars(pre, spec.jitter_expr, &mut scope);
        collect_expr_vars(pre, spec.obs_sd, &mut scope);
        scope.push(spec.obs_var);
        scope.retain(|&v| v != matched.latent_var);
        scope.sort_unstable();
        scope.dedup();

        post.factors.push(Factor {
            id: next_factor_id,
            plates: Vec::new(),
            kind: FactorKind::Potential {
                expr: marg_expr,
                scope,
                role: PotentialRole::Raw,
            },
            modifier: None,
            span,
        });

        let witness = DenseGpWitness {
            eliminated_var: matched.latent_var,
            latent_dim: matched.latent_dim,
            prior_factor_id: spec.prior_factor_id,
            obs_factor_id: spec.obs_factor_id,
            prior_mean: spec.prior_mean,
            prior_covariance: spec.prior_covariance,
            inputs_expr: spec.inputs_expr,
            amplitude_expr: spec.amplitude_expr,
            lengthscale_expr: spec.lengthscale_expr,
            jitter_expr: spec.jitter_expr,
            obs_var: spec.obs_var,
            obs_sd: spec.obs_sd,
            marginal_factor_id: next_factor_id,
            positivity_tono_cert: emit_dense_gp_positivity_cert(),
            reconstruct_matheron,
        };

        let cert = RewriteCertificate::seal(
            RULE_DENSE_GP_MARGINAL,
            THEOREM_DENSE_GP_MARGINAL,
            pre.model_hash,
            pre.content_hash(),
            post.content_hash(),
            CertWitness::DenseGp(witness),
        );

        // Immediate trusted replay verification before returning `Evidence::Proved`!
        verify_certificate(pre, &post, &cert)?;

        let reconstruct = Kernel::new(KernelKind::DenseGpMatheron {
            latent_dim: matched.latent_dim,
            eliminated: matched.latent_var,
            spec: reconstruct_matheron,
        });

        let short_hash = &cert.digest.to_hex()[..6];
        let decision = Decision {
            pass: 4,
            rule: RuleId::new(RULE_DENSE_GP_MARGINAL),
            status: DecisionStatus::Fired,
            reason: format!(
                "{}[{}], kernel=RBF+jitter, solver=DenseCholesky+Matheron, cert=Proved@{short_hash}",
                matched.latent_name, matched.latent_dim_name
            ),
            spans: vec![span],
            predicted_cost: Some(1.0),
        };

        let rewrite = Rewrite {
            post,
            reconstruct,
            rule: RuleId::new(RULE_DENSE_GP_MARGINAL),
            evidence: Evidence::Proved {
                theorem: THEOREM_DENSE_GP_MARGINAL.to_owned(),
                witness_hash: cert.digest,
            },
            explain: decision,
        };

        return Ok(Some(DenseGpElimination {
            eliminated_name: matched.latent_name.clone(),
            eliminated_var: matched.latent_var,
            latent_dim_name: matched.latent_dim_name.clone(),
            latent_dim: matched.latent_dim,
            prior_factor_id: spec.prior_factor_id,
            obs_factor_id: spec.obs_factor_id,
            prior_mean: spec.prior_mean,
            prior_covariance: spec.prior_covariance,
            inputs_expr: spec.inputs_expr,
            inputs_name: spec.inputs_name,
            amplitude_expr: spec.amplitude_expr,
            lengthscale_expr: spec.lengthscale_expr,
            jitter_expr: spec.jitter_expr,
            obs_var: spec.obs_var,
            obs_var_name: spec.obs_var_name,
            obs_sd: spec.obs_sd,
            marginal_factor_id: next_factor_id,
            reconstruct_matheron,
            certificate: cert,
            rewrite,
        }));
    }
    Ok(None)
}

/// Returns explicit [`DenseGpCertDecline`] diagnostics for every structurally matched dense GP
/// in `d` that falls outside the Lean-proved `NumenomicsPPL.denseGp_sound` subset, plus
/// [`DecisionStatus::Refused`] decisions for both structural and certification declines.
#[must_use]
pub fn dense_gp_decline_decisions(
    d: &Density<Constrained>,
) -> (DenseGpAnalysis, Vec<DenseGpCertDecline>, Vec<Decision>) {
    let analysis = analyze_dense_gp(d);
    let mut cert_declines = Vec::new();
    let mut decisions = Vec::new();
    for m in &analysis.matches {
        if let Err(reason) = check_lean_cert_contract(d, m) {
            decisions.push(Decision {
                pass: 4,
                rule: RuleId::new(RULE_DENSE_GP_MARGINAL),
                status: DecisionStatus::Refused,
                reason: format!("{}: certification declined: {reason}", m.latent_name),
                spans: vec![m.span],
                predicted_cost: None,
            });
            cert_declines.push(DenseGpCertDecline {
                latent_var: m.latent_var,
                latent_name: m.latent_name.clone(),
                latent_dim: m.latent_dim,
                reason,
                span: m.span,
            });
        }
    }
    for dec in &analysis.declines {
        decisions.push(Decision {
            pass: 4,
            rule: RuleId::new(RULE_DENSE_GP_MARGINAL),
            status: DecisionStatus::Refused,
            reason: format!("{}: declined: {}", dec.latent_name, dec.reason),
            spans: vec![dec.span],
            predicted_cost: None,
        });
    }
    (analysis, cert_declines, decisions)
}

#[allow(clippy::too_many_lines)]
fn validate_strictly_positive_scalar_data_jitter(
    d: &Density<Constrained>,
    expr: ExprId,
) -> Result<(), DenseGpCertDeclineReason> {
    let mut visited = Vec::new();
    let mut cur = expr;
    for _ in 0..32 {
        let Some(node) = d.exprs.get(cur) else {
            return Err(DenseGpCertDeclineReason::InvalidJitter {
                detail: "dangling jitter expression".into(),
            });
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(v)),
                dims,
            } => {
                if !dims.is_empty() {
                    return Err(DenseGpCertDeclineReason::InvalidJitter {
                        detail: "jitter must be a scalar, not a vector".into(),
                    });
                }
                if !(*v > 0.0 && v.is_finite()) {
                    return Err(DenseGpCertDeclineReason::InvalidJitter {
                        detail: format!("jitter literal {v} is not strictly positive and finite"),
                    });
                }
                return Ok(());
            }
            ExprKind::Atom {
                atom: Atom::Const(Literal::Int(v)),
                dims,
            } => {
                if !dims.is_empty() || *v <= 0 {
                    return Err(DenseGpCertDeclineReason::InvalidJitter {
                        detail: format!("jitter literal {v} must be a strictly positive scalar"),
                    });
                }
                return Ok(());
            }
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                dims,
            } => {
                if !dims.is_empty() {
                    return Err(DenseGpCertDeclineReason::InvalidJitter {
                        detail: "jitter must be scalar".into(),
                    });
                }
                if d.state_vars.iter().any(|v| v.id == *vid) {
                    return Err(DenseGpCertDeclineReason::InvalidJitter {
                        detail: "parameter-stage jitter is forbidden; jitter must be Stage::Data independent of θ".into(),
                    });
                }
                if let Some(dv) = d.data_vars.iter().find(|v| v.id == *vid) {
                    if dv.ty.dtype != Dtype::Real
                        || !dv.ty.dims.is_empty()
                        || !matches!(dv.ty.stage, Stage::Static | Stage::Data)
                    {
                        return Err(DenseGpCertDeclineReason::InvalidJitter {
                            detail: format!(
                                "data jitter `{}` must be scalar Stage::Data real",
                                dv.name
                            ),
                        });
                    }
                    let pos_data = positive_declared_data_vars(d);
                    if !pos_data.contains(vid) {
                        return Err(DenseGpCertDeclineReason::InvalidJitter {
                            detail: format!(
                                "data jitter `{}` lacks strictly positive support declaration",
                                dv.name
                            ),
                        });
                    }
                    return Ok(());
                }
                if visited.contains(vid) {
                    return Err(DenseGpCertDeclineReason::InvalidJitter {
                        detail: "cyclic deterministic jitter reference".into(),
                    });
                }
                visited.push(*vid);
                let Some(det) = d.deterministic_vars.iter().find(|v| v.id == *vid) else {
                    return Err(DenseGpCertDeclineReason::InvalidJitter {
                        detail: "unresolved jitter variable".into(),
                    });
                };
                if !matches!(det.ty.stage, Stage::Static | Stage::Data) || !det.ty.dims.is_empty() {
                    return Err(DenseGpCertDeclineReason::InvalidJitter {
                        detail: "deterministic jitter alias must be scalar Stage::Data".into(),
                    });
                }
                let Some(init) = det.init else {
                    return Err(DenseGpCertDeclineReason::InvalidJitter {
                        detail: "deterministic jitter alias missing init".into(),
                    });
                };
                cur = init;
            }
            _ => {
                return Err(DenseGpCertDeclineReason::InvalidJitter {
                    detail: "jitter must be a strictly positive scalar Stage::Data constant or positive data variable".into(),
                });
            }
        }
    }
    Err(DenseGpCertDeclineReason::InvalidJitter {
        detail: "jitter resolution exceeded depth limit".into(),
    })
}

/// Collects every `VarId` referenced by a certified [`DenseGpElimination`] (`prior_mean`,
/// `inputs_expr`, `amplitude_expr`, `lengthscale_expr`, `jitter_expr`, `obs_sd`, `obs_var`)
/// so downstream passes (such as Pass 5 non-centering) keep them intact in `state_vars`.
pub(crate) fn collect_dense_gp_referenced_vars(
    d: &Density<Constrained>,
    gp: &DenseGpElimination,
    out: &mut Vec<VarId>,
) {
    collect_expr_vars(d, gp.prior_mean, out);
    collect_expr_vars(d, gp.inputs_expr, out);
    collect_expr_vars(d, gp.amplitude_expr, out);
    collect_expr_vars(d, gp.lengthscale_expr, out);
    collect_expr_vars(d, gp.jitter_expr, out);
    collect_expr_vars(d, gp.obs_sd, out);
    out.push(gp.obs_var);
    out.sort_unstable();
    out.dedup();
}

/// Post-Pass-5 compile-time invariant check: returns `true` iff every expression referenced by
/// `gp` remains directly bindable against `final_density` (`ReducedPosterior::bind` will succeed).
#[must_use]
pub(crate) fn dense_gp_bindable_in_density(
    final_density: &Density<Constrained>,
    gp: &DenseGpElimination,
) -> bool {
    is_bindable_prior_mean(final_density, gp.prior_mean, gp.latent_dim)
        && extract_data_stage_gp_inputs_name(final_density, gp.inputs_expr, gp.latent_dim)
            .as_deref()
            == Some(gp.inputs_name.as_str())
        && is_bindable_positive_scalar_param(final_density, gp.amplitude_expr)
        && is_bindable_positive_scalar_param(final_density, gp.lengthscale_expr)
        && is_bindable_positive_scalar_param(final_density, gp.obs_sd)
        && validate_strictly_positive_scalar_data_jitter(final_density, gp.jitter_expr).is_ok()
}

/// Checks that `expr` is directly bindable by `runtime/dense_gp.rs::resolve_prior_mean`:
/// either a finite scalar/vector constant/fill literal (`zeros(N)`, `0.0`, `1.5`) or a direct
/// `Atom::Ref` to a `Real` variable in `state_vars` or `data_vars` with shape `[]` or `[latent_dim]`.
/// Compound expressions (`mu + b * w`, `2.0 * mu`, `-1.5`) and deterministic aliases (`mm = ...`)
/// cleanly decline so existing models stay uncollapsed and bindable under default `enable_dense_gp`.
fn is_bindable_prior_mean(d: &Density<Constrained>, expr: ExprId, latent_dim: DimId) -> bool {
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    match &node.kind {
        ExprKind::Atom {
            atom:
                Atom::Fill {
                    value: Literal::Real(v),
                }
                | Atom::Const(Literal::Real(v)),
            dims,
        } => v.is_finite() && (dims.is_empty() || dims.as_slice() == [latent_dim]),
        ExprKind::Atom {
            atom:
                Atom::Fill {
                    value: Literal::Int(_),
                }
                | Atom::Const(Literal::Int(_)),
            dims,
        } => dims.is_empty() || dims.as_slice() == [latent_dim],
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            dims,
        } if dims.is_empty() => d
            .state_vars
            .iter()
            .chain(&d.data_vars)
            .find(|v| v.id == *vid)
            .is_some_and(|v| {
                v.ty.dtype == Dtype::Real
                    && (v.ty.dims.is_empty() || v.ty.dims.as_slice() == [latent_dim])
            }),
        _ => false,
    }
}

/// Checks that `expr` is directly bindable by `runtime/priors.rs::resolve_scalar_expr` AND
/// algebraically positive: either a finite strictly positive scalar literal or a direct `Atom::Ref`
/// to a scalar `Real` variable in `state_vars` or `data_vars` with positive support (never a
/// `deterministic_vars` alias or derived expression like `aa = alpha` or `ss = sigma * 2.0`).
fn is_bindable_positive_scalar_param(d: &Density<Constrained>, expr: ExprId) -> bool {
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            dims,
        } => dims.is_empty() && *v > 0.0 && v.is_finite(),
        ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            dims,
        } => dims.is_empty() && *v > 0,
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            dims,
        } if dims.is_empty() => {
            d.state_vars
                .iter()
                .chain(&d.data_vars)
                .find(|v| v.id == *vid)
                .is_some_and(|v| v.ty.dtype == Dtype::Real && v.ty.dims.is_empty())
                && is_positive_expr(d, expr)
        }
        _ => false,
    }
}

fn extract_data_stage_gp_inputs_name(
    d: &Density<Constrained>,
    expr: ExprId,
    latent_dim: DimId,
) -> Option<String> {
    let mut visited = Vec::new();
    let mut cur = expr;
    for _ in 0..32 {
        let ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } = &d.exprs.get(cur)?.kind
        else {
            return None;
        };
        if d.state_vars.iter().any(|v| v.id == *vid) {
            return None;
        }
        if let Some(dv) = d.data_vars.iter().find(|v| v.id == *vid) {
            if dv.ty.dtype != Dtype::Real || !matches!(dv.ty.stage, Stage::Static | Stage::Data) {
                return None;
            }
            let shape_ok = match dv.ty.dims.as_slice() {
                [d0] => *d0 == latent_dim,
                [d0, d1] => *d0 == latent_dim && d.dims.iter().any(|decl| decl.id == *d1),
                _ => false,
            };
            return shape_ok.then(|| dv.name.clone());
        }
        if visited.contains(vid) {
            return None;
        }
        visited.push(*vid);
        let det = d.deterministic_vars.iter().find(|v| v.id == *vid)?;
        if !matches!(det.ty.stage, Stage::Static | Stage::Data) {
            return None;
        }
        cur = det.init?;
    }
    None
}

fn expr_has_any_free_plate_index(d: &Density<Constrained>, expr: ExprId) -> bool {
    fn walk(
        d: &Density<Constrained>,
        expr: ExprId,
        bound: &mut Vec<DimId>,
        visited: &mut Vec<VarId>,
    ) -> bool {
        let Some(node) = d.exprs.get(expr) else {
            return true;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::PlateIndex(p),
                ..
            } => !bound.contains(p),
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if visited.contains(vid) {
                    return false;
                }
                visited.push(*vid);
                let has = det_var_init(d, *vid).is_some_and(|init| walk(d, init, bound, visited));
                visited.pop();
                has
            }
            ExprKind::Atom { .. } => false,
            ExprKind::Map { args, .. } => args.iter().any(|&a| walk(d, a, bound, visited)),
            ExprKind::Call { kernel, args } => {
                args.iter().any(|&a| walk(d, a, bound, visited))
                    || numenomics_model::parse_user_ode_kernel(&kernel.0)
                        .and_then(|(_, ode_id)| d.user_ode(ode_id))
                        .is_some_and(|ode| walk(d, ode.rhs, bound, visited))
                    || numenomics_model::parse_user_algebra_kernel(&kernel.0)
                        .and_then(|alg_id| d.user_algebra(alg_id))
                        .is_some_and(|alg| walk(d, alg.residual, bound, visited))
            }
            ExprKind::Gather { source, index, .. } => {
                walk(d, *source, bound, visited) || walk(d, *index, bound, visited)
            }
            ExprKind::Reduce { dims, arg, .. } => {
                let prev = bound.len();
                bound.extend_from_slice(dims);
                let has = walk(d, *arg, bound, visited);
                bound.truncate(prev);
                has
            }
            ExprKind::Contract { inputs, .. } => {
                inputs.iter().any(|&(e, _)| walk(d, e, bound, visited))
            }
            ExprKind::LinOp(op) => {
                let mut exprs = Vec::new();
                op.collect_exprs(&mut exprs);
                exprs.into_iter().any(|e| walk(d, e, bound, visited))
            }
            ExprKind::Scan {
                seq_dim,
                init,
                body,
                ..
            } => {
                if walk(d, *init, bound, visited) {
                    return true;
                }
                bound.push(*seq_dim);
                let has = walk(d, *body, bound, visited);
                bound.pop();
                has
            }
        }
    }
    let mut bound = Vec::new();
    let mut visited = Vec::new();
    walk(d, expr, &mut bound, &mut visited)
}

/// Runs read-only Pass 4 structural discovery for canonical dense Gaussian Process blocks.
///
/// Recognizes:
/// - Centered covariance priors `f: real[N] ~ mv_normal(mu, K)`
/// - Centered Cholesky priors `f: real[N] ~ mv_normal_chol(mu, L)`
/// - Non-centered Cholesky priors `z: real[N] ~ normal(0, 1)` with `f = L @ z` or `f = mu + L @ z`
///
/// Paired with conjugate Gaussian observations:
/// - Plated scalar `y[i] ~ normal(a[i] + s * f[i], sigma)` (`H = I`)
/// - Indexed `y[i] ~ normal(a[i] + s * f[idx[i]], sigma[i])` (homoscedastic or heteroscedastic,
///   with optional `Stage::Data` `| mi(mask)`)
/// - Linear projection `y[i] ~ normal(a[i] + s * (H @ f)[i], sigma[i])` or `dot(H[i], f)`
/// - Multivariate `y ~ mv_normal(a + H @ f, R)` or `mv_normal_chol(a + H @ f, L_R)`
///
/// Never mutates `d` and never emits unverified certificates. Every candidate GP block that fails
/// any conjugacy, linearity, positivity, support, cyclicity, or isolation invariant is returned in
/// [`DenseGpAnalysis::declines`] with an explicit [`DenseGpDeclineReason`].
#[must_use]
pub fn analyze_dense_gp(d: &Density<Constrained>) -> DenseGpAnalysis {
    let mut analysis = DenseGpAnalysis::default();
    let pos_data_vars = positive_declared_data_vars(d);

    for var in &d.state_vars {
        if var.ty.dtype != Dtype::Real || var.ty.dims.len() != 1 {
            continue;
        }
        let latent_dim = var.ty.dims[0];

        let Some(candidate) = find_gp_prior_candidate(d, var.id, latent_dim) else {
            continue;
        };

        match evaluate_candidate(d, var, latent_dim, candidate, &pos_data_vars) {
            Ok(matched) => analysis.matches.push(matched),
            Err(decline) => analysis.declines.push(decline),
        }
    }

    analysis
}

struct PriorCandidate {
    prior: DenseGpPriorForm,
    prior_span: SourceSpan,
    prior_has_modifier: bool,
    cyclic_prior: bool,
}

fn find_gp_prior_candidate(
    d: &Density<Constrained>,
    var_id: VarId,
    latent_dim: DimId,
) -> Option<PriorCandidate> {
    // 1. Centered `mv_normal(mu, K)` or `mv_normal_chol(mu, L)` on 1D `var_id`.
    for factor in &d.factors {
        if !factor.plates.is_empty() {
            continue;
        }
        let FactorKind::Dist {
            family,
            value,
            args,
            role: FactorRole::Latent,
        } = &factor.kind
        else {
            continue;
        };
        if args.len() != 2 || !expr_is_var_ref(d, *value, var_id) {
            continue;
        }
        match family {
            DistFamily::MvNormal => {
                let mean = args[0];
                let covariance = args[1];
                let cyclic_prior =
                    expr_uses_var(d, mean, var_id) || expr_uses_var(d, covariance, var_id);
                let kernel_summary = summarize_covariance_kernel(d, covariance);
                return Some(PriorCandidate {
                    prior: DenseGpPriorForm::CenteredCovariance {
                        prior_factor: factor.id,
                        mean,
                        covariance,
                        kernel_summary,
                    },
                    prior_span: factor.span,
                    prior_has_modifier: factor.modifier.is_some(),
                    cyclic_prior,
                });
            }
            DistFamily::MvNormalChol => {
                let mean = args[0];
                let chol_factor = args[1];
                let cyclic_prior =
                    expr_uses_var(d, mean, var_id) || expr_uses_var(d, chol_factor, var_id);
                return Some(PriorCandidate {
                    prior: DenseGpPriorForm::CenteredCholesky {
                        prior_factor: factor.id,
                        mean,
                        chol_factor,
                    },
                    prior_span: factor.span,
                    prior_has_modifier: factor.modifier.is_some(),
                    cyclic_prior,
                });
            }
            _ => {}
        }
    }

    // 2. Non-centered `z: real[N] ~ normal(0, 1)` paired with `f = [mu +] L @ z`
    //    where `L` is a square `[N, N]` matrix expression.
    let prior_factor = find_std_normal_prior(d, var_id, latent_dim)?;

    // 2a. Look for a deterministic alias `f = L @ z` or `f = mu + L @ z`.
    if let Some((alias_id, mean, chol_factor)) = find_non_centered_det_alias(d, var_id, latent_dim)
    {
        let cyclic_prior = expr_uses_var(d, chol_factor, var_id)
            || mean.is_some_and(|m| expr_uses_var(d, m, var_id));
        let pruned_det_vars = collect_dependent_det_vars(d, var_id);
        return Some(PriorCandidate {
            prior: DenseGpPriorForm::NonCenteredCholesky {
                prior_factor: prior_factor.id,
                mean,
                chol_factor,
                latent_alias: Some(alias_id),
                pruned_det_vars,
            },
            prior_span: prior_factor.span,
            prior_has_modifier: prior_factor.modifier.is_some(),
            cyclic_prior,
        });
    }

    // 2b. Look for an inline `L @ z` matrix-vector contraction directly inside an observation factor.
    if let Some((mean, chol_factor)) = find_inline_non_centered_chol(d, var_id, latent_dim) {
        let cyclic_prior = expr_uses_var(d, chol_factor, var_id)
            || mean.is_some_and(|m| expr_uses_var(d, m, var_id));
        return Some(PriorCandidate {
            prior: DenseGpPriorForm::NonCenteredCholesky {
                prior_factor: prior_factor.id,
                mean,
                chol_factor,
                latent_alias: None,
                pruned_det_vars: Vec::new(),
            },
            prior_span: prior_factor.span,
            prior_has_modifier: prior_factor.modifier.is_some(),
            cyclic_prior,
        });
    }

    None
}

#[allow(clippy::too_many_lines)]
fn evaluate_candidate(
    d: &Density<Constrained>,
    var: &numenomics_model::VarDecl,
    latent_dim: DimId,
    candidate: PriorCandidate,
    pos_data_vars: &BTreeSet<VarId>,
) -> Result<DenseGpMatch, DenseGpDecline> {
    let make_decline = |reason: DenseGpDeclineReason, span: SourceSpan| DenseGpDecline {
        latent_var: var.id,
        latent_name: var.name.clone(),
        latent_dim,
        reason,
        span,
    };

    // 1. Unconstrained R^N support check (rejects `positive[N]`, `interval`, `ordered`, etc.).
    if var.ty.support != Support::Real {
        return Err(make_decline(
            DenseGpDeclineReason::NonRealLatentSupport {
                support: var.ty.support.clone(),
            },
            var.span,
        ));
    }

    // 2. Prior modifier guard (`trunc`, `cens`, `weight`, `mi`).
    if candidate.prior_has_modifier {
        return Err(make_decline(
            DenseGpDeclineReason::PriorModifierPresent {
                factor_id: candidate.prior.prior_factor(),
            },
            candidate.prior_span,
        ));
    }

    // 3. Prior cyclicity guard (`K`/`L`/`mu` must not depend on `f` or `z`).
    if candidate.cyclic_prior {
        return Err(make_decline(
            DenseGpDeclineReason::CyclicPriorDependency {
                factor_id: candidate.prior.prior_factor(),
            },
            candidate.prior_span,
        ));
    }

    // 4. Support-bound leak guard.
    if support_bounds_use_var(d, var.id) {
        return Err(make_decline(
            DenseGpDeclineReason::SupportBoundDependency,
            var.span,
        ));
    }

    let prior_factor_id = candidate.prior.prior_factor();
    let latent_target = match &candidate.prior {
        DenseGpPriorForm::NonCenteredCholesky {
            latent_alias: Some(alias),
            ..
        } => LatentTarget::Var(*alias),
        DenseGpPriorForm::NonCenteredCholesky {
            latent_alias: None,
            chol_factor,
            ..
        } => LatentTarget::InlineMatVec {
            chol_factor: *chol_factor,
            z_var: var.id,
        },
        DenseGpPriorForm::CenteredCovariance { .. } | DenseGpPriorForm::CenteredCholesky { .. } => {
            LatentTarget::Var(var.id)
        }
    };

    // 5. Inspect every other factor in the density; every factor using `var.id` must be a
    //    conjugate Gaussian observation site, and all remaining factors are recorded as surviving.
    let mut obs_sites = Vec::new();
    let mut captured_factors = vec![prior_factor_id];
    let mut surviving_factors = Vec::new();
    let mut merged_span = candidate.prior_span;

    for factor in &d.factors {
        if factor.id == prior_factor_id {
            continue;
        }
        if !factor_uses_var(d, factor, var.id) {
            surviving_factors.push(factor.id);
            continue;
        }
        let site = parse_obs_factor(d, factor, var.id, latent_target, latent_dim, pos_data_vars)
            .map_err(|reason| make_decline(reason, factor.span))?;

        merged_span = merged_span.merge(factor.span);
        captured_factors.push(factor.id);
        obs_sites.push(site);
    }

    if obs_sites.is_empty() {
        return Err(make_decline(
            DenseGpDeclineReason::MissingObservationSite,
            candidate.prior_span,
        ));
    }

    // 6. Compute exact hyperparameter (`state_vars`) and data (`data_vars`) dependency sets.
    let mut raw_deps = Vec::new();
    if let Some(mu) = candidate.prior.mean_expr() {
        collect_expr_vars(d, mu, &mut raw_deps);
    }
    collect_expr_vars(d, candidate.prior.covariance_or_chol_expr(), &mut raw_deps);
    for site in &obs_sites {
        raw_deps.push(site.obs_var);
        for &(_, off) in &site.offsets {
            collect_expr_vars(d, off, &mut raw_deps);
        }
        if let Some(s) = site.scale {
            collect_expr_vars(d, s, &mut raw_deps);
        }
        match &site.kind {
            DenseGpObsKind::ScalarNormal {
                obs_index,
                obs_sd,
                missing_mask,
                ..
            } => {
                collect_expr_vars(d, *obs_sd, &mut raw_deps);
                if let Some(mask) = missing_mask {
                    collect_expr_vars(d, *mask, &mut raw_deps);
                }
                match obs_index {
                    DenseGpObsIndex::DirectPlate => {}
                    DenseGpObsIndex::IndexedMap { index_map_var, .. } => {
                        raw_deps.push(*index_map_var);
                    }
                    DenseGpObsIndex::LinearProjection { design_expr } => {
                        collect_expr_vars(d, *design_expr, &mut raw_deps);
                    }
                }
            }
            DenseGpObsKind::MultivariateNormal {
                design_expr,
                noise_matrix,
                ..
            } => {
                if let Some(h) = design_expr {
                    collect_expr_vars(d, *h, &mut raw_deps);
                }
                collect_expr_vars(d, *noise_matrix, &mut raw_deps);
            }
        }
    }

    let mut hyperparameter_deps = BTreeSet::new();
    let mut data_deps = BTreeSet::new();
    for dep in raw_deps {
        if dep == var.id {
            continue;
        }
        if d.state_vars.iter().any(|v| v.id == dep) {
            hyperparameter_deps.insert(dep);
        } else if d.data_vars.iter().any(|v| v.id == dep) {
            data_deps.insert(dep);
        }
    }

    let latent_alias = match &candidate.prior {
        DenseGpPriorForm::NonCenteredCholesky { latent_alias, .. } => *latent_alias,
        DenseGpPriorForm::CenteredCovariance { .. } | DenseGpPriorForm::CenteredCholesky { .. } => {
            None
        }
    };
    let covariance_expr = candidate.prior.covariance_or_chol_expr();
    let latent_dim_name = dim_name(d, latent_dim);

    Ok(DenseGpMatch {
        latent_var: var.id,
        latent_name: var.name.clone(),
        latent_alias,
        latent_dim,
        latent_dim_name,
        prior: candidate.prior,
        covariance_expr,
        obs_sites,
        captured_factors,
        surviving_factors,
        hyperparameter_deps,
        data_deps,
        span: merged_span,
    })
}

#[derive(Debug, Clone, Copy)]
enum LatentTarget {
    /// Direct variable reference `f` (centered) or deterministic alias `f = mu + L @ z`.
    Var(VarId),
    /// Inline matrix-vector contraction `L @ z` without a deterministic alias.
    InlineMatVec { chol_factor: ExprId, z_var: VarId },
}

#[allow(clippy::too_many_lines)]
fn parse_obs_factor(
    d: &Density<Constrained>,
    factor: &Factor,
    state_var: VarId,
    target: LatentTarget,
    latent_dim: DimId,
    pos_data_vars: &BTreeSet<VarId>,
) -> Result<DenseGpObsSite, DenseGpDeclineReason> {
    // 1. Validate factor kind & role first.
    let FactorKind::Dist {
        family,
        value,
        args,
        role,
    } = &factor.kind
    else {
        let detail = match &factor.kind {
            FactorKind::Potential { .. } => "potential / custom target += factor",
            FactorKind::LogQuad { .. } => "LogQuad factor",
            FactorKind::Table { .. } => "Table factor",
            FactorKind::Dist { .. } => unreachable!(),
        };
        return Err(DenseGpDeclineReason::LeakedIntoUncapturedFactor {
            factor_id: factor.id,
            detail: detail.to_owned(),
        });
    };

    if *role != FactorRole::Observed {
        return Err(DenseGpDeclineReason::LeakedIntoUncapturedFactor {
            factor_id: factor.id,
            detail: format!("secondary latent `{}` prior factor", family.as_str()),
        });
    }

    // 2. Non-Gaussian observation likelihood -> explicit decline.
    if !matches!(
        family,
        DistFamily::Normal | DistFamily::MvNormal | DistFamily::MvNormalChol
    ) {
        return Err(DenseGpDeclineReason::NonGaussianObservation {
            factor_id: factor.id,
            family: *family,
        });
    }

    // 3. Validate modifiers (`| mi(mask)` with `Stage::Data` mask independent of latent is allowed
    //    on scalar `Normal` observations; all other modifiers are declined).
    let missing_mask = match &factor.modifier {
        None => None,
        Some(DistModifier::Mi { is_missing }) if *family == DistFamily::Normal => {
            if expr_uses_var(d, *is_missing, state_var) || !expr_is_data_stage(d, *is_missing) {
                return Err(DenseGpDeclineReason::UnsupportedObsModifier {
                    factor_id: factor.id,
                });
            }
            Some(*is_missing)
        }
        Some(_) => {
            return Err(DenseGpDeclineReason::UnsupportedObsModifier {
                factor_id: factor.id,
            });
        }
    };

    // 4. Observed response `y` must be an observed data variable independent of `state_var`.
    if expr_uses_var(d, *value, state_var) {
        return Err(DenseGpDeclineReason::LeakedIntoUncapturedFactor {
            factor_id: factor.id,
            detail: "latent GP vector appears in observed response value".to_owned(),
        });
    }

    match family {
        DistFamily::Normal => {
            if args.len() != 2 {
                return Err(DenseGpDeclineReason::LeakedIntoUncapturedFactor {
                    factor_id: factor.id,
                    detail: "malformed normal observation arity".to_owned(),
                });
            }
            let mean_expr = args[0];
            let obs_sd = args[1];

            // Scale must be independent of latent GP and strictly positive.
            if expr_uses_var(d, obs_sd, state_var) {
                return Err(DenseGpDeclineReason::LatentDependentObsNoise {
                    factor_id: factor.id,
                });
            }
            if !is_gp_positive_expr(d, obs_sd, pos_data_vars) {
                return Err(DenseGpDeclineReason::NonPositiveObsNoise {
                    factor_id: factor.id,
                });
            }

            if factor.plates.len() != 1 {
                return Err(DenseGpDeclineReason::LeakedIntoUncapturedFactor {
                    factor_id: factor.id,
                    detail: format!(
                        "scalar normal observation has {} plates (expected 1)",
                        factor.plates.len()
                    ),
                });
            }
            let obs_dim = factor.plates[0];
            let Some(obs_var) = extract_data_plate_gather(d, *value, obs_dim) else {
                return Err(DenseGpDeclineReason::LeakedIntoUncapturedFactor {
                    factor_id: factor.id,
                    detail:
                        "observed response is not a 1D data variable indexed by observation plate"
                            .to_owned(),
                });
            };

            let parsed =
                parse_scalar_affine_mean(d, mean_expr, state_var, target, latent_dim, obs_dim)
                    .ok_or(DenseGpDeclineReason::NonlinearObservationMean {
                        factor_id: factor.id,
                    })?;

            // Guard against scale/offset accidentally referencing `state_var` (defense in depth).
            if parsed.scale.is_some_and(|s| expr_uses_var(d, s, state_var))
                || parsed
                    .offsets
                    .iter()
                    .any(|&(_, off)| expr_uses_var(d, off, state_var))
            {
                return Err(DenseGpDeclineReason::NonlinearObservationMean {
                    factor_id: factor.id,
                });
            }

            let is_heteroscedastic = expr_varies_over_dim(d, obs_sd, obs_dim);

            Ok(DenseGpObsSite {
                factor_id: factor.id,
                obs_var,
                obs_var_name: var_name(d, obs_var),
                offsets: parsed.offsets,
                scale: parsed.scale,
                negate_scale: parsed.negate_scale,
                kind: DenseGpObsKind::ScalarNormal {
                    obs_dim,
                    obs_index: parsed.obs_index,
                    obs_sd,
                    is_heteroscedastic,
                    missing_mask,
                },
                span: factor.span,
            })
        }
        DistFamily::MvNormal | DistFamily::MvNormalChol => {
            if !factor.plates.is_empty() || args.len() != 2 {
                return Err(DenseGpDeclineReason::LeakedIntoUncapturedFactor {
                    factor_id: factor.id,
                    detail: "multivariate normal observation must be unplated with 2 args"
                        .to_owned(),
                });
            }
            let mean_expr = args[0];
            let noise_matrix = args[1];

            if expr_uses_var(d, noise_matrix, state_var) {
                return Err(DenseGpDeclineReason::LatentDependentObsNoise {
                    factor_id: factor.id,
                });
            }

            let Some((obs_var, obs_dim)) = extract_data_1d_var(d, *value) else {
                return Err(DenseGpDeclineReason::LeakedIntoUncapturedFactor {
                    factor_id: factor.id,
                    detail: "multivariate normal observation value is not a 1D data variable"
                        .to_owned(),
                });
            };

            let parsed =
                parse_vector_affine_mean(d, mean_expr, state_var, target, latent_dim, obs_dim)
                    .ok_or(DenseGpDeclineReason::NonlinearObservationMean {
                        factor_id: factor.id,
                    })?;

            if parsed.scale.is_some_and(|s| expr_uses_var(d, s, state_var))
                || parsed
                    .offsets
                    .iter()
                    .any(|&(_, off)| expr_uses_var(d, off, state_var))
            {
                return Err(DenseGpDeclineReason::NonlinearObservationMean {
                    factor_id: factor.id,
                });
            }

            Ok(DenseGpObsSite {
                factor_id: factor.id,
                obs_var,
                obs_var_name: var_name(d, obs_var),
                offsets: parsed.offsets,
                scale: parsed.scale,
                negate_scale: parsed.negate_scale,
                kind: DenseGpObsKind::MultivariateNormal {
                    obs_dim,
                    design_expr: parsed.design_expr,
                    noise_matrix,
                    is_cholesky: *family == DistFamily::MvNormalChol,
                },
                span: factor.span,
            })
        }
        _ => unreachable!(),
    }
}

struct ParsedScalarAffine {
    offsets: Vec<(bool, ExprId)>,
    scale: Option<ExprId>,
    negate_scale: bool,
    obs_index: DenseGpObsIndex,
}

struct ParsedVectorAffine {
    offsets: Vec<(bool, ExprId)>,
    scale: Option<ExprId>,
    negate_scale: bool,
    design_expr: Option<ExprId>,
}

fn parse_scalar_affine_mean(
    d: &Density<Constrained>,
    expr: ExprId,
    state_var: VarId,
    target: LatentTarget,
    latent_dim: DimId,
    obs_dim: DimId,
) -> Option<ParsedScalarAffine> {
    let mut offsets = Vec::new();
    let (core, sign_neg) = strip_additive_offsets(d, expr, state_var, &mut offsets)?;
    let (inner, mut scale, mul_neg) = strip_scalar_multiplier(d, core, state_var)?;
    let mut extra_neg = false;
    let obs_index = match_scalar_latent_use(
        d,
        inner,
        state_var,
        target,
        latent_dim,
        obs_dim,
        &mut offsets,
        &mut scale,
        &mut extra_neg,
    )?;

    Some(ParsedScalarAffine {
        offsets,
        scale,
        negate_scale: sign_neg ^ mul_neg ^ extra_neg,
        obs_index,
    })
}

fn parse_vector_affine_mean(
    d: &Density<Constrained>,
    expr: ExprId,
    state_var: VarId,
    target: LatentTarget,
    latent_dim: DimId,
    obs_dim: DimId,
) -> Option<ParsedVectorAffine> {
    let mut offsets = Vec::new();
    let (core, sign_neg) = strip_additive_offsets(d, expr, state_var, &mut offsets)?;
    let (inner, scale, mul_neg) = strip_scalar_multiplier(d, core, state_var)?;
    let vector_use = match_vector_latent_use(d, inner, state_var, target, latent_dim, obs_dim)?;
    let design_expr = match vector_use {
        VectorLatentUse::Identity => None,
        VectorLatentUse::Matrix(h) => Some(h),
    };

    Some(ParsedVectorAffine {
        offsets,
        scale,
        negate_scale: sign_neg ^ mul_neg,
        design_expr,
    })
}

/// Strips arbitrary nested `+` / `-` / unary `-` additive offsets that do not reference `state_var`,
/// returning `(core_expr, core_is_negated)`. Rejects expressions where both sides of `+`/`-`
/// depend on `state_var` (unless collapsed through a deterministic alias handled later).
fn strip_additive_offsets(
    d: &Density<Constrained>,
    expr: ExprId,
    state_var: VarId,
    offsets: &mut Vec<(bool, ExprId)>,
) -> Option<(ExprId, bool)> {
    let mut cur = expr;
    let mut neg = false;
    let mut guard = 0usize;

    loop {
        guard += 1;
        if guard > 64 {
            return None;
        }
        let node = d.exprs.get(cur)?;
        match &node.kind {
            ExprKind::Map {
                op: MapOp::Neg,
                args,
            } if args.len() == 1 => {
                neg = !neg;
                cur = args[0];
            }
            ExprKind::Map {
                op: MapOp::Add,
                args,
            } if args.len() == 2 => {
                let l_uses = expr_uses_var(d, args[0], state_var);
                let r_uses = expr_uses_var(d, args[1], state_var);
                match (l_uses, r_uses) {
                    (true, false) => {
                        offsets.push((neg, args[1]));
                        cur = args[0];
                    }
                    (false, true) => {
                        offsets.push((neg, args[0]));
                        cur = args[1];
                    }
                    _ => return None,
                }
            }
            ExprKind::Map {
                op: MapOp::Sub,
                args,
            } if args.len() == 2 => {
                let l_uses = expr_uses_var(d, args[0], state_var);
                let r_uses = expr_uses_var(d, args[1], state_var);
                match (l_uses, r_uses) {
                    (true, false) => {
                        offsets.push((!neg, args[1]));
                        cur = args[0];
                    }
                    (false, true) => {
                        offsets.push((neg, args[0]));
                        neg = !neg;
                        cur = args[1];
                    }
                    _ => return None,
                }
            }
            // Transparently unwrap deterministic variable aliases (e.g. `eta = a + H @ f`) unless
            // this ref IS the latent target itself (caller handles det aliases inside gather too).
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } if *vid != state_var => {
                if let Some(init) = det_var_init(d, *vid) {
                    // Only unwrap if `init` actually has additive structure; otherwise stop so
                    // `match_*_latent_use` can match `LatentTarget::Var(*vid)` cleanly!
                    if is_additive_expr(d, init) {
                        cur = init;
                        continue;
                    }
                }
                return Some((cur, neg));
            }
            _ => return Some((cur, neg)),
        }
    }
}

/// Strips a single multiplicative factor `s * core` or `core * s` (and unary `-`) where `s` does
/// not reference `state_var`.
fn strip_scalar_multiplier(
    d: &Density<Constrained>,
    expr: ExprId,
    state_var: VarId,
) -> Option<(ExprId, Option<ExprId>, bool)> {
    let node = d.exprs.get(expr)?;
    match &node.kind {
        ExprKind::Map {
            op: MapOp::Neg,
            args,
        } if args.len() == 1 => {
            let (inner, scale, neg) = strip_scalar_multiplier(d, args[0], state_var)?;
            Some((inner, scale, !neg))
        }
        ExprKind::Map {
            op: MapOp::Mul,
            args,
        } if args.len() == 2 => {
            let l_uses = expr_uses_var(d, args[0], state_var);
            let r_uses = expr_uses_var(d, args[1], state_var);
            match (l_uses, r_uses) {
                (true, false) => Some((args[0], Some(args[1]), false)),
                (false, true) => Some((args[1], Some(args[0]), false)),
                _ => None,
            }
        }
        _ => Some((expr, None, false)),
    }
}

/// Matches a scalar (within `obs_dim`) linear use of the latent GP vector:
/// - `f[i]` (`DirectPlate`, `obs_dim == latent_dim`)
/// - `f[idx[i]]` (`IndexedMap`)
/// - `(H @ f)[i]` or `dot(H[i], f)` (`LinearProjection`)
/// - Also handles deterministic aliases wrapped by a gather (`mu_obs = a + s * (H @ f); mu_obs[i]`),
///   propagating inner additive offsets and scalar multipliers into the caller's accumulators.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn match_scalar_latent_use(
    d: &Density<Constrained>,
    expr: ExprId,
    state_var: VarId,
    target: LatentTarget,
    latent_dim: DimId,
    obs_dim: DimId,
    offsets: &mut Vec<(bool, ExprId)>,
    scale: &mut Option<ExprId>,
    extra_neg: &mut bool,
) -> Option<DenseGpObsIndex> {
    let node = d.exprs.get(expr)?;
    match &node.kind {
        ExprKind::Gather {
            source,
            dim,
            axis: 0,
            index,
        } => {
            // Case 1: Direct or indexed gather of the latent vector `f` (or inline `L @ z`).
            if *dim == latent_dim && matches_latent_target_expr(d, *source, target) {
                if *dim == obs_dim && is_plate_index(d, *index, obs_dim) {
                    return Some(DenseGpObsIndex::DirectPlate);
                }
                if let Some(index_map_var) =
                    extract_index_map_gather(d, *index, latent_dim, obs_dim)
                {
                    return Some(DenseGpObsIndex::IndexedMap {
                        obs_dim,
                        index_map_var,
                    });
                }
                return None;
            }

            // Case 2: Gather `(H @ f)[i]` (or `(a + s * (H @ f))[i]` via det var `mu_obs`) along `obs_dim`.
            if *dim == obs_dim && is_plate_index(d, *index, obs_dim) {
                let unwrapped = unwrap_det_chain_preserving_target(d, *source, target);
                if let Some(design_expr) =
                    match_matvec_with_target(d, unwrapped, state_var, target, latent_dim, obs_dim)
                {
                    return Some(DenseGpObsIndex::LinearProjection { design_expr });
                }
                let mut inner_offsets = Vec::new();
                if let Some((core, inner_add_neg)) =
                    strip_additive_offsets(d, unwrapped, state_var, &mut inner_offsets)
                    && let Some((inner, inner_scale, inner_mul_neg)) =
                        strip_scalar_multiplier(d, core, state_var)
                {
                    if inner_scale.is_some() && scale.is_some() {
                        return None;
                    }
                    if obs_dim == latent_dim && matches_latent_target_expr(d, inner, target) {
                        offsets.extend(inner_offsets);
                        if inner_scale.is_some() {
                            *scale = inner_scale;
                        }
                        *extra_neg ^= inner_add_neg ^ inner_mul_neg;
                        return Some(DenseGpObsIndex::DirectPlate);
                    }
                    if let Some(design_expr) =
                        match_matvec_with_target(d, inner, state_var, target, latent_dim, obs_dim)
                    {
                        offsets.extend(inner_offsets);
                        if inner_scale.is_some() {
                            *scale = inner_scale;
                        }
                        *extra_neg ^= inner_add_neg ^ inner_mul_neg;
                        return Some(DenseGpObsIndex::LinearProjection { design_expr });
                    }
                }
            }

            // Case 3: Gather of a deterministic alias `eta = a + s * f` indexed by `idx[i]`.
            if *dim == latent_dim
                && let Some(index_map_var) =
                    extract_index_map_gather(d, *index, latent_dim, obs_dim)
            {
                let unwrapped = unwrap_det_chain_preserving_target(d, *source, target);
                let mut inner_offsets = Vec::new();
                if let Some((core, inner_add_neg)) =
                    strip_additive_offsets(d, unwrapped, state_var, &mut inner_offsets)
                    && let Some((inner, inner_scale, inner_mul_neg)) =
                        strip_scalar_multiplier(d, core, state_var)
                    && matches_latent_target_expr(d, inner, target)
                {
                    if inner_scale.is_some() && scale.is_some() {
                        return None;
                    }
                    offsets.extend(inner_offsets);
                    if inner_scale.is_some() {
                        *scale = inner_scale;
                    }
                    *extra_neg ^= inner_add_neg ^ inner_mul_neg;
                    return Some(DenseGpObsIndex::IndexedMap {
                        obs_dim,
                        index_map_var,
                    });
                }
            }

            None
        }
        // Case 4: Row-wise dot product `dot(H[i], f)` or `dot(f, H[i])`.
        ExprKind::Contract { inputs, output } if inputs.len() == 2 && output.is_empty() => {
            let (e0, l0) = &inputs[0];
            let (e1, l1) = &inputs[1];
            if l0.len() != 1 || l1.len() != 1 || l0[0] != l1[0] {
                return None;
            }
            if matches_latent_target_expr(d, *e1, target) && !expr_uses_var(d, *e0, state_var) {
                let design_expr = extract_row_gather_source(d, *e0, obs_dim, latent_dim)?;
                return Some(DenseGpObsIndex::LinearProjection { design_expr });
            }
            if matches_latent_target_expr(d, *e0, target) && !expr_uses_var(d, *e1, state_var) {
                let design_expr = extract_row_gather_source(d, *e1, obs_dim, latent_dim)?;
                return Some(DenseGpObsIndex::LinearProjection { design_expr });
            }
            None
        }
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } if *vid != state_var => {
            let init = det_var_init(d, *vid)?;
            match_scalar_latent_use(
                d, init, state_var, target, latent_dim, obs_dim, offsets, scale, extra_neg,
            )
        }
        _ => None,
    }
}

enum VectorLatentUse {
    Identity,
    Matrix(ExprId),
}

/// Matches a vector-valued linear use of the latent GP vector for `mv_normal` observations:
/// - `f` (when `obs_dim == latent_dim`, returning `VectorLatentUse::Identity` for `H = I`)
/// - `H @ f` (returning `VectorLatentUse::Matrix(H)`)
fn match_vector_latent_use(
    d: &Density<Constrained>,
    expr: ExprId,
    state_var: VarId,
    target: LatentTarget,
    latent_dim: DimId,
    obs_dim: DimId,
) -> Option<VectorLatentUse> {
    if obs_dim == latent_dim && matches_latent_target_expr(d, expr, target) {
        return Some(VectorLatentUse::Identity);
    }
    let unwrapped = unwrap_det_chain_preserving_target(d, expr, target);
    if obs_dim == latent_dim && matches_latent_target_expr(d, unwrapped, target) {
        return Some(VectorLatentUse::Identity);
    }
    if let Some(h) = match_matvec_with_target(d, unwrapped, state_var, target, latent_dim, obs_dim)
    {
        return Some(VectorLatentUse::Matrix(h));
    }
    None
}

fn match_matvec_with_target(
    d: &Density<Constrained>,
    expr: ExprId,
    state_var: VarId,
    target: LatentTarget,
    latent_dim: DimId,
    obs_dim: DimId,
) -> Option<ExprId> {
    let ExprKind::Contract { inputs, output } = &d.exprs.get(expr)?.kind else {
        return None;
    };
    if inputs.len() != 2 || output.len() != 1 {
        return None;
    }
    let out_lbl = output[0];
    let (e0, l0) = &inputs[0];
    let (e1, l1) = &inputs[1];

    // Standard `H @ f`: `[(H, [0, 1]), (f, [1])] -> [0]`
    if l0.len() == 2
        && l1.len() == 1
        && l0[0] == out_lbl
        && l0[1] == l1[0]
        && matches_latent_target_expr(d, *e1, target)
        && !expr_uses_var(d, *e0, state_var)
        && expr_dims(d, *e0).as_deref() == Some(&[obs_dim, latent_dim])
    {
        return Some(*e0);
    }
    // Commuted operand order `[(f, [1]), (H, [0, 1])] -> [0]`
    if l1.len() == 2
        && l0.len() == 1
        && l1[0] == out_lbl
        && l1[1] == l0[0]
        && matches_latent_target_expr(d, *e0, target)
        && !expr_uses_var(d, *e1, state_var)
        && expr_dims(d, *e1).as_deref() == Some(&[obs_dim, latent_dim])
    {
        return Some(*e1);
    }
    None
}

fn matches_latent_target_expr(
    d: &Density<Constrained>,
    expr: ExprId,
    target: LatentTarget,
) -> bool {
    match target {
        LatentTarget::Var(vid) => expr_is_var_ref(d, expr, vid),
        LatentTarget::InlineMatVec { chol_factor, z_var } => {
            extract_square_matvec(d, expr, z_var).is_some_and(|l| l == chol_factor)
        }
    }
}

fn unwrap_det_chain_preserving_target(
    d: &Density<Constrained>,
    mut expr: ExprId,
    target: LatentTarget,
) -> ExprId {
    for _ in 0..32 {
        if matches_latent_target_expr(d, expr, target) {
            return expr;
        }
        let Some(ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        }) = d.exprs.get(expr).map(|n| &n.kind)
        else {
            return expr;
        };
        let Some(init) = det_var_init(d, *vid) else {
            return expr;
        };
        expr = init;
    }
    expr
}

fn find_std_normal_prior(
    d: &Density<Constrained>,
    var_id: VarId,
    latent_dim: DimId,
) -> Option<&Factor> {
    d.factors.iter().find(|factor| {
        if factor.plates != [latent_dim] {
            return false;
        }
        let FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Latent,
        } = &factor.kind
        else {
            return false;
        };
        args.len() == 2
            && is_plate_gather_of_var(d, *value, var_id, latent_dim)
            && is_const_f64(d, args[0], 0.0)
            && is_const_f64(d, args[1], 1.0)
    })
}

fn find_non_centered_det_alias(
    d: &Density<Constrained>,
    z_var: VarId,
    latent_dim: DimId,
) -> Option<(VarId, Option<ExprId>, ExprId)> {
    for det in &d.deterministic_vars {
        if det.ty.dtype != Dtype::Real || det.ty.dims != [latent_dim] {
            continue;
        }
        let Some(init) = det.init else {
            continue;
        };
        if let Some((mean, chol)) = match_non_centered_transform(d, init, z_var, latent_dim) {
            return Some((det.id, mean, chol));
        }
    }
    None
}

fn find_inline_non_centered_chol(
    d: &Density<Constrained>,
    z_var: VarId,
    latent_dim: DimId,
) -> Option<(Option<ExprId>, ExprId)> {
    for factor in &d.factors {
        let FactorKind::Dist {
            role: FactorRole::Observed,
            args,
            ..
        } = &factor.kind
        else {
            continue;
        };
        if let Some(&mean_arg) = args.first()
            && let Some(chol) = find_square_matvec_in_expr(d, mean_arg, z_var, latent_dim)
        {
            return Some((None, chol));
        }
    }
    None
}

fn find_square_matvec_in_expr(
    d: &Density<Constrained>,
    expr: ExprId,
    z_var: VarId,
    latent_dim: DimId,
) -> Option<ExprId> {
    if let Some(l) = extract_square_matvec(d, expr, z_var)
        && expr_dims(d, l).as_deref() == Some(&[latent_dim, latent_dim])
    {
        return Some(l);
    }
    let node = d.exprs.get(expr)?;
    match &node.kind {
        ExprKind::Gather { source, .. } => {
            find_square_matvec_in_expr(d, *source, z_var, latent_dim)
        }
        ExprKind::Map { args, .. } => args
            .iter()
            .find_map(|&a| find_square_matvec_in_expr(d, a, z_var, latent_dim)),
        ExprKind::Contract { inputs, .. } => inputs
            .iter()
            .find_map(|&(e, _)| find_square_matvec_in_expr(d, e, z_var, latent_dim)),
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } if *vid != z_var => {
            let init = det_var_init(d, *vid)?;
            find_square_matvec_in_expr(d, init, z_var, latent_dim)
        }
        _ => None,
    }
}

/// Matches `L @ z` or `mu + L @ z` or `L @ z + mu` where `L` has dims `[N, N]`.
fn match_non_centered_transform(
    d: &Density<Constrained>,
    expr: ExprId,
    z_var: VarId,
    latent_dim: DimId,
) -> Option<(Option<ExprId>, ExprId)> {
    if let Some(l) = extract_square_matvec(d, expr, z_var)
        && expr_dims(d, l).as_deref() == Some(&[latent_dim, latent_dim])
    {
        return Some((None, l));
    }
    let ExprKind::Map {
        op: MapOp::Add,
        args,
    } = &d.exprs.get(expr)?.kind
    else {
        return None;
    };
    if args.len() != 2 {
        return None;
    }
    if let Some(l) = extract_square_matvec(d, args[1], z_var)
        && expr_dims(d, l).as_deref() == Some(&[latent_dim, latent_dim])
    {
        return Some((Some(args[0]), l));
    }
    if let Some(l) = extract_square_matvec(d, args[0], z_var)
        && expr_dims(d, l).as_deref() == Some(&[latent_dim, latent_dim])
    {
        return Some((Some(args[1]), l));
    }
    None
}

fn extract_square_matvec(d: &Density<Constrained>, expr: ExprId, z_var: VarId) -> Option<ExprId> {
    let ExprKind::Contract { inputs, output } = &d.exprs.get(expr)?.kind else {
        return None;
    };
    if inputs.len() != 2 || output.len() != 1 {
        return None;
    }
    let out_lbl = output[0];
    let (e0, l0) = &inputs[0];
    let (e1, l1) = &inputs[1];
    if l0.len() == 2
        && l1.len() == 1
        && l0[0] == out_lbl
        && l0[1] == l1[0]
        && expr_is_var_ref(d, *e1, z_var)
    {
        return Some(*e0);
    }
    if l1.len() == 2
        && l0.len() == 1
        && l1[0] == out_lbl
        && l1[1] == l0[0]
        && expr_is_var_ref(d, *e0, z_var)
    {
        return Some(*e1);
    }
    None
}

fn summarize_covariance_kernel(d: &Density<Constrained>, expr: ExprId) -> DenseGpKernelSummary {
    let resolved = resolve_det_expr(d, expr);
    let pos_data = positive_declared_data_vars(d);
    if let Some(ExprKind::LinOp(linop)) = d.exprs.get(resolved).map(|n| &n.kind) {
        let mut kernels = Vec::new();
        collect_gp_kernels(linop, &mut kernels);
        let has_additive_positive_jitter = linop_has_additive_positive_jitter(d, linop, &pos_data);
        let psd_status = linop.structural_psd(&|e| is_gp_positive_expr(d, e, &pos_data));
        DenseGpKernelSummary {
            kernels,
            has_additive_positive_jitter,
            psd_status,
        }
    } else {
        DenseGpKernelSummary {
            kernels: Vec::new(),
            has_additive_positive_jitter: false,
            psd_status: PsdStatus::RequiresCheck,
        }
    }
}

fn collect_gp_kernels(linop: &LinOp, out: &mut Vec<GpKernel>) {
    match linop {
        LinOp::Kernel { kernel, .. } => out.push(*kernel),
        LinOp::Sum(terms) => {
            for t in terms {
                collect_gp_kernels(t, out);
            }
        }
        LinOp::Scale { op, .. } | LinOp::BlockDiag { block: op, .. } => {
            collect_gp_kernels(op, out);
        }
        LinOp::Kron(a, b) => {
            collect_gp_kernels(a, out);
            collect_gp_kernels(b, out);
        }
        LinOp::Congruence {
            inner: Some(inner), ..
        } => collect_gp_kernels(inner, out),
        LinOp::Diag { .. }
        | LinOp::Dense { .. }
        | LinOp::Sparse { .. }
        | LinOp::LowRank { .. }
        | LinOp::StateSpace { .. }
        | LinOp::Congruence { inner: None, .. } => {}
    }
}

fn linop_has_additive_positive_jitter(
    d: &Density<Constrained>,
    linop: &LinOp,
    pos_data: &BTreeSet<VarId>,
) -> bool {
    match linop {
        LinOp::Diag { diag, .. } => is_gp_positive_expr(d, *diag, pos_data),
        LinOp::Kernel {
            kernel: GpKernel::WhiteNoise,
            params,
            ..
        } => params
            .first()
            .is_some_and(|&p| is_gp_positive_expr(d, p, pos_data)),
        LinOp::Sum(terms) => terms
            .iter()
            .any(|t| linop_has_additive_positive_jitter(d, t, pos_data)),
        _ => false,
    }
}

fn collect_dependent_det_vars(d: &Density<Constrained>, target: VarId) -> Vec<VarId> {
    d.deterministic_vars
        .iter()
        .filter(|dv| dv.init.is_some_and(|e| expr_uses_var(d, e, target)))
        .map(|dv| dv.id)
        .collect()
}

fn positive_declared_data_vars(d: &Density<Constrained>) -> BTreeSet<VarId> {
    d.data_vars
        .iter()
        .filter(|v| match v.ty.support {
            Support::Lower(lo) | Support::Interval(lo, _) => is_const_nonneg(d, lo),
            _ => false,
        })
        .map(|v| v.id)
        .collect()
}

fn is_const_nonneg(d: &Density<Constrained>, expr: ExprId) -> bool {
    match d.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Real(c)),
            ..
        }) => *c >= 0.0 && c.is_finite(),
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Int(c)),
            ..
        }) => *c >= 0,
        _ => false,
    }
}

fn is_gp_positive_expr(
    d: &Density<Constrained>,
    expr: ExprId,
    pos_data_vars: &BTreeSet<VarId>,
) -> bool {
    is_positive_expr(d, expr) || is_provably_positive_expr(d, expr, pos_data_vars, true)
}

fn is_additive_expr(d: &Density<Constrained>, expr: ExprId) -> bool {
    matches!(
        d.exprs.get(expr).map(|n| &n.kind),
        Some(ExprKind::Map {
            op: MapOp::Add | MapOp::Sub | MapOp::Neg,
            ..
        })
    )
}

fn expr_is_var_ref(d: &Density<Constrained>, expr: ExprId, target: VarId) -> bool {
    matches!(
        d.exprs.get(expr).map(|n| &n.kind),
        Some(ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        }) if *vid == target
    )
}

fn det_var_init(d: &Density<Constrained>, var_id: VarId) -> Option<ExprId> {
    d.deterministic_vars
        .iter()
        .find(|v| v.id == var_id)
        .and_then(|v| v.init)
}

fn resolve_det_expr(d: &Density<Constrained>, mut expr: ExprId) -> ExprId {
    for _ in 0..32 {
        let Some(ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        }) = d.exprs.get(expr).map(|n| &n.kind)
        else {
            return expr;
        };
        let Some(init) = det_var_init(d, *vid) else {
            return expr;
        };
        expr = init;
    }
    expr
}

fn is_plate_index(d: &Density<Constrained>, expr: ExprId, dim: DimId) -> bool {
    matches!(
        d.exprs.get(expr).map(|n| &n.kind),
        Some(ExprKind::Atom {
            atom: Atom::PlateIndex(p),
            ..
        }) if *p == dim
    )
}

fn is_plate_gather_of_var(
    d: &Density<Constrained>,
    expr: ExprId,
    var_id: VarId,
    dim: DimId,
) -> bool {
    matches!(
        d.exprs.get(expr).map(|n| &n.kind),
        Some(ExprKind::Gather {
            source,
            dim: gd,
            axis: 0,
            index,
        }) if *gd == dim && expr_is_var_ref(d, *source, var_id) && is_plate_index(d, *index, dim)
    )
}

fn is_const_f64(d: &Density<Constrained>, expr: ExprId, expected: f64) -> bool {
    match d.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            ..
        }) => v.to_bits() == expected.to_bits(),
        #[allow(clippy::cast_precision_loss)]
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            ..
        }) => (*v as f64).to_bits() == expected.to_bits(),
        _ => false,
    }
}

fn extract_data_plate_gather(
    d: &Density<Constrained>,
    expr: ExprId,
    obs_dim: DimId,
) -> Option<VarId> {
    let ExprKind::Gather {
        source,
        dim,
        axis: 0,
        index,
    } = &d.exprs.get(expr)?.kind
    else {
        return None;
    };
    if *dim != obs_dim || !is_plate_index(d, *index, obs_dim) {
        return None;
    }
    let ExprKind::Atom {
        atom: Atom::Ref(vid),
        ..
    } = &d.exprs.get(*source)?.kind
    else {
        return None;
    };
    d.data_vars
        .iter()
        .any(|v| v.id == *vid && v.ty.dtype == Dtype::Real && v.ty.dims == [obs_dim])
        .then_some(*vid)
}

fn extract_data_1d_var(d: &Density<Constrained>, expr: ExprId) -> Option<(VarId, DimId)> {
    let ExprKind::Atom {
        atom: Atom::Ref(vid),
        ..
    } = &d.exprs.get(expr)?.kind
    else {
        return None;
    };
    let v = d.data_vars.iter().find(|v| v.id == *vid)?;
    if v.ty.dtype == Dtype::Real && v.ty.dims.len() == 1 {
        Some((*vid, v.ty.dims[0]))
    } else {
        None
    }
}

fn extract_index_map_gather(
    d: &Density<Constrained>,
    expr: ExprId,
    target_dim: DimId,
    obs_dim: DimId,
) -> Option<VarId> {
    let ExprKind::Gather {
        source,
        dim,
        axis: 0,
        index,
    } = &d.exprs.get(expr)?.kind
    else {
        return None;
    };
    if *dim != obs_dim || !is_plate_index(d, *index, obs_dim) {
        return None;
    }
    let ExprKind::Atom {
        atom: Atom::Ref(vid),
        ..
    } = &d.exprs.get(*source)?.kind
    else {
        return None;
    };
    d.data_vars
        .iter()
        .any(|v| v.id == *vid && v.ty.dtype == Dtype::Index(target_dim) && v.ty.dims == [obs_dim])
        .then_some(*vid)
}

fn extract_row_gather_source(
    d: &Density<Constrained>,
    expr: ExprId,
    obs_dim: DimId,
    latent_dim: DimId,
) -> Option<ExprId> {
    let ExprKind::Gather {
        source,
        dim,
        axis: 0,
        index,
    } = &d.exprs.get(expr)?.kind
    else {
        return None;
    };
    if *dim == obs_dim
        && is_plate_index(d, *index, obs_dim)
        && expr_dims(d, *source).as_deref() == Some(&[obs_dim, latent_dim])
    {
        Some(*source)
    } else {
        None
    }
}

fn expr_dims(d: &Density<Constrained>, expr: ExprId) -> Option<Vec<DimId>> {
    let node = d.exprs.get(expr)?;
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => d
            .state_vars
            .iter()
            .chain(&d.data_vars)
            .chain(&d.deterministic_vars)
            .find(|v| v.id == *vid)
            .map(|v| v.ty.dims.clone()),
        ExprKind::Atom {
            atom: Atom::Fill { .. },
            dims,
        } => Some(dims.clone()),
        ExprKind::Atom { .. } => Some(Vec::new()),
        ExprKind::LinOp(op) => op.primary_dim().map(|dim| vec![dim, dim]),
        ExprKind::Gather { source, dim, .. } => {
            let mut dims = expr_dims(d, *source)?;
            if let Some(pos) = dims.iter().position(|&x| x == *dim) {
                dims.remove(pos);
            }
            Some(dims)
        }
        ExprKind::Map { op, args } => {
            if let MapOp::Expand(dim) = op {
                let mut dims = expr_dims(d, *args.first()?)?;
                if !dims.contains(dim) {
                    dims.push(*dim);
                }
                return Some(dims);
            }
            let mut best = Vec::new();
            for &a in args {
                let ad = expr_dims(d, a)?;
                if ad.len() > best.len() {
                    best = ad;
                }
            }
            Some(best)
        }
        ExprKind::Contract { inputs, output } => {
            let mut out = Vec::with_capacity(output.len());
            for &lbl in output {
                let mut found = None;
                for (inp_e, inp_lbls) in inputs {
                    if let Some(pos) = inp_lbls.iter().position(|&l| l == lbl)
                        && let Some(ds) = expr_dims(d, *inp_e)
                        && let Some(&dim) = ds.get(pos)
                    {
                        found = Some(dim);
                        break;
                    }
                }
                out.push(found?);
            }
            Some(out)
        }
        _ => None,
    }
}

fn expr_is_data_stage(d: &Density<Constrained>, expr: ExprId) -> bool {
    let mut vars = Vec::new();
    collect_expr_vars(d, expr, &mut vars);
    vars.into_iter().all(|vid| {
        d.state_vars.iter().all(|s| s.id != vid)
            && d.data_vars
                .iter()
                .chain(&d.deterministic_vars)
                .find(|v| v.id == vid)
                .is_none_or(|v| matches!(v.ty.stage, Stage::Static | Stage::Data))
    })
}

fn expr_varies_over_dim(d: &Density<Constrained>, expr: ExprId, target_dim: DimId) -> bool {
    let mut visited = Vec::new();
    expr_varies_over_dim_inner(d, expr, target_dim, &mut visited)
}

fn expr_varies_over_dim_inner(
    d: &Density<Constrained>,
    expr: ExprId,
    target_dim: DimId,
    visited: &mut Vec<VarId>,
) -> bool {
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::PlateIndex(dim),
            ..
        } => *dim == target_dim,
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => {
            if visited.contains(vid) {
                return false;
            }
            visited.push(*vid);
            if let Some(init) = det_var_init(d, *vid) {
                return expr_varies_over_dim_inner(d, init, target_dim, visited);
            }
            false
        }
        ExprKind::Atom { .. } => false,
        ExprKind::Map { args, .. } => args
            .iter()
            .any(|&a| expr_varies_over_dim_inner(d, a, target_dim, visited)),
        ExprKind::Call { kernel, args } => {
            args.iter()
                .any(|&a| expr_varies_over_dim_inner(d, a, target_dim, visited))
                || numenomics_model::parse_user_ode_kernel(&kernel.0)
                    .and_then(|(_, ode_id)| d.user_ode(ode_id))
                    .is_some_and(|ode| expr_varies_over_dim_inner(d, ode.rhs, target_dim, visited))
                || numenomics_model::parse_user_algebra_kernel(&kernel.0)
                    .and_then(|alg_id| d.user_algebra(alg_id))
                    .is_some_and(|alg| {
                        expr_varies_over_dim_inner(d, alg.residual, target_dim, visited)
                    })
        }
        ExprKind::Gather { source, index, .. } => {
            expr_varies_over_dim_inner(d, *source, target_dim, visited)
                || expr_varies_over_dim_inner(d, *index, target_dim, visited)
        }
        ExprKind::Reduce { arg, .. } => expr_varies_over_dim_inner(d, *arg, target_dim, visited),
        ExprKind::Contract { inputs, .. } => inputs
            .iter()
            .any(|&(e, _)| expr_varies_over_dim_inner(d, e, target_dim, visited)),
        ExprKind::LinOp(op) => {
            let mut exprs = Vec::new();
            op.collect_exprs(&mut exprs);
            exprs
                .into_iter()
                .any(|e| expr_varies_over_dim_inner(d, e, target_dim, visited))
        }
        ExprKind::Scan { init, body, .. } => {
            expr_varies_over_dim_inner(d, *init, target_dim, visited)
                || expr_varies_over_dim_inner(d, *body, target_dim, visited)
        }
    }
}

fn dim_name(d: &Density<Constrained>, dim: DimId) -> String {
    d.dims
        .iter()
        .find(|decl| decl.id == dim)
        .map_or_else(|| format!("dim_{}", dim.0), |decl| decl.name.clone())
}

fn var_name(d: &Density<Constrained>, var: VarId) -> String {
    d.state_vars
        .iter()
        .chain(&d.data_vars)
        .chain(&d.deterministic_vars)
        .find(|v| v.id == var)
        .map_or_else(|| format!("var_{}", var.0), |v| v.name.clone())
}

/// Exact dense Gaussian Process linear-algebra and Matheron conditional reconstruction helpers
/// (Astra Audit §4.1, `Numenomics/numenomics#186`).
///
/// Provided for scaffolding verification and future Pass 4 certified runtime lowering.
pub mod math {
    use numenomics_core::simd::cholesky_in_place;
    use std::f64::consts::PI;

    /// Exact dense GP marginalization and conditional posterior factorization for:
    /// - Prior: `f ~ N(mu, K)` (`N`-dimensional, `K` symmetric positive definite)
    /// - Likelihood: `y | f ~ N(a + H f, R)` (`M`-dimensional, `H` is `M x N`, `R` is `M x M` SPD)
    #[derive(Debug, Clone)]
    pub struct DenseGpExactFactorization {
        /// Latent dimension `N`.
        pub n: usize,
        /// Observation dimension `M`.
        pub m: usize,
        /// Marginal mean `m_y = a + H mu` (length `M`).
        pub marginal_mean: Vec<f64>,
        /// Marginal covariance `C = H K H^T + R` (`M x M`, row-major).
        pub marginal_cov: Vec<f64>,
        /// Lower-triangular Cholesky factor `L_C` of `C` (`M x M`, row-major).
        pub chol_c: Vec<f64>,
        /// Exact marginal log-density `log N(y | a + H mu, H K H^T + R)`.
        pub marginal_logp: f64,
        /// Exact `v = C^{-1} (y - a - H mu)` (length `M`).
        pub alpha_vec: Vec<f64>,
        /// Exact posterior mean `mu_post = mu + K H^T C^{-1} (y - a - H mu)` (length `N`).
        pub posterior_mean: Vec<f64>,
        /// Exact posterior covariance `Sigma_post = K - K H^T C^{-1} H K` (`N x N`, row-major).
        pub posterior_cov: Vec<f64>,
        /// Gain matrix `G = K H^T C^{-1}` (`N x M`, row-major) used by Matheron's rule.
        pub kalman_gain: Vec<f64>,
    }

    /// Forward-substitutes `L x = b` for lower-triangular `L` (`n x n`, row-major).
    #[must_use]
    pub fn solve_lower_vec(n: usize, l: &[f64], b: &[f64]) -> Option<Vec<f64>> {
        if l.len() != n * n || b.len() != n {
            return None;
        }
        let mut x = vec![0.0_f64; n];
        for i in 0..n {
            let mut sum = b[i];
            for j in 0..i {
                sum -= l[i * n + j] * x[j];
            }
            let diag = l[i * n + i];
            if !diag.is_finite() || diag <= 0.0 {
                return None;
            }
            x[i] = sum / diag;
        }
        Some(x)
    }

    /// Back-substitutes `L^T x = b` for lower-triangular `L` (`n x n`, row-major).
    #[must_use]
    pub fn solve_upper_transpose_vec(n: usize, l: &[f64], b: &[f64]) -> Option<Vec<f64>> {
        if l.len() != n * n || b.len() != n {
            return None;
        }
        let mut x = vec![0.0_f64; n];
        for i in (0..n).rev() {
            let mut sum = b[i];
            for j in (i + 1)..n {
                sum -= l[j * n + i] * x[j];
            }
            let diag = l[i * n + i];
            if !diag.is_finite() || diag <= 0.0 {
                return None;
            }
            x[i] = sum / diag;
        }
        Some(x)
    }

    /// Builds a 1D RBF covariance matrix `K_ij = alpha^2 exp(-(x_i - x_j)^2 / (2 ell^2)) + jitter * delta_ij`.
    #[must_use]
    pub fn rbf_covariance_1d(x: &[f64], alpha: f64, ell: f64, jitter: f64) -> Vec<f64> {
        let n = x.len();
        let a2 = alpha * alpha;
        let inv_2ell2 = 0.5 / (ell * ell);
        let mut k = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..=i {
                let d = x[i] - x[j];
                let val = a2 * (-(d * d) * inv_2ell2).exp() + if i == j { jitter } else { 0.0 };
                k[i * n + j] = val;
                k[j * n + i] = val;
            }
        }
        k
    }

    /// Evaluates exact `log N(x | mu, cov)` via Cholesky factorization.
    #[must_use]
    pub fn mv_normal_logp(x: &[f64], mu: &[f64], cov: &[f64]) -> Option<f64> {
        let n = x.len();
        if mu.len() != n || cov.len() != n * n {
            return None;
        }
        let mut l = cov.to_vec();
        cholesky_in_place(&mut l, n).ok()?;
        let diff: Vec<f64> = x.iter().zip(mu).map(|(xi, mi)| xi - mi).collect();
        let u = solve_lower_vec(n, &l, &diff)?;
        let log_det_half: f64 = (0..n).map(|i| l[i * n + i].ln()).sum();
        let quad: f64 = u.iter().map(|v| v * v).sum();
        #[allow(clippy::cast_precision_loss)]
        Some(-0.5 * (n as f64) * (2.0 * PI).ln() - log_det_half - 0.5 * quad)
    }

    /// Computes the exact dense GP marginal log-likelihood, posterior mean & covariance,
    /// and Kalman/Matheron gain `G = K H^T C^{-1}` for `f ~ N(mu, K)` and `y | f ~ N(a + H f, R)`.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn exact_dense_gp_factorization(
        n_latent: usize,
        m_obs: usize,
        mu: &[f64],
        k_prior: &[f64],
        a_offset: &[f64],
        h_obs: &[f64],
        r_noise: &[f64],
        obs_y: &[f64],
    ) -> Option<DenseGpExactFactorization> {
        if mu.len() != n_latent
            || k_prior.len() != n_latent * n_latent
            || a_offset.len() != m_obs
            || h_obs.len() != m_obs * n_latent
            || r_noise.len() != m_obs * m_obs
            || obs_y.len() != m_obs
        {
            return None;
        }

        // HK = H * K (m_obs x n_latent)
        let mut hk = vec![0.0_f64; m_obs * n_latent];
        for row in 0..m_obs {
            for col in 0..n_latent {
                let mut acc = 0.0;
                for inner in 0..n_latent {
                    acc += h_obs[row * n_latent + inner] * k_prior[inner * n_latent + col];
                }
                hk[row * n_latent + col] = acc;
            }
        }

        // C = H K H^T + R (m_obs x m_obs)
        let mut cov_c = vec![0.0_f64; m_obs * m_obs];
        for row in 0..m_obs {
            for col in 0..=row {
                let mut acc = r_noise[row * m_obs + col];
                for inner in 0..n_latent {
                    acc += hk[row * n_latent + inner] * h_obs[col * n_latent + inner];
                }
                cov_c[row * m_obs + col] = acc;
                cov_c[col * m_obs + row] = acc;
            }
        }

        // m_y = a + H mu
        let mut marginal_mean = vec![0.0_f64; m_obs];
        for row in 0..m_obs {
            let mut acc = a_offset[row];
            for col in 0..n_latent {
                acc += h_obs[row * n_latent + col] * mu[col];
            }
            marginal_mean[row] = acc;
        }

        let mut chol_c = cov_c.clone();
        cholesky_in_place(&mut chol_c, m_obs).ok()?;
        let resid: Vec<f64> = obs_y
            .iter()
            .zip(&marginal_mean)
            .map(|(yi, mi)| yi - mi)
            .collect();
        let whitened_u = solve_lower_vec(m_obs, &chol_c, &resid)?;
        let alpha_vec = solve_upper_transpose_vec(m_obs, &chol_c, &whitened_u)?;

        let log_det_half: f64 = (0..m_obs).map(|idx| chol_c[idx * m_obs + idx].ln()).sum();
        let quad: f64 = whitened_u.iter().map(|val| val * val).sum();
        #[allow(clippy::cast_precision_loss)]
        let marginal_logp = -0.5 * (m_obs as f64) * (2.0 * PI).ln() - log_det_half - 0.5 * quad;

        // Solve L_C W = H K column-by-column -> W is m_obs x n_latent, and G^T = L_C^{-T} W -> G = K H^T C^{-1}.
        let mut woodbury_w = vec![0.0_f64; m_obs * n_latent];
        let mut kalman_gain = vec![0.0_f64; n_latent * m_obs];
        for col in 0..n_latent {
            let col_hk: Vec<f64> = (0..m_obs).map(|row| hk[row * n_latent + col]).collect();
            let col_w = solve_lower_vec(m_obs, &chol_c, &col_hk)?;
            let col_gt = solve_upper_transpose_vec(m_obs, &chol_c, &col_w)?;
            for row in 0..m_obs {
                woodbury_w[row * n_latent + col] = col_w[row];
                kalman_gain[col * m_obs + row] = col_gt[row];
            }
        }

        // mu_post = mu + W^T u = mu + G (y - a - H mu)
        let mut posterior_mean = vec![0.0_f64; n_latent];
        for col in 0..n_latent {
            let mut acc = mu[col];
            for row in 0..m_obs {
                acc += woodbury_w[row * n_latent + col] * whitened_u[row];
            }
            posterior_mean[col] = acc;
        }

        // Sigma_post = K - W^T W
        let mut posterior_cov = vec![0.0_f64; n_latent * n_latent];
        for row in 0..n_latent {
            for col in 0..=row {
                let mut acc = k_prior[row * n_latent + col];
                for inner in 0..m_obs {
                    acc -= woodbury_w[inner * n_latent + row] * woodbury_w[inner * n_latent + col];
                }
                posterior_cov[row * n_latent + col] = acc;
                posterior_cov[col * n_latent + row] = acc;
            }
        }

        Some(DenseGpExactFactorization {
            n: n_latent,
            m: m_obs,
            marginal_mean,
            marginal_cov: cov_c,
            chol_c,
            marginal_logp,
            alpha_vec,
            posterior_mean,
            posterior_cov,
            kalman_gain,
        })
    }

    /// Evaluates one exact Matheron conditional sample (Astra Audit §4.1):
    ///
    /// Given independent standard-normal draws `eps_f` (length `n`) and `eps_y` (length `m`),
    /// forms `f_0 = mu + L_K eps_f` and `e_0 = L_R eps_y`, returning:
    /// `f = f_0 + K H^T C^{-1} (y - a - H f_0 - e_0)`.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn matheron_sample(
        fact: &DenseGpExactFactorization,
        mu: &[f64],
        chol_k: &[f64],
        a_offset: &[f64],
        h_obs: &[f64],
        chol_r: &[f64],
        y: &[f64],
        eps_f: &[f64],
        eps_y: &[f64],
    ) -> Option<Vec<f64>> {
        let (n, m) = (fact.n, fact.m);
        if mu.len() != n
            || chol_k.len() != n * n
            || a_offset.len() != m
            || h_obs.len() != m * n
            || chol_r.len() != m * m
            || y.len() != m
            || eps_f.len() != n
            || eps_y.len() != m
        {
            return None;
        }

        // f_0 = mu + L_K eps_f
        let mut f0 = vec![0.0_f64; n];
        for i in 0..n {
            let mut s = mu[i];
            for j in 0..=i {
                s += chol_k[i * n + j] * eps_f[j];
            }
            f0[i] = s;
        }

        // e_0 = L_R eps_y, delta = y - a - H f_0 - e_0
        let mut delta = vec![0.0_f64; m];
        for i in 0..m {
            let mut hf0 = 0.0;
            for j in 0..n {
                hf0 += h_obs[i * n + j] * f0[j];
            }
            let mut e0 = 0.0;
            for j in 0..=i {
                e0 += chol_r[i * m + j] * eps_y[j];
            }
            delta[i] = y[i] - a_offset[i] - hf0 - e0;
        }

        // f = f_0 + G delta
        let mut f = f0;
        for i in 0..n {
            let mut corr = 0.0;
            for j in 0..m {
                corr += fact.kalman_gain[i * m + j] * delta[j];
            }
            f[i] += corr;
        }
        Some(f)
    }

    /// Computes the exact analytical pushforward covariance of Matheron's linear map:
    /// `(I - G H) K (I - G H)^T + G R G^T`, which algebraically equals `Sigma_post`.
    #[must_use]
    pub fn matheron_pushforward_covariance(
        fact: &DenseGpExactFactorization,
        k_prior: &[f64],
        h_obs: &[f64],
        r_noise: &[f64],
    ) -> Vec<f64> {
        let (n, m) = (fact.n, fact.m);
        // P = I - G H (n x n)
        let mut p = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..n {
                let mut gh = 0.0;
                for q in 0..m {
                    gh += fact.kalman_gain[i * m + q] * h_obs[q * n + j];
                }
                p[i * n + j] = if i == j { 1.0 - gh } else { -gh };
            }
        }
        // PK = P * K (n x n)
        let mut pk = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..n {
                let mut s = 0.0;
                for q in 0..n {
                    s += p[i * n + q] * k_prior[q * n + j];
                }
                pk[i * n + j] = s;
            }
        }
        // GR = G * R (n x m)
        let mut gr = vec![0.0_f64; n * m];
        for i in 0..n {
            for j in 0..m {
                let mut s = 0.0;
                for q in 0..m {
                    s += fact.kalman_gain[i * m + q] * r_noise[q * m + j];
                }
                gr[i * m + j] = s;
            }
        }
        // out = PK * P^T + GR * G^T
        let mut out = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..n {
                let mut s = 0.0;
                for q in 0..n {
                    s += pk[i * n + q] * p[j * n + q];
                }
                for q in 0..m {
                    s += gr[i * m + q] * fact.kalman_gain[j * m + q];
                }
                out[i * n + j] = s;
            }
        }
        out
    }

    /// Exact analytical marginal log-likelihood gradient `(d/d alpha, d/d ell, d/d sigma)`
    /// for canonical 1D RBF GP regression `f ~ N(0, K_rbf(x; alpha, ell) + jitter I)`,
    /// `y ~ N(f, sigma I)` using Astra Audit §4.1:
    /// `d_theta l = 0.5 * tr((v v^T - C^{-1}) d_theta C)`.
    #[must_use]
    pub fn rbf_marginal_grad_1d(
        inputs: &[f64],
        obs_y: &[f64],
        alpha: f64,
        ell: f64,
        jitter: f64,
        sigma: f64,
    ) -> Option<(f64, f64, f64)> {
        let dim = inputs.len();
        if obs_y.len() != dim {
            return None;
        }
        let k_base = rbf_covariance_1d(inputs, alpha, ell, 0.0);
        let mut cov_c = rbf_covariance_1d(inputs, alpha, ell, jitter);
        let sigma_sq = sigma * sigma;
        for idx in 0..dim {
            cov_c[idx * dim + idx] += sigma_sq;
        }
        let mut chol_l = cov_c;
        cholesky_in_place(&mut chol_l, dim).ok()?;
        let whitened_u = solve_lower_vec(dim, &chol_l, obs_y)?;
        let solved_v = solve_upper_transpose_vec(dim, &chol_l, &whitened_u)?;

        // Compute C^{-1} column by column via Cholesky solves.
        let mut c_inv = vec![0.0_f64; dim * dim];
        for col in 0..dim {
            let mut basis = vec![0.0_f64; dim];
            basis[col] = 1.0;
            let fwd = solve_lower_vec(dim, &chol_l, &basis)?;
            let inv_col = solve_upper_transpose_vec(dim, &chol_l, &fwd)?;
            for row in 0..dim {
                c_inv[row * dim + col] = inv_col[row];
            }
        }

        let inv_ell3 = 1.0 / (ell * ell * ell);
        let mut g_alpha = 0.0;
        let mut g_ell = 0.0;
        let mut g_sigma = 0.0;
        for row in 0..dim {
            for col in 0..dim {
                let weight = solved_v[row] * solved_v[col] - c_inv[row * dim + col];
                let d_alpha = 2.0 * k_base[row * dim + col] / alpha;
                let diff = inputs[row] - inputs[col];
                let d_ell = k_base[row * dim + col] * (diff * diff) * inv_ell3;
                g_alpha += 0.5 * weight * d_alpha;
                g_ell += 0.5 * weight * d_ell;
                if row == col {
                    g_sigma += 0.5 * weight * (2.0 * sigma);
                }
            }
        }
        Some((g_alpha, g_ell, g_sigma))
    }
}
