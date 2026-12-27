//! The four canonical factor kinds (`Dist`, `LogQuad`, `Table`, `Potential`) and typed bijectors.

use crate::expr::LinOp;
use crate::hash::CanonicalEncoder;
use crate::span::SourceSpan;
use crate::types::{DimId, ExprId, FactorId, VarId};
use serde::{Deserialize, Serialize};

/// Role of a distributional factor in a [`crate::Model`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FactorRole {
    /// Prior / generative density over a latent parameter variable.
    Latent,
    /// Likelihood factor conditioning on observed data.
    Observed,
}

impl FactorRole {
    pub(crate) fn encode_canonical(self, enc: &mut CanonicalEncoder) {
        enc.write_tag(match self {
            Self::Latent => 0,
            Self::Observed => 1,
        });
    }
}

/// Built-in probability distribution families in `ModelGraph` v2.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DistFamily {
    /// `normal(mu, sigma)`
    Normal,
    /// `half_normal(sigma)` on `(0, +∞)`
    HalfNormal,
    /// `student_t(nu, mu, sigma)`
    StudentT,
    /// `half_student_t(nu, sigma)` on `(0, +∞)`
    HalfStudentT,
    /// `cauchy(loc, scale)`
    Cauchy,
    /// `half_cauchy(scale)` on `(0, +∞)`
    HalfCauchy,
    /// `exponential(rate)` on `(0, +∞)`
    Exponential,
    /// `gamma(alpha, beta)` (shape, rate) on `(0, +∞)`
    Gamma,
    /// `inv_gamma(alpha, beta)` on `(0, +∞)`
    InvGamma,
    /// `beta(alpha, beta)` on `(0, 1)`
    Beta,
    /// `uniform(lo, hi)` on `(lo, hi)`
    Uniform,
    /// `log_normal(mu, sigma)` on `(0, +∞)`
    LogNormal,
    /// `bernoulli(p)` on `{0, 1}`
    Bernoulli,
    /// `bernoulli_logit(eta)` on `{0, 1}`
    BernoulliLogit,
    /// `binomial(n, p)`
    Binomial,
    /// `binomial_logit(n, eta)`
    BinomialLogit,
    /// `poisson(lambda)`
    Poisson,
    /// `poisson_log(eta)`
    PoissonLog,
    /// `categorical(probs)` over `0..K-1` where `probs: Simplex(K)`
    Categorical,
    /// `categorical_logit(logits)` over `0..K-1`
    CategoricalLogit,
    /// `dirichlet(alpha)` over `Simplex(K)`
    Dirichlet,
    /// `mv_normal(mu, cov)` where `cov` is a `LinOp` or `Spd(D)` matrix
    MvNormal,
    /// `mv_normal_chol(mu, L)` where `L` is lower-triangular Cholesky factor
    MvNormalChol,
    /// `mv_normal_prec(mu, P)` where `P` is a precision `LinOp` or `Spd(D)` matrix
    MvNormalPrec,
    /// `lkj_corr_chol(eta)` on `CholCorr(D)`
    LkjCorrChol,
}

impl DistFamily {
    /// Canonical `.num` identifier name for this distribution family.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::HalfNormal => "half_normal",
            Self::StudentT => "student_t",
            Self::HalfStudentT => "half_student_t",
            Self::Cauchy => "cauchy",
            Self::HalfCauchy => "half_cauchy",
            Self::Exponential => "exponential",
            Self::Gamma => "gamma",
            Self::InvGamma => "inv_gamma",
            Self::Beta => "beta",
            Self::Uniform => "uniform",
            Self::LogNormal => "log_normal",
            Self::Bernoulli => "bernoulli",
            Self::BernoulliLogit => "bernoulli_logit",
            Self::Binomial => "binomial",
            Self::BinomialLogit => "binomial_logit",
            Self::Poisson => "poisson",
            Self::PoissonLog => "poisson_log",
            Self::Categorical => "categorical",
            Self::CategoricalLogit => "categorical_logit",
            Self::Dirichlet => "dirichlet",
            Self::MvNormal => "mv_normal",
            Self::MvNormalChol => "mv_normal_chol",
            Self::MvNormalPrec => "mv_normal_prec",
            Self::LkjCorrChol => "lkj_corr_chol",
        }
    }

    /// Parses a `.num` distribution name into a [`DistFamily`].
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "normal" => Some(Self::Normal),
            "half_normal" => Some(Self::HalfNormal),
            "student_t" => Some(Self::StudentT),
            "half_student_t" => Some(Self::HalfStudentT),
            "cauchy" => Some(Self::Cauchy),
            "half_cauchy" => Some(Self::HalfCauchy),
            "exponential" => Some(Self::Exponential),
            "gamma" => Some(Self::Gamma),
            "inv_gamma" => Some(Self::InvGamma),
            "beta" => Some(Self::Beta),
            "uniform" => Some(Self::Uniform),
            "log_normal" => Some(Self::LogNormal),
            "bernoulli" => Some(Self::Bernoulli),
            "bernoulli_logit" => Some(Self::BernoulliLogit),
            "binomial" => Some(Self::Binomial),
            "binomial_logit" => Some(Self::BinomialLogit),
            "poisson" => Some(Self::Poisson),
            "poisson_log" => Some(Self::PoissonLog),
            "categorical" => Some(Self::Categorical),
            "categorical_logit" => Some(Self::CategoricalLogit),
            "dirichlet" => Some(Self::Dirichlet),
            "mv_normal" => Some(Self::MvNormal),
            "mv_normal_chol" => Some(Self::MvNormalChol),
            "mv_normal_prec" => Some(Self::MvNormalPrec),
            "lkj_corr_chol" => Some(Self::LkjCorrChol),
            _ => None,
        }
    }

    /// Expected number of distribution parameters.
    #[must_use]
    pub const fn arity(self) -> usize {
        match self {
            Self::HalfNormal
            | Self::HalfCauchy
            | Self::Exponential
            | Self::Bernoulli
            | Self::BernoulliLogit
            | Self::Poisson
            | Self::PoissonLog
            | Self::Categorical
            | Self::CategoricalLogit
            | Self::Dirichlet
            | Self::LkjCorrChol => 1,
            Self::Normal
            | Self::HalfStudentT
            | Self::Cauchy
            | Self::Gamma
            | Self::InvGamma
            | Self::Beta
            | Self::Uniform
            | Self::LogNormal
            | Self::Binomial
            | Self::BinomialLogit
            | Self::MvNormal
            | Self::MvNormalChol
            | Self::MvNormalPrec => 2,
            Self::StudentT => 3,
        }
    }

    /// Number of intrinsic event dimensions consumed by a single draw (beyond plate dims).
    #[must_use]
    pub const fn event_rank(self) -> usize {
        match self {
            Self::Dirichlet | Self::MvNormal | Self::MvNormalChol | Self::MvNormalPrec => 1,
            Self::LkjCorrChol => 2,
            _ => 0,
        }
    }

    /// Whether this distribution produces discrete integer / finite outcomes.
    #[must_use]
    pub const fn is_discrete(self) -> bool {
        matches!(
            self,
            Self::Bernoulli
                | Self::BernoulliLogit
                | Self::Binomial
                | Self::BinomialLogit
                | Self::Poisson
                | Self::PoissonLog
                | Self::Categorical
                | Self::CategoricalLogit
        )
    }

    pub(crate) fn encode_canonical(self, enc: &mut CanonicalEncoder) {
        let tag: u8 = match self {
            Self::Normal => 0,
            Self::HalfNormal => 1,
            Self::StudentT => 2,
            Self::HalfStudentT => 3,
            Self::Cauchy => 4,
            Self::HalfCauchy => 5,
            Self::Exponential => 6,
            Self::Gamma => 7,
            Self::InvGamma => 8,
            Self::Beta => 9,
            Self::Uniform => 10,
            Self::LogNormal => 11,
            Self::Bernoulli => 12,
            Self::BernoulliLogit => 13,
            Self::Binomial => 14,
            Self::BinomialLogit => 15,
            Self::Poisson => 16,
            Self::PoissonLog => 17,
            Self::Categorical => 18,
            Self::CategoricalLogit => 19,
            Self::Dirichlet => 20,
            Self::MvNormal => 21,
            Self::MvNormalChol => 22,
            Self::MvNormalPrec => 23,
            Self::LkjCorrChol => 24,
        };
        enc.write_tag(tag);
    }
}

/// The 4 canonical factor kinds of `ModelGraph` v2 (RFC §4.2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum FactorKind {
    /// Distributional prior or observation factor.
    Dist {
        /// Probability family.
        family: DistFamily,
        /// Variable or expression distributed according to `family`.
        value: ExprId,
        /// Distribution parameters.
        args: Vec<ExprId>,
        /// Role: latent prior vs. observed likelihood.
        role: FactorRole,
    },
    /// Unified Gaussian quadratic normal form: `-1/2 x^T P x + b^T x + c`.
    ///
    /// Subsumes dense regression, random effects, GPs, ICAR, and Kalman models.
    LogQuad {
        /// Ordered block of latent Gaussian variables `x`.
        block: Vec<VarId>,
        /// Structured symmetric precision operator `P`.
        precision: LinOp,
        /// Linear term `b` (matching flattened `block` dimension).
        linear: ExprId,
        /// Constant / normalizing log-term `c` (independent of `block`).
        constant: ExprId,
    },
    /// Discrete sum-product factor over [`crate::Support::Finite`] variables.
    Table {
        /// Discrete finite latent variables in scope of this table.
        finite_vars: Vec<VarId>,
        /// Log-potential table tensor indexed by `finite_vars`.
        logits: ExprId,
    },
    /// Explicit escape hatch adding `expr` directly to log-density with exact
    /// declared variable scope and zero structural claims.
    Potential {
        /// Scalar log-potential expression (within `plates`).
        expr: ExprId,
        /// Explicit variable scope read by `expr`.
        scope: Vec<VarId>,
    },
}

impl FactorKind {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        match self {
            Self::Dist {
                family,
                value,
                args,
                role,
            } => {
                enc.write_tag(0);
                family.encode_canonical(enc);
                enc.write_u32(value.0);
                enc.write_slice(args, |e, id| e.write_u32(id.0));
                role.encode_canonical(enc);
            }
            Self::LogQuad {
                block,
                precision,
                linear,
                constant,
            } => {
                enc.write_tag(1);
                enc.write_slice(block, |e, v| e.write_u32(v.0));
                precision.encode_canonical(enc);
                enc.write_u32(linear.0);
                enc.write_u32(constant.0);
            }
            Self::Table {
                finite_vars,
                logits,
            } => {
                enc.write_tag(2);
                enc.write_slice(finite_vars, |e, v| e.write_u32(v.0));
                enc.write_u32(logits.0);
            }
            Self::Potential { expr, scope } => {
                enc.write_tag(3);
                enc.write_u32(expr.0);
                enc.write_slice(scope, |e, v| e.write_u32(v.0));
            }
        }
    }
}

/// Optional lower/upper bounds for truncation or censoring modifiers.
///
/// `None` represents an unbounded side (written `_` in `.num` syntax).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Bounds {
    /// Optional lower bound expression (`lo`).
    pub lo: Option<ExprId>,
    /// Optional upper bound expression (`hi`).
    pub hi: Option<ExprId>,
}

impl Bounds {
    /// Collects all present bound expression IDs.
    #[must_use]
    pub fn exprs(self) -> Vec<ExprId> {
        let mut out = Vec::with_capacity(2);
        if let Some(lo) = self.lo {
            out.push(lo);
        }
        if let Some(hi) = self.hi {
            out.push(hi);
        }
        out
    }

    pub(crate) fn encode_canonical(self, enc: &mut CanonicalEncoder) {
        enc.write_bool(self.lo.is_some());
        if let Some(lo) = self.lo {
            enc.write_u32(lo.0);
        }
        enc.write_bool(self.hi.is_some());
        if let Some(hi) = self.hi {
            enc.write_u32(hi.0);
        }
    }
}

/// Observation / sampling modifier attached to a [`FactorKind::Dist`] factor.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DistModifier {
    /// Truncation modifier `| trunc(lo, hi)`.
    ///
    /// Renormalizes density to `log p(y) - log(F(hi) - F(lo))` and treats values
    /// outside `[lo, hi]` as [`crate::Outcome::OutsideSupport`].
    Trunc(Bounds),
    /// Censoring modifier `| cens(lo, hi)`.
    ///
    /// - `(Some(a), None)`: right-censored (`Y >= a`) via `lccdf(a)`.
    /// - `(None, Some(b))`: left-censored (`Y <= b`) via `lcdf(b)`.
    /// - `(Some(a), Some(b))`: interval-censored (`a <= Y <= b`) via `log(F(b) - F(a))`.
    Cens(Bounds),
    /// Missing-data indicator modifier `| mi(is_missing)`.
    ///
    /// When `is_missing` evaluates to `true`, the observation factor contributes `0.0`
    /// without reading `value` (exact marginalization over missing entries).
    Mi {
        /// Boolean missingness indicator expression (scalar within enclosing plates).
        is_missing: ExprId,
    },
}

impl DistModifier {
    /// Collects all expression IDs referenced by this modifier.
    #[must_use]
    pub fn exprs(&self) -> Vec<ExprId> {
        match self {
            Self::Trunc(b) | Self::Cens(b) => b.exprs(),
            Self::Mi { is_missing } => vec![*is_missing],
        }
    }

    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        match self {
            Self::Trunc(b) => {
                enc.write_tag(0);
                b.encode_canonical(enc);
            }
            Self::Cens(b) => {
                enc.write_tag(1);
                b.encode_canonical(enc);
            }
            Self::Mi { is_missing } => {
                enc.write_tag(2);
                enc.write_u32(is_missing.0);
            }
        }
    }
}

/// Factor entry inside a [`crate::Model`] or [`crate::Density`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Factor {
    /// Unique identifier within the model.
    pub id: FactorId,
    /// Enclosing plate dimensions (in canonical nesting order).
    pub plates: Vec<DimId>,
    /// Semantic factor payload.
    pub kind: FactorKind,
    /// Optional distribution modifier (`| trunc(...)`, `| cens(...)`, `| mi(...)`).
    #[serde(default)]
    pub modifier: Option<DistModifier>,
    /// Source provenance span.
    pub span: SourceSpan,
}

impl Factor {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_u32(self.id.0);
        enc.write_slice(&self.plates, |e, d| e.write_u32(d.0));
        self.kind.encode_canonical(enc);
        enc.write_bool(self.modifier.is_some());
        if let Some(m) = &self.modifier {
            m.encode_canonical(enc);
        }
    }
}

/// Typed support bijector (RFC §8 Rule 1: only a `Bijector` emits a Jacobian).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BijectorKind {
    /// Identity map on `Real`.
    Identity,
    /// `x = lo + exp(u)`.
    LowerExp {
        /// Lower bound expression.
        lower: ExprId,
    },
    /// `x = hi - exp(u)`.
    UpperNegExp {
        /// Upper bound expression.
        upper: ExprId,
    },
    /// `x = lo + (hi - lo) * sigmoid(u)`.
    IntervalLogit {
        /// Lower bound expression.
        lower: ExprId,
        /// Upper bound expression.
        upper: ExprId,
    },
    /// Cumulative exp transform for `Ordered(dim)`.
    OrderedExp {
        /// Ordered axis dimension.
        dim: DimId,
    },
    /// Stick-breaking / isometric simplex bijection for `Simplex(dim)`.
    Simplex {
        /// Simplex axis dimension.
        dim: DimId,
    },
    /// Isometric Helmert basis for `ZeroSum(dim)`.
    ZeroSum {
        /// Zero-sum axis dimension.
        dim: DimId,
    },
    /// Cholesky correlation bijection for `CholCorr(dim)`.
    CholCorr {
        /// Matrix dimension.
        dim: DimId,
    },
    /// Lower-triangular log-diagonal Cholesky bijection for `Spd(dim)`.
    SpdChol {
        /// Matrix dimension.
        dim: DimId,
    },
}

/// Typed Jacobian record attached exclusively to [`crate::Density<crate::Unconstrained>`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BijectorTerm {
    /// Transformed latent variable.
    pub var: VarId,
    /// Bijection applied (`Unconstrained -> Constrained`).
    pub bijector: BijectorKind,
    /// Source provenance span.
    pub span: SourceSpan,
}
