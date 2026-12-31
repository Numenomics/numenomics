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
    /// `weibull(alpha, sigma)` on `(0, +∞)`
    Weibull,
    /// `scaled_inv_chi_square(nu, s)` on `(0, +∞)`
    ScaledInvChiSquare,
    /// `neg_binomial_2(mu, phi)` on `ℕ₀`
    NegBinomial2,
    /// `neg_binomial_2_log(eta, phi)` on `ℕ₀`
    NegBinomial2Log,
    /// `beta_binomial(n, alpha, beta)` on `0..=n`
    BetaBinomial,
    /// `beta_binomial_logit(n, eta, phi)` on `0..=n`
    BetaBinomialLogit,
    /// `multinomial(probs)` on count vector `int[K]`
    Multinomial,
    /// `multinomial_logit(logits)` on count vector `int[K]`
    MultinomialLogit,
    /// `ordered_logistic(eta, c)` on `0..=K`
    OrderedLogistic,
    /// `ordered_probit(eta, c)` on `0..=K`
    OrderedProbit,
    /// `beta_prime(alpha, beta)` on `(0, +∞)`
    BetaPrime,
    /// `laplace(mu, b)` on `ℝ`
    Laplace,
    /// `kumaraswamy(a, b)` on `(0, 1)`
    Kumaraswamy,
    /// `frechet(alpha, sigma)` on `(0, +∞)`
    Frechet,
    /// `gompertz(eta, b)` on `(0, +∞)`
    Gompertz,
    /// `skew_normal(xi, omega, alpha)` on `ℝ`
    SkewNormal,
    /// `shifted_lognormal(mu, sigma, ndt)` on `(ndt, +∞)`
    ShiftedLogNormal,
    /// `exgaussian(mu, sigma, beta)` on `ℝ`
    ExGaussian,
    /// `asym_laplace(mu, sigma, p)` on `ℝ`
    AsymLaplace,
    /// `inv_gaussian(mu, lambda)` on `(0, +∞)`
    InvGaussian,
    /// `gen_extreme_value(mu, sigma, xi)` on valid support
    GenExtremeValue,
    /// `dirichlet_multinomial(alpha)` on count vector `int[K]`
    DirichletMultinomial,
    /// `von_mises(mu, kappa)` on `ℝ` (circular)
    VonMises,
    /// `ordered_sratio(eta, c)` stopping-ratio ordinal on `0..=K`
    OrderedSratio,
    /// `ordered_cratio(eta, c)` continuation-ratio ordinal on `0..=K`
    OrderedCratio,
    /// `ordered_acat(eta, c)` adjacent-category ordinal on `0..=K`
    OrderedAcat,
    /// `wiener(alpha, tau, beta, delta)` upper-boundary Wiener first-passage time on `(tau, +∞)`
    Wiener,
    /// `pareto(m, alpha)` Type-I Pareto on `[m, +∞)` with scale/minimum `m > 0` and shape `alpha > 0`
    Pareto,
    /// `mv_student_t(nu, mu, Sigma)` multivariate Student-t with `nu > 0` and SPD covariance `Sigma`
    MvStudentT,
    /// `mv_student_t_chol(nu, mu, L)` multivariate Student-t with `nu > 0` and lower Cholesky factor `L`
    MvStudentTChol,
    /// `beta_proportion(mu, kappa)` mean-precision Beta on `(0, 1)` with `mu in (0, 1), kappa > 0`
    BetaProportion,
    /// `logistic(mu, s)` on `ℝ` with scale `s > 0`
    Logistic,
    /// `gumbel(mu, beta)` on `ℝ` with scale `beta > 0`
    Gumbel,
    /// `zero_inflated_poisson(theta, lambda)` on `ℕ₀` with `theta in (0, 1), lambda > 0`
    ZeroInflatedPoisson,
    /// `zero_inflated_neg_binomial(theta, mu, phi)` on `ℕ₀` with `theta in (0, 1), mu > 0, phi > 0`
    ZeroInflatedNegBinomial,
    /// `hurdle_poisson(theta, lambda)` on `ℕ₀` with `theta in (0, 1), lambda > 0`
    HurdlePoisson,
    /// `hurdle_neg_binomial(theta, mu, phi)` on `ℕ₀` with `theta in (0, 1), mu > 0, phi > 0`
    HurdleNegBinomial,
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
            Self::Weibull => "weibull",
            Self::ScaledInvChiSquare => "scaled_inv_chi_square",
            Self::NegBinomial2 => "neg_binomial_2",
            Self::NegBinomial2Log => "neg_binomial_2_log",
            Self::BetaBinomial => "beta_binomial",
            Self::BetaBinomialLogit => "beta_binomial_logit",
            Self::Multinomial => "multinomial",
            Self::MultinomialLogit => "multinomial_logit",
            Self::OrderedLogistic => "ordered_logistic",
            Self::OrderedProbit => "ordered_probit",
            Self::BetaPrime => "beta_prime",
            Self::Laplace => "laplace",
            Self::Kumaraswamy => "kumaraswamy",
            Self::Frechet => "frechet",
            Self::Gompertz => "gompertz",
            Self::SkewNormal => "skew_normal",
            Self::ShiftedLogNormal => "shifted_lognormal",
            Self::ExGaussian => "exgaussian",
            Self::AsymLaplace => "asym_laplace",
            Self::InvGaussian => "inv_gaussian",
            Self::GenExtremeValue => "gen_extreme_value",
            Self::DirichletMultinomial => "dirichlet_multinomial",
            Self::VonMises => "von_mises",
            Self::OrderedSratio => "ordered_sratio",
            Self::OrderedCratio => "ordered_cratio",
            Self::OrderedAcat => "ordered_acat",
            Self::Wiener => "wiener",
            Self::Pareto => "pareto",
            Self::MvStudentT => "mv_student_t",
            Self::MvStudentTChol => "mv_student_t_chol",
            Self::BetaProportion => "beta_proportion",
            Self::Logistic => "logistic",
            Self::Gumbel => "gumbel",
            Self::ZeroInflatedPoisson => "zero_inflated_poisson",
            Self::ZeroInflatedNegBinomial => "zero_inflated_neg_binomial",
            Self::HurdlePoisson => "hurdle_poisson",
            Self::HurdleNegBinomial => "hurdle_neg_binomial",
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
            "weibull" => Some(Self::Weibull),
            "scaled_inv_chi_square" => Some(Self::ScaledInvChiSquare),
            "neg_binomial_2" => Some(Self::NegBinomial2),
            "neg_binomial_2_log" => Some(Self::NegBinomial2Log),
            "beta_binomial" => Some(Self::BetaBinomial),
            "beta_binomial_logit" => Some(Self::BetaBinomialLogit),
            "multinomial" => Some(Self::Multinomial),
            "multinomial_logit" => Some(Self::MultinomialLogit),
            "ordered_logistic" => Some(Self::OrderedLogistic),
            "ordered_probit" => Some(Self::OrderedProbit),
            "beta_prime" => Some(Self::BetaPrime),
            "laplace" => Some(Self::Laplace),
            "kumaraswamy" => Some(Self::Kumaraswamy),
            "frechet" => Some(Self::Frechet),
            "gompertz" => Some(Self::Gompertz),
            "skew_normal" => Some(Self::SkewNormal),
            "shifted_lognormal" => Some(Self::ShiftedLogNormal),
            "exgaussian" => Some(Self::ExGaussian),
            "asym_laplace" => Some(Self::AsymLaplace),
            "inv_gaussian" => Some(Self::InvGaussian),
            "gen_extreme_value" => Some(Self::GenExtremeValue),
            "dirichlet_multinomial" => Some(Self::DirichletMultinomial),
            "von_mises" => Some(Self::VonMises),
            "ordered_sratio" => Some(Self::OrderedSratio),
            "ordered_cratio" => Some(Self::OrderedCratio),
            "ordered_acat" => Some(Self::OrderedAcat),
            "wiener" => Some(Self::Wiener),
            "pareto" => Some(Self::Pareto),
            "mv_student_t" => Some(Self::MvStudentT),
            "mv_student_t_chol" => Some(Self::MvStudentTChol),
            "beta_proportion" => Some(Self::BetaProportion),
            "logistic" => Some(Self::Logistic),
            "gumbel" => Some(Self::Gumbel),
            "zero_inflated_poisson" => Some(Self::ZeroInflatedPoisson),
            "zero_inflated_neg_binomial" => Some(Self::ZeroInflatedNegBinomial),
            "hurdle_poisson" => Some(Self::HurdlePoisson),
            "hurdle_neg_binomial" => Some(Self::HurdleNegBinomial),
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
            | Self::LkjCorrChol
            | Self::Multinomial
            | Self::MultinomialLogit
            | Self::DirichletMultinomial => 1,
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
            | Self::MvNormalPrec
            | Self::Weibull
            | Self::ScaledInvChiSquare
            | Self::NegBinomial2
            | Self::NegBinomial2Log
            | Self::OrderedLogistic
            | Self::OrderedProbit
            | Self::BetaPrime
            | Self::Laplace
            | Self::Kumaraswamy
            | Self::Frechet
            | Self::Gompertz
            | Self::InvGaussian
            | Self::VonMises
            | Self::OrderedSratio
            | Self::OrderedCratio
            | Self::OrderedAcat
            | Self::Pareto
            | Self::BetaProportion
            | Self::Logistic
            | Self::Gumbel
            | Self::ZeroInflatedPoisson
            | Self::HurdlePoisson => 2,
            Self::StudentT
            | Self::BetaBinomial
            | Self::BetaBinomialLogit
            | Self::SkewNormal
            | Self::ShiftedLogNormal
            | Self::ExGaussian
            | Self::AsymLaplace
            | Self::GenExtremeValue
            | Self::MvStudentT
            | Self::MvStudentTChol
            | Self::ZeroInflatedNegBinomial
            | Self::HurdleNegBinomial => 3,
            Self::Wiener => 4,
        }
    }

    /// Expected number of arguments to `<family>_rng(...)` in `emit` expressions.
    ///
    /// Matches [`Self::arity`] for every family whose density arguments already determine the
    /// draw shape and total count; adds the trial count `N` for `multinomial*` /
    /// `dirichlet_multinomial`, and the matrix dimension `K` for `lkj_corr_chol`.
    #[must_use]
    pub const fn rng_arity(self) -> usize {
        match self {
            Self::Multinomial
            | Self::MultinomialLogit
            | Self::DirichletMultinomial
            | Self::LkjCorrChol => 2,
            _ => self.arity(),
        }
    }

    /// Number of intrinsic event dimensions consumed by a single draw (beyond plate dims).
    #[must_use]
    pub const fn event_rank(self) -> usize {
        match self {
            Self::Dirichlet
            | Self::MvNormal
            | Self::MvNormalChol
            | Self::MvNormalPrec
            | Self::MvStudentT
            | Self::MvStudentTChol
            | Self::Multinomial
            | Self::MultinomialLogit
            | Self::DirichletMultinomial => 1,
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
                | Self::NegBinomial2
                | Self::NegBinomial2Log
                | Self::BetaBinomial
                | Self::BetaBinomialLogit
                | Self::Multinomial
                | Self::MultinomialLogit
                | Self::OrderedLogistic
                | Self::OrderedProbit
                | Self::DirichletMultinomial
                | Self::OrderedSratio
                | Self::OrderedCratio
                | Self::OrderedAcat
                | Self::ZeroInflatedPoisson
                | Self::ZeroInflatedNegBinomial
                | Self::HurdlePoisson
                | Self::HurdleNegBinomial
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
            Self::Weibull => 25,
            Self::ScaledInvChiSquare => 26,
            Self::NegBinomial2 => 27,
            Self::NegBinomial2Log => 28,
            Self::BetaBinomial => 29,
            Self::BetaBinomialLogit => 30,
            Self::Multinomial => 31,
            Self::MultinomialLogit => 32,
            Self::OrderedLogistic => 33,
            Self::OrderedProbit => 34,
            Self::BetaPrime => 35,
            Self::Laplace => 36,
            Self::Kumaraswamy => 37,
            Self::Frechet => 38,
            Self::Gompertz => 39,
            Self::SkewNormal => 40,
            Self::ShiftedLogNormal => 41,
            Self::ExGaussian => 42,
            Self::AsymLaplace => 43,
            Self::InvGaussian => 44,
            Self::GenExtremeValue => 45,
            Self::DirichletMultinomial => 46,
            Self::VonMises => 47,
            Self::OrderedSratio => 48,
            Self::OrderedCratio => 49,
            Self::OrderedAcat => 50,
            Self::Wiener => 51,
            Self::Pareto => 52,
            Self::MvStudentT => 53,
            Self::MvStudentTChol => 54,
            Self::BetaProportion => 55,
            Self::Logistic => 56,
            Self::Gumbel => 57,
            Self::ZeroInflatedPoisson => 58,
            Self::ZeroInflatedNegBinomial => 59,
            Self::HurdlePoisson => 60,
            Self::HurdleNegBinomial => 61,
        };
        enc.write_tag(tag);
    }
}

/// Semantic origin of a [`FactorKind::Potential`] factor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum PotentialRole {
    /// Raw `potential(...) += ...` statement or pass-generated marginalized potential.
    #[default]
    Raw,
    /// Improper flat prior (`x ~ flat()`), contributing `0.0`.
    FlatPrior {
        /// Parameter declared with `flat()`.
        target: VarId,
    },
    /// Custom `dist` prior (`x ~ my_dist(args...)`) lowered to a potential.
    Prior {
        /// Parameter sampled from the custom distribution.
        target: VarId,
        /// Sampled value (`x[t]` in `x[t] ~ my_dist(...)`). Any other reference to `target`
        /// in the potential, such as `x[t - 1]`, comes from a hyperparameter.
        value: ExprId,
    },
    /// Custom `dist` observation (`observe y ~ my_dist(args...)`) lowered to a potential.
    Observed {
        /// Optional missingness indicator expression from `| mi(is_missing)` or `real?`.
        #[serde(default)]
        is_missing: Option<ExprId>,
        /// Observed target value expression (`y` in `observe y ~ my_dist(...)`), preserved so
        /// Pass 0 enforces `N14 StageViolation` and `N16 PlateMismatch` identically to built-in
        /// `Dist` observations.
        #[serde(default)]
        value: Option<ExprId>,
    },
}

impl PotentialRole {
    pub(crate) fn encode_canonical(self, enc: &mut CanonicalEncoder) {
        match self {
            Self::Raw => enc.write_tag(0),
            Self::FlatPrior { target } => {
                enc.write_tag(1);
                enc.write_u32(target.0);
            }
            Self::Prior { target, value } => {
                enc.write_tag(2);
                enc.write_u32(target.0);
                enc.write_u32(value.0);
            }
            Self::Observed { is_missing, value } => {
                enc.write_tag(3);
                enc.write_bool(is_missing.is_some());
                if let Some(id) = is_missing {
                    enc.write_u32(id.0);
                }
                enc.write_bool(value.is_some());
                if let Some(id) = value {
                    enc.write_u32(id.0);
                }
            }
        }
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
        /// Semantic origin distinguishing custom `dist` priors/observations, `flat()`
        /// priors, and raw `potential(...)` statements.
        #[serde(default)]
        role: PotentialRole,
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
            Self::Potential { expr, scope, role } => {
                enc.write_tag(3);
                enc.write_u32(expr.0);
                enc.write_slice(scope, |e, v| e.write_u32(v.0));
                role.encode_canonical(enc);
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
    /// Case-weight modifier `| weight(w)`.
    ///
    /// Multiplies the factor's log-density contribution by nonnegative scalar `w`.
    Weight(ExprId),
    /// Composition of multiple distinct modifiers (e.g. `| cens(...) | weight(...)`).
    Chain(Vec<DistModifier>),
}

impl DistModifier {
    /// Builds an optional canonical modifier from a list of modifiers, flattening nested chains.
    #[must_use]
    pub fn from_vec(modifiers: Vec<Self>) -> Option<Self> {
        fn push_flat(out: &mut Vec<DistModifier>, m: DistModifier) {
            match m {
                DistModifier::Chain(items) => {
                    for item in items {
                        push_flat(out, item);
                    }
                }
                other => out.push(other),
            }
        }
        let mut flat = Vec::with_capacity(modifiers.len());
        for m in modifiers {
            push_flat(&mut flat, m);
        }
        // Canonicalize distinct modifier order (`Mi`, `Trunc`, `Cens`, `Weight`) so
        // equivalent chains like `| cens | weight` and `| weight | cens` hash identically.
        flat.sort_by_key(|m| match m {
            Self::Mi { .. } => 0u8,
            Self::Trunc(_) => 1,
            Self::Cens(_) => 2,
            Self::Weight(_) => 3,
            Self::Chain(_) => 4,
        });
        match flat.len() {
            0 => None,
            1 => flat.pop(),
            _ => Some(Self::Chain(flat)),
        }
    }

    /// Visits every leaf modifier (recursing into [`Self::Chain`]) in order.
    pub fn visit<'a>(&'a self, f: &mut impl FnMut(&'a Self)) {
        match self {
            Self::Chain(items) => {
                for item in items {
                    item.visit(f);
                }
            }
            other => f(other),
        }
    }

    /// Returns the truncation bounds if this modifier (or chain) includes `Trunc`.
    #[must_use]
    pub fn trunc_bounds(&self) -> Option<&Bounds> {
        let mut found = None;
        self.visit(&mut |m| {
            if let Self::Trunc(b) = m {
                found = Some(b);
            }
        });
        found
    }

    /// Returns the censoring bounds if this modifier (or chain) includes `Cens`.
    #[must_use]
    pub fn cens_bounds(&self) -> Option<&Bounds> {
        let mut found = None;
        self.visit(&mut |m| {
            if let Self::Cens(b) = m {
                found = Some(b);
            }
        });
        found
    }

    /// Returns the missingness indicator expression if this modifier (or chain) includes `Mi`.
    #[must_use]
    pub fn missing_indicator(&self) -> Option<ExprId> {
        let mut found = None;
        self.visit(&mut |m| {
            if let Self::Mi { is_missing } = m {
                found = Some(*is_missing);
            }
        });
        found
    }

    /// Returns the weight expression if this modifier (or chain) includes `Weight`.
    #[must_use]
    pub fn weight_expr(&self) -> Option<ExprId> {
        let mut found = None;
        self.visit(&mut |m| {
            if let Self::Weight(w) = m {
                found = Some(*w);
            }
        });
        found
    }

    /// Rewrites every referenced [`ExprId`] in place.
    pub fn map_exprs_mut(&mut self, f: &mut dyn FnMut(ExprId) -> ExprId) {
        match self {
            Self::Trunc(Bounds { lo, hi }) | Self::Cens(Bounds { lo, hi }) => {
                for bound in [lo, hi].into_iter().flatten() {
                    *bound = f(*bound);
                }
            }
            Self::Mi { is_missing: e } | Self::Weight(e) => *e = f(*e),
            Self::Chain(items) => {
                for item in items {
                    item.map_exprs_mut(f);
                }
            }
        }
    }

    /// Fallibly maps every referenced [`ExprId`] into a new [`DistModifier`].
    ///
    /// # Errors
    /// Propagates the first error returned by `f`.
    pub fn try_map_exprs<E>(
        &self,
        f: &mut dyn FnMut(ExprId) -> Result<ExprId, E>,
    ) -> Result<Self, E> {
        match self {
            Self::Trunc(b) => Ok(Self::Trunc(Bounds {
                lo: b.lo.map(&mut *f).transpose()?,
                hi: b.hi.map(f).transpose()?,
            })),
            Self::Cens(b) => Ok(Self::Cens(Bounds {
                lo: b.lo.map(&mut *f).transpose()?,
                hi: b.hi.map(f).transpose()?,
            })),
            Self::Mi { is_missing } => Ok(Self::Mi {
                is_missing: f(*is_missing)?,
            }),
            Self::Weight(w) => Ok(Self::Weight(f(*w)?)),
            Self::Chain(items) => Ok(Self::Chain(
                items
                    .iter()
                    .map(|item| item.try_map_exprs(f))
                    .collect::<Result<Vec<_>, _>>()?,
            )),
        }
    }

    /// Collects all expression IDs referenced by this modifier.
    #[must_use]
    pub fn exprs(&self) -> Vec<ExprId> {
        let mut out = Vec::new();
        self.visit(&mut |m| match m {
            Self::Trunc(b) | Self::Cens(b) => out.extend(b.exprs()),
            Self::Mi { is_missing } => out.push(*is_missing),
            Self::Weight(w) => out.push(*w),
            Self::Chain(_) => unreachable!(),
        });
        out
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
            Self::Weight(w) => {
                enc.write_tag(3);
                enc.write_u32(w.0);
            }
            Self::Chain(items) => {
                enc.write_tag(4);
                enc.write_slice(items, |e, m| m.encode_canonical(e));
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
    /// Cumulative exp transform for `PositiveOrdered(dim)`: `x_k = ∑_{j ≤ k} exp(z_j)`.
    PositiveOrdered {
        /// Positive-ordered axis dimension.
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
    /// Lower-triangular log-diagonal Cholesky bijection for `CholCov(rows, cols)` (`cols ≤ rows`).
    SpdChol {
        /// Row dimension `M`.
        rows: DimId,
        /// Column dimension `N` (`N ≤ M`).
        cols: DimId,
    },
    /// Composite SPD covariance bijection `z ↦ L(z) L(z)ᵀ` with exact Bartlett Jacobian for `Spd(dim)`.
    Spd {
        /// Matrix dimension `D`.
        dim: DimId,
    },
    /// Unit-sphere / radial-Gaussian projection embedding for `UnitVector(dim)`.
    UnitVector {
        /// Vector dimension.
        dim: DimId,
    },
}

impl BijectorKind {
    fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        let (tag, operands): (u8, &[u32]) = match self {
            Self::Identity => (0, &[]),
            Self::LowerExp { lower } => (1, &[lower.0]),
            Self::UpperNegExp { upper } => (2, &[upper.0]),
            Self::IntervalLogit { lower, upper } => (3, &[lower.0, upper.0]),
            Self::OrderedExp { dim } => (4, &[dim.0]),
            Self::Simplex { dim } => (5, &[dim.0]),
            Self::ZeroSum { dim } => (6, &[dim.0]),
            Self::CholCorr { dim } => (7, &[dim.0]),
            Self::SpdChol { rows, cols } => (8, &[rows.0, cols.0]),
            Self::UnitVector { dim } => (9, &[dim.0]),
            Self::PositiveOrdered { dim } => (10, &[dim.0]),
            Self::Spd { dim } => (11, &[dim.0]),
        };
        enc.write_tag(tag);
        for &operand in operands {
            enc.write_u32(operand);
        }
    }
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

impl BijectorTerm {
    /// Encodes the transformed variable, the bijector kind, and its bounds or dimension
    /// (source spans are excluded, as in every canonical encoding).
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_u32(self.var.0);
        self.bijector.encode_canonical(enc);
    }
}
