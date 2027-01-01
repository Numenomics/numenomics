//! Stan distribution names whose `.num` family has the same parameterization.

use numenomics_model::DistFamily;

/// The `.num` family for a Stan distribution, if one matches exactly.
pub(crate) fn family(stan: &str) -> Option<DistFamily> {
    let name = match stan {
        "lognormal" => "log_normal",
        "multi_normal" => "mv_normal",
        "multi_normal_cholesky" => "mv_normal_chol",
        "multi_normal_prec" => "mv_normal_prec",
        "multi_student_t" => "mv_student_t",
        "multi_student_t_cholesky" => "mv_student_t_chol",
        "lkj_corr_cholesky" => "lkj_corr_chol",
        "double_exponential" => "laplace",
        "normal"
        | "cauchy"
        | "student_t"
        | "exponential"
        | "gamma"
        | "inv_gamma"
        | "beta"
        | "beta_proportion"
        | "logistic"
        | "gumbel"
        | "uniform"
        | "weibull"
        | "frechet"
        | "pareto"
        | "skew_normal"
        | "von_mises"
        | "wiener"
        | "scaled_inv_chi_square"
        | "bernoulli"
        | "bernoulli_logit"
        | "binomial"
        | "binomial_logit"
        | "beta_binomial"
        | "poisson"
        | "poisson_log"
        | "neg_binomial_2"
        | "neg_binomial_2_log"
        | "categorical"
        | "categorical_logit"
        | "multinomial"
        | "multinomial_logit"
        | "dirichlet"
        | "dirichlet_multinomial"
        | "ordered_logistic"
        | "ordered_probit" => stan,
        _ => return None,
    };
    DistFamily::from_name(name)
}

/// The plain distribution behind a `*_glm(X, alpha, beta, ...)` form.
pub(crate) fn glm_base(stan: &str) -> Option<&'static str> {
    Some(match stan {
        "normal_id_glm" => "normal",
        "bernoulli_logit_glm" => "bernoulli_logit",
        "poisson_log_glm" => "poisson_log",
        "neg_binomial_2_log_glm" => "neg_binomial_2_log",
        _ => return None,
    })
}

/// Rank of argument `index` for a single draw.
pub(crate) const fn arg_rank(family: DistFamily, index: usize) -> usize {
    match (family, index) {
        (DistFamily::MvNormal | DistFamily::MvNormalChol | DistFamily::MvNormalPrec, 1)
        | (DistFamily::MvStudentT | DistFamily::MvStudentTChol, 2) => 2,
        (
            DistFamily::MvNormal
            | DistFamily::MvNormalChol
            | DistFamily::MvNormalPrec
            | DistFamily::Dirichlet
            | DistFamily::DirichletMultinomial
            | DistFamily::Multinomial
            | DistFamily::MultinomialLogit
            | DistFamily::Categorical
            | DistFamily::CategoricalLogit,
            _,
        )
        | (
            DistFamily::MvStudentT
            | DistFamily::MvStudentTChol
            | DistFamily::OrderedLogistic
            | DistFamily::OrderedProbit,
            1,
        ) => 1,
        _ => 0,
    }
}

/// Outcomes that Stan counts from 1 and `.num` from 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Category {
    /// `1..K`, where `K` is the size of the probability vector.
    Nominal,
    /// `1..K`, with `K - 1` cutpoints.
    Ordinal,
}

pub(crate) const fn category(family: DistFamily) -> Option<Category> {
    match family {
        DistFamily::Categorical | DistFamily::CategoricalLogit => Some(Category::Nominal),
        DistFamily::OrderedLogistic | DistFamily::OrderedProbit => Some(Category::Ordinal),
        _ => None,
    }
}

/// Continuous families whose CDF `.num` evaluates exactly like Stan, for
/// `| trunc(...)` and `| cens(...)`. `uniform` is missing because Stan's
/// `uniform_lcdf` is zero above the upper bound.
pub(crate) const fn has_cdf(family: DistFamily) -> bool {
    matches!(
        family,
        DistFamily::Normal
            | DistFamily::Cauchy
            | DistFamily::Laplace
            | DistFamily::Logistic
            | DistFamily::Gumbel
            | DistFamily::Exponential
            | DistFamily::LogNormal
            | DistFamily::Weibull
            | DistFamily::Frechet
            | DistFamily::Pareto
    )
}

/// Whether Stan's CDF rejects negative arguments.
pub(crate) const fn has_nonnegative_cdf(family: DistFamily) -> bool {
    matches!(
        family,
        DistFamily::Exponential
            | DistFamily::LogNormal
            | DistFamily::Weibull
            | DistFamily::Frechet
            | DistFamily::Pareto
    )
}
