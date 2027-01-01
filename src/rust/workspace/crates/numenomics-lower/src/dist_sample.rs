//! Deterministic Philox-seeded forward samplers for every generative [`DistFamily`],
//! shared by [`crate::PriorPredictive`], posterior prediction, and `emit` `*_rng` calls.

use crate::effects::outcome_to_string;
use numenomics_core::rng::Substream;
use numenomics_core::special::{HALF_LN_2PI, lgamma, log_diff_exp};
use numenomics_model::{DistFamily, FaultKind, Outcome, SourceSpan};
use numenomics_ref::math::{
    cholesky_lower, erfcx_fn, log_sum_exp, scalar_interval_log_prob, sigmoid, softplus,
    std_normal_lcdf,
};
use numenomics_ref::tensor::Tensor;
use std::f64::consts::PI;

/// Maximum exponential-stepping iterations when bracketing an open truncation bound.
const MAX_BRACKET_STEPS: usize = 2_048;

/// Maximum bisection iterations when inverting a scalar CDF.
///
/// Even across the full finite `f64` dynamic range (`-f64::MAX..=f64::MAX` down to subnormal
/// ULP), `f64::midpoint` converges in at most ~2152 steps.
const MAX_BISECT_STEPS: usize = 4_096;

/// Maximum per-event redraws when a valid draw rounds or underflows onto an open support
/// boundary (e.g. `beta(50, 0.05)` rounding to `1.0`, `gamma(0.001, 1)` underflowing to `0.0`,
/// or `beta(0.01, 0.01)` yielding `0.0 / 0.0 = NaN`).
///
/// Genuinely unrepresentable distributions (e.g. `log_normal(-1000, 1)` or
/// `log_normal(1000, 1)`) exhaust all redraws and return the underlying numerical error.
pub(crate) const MAX_BOUNDARY_REDRAWS: usize = 128;

/// Error from [`sample_dist_checked`], distinguishing invalid arguments from numerical
/// overflow/underflow on valid parameters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SampleError {
    /// Missing/invalid arguments, bad matrix/shape, or unsupported distribution family.
    Invalid(String),
    /// Valid parameters, but the unconditional draw overflowed (`+/-inf`, `NaN`) or underflowed
    /// outside strictly positive / open-interval support (e.g. `0.0` for `log_normal`).
    Numerical(String),
}

impl SampleError {
    pub(crate) fn into_message(self) -> String {
        match self {
            Self::Invalid(msg) | Self::Numerical(msg) => msg,
        }
    }
}

/// Outcome of inverting a scalar truncated CDF in [`sample_truncated_by_inversion`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum InversionResult {
    /// Successfully inverted a finite, in-support draw inside the truncation bounds.
    Draw(f64),
    /// The family has a CDF, so no finite in-support draw is reachable (empty/non-finite
    /// bounds, zero probability mass, or the conditional draw underflows/overflows `f64`).
    Unreachable,
    /// This distribution family has no scalar CDF for inversion.
    Unsupported,
}

/// Whether `family` has strictly positive support `(0, +inf)` (where `0.0` is outside support).
const fn has_strictly_positive_support(family: DistFamily) -> bool {
    matches!(
        family,
        DistFamily::HalfNormal
            | DistFamily::HalfStudentT
            | DistFamily::HalfCauchy
            | DistFamily::Exponential
            | DistFamily::Gamma
            | DistFamily::InvGamma
            | DistFamily::ScaledInvChiSquare
            | DistFamily::BetaPrime
            | DistFamily::InvGaussian
            | DistFamily::LogNormal
            | DistFamily::Weibull
            | DistFamily::Frechet
            | DistFamily::Gompertz
            | DistFamily::Pareto
    )
}

/// Draws one event from `family(args...)`.
///
/// `event_shape` is the shape of the event being sampled; only `lkj_corr_chol`, whose
/// arguments do not determine its dimension, reads it.
///
/// # Errors
/// Returns an error string on missing or non-scalar arguments, arguments outside the parameter
/// space of `family` (they are never clamped), a draw that overflows or underflows outside
/// strictly positive support, or a family without a generative sampler.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn sample_dist(
    family: DistFamily,
    args: &[Tensor],
    event_shape: Option<&[usize]>,
    rng: &mut Substream,
    site: SourceSpan,
) -> Result<Vec<f64>, String> {
    sample_dist_checked(family, args, event_shape, rng, site).map_err(SampleError::into_message)
}

/// Draws one event from `family(args...)`, retrying up to [`MAX_BOUNDARY_REDRAWS`] times on
/// numerical boundary/underflow/overflow errors while immediately propagating invalid-argument
/// errors.
pub(crate) fn sample_dist_with_redraw(
    family: DistFamily,
    args: &[Tensor],
    event_shape: Option<&[usize]>,
    rng: &mut Substream,
    site: SourceSpan,
) -> Result<Vec<f64>, SampleError> {
    let mut last_err = None;
    for _ in 0..MAX_BOUNDARY_REDRAWS {
        match sample_dist_checked(family, args, event_shape, rng, site) {
            Ok(draw) => return Ok(draw),
            Err(SampleError::Invalid(msg)) => return Err(SampleError::Invalid(msg)),
            Err(SampleError::Numerical(msg)) => last_err = Some(msg),
        }
    }
    Err(SampleError::Numerical(last_err.unwrap_or_default()))
}

/// Like [`sample_dist`], preserving whether a failure came from invalid parameters or from
/// numerical overflow/underflow of an unconditional draw.
#[allow(clippy::too_many_lines)]
pub(crate) fn sample_dist_checked(
    family: DistFamily,
    args: &[Tensor],
    event_shape: Option<&[usize]>,
    rng: &mut Substream,
    site: SourceSpan,
) -> Result<Vec<f64>, SampleError> {
    let sarg = |i: usize| -> Result<f64, SampleError> {
        args.get(i)
            .ok_or_else(|| {
                SampleError::Invalid(format!("missing arg {i} for {}", family.as_str()))
            })?
            .to_scalar(site)
            .and_then(|s| s.as_f64(site))
            .map_err(|o| SampleError::Invalid(outcome_to_string(o)))
    };
    // Scalar argument `i`, which must satisfy `valid`.
    let checked = |i: usize, needs: &str, valid: fn(f64) -> bool| -> Result<f64, SampleError> {
        let v = sarg(i)?;
        if valid(v) {
            Ok(v)
        } else {
            Err(SampleError::Invalid(format!(
                "`{}` needs {needs}, got {v}",
                family.as_str()
            )))
        }
    };
    let finite = |i, name: &str| checked(i, &format!("a finite {name}"), f64::is_finite);
    let positive = |i, name: &str| {
        checked(i, &format!("a finite {name} > 0"), |v| {
            v.is_finite() && v > 0.0
        })
    };
    let probability = |i| checked(i, "a probability in [0, 1]", |v| (0.0..=1.0).contains(&v));
    let trials = |i| {
        checked(i, "a whole number of trials >= 0", |v| {
            (0.0..=MAX_COUNT).contains(&v) && v.fract() == 0.0
        })
    };

    let draw = match family {
        DistFamily::Normal => {
            vec![finite(0, "mean")? + positive(1, "scale")? * rng.normal_f64()]
        }
        DistFamily::HalfNormal => vec![(positive(0, "scale")? * rng.normal_f64()).abs()],
        DistFamily::StudentT => {
            let (nu, mu, sigma) = (
                positive(0, "degrees of freedom")?,
                finite(1, "location")?,
                positive(2, "scale")?,
            );
            vec![mu + sigma * sample_student_t(nu, rng)?]
        }
        DistFamily::HalfStudentT => {
            let (nu, sigma) = (positive(0, "degrees of freedom")?, positive(1, "scale")?);
            vec![(sigma * sample_student_t(nu, rng)?).abs()]
        }
        DistFamily::Cauchy => {
            vec![finite(0, "location")? + positive(1, "scale")? * sample_cauchy(rng)]
        }
        DistFamily::HalfCauchy => vec![(positive(0, "scale")? * sample_cauchy(rng)).abs()],
        DistFamily::Exponential => {
            let rate = positive(0, "rate")?;
            let u = (1.0 - rng.uniform_f64_half_open()).max(1e-15);
            vec![-u.ln() / rate]
        }
        DistFamily::Gamma => {
            vec![sample_gamma(
                positive(0, "shape")?,
                positive(1, "rate")?,
                rng,
            )?]
        }
        DistFamily::InvGamma => {
            let gamma = sample_gamma(positive(0, "shape")?, positive(1, "scale")?, rng)?;
            vec![1.0 / gamma.max(1e-300)]
        }
        DistFamily::ScaledInvChiSquare => {
            let (nu, s) = (positive(0, "degrees of freedom")?, positive(1, "scale")?);
            let gamma = sample_gamma(0.5 * nu, 1.0, rng)?;
            vec![(0.5 * nu * s * s) / gamma]
        }
        DistFamily::Beta => {
            let x = sample_gamma(positive(0, "first shape")?, 1.0, rng)?;
            let y = sample_gamma(positive(1, "second shape")?, 1.0, rng)?;
            vec![x / (x + y)]
        }
        DistFamily::BetaPrime => {
            let x = sample_gamma(positive(0, "first shape")?, 1.0, rng)?;
            let y = sample_gamma(positive(1, "second shape")?, 1.0, rng)?;
            vec![x / y]
        }
        DistFamily::Kumaraswamy => {
            let (a, b) = (positive(0, "first shape")?, positive(1, "second shape")?);
            let u = rng.uniform_f64();
            vec![kumaraswamy_icdf(u, a, b)]
        }
        DistFamily::Uniform => {
            let (lo, hi) = (finite(0, "lower bound")?, finite(1, "upper bound")?);
            if lo >= hi {
                return Err(SampleError::Invalid(format!(
                    "`uniform` needs lo < hi, got ({lo}, {hi})"
                )));
            }
            vec![lo + (hi - lo) * rng.uniform_f64_half_open()]
        }
        DistFamily::LogNormal => {
            vec![(finite(0, "location")? + positive(1, "scale")? * rng.normal_f64()).exp()]
        }
        DistFamily::ShiftedLogNormal => {
            let (mu, sigma, ndt) = (
                finite(0, "location")?,
                positive(1, "scale")?,
                finite(2, "shift")?,
            );
            let d = (mu + sigma * rng.normal_f64()).exp();
            let x = ndt + d;
            if !d.is_finite() || d <= 0.0 || !x.is_finite() || x <= ndt {
                return Err(SampleError::Numerical(format!(
                    "`shifted_lognormal` drew boundary value {x} (outside open ({ndt}, +inf))"
                )));
            }
            vec![x]
        }
        DistFamily::Weibull => {
            let (alpha, sigma) = (positive(0, "shape")?, positive(1, "scale")?);
            let u = rng.uniform_f64();
            vec![sigma * (-u.ln()).powf(1.0 / alpha)]
        }
        DistFamily::Frechet => {
            let (alpha, sigma) = (positive(0, "shape")?, positive(1, "scale")?);
            let u = rng.uniform_f64();
            vec![sigma * (-u.ln()).powf(-1.0 / alpha)]
        }
        DistFamily::Gompertz => {
            let (eta, b) = (positive(0, "shape")?, positive(1, "scale")?);
            let u = rng.uniform_f64();
            vec![(-u.ln() / eta).ln_1p() / b]
        }
        DistFamily::SkewNormal => {
            let (xi, omega, alpha) = (
                finite(0, "location")?,
                positive(1, "scale")?,
                finite(2, "shape")?,
            );
            let denom = alpha.hypot(1.0);
            let delta = alpha / denom;
            let sqrt_one_minus_delta_sq = 1.0 / denom;
            let z0 = rng.normal_f64().abs();
            let z1 = rng.normal_f64();
            vec![xi + omega * (delta * z0 + sqrt_one_minus_delta_sq * z1)]
        }
        DistFamily::ExGaussian => {
            let (mu, sigma, beta) = (
                finite(0, "location")?,
                positive(1, "scale")?,
                positive(2, "exponential scale")?,
            );
            let u = rng.uniform_f64();
            vec![mu + sigma * rng.normal_f64() - beta * u.ln()]
        }
        DistFamily::AsymLaplace => {
            let (mu, sigma, p) = (
                finite(0, "location")?,
                positive(1, "scale")?,
                checked(2, "a quantile in (0, 1)", |v| v > 0.0 && v < 1.0)?,
            );
            let u = rng.uniform_f64();
            let x = if u < p {
                mu + (sigma / (1.0 - p)) * (u / p).ln()
            } else {
                mu - (sigma / p) * ((1.0 - u) / (1.0 - p)).ln()
            };
            vec![x]
        }
        DistFamily::InvGaussian => {
            let (mu, lambda) = (positive(0, "mean")?, positive(1, "shape")?);
            vec![sample_inv_gaussian(mu, lambda, rng)]
        }
        DistFamily::GenExtremeValue => {
            let (mu, sigma, xi) = (
                finite(0, "location")?,
                positive(1, "scale")?,
                finite(2, "shape")?,
            );
            let e = -rng.uniform_f64().ln();
            let z = if xi.abs() < 1e-8 {
                -e.ln()
            } else {
                (-xi * e.ln()).exp_m1() / xi
            };
            let x = mu + sigma * z;
            if xi.abs() >= 1e-8 && 1.0 + xi * ((x - mu) / sigma) <= 0.0 {
                return Err(SampleError::Numerical(format!(
                    "`gen_extreme_value` drew boundary value {x} outside support"
                )));
            }
            vec![x]
        }
        DistFamily::VonMises => {
            let (mu, kappa) = (
                finite(0, "location")?,
                checked(1, "a finite concentration >= 0", |v| {
                    v.is_finite() && v >= 0.0
                })?,
            );
            vec![sample_von_mises(mu, kappa, rng)?]
        }
        DistFamily::Wiener => {
            let (alpha, tau, beta, delta) = (
                positive(0, "boundary separation")?,
                positive(1, "non-decision time")?,
                checked(2, "a relative starting point in (0, 1)", |v| {
                    v > 0.0 && v < 1.0
                })?,
                finite(3, "drift rate")?,
            );
            let y = sample_wiener(alpha, tau, beta, delta, rng)?;
            vec![y]
        }
        DistFamily::Pareto => {
            let (m, alpha) = (positive(0, "scale")?, positive(1, "shape")?);
            let u = rng.uniform_f64();
            let x = m * (-u.ln() / alpha).exp();
            if !x.is_finite() || x < m {
                return Err(SampleError::Numerical(format!(
                    "`pareto` drew invalid value {x} (outside [{m}, +inf))"
                )));
            }
            vec![x]
        }
        DistFamily::BetaProportion => {
            let mu = checked(0, "mean in (0, 1)", |v| v > 0.0 && v < 1.0)?;
            let kappa = positive(1, "precision")?;
            let alpha = mu * kappa;
            let beta = (1.0 - mu) * kappa;
            if !(alpha.is_finite() && alpha > 0.0 && beta.is_finite() && beta > 0.0) {
                return Err(SampleError::Numerical(
                    "`beta_proportion` implied shape underflowed to 0".to_owned(),
                ));
            }
            let x = sample_gamma(alpha, 1.0, rng)?;
            let y = sample_gamma(beta, 1.0, rng)?;
            vec![x / (x + y)]
        }
        DistFamily::Logistic => {
            let (mu, s) = (finite(0, "location")?, positive(1, "scale")?);
            let u = rng.uniform_f64();
            vec![mu + s * (u.ln() - (-u).ln_1p())]
        }
        DistFamily::Gumbel => {
            let (mu, beta) = (finite(0, "location")?, positive(1, "scale")?);
            let u = rng.uniform_f64();
            vec![mu - beta * (-u.ln()).ln()]
        }
        DistFamily::ZeroInflatedPoisson => {
            let theta = checked(0, "zero-inflation probability in (0, 1)", |v| {
                v > 0.0 && v < 1.0
            })?;
            let lambda = positive(1, "rate")?;
            if rng.uniform_f64_half_open() < theta {
                vec![0.0]
            } else {
                vec![sample_poisson(lambda, rng).map_err(SampleError::Invalid)?]
            }
        }
        DistFamily::ZeroInflatedNegBinomial => {
            let theta = checked(0, "zero-inflation probability in (0, 1)", |v| {
                v > 0.0 && v < 1.0
            })?;
            let (mu, phi) = (positive(1, "mean")?, positive(2, "dispersion")?);
            if rng.uniform_f64_half_open() < theta {
                vec![0.0]
            } else {
                vec![sample_neg_binomial_2(mu, phi, rng).map_err(SampleError::Numerical)?]
            }
        }
        DistFamily::HurdlePoisson => {
            let theta = checked(0, "hurdle zero probability in (0, 1)", |v| {
                v > 0.0 && v < 1.0
            })?;
            let lambda = positive(1, "rate")?;
            if rng.uniform_f64_half_open() < theta {
                vec![0.0]
            } else {
                vec![sample_zero_truncated_poisson(lambda, rng)?]
            }
        }
        DistFamily::HurdleNegBinomial => {
            let theta = checked(0, "hurdle zero probability in (0, 1)", |v| {
                v > 0.0 && v < 1.0
            })?;
            let (mu, phi) = (positive(1, "mean")?, positive(2, "dispersion")?);
            if rng.uniform_f64_half_open() < theta {
                vec![0.0]
            } else {
                vec![sample_zero_truncated_neg_binomial_2(mu, phi, rng)?]
            }
        }
        DistFamily::Bernoulli => vec![sample_binomial(1.0, probability(0)?, rng)],
        DistFamily::BernoulliLogit => {
            vec![sample_binomial(1.0, sigmoid(finite(0, "logit")?), rng)]
        }
        DistFamily::Binomial => vec![sample_binomial(trials(0)?, probability(1)?, rng)],
        DistFamily::BinomialLogit => {
            vec![sample_binomial(
                trials(0)?,
                sigmoid(finite(1, "logit")?),
                rng,
            )]
        }
        DistFamily::BetaBinomial => {
            let (n, alpha, beta) = (
                trials(0)?,
                positive(1, "first shape")?,
                positive(2, "second shape")?,
            );
            if n == 0.0 {
                vec![0.0]
            } else {
                let x = sample_gamma(alpha, 1.0, rng)?;
                let y = sample_gamma(beta, 1.0, rng)?;
                let sum = x + y;
                if !sum.is_finite() || sum <= 0.0 {
                    return Err(SampleError::Numerical(
                        "`beta_binomial` latent beta draw underflowed".to_owned(),
                    ));
                }
                let p = (x / sum).clamp(0.0, 1.0);
                vec![sample_binomial(n, p, rng)]
            }
        }
        DistFamily::BetaBinomialLogit => {
            let (n, eta, phi) = (
                trials(0)?,
                finite(1, "logit")?,
                positive(2, "concentration")?,
            );
            let alpha = (-softplus(-eta)).exp() * phi;
            let beta = (-softplus(eta)).exp() * phi;
            if !alpha.is_finite() || alpha <= 0.0 || !beta.is_finite() || beta <= 0.0 {
                return Err(SampleError::Numerical(
                    "`beta_binomial_logit` implied beta shape underflowed to 0".to_owned(),
                ));
            }
            if n == 0.0 {
                vec![0.0]
            } else {
                let x = sample_gamma(alpha, 1.0, rng)?;
                let y = sample_gamma(beta, 1.0, rng)?;
                let sum = x + y;
                if !sum.is_finite() || sum <= 0.0 {
                    return Err(SampleError::Numerical(
                        "`beta_binomial_logit` latent beta draw underflowed".to_owned(),
                    ));
                }
                let p = (x / sum).clamp(0.0, 1.0);
                vec![sample_binomial(n, p, rng)]
            }
        }
        DistFamily::Poisson => vec![sample_poisson(sarg(0)?, rng).map_err(SampleError::Invalid)?],
        DistFamily::PoissonLog => {
            let rate = finite(0, "log rate")?.exp();
            vec![sample_poisson(rate, rng).map_err(SampleError::Numerical)?]
        }
        DistFamily::NegBinomial2 => {
            let mean = checked(0, "a finite mean >= 0", |v| v.is_finite() && v >= 0.0)?;
            vec![
                sample_neg_binomial_2(mean, positive(1, "dispersion")?, rng)
                    .map_err(SampleError::Numerical)?,
            ]
        }
        DistFamily::NegBinomial2Log => {
            let mean = finite(0, "log mean")?.exp();
            vec![
                sample_neg_binomial_2(mean, positive(1, "dispersion")?, rng)
                    .map_err(SampleError::Numerical)?,
            ]
        }
        DistFamily::Laplace => {
            let (loc, scale) = (finite(0, "location")?, positive(1, "scale")?);
            let centered = rng.uniform_f64_half_open() - 0.5;
            vec![loc - scale * centered.signum() * (1.0 - 2.0 * centered.abs()).max(1e-15).ln()]
        }
        DistFamily::OrderedLogistic => {
            let eta = finite(0, "predictor")?;
            let cuts = vector_arg(family, args, 1, site).map_err(SampleError::Invalid)?;
            if cuts.is_empty()
                || cuts.iter().any(|c| !c.is_finite())
                || cuts.windows(2).any(|w| w[0] >= w[1])
            {
                return Err(SampleError::Invalid(format!(
                    "`ordered_logistic` needs non-empty finite, increasing cutpoints, got {cuts:?}"
                )));
            }
            let u = rng.uniform_f64_half_open();
            let category = cuts.iter().take_while(|&&cut| u >= sigmoid(cut - eta));
            #[allow(clippy::cast_precision_loss)]
            {
                vec![category.count() as f64]
            }
        }
        DistFamily::OrderedProbit => {
            let eta = finite(0, "predictor")?;
            let cuts = vector_arg(family, args, 1, site).map_err(SampleError::Invalid)?;
            if cuts.is_empty()
                || cuts.iter().any(|c| !c.is_finite())
                || cuts.windows(2).any(|w| w[0] >= w[1])
            {
                return Err(SampleError::Invalid(format!(
                    "`ordered_probit` needs non-empty finite, increasing cutpoints, got {cuts:?}"
                )));
            }
            let z = eta + rng.normal_f64();
            let category = cuts.partition_point(|&cut| cut < z);
            #[allow(clippy::cast_precision_loss)]
            {
                vec![category as f64]
            }
        }
        DistFamily::OrderedSratio | DistFamily::OrderedCratio => {
            let eta = finite(0, "predictor")?;
            let cuts = vector_arg(family, args, 1, site).map_err(SampleError::Invalid)?;
            if cuts.is_empty() || cuts.iter().any(|c| !c.is_finite()) {
                return Err(SampleError::Invalid(format!(
                    "`{}` needs non-empty finite cutpoints, got {cuts:?}",
                    family.as_str()
                )));
            }
            let mut category = cuts.len();
            for (j, &cut) in cuts.iter().enumerate() {
                if rng.uniform_f64_half_open() < sigmoid(cut - eta) {
                    category = j;
                    break;
                }
            }
            #[allow(clippy::cast_precision_loss)]
            {
                vec![category as f64]
            }
        }
        DistFamily::OrderedAcat => {
            let eta = finite(0, "predictor")?;
            let cuts = vector_arg(family, args, 1, site).map_err(SampleError::Invalid)?;
            if cuts.is_empty() || cuts.iter().any(|c| !c.is_finite()) {
                return Err(SampleError::Invalid(format!(
                    "`ordered_acat` needs non-empty finite cutpoints, got {cuts:?}"
                )));
            }
            let mut unnorm = Vec::with_capacity(cuts.len() + 1);
            unnorm.push(0.0_f64);
            let mut acc = 0.0_f64;
            for &cut in &cuts {
                acc += eta - cut;
                if !acc.is_finite() {
                    return Err(SampleError::Numerical(
                        "`ordered_acat` cumulative logits overflowed".to_owned(),
                    ));
                }
                unnorm.push(acc);
            }
            let probs = softmax_checked(&unnorm, "ordered_acat")?;
            vec![sample_category(&probs, rng)]
        }
        DistFamily::Categorical => {
            let probs = vector_arg(family, args, 0, site).map_err(SampleError::Invalid)?;
            let total: f64 = probs.iter().sum();
            if probs.is_empty()
                || !probs.iter().all(|&p| p.is_finite() && p >= 0.0)
                || (total - 1.0).abs() > 1e-6
            {
                return Err(SampleError::Invalid(format!(
                    "`categorical` needs probabilities that sum to 1, got {probs:?}"
                )));
            }
            vec![sample_category(&probs, rng)]
        }
        DistFamily::CategoricalLogit => {
            let logits = vector_arg(family, args, 0, site).map_err(SampleError::Invalid)?;
            let probs = softmax_checked(&logits, "categorical_logit")?;
            vec![sample_category(&probs, rng)]
        }
        DistFamily::Multinomial => {
            let probs = vector_arg(family, args, 0, site).map_err(SampleError::Invalid)?;
            let total: f64 = probs.iter().sum();
            if probs.is_empty()
                || !probs.iter().all(|&p| p.is_finite() && p >= 0.0)
                || (total - 1.0).abs() > 1e-6
            {
                return Err(SampleError::Invalid(format!(
                    "`multinomial` needs non-empty probabilities that sum to 1, got {probs:?}"
                )));
            }
            let n = trials(1).map_err(|_| {
                SampleError::Invalid(
                    "`multinomial` requires a whole number of trials N >= 0 as second argument \
                     (or observed counts in data)"
                        .to_owned(),
                )
            })?;
            sample_multinomial(&probs, n, rng)
        }
        DistFamily::MultinomialLogit => {
            let logits = vector_arg(family, args, 0, site).map_err(SampleError::Invalid)?;
            let probs = softmax_checked(&logits, "multinomial_logit")?;
            let n = trials(1).map_err(|_| {
                SampleError::Invalid(
                    "`multinomial_logit` requires a whole number of trials N >= 0 as second \
                     argument (or observed counts in data)"
                        .to_owned(),
                )
            })?;
            sample_multinomial(&probs, n, rng)
        }
        DistFamily::DirichletMultinomial => {
            let alphas = vector_arg(family, args, 0, site).map_err(SampleError::Invalid)?;
            if alphas.is_empty() || !alphas.iter().all(|&a| a.is_finite() && a > 0.0) {
                return Err(SampleError::Invalid(format!(
                    "`dirichlet_multinomial` needs non-empty finite concentrations > 0, got {alphas:?}"
                )));
            }
            let n = trials(1).map_err(|_| {
                SampleError::Invalid(
                    "`dirichlet_multinomial` requires a whole number of trials N >= 0 as second \
                     argument (or observed counts in data)"
                        .to_owned(),
                )
            })?;
            let mut probs: Vec<f64> = alphas
                .iter()
                .map(|&a| sample_gamma(a, 1.0, rng))
                .collect::<Result<Vec<_>, _>>()?;
            let sum: f64 = probs.iter().sum();
            if !sum.is_finite() || sum <= 0.0 {
                return Err(SampleError::Numerical(
                    "`dirichlet_multinomial` latent dirichlet draw underflowed".to_owned(),
                ));
            }
            for p in &mut probs {
                *p /= sum;
            }
            sample_multinomial(&probs, n, rng)
        }
        DistFamily::Dirichlet => {
            let alphas = vector_arg(family, args, 0, site).map_err(SampleError::Invalid)?;
            if alphas.is_empty() || !alphas.iter().all(|&a| a.is_finite() && a > 0.0) {
                return Err(SampleError::Invalid(format!(
                    "`dirichlet` needs finite concentrations > 0, got {alphas:?}"
                )));
            }
            let mut gs: Vec<f64> = alphas
                .iter()
                .map(|&a| sample_gamma(a, 1.0, rng))
                .collect::<Result<Vec<_>, _>>()?;
            let sum: f64 = gs.iter().sum();
            for v in &mut gs {
                *v /= sum;
            }
            gs
        }
        DistFamily::MvNormal => {
            let mu = vector_arg(family, args, 0, site).map_err(SampleError::Invalid)?;
            let cov = vector_arg(family, args, 1, site).map_err(SampleError::Invalid)?;
            let chol = covariance_factor(&cov)
                .map_err(|e| SampleError::Invalid(format!("`mv_normal` {e}")))?;
            sample_mv_normal_chol(&mu, &chol, rng).map_err(SampleError::Invalid)?
        }
        DistFamily::MvNormalChol => {
            let mu = vector_arg(family, args, 0, site).map_err(SampleError::Invalid)?;
            let chol = vector_arg(family, args, 1, site).map_err(SampleError::Invalid)?;
            check_cholesky_factor(&chol)
                .map_err(|e| SampleError::Invalid(format!("`mv_normal_chol` {e}")))?;
            sample_mv_normal_chol(&mu, &chol, rng).map_err(SampleError::Invalid)?
        }
        DistFamily::MvNormalPrec => {
            let mu = vector_arg(family, args, 0, site).map_err(SampleError::Invalid)?;
            let prec = vector_arg(family, args, 1, site).map_err(SampleError::Invalid)?;
            let chol = covariance_factor(&prec)
                .map_err(|e| SampleError::Invalid(format!("`mv_normal_prec` {e}")))?;
            sample_mv_normal_prec_chol(&mu, &chol, rng).map_err(SampleError::Invalid)?
        }
        DistFamily::MvStudentT => {
            let nu = positive(0, "degrees of freedom")?;
            let mu = vector_arg(family, args, 1, site).map_err(SampleError::Invalid)?;
            let cov = vector_arg(family, args, 2, site).map_err(SampleError::Invalid)?;
            let chol = covariance_factor(&cov)
                .map_err(|e| SampleError::Invalid(format!("`mv_student_t` {e}")))?;
            sample_mv_student_t_chol(nu, &mu, &chol, rng)?
        }
        DistFamily::MvStudentTChol => {
            let nu = positive(0, "degrees of freedom")?;
            let mu = vector_arg(family, args, 1, site).map_err(SampleError::Invalid)?;
            let chol = vector_arg(family, args, 2, site).map_err(SampleError::Invalid)?;
            check_cholesky_factor(&chol)
                .map_err(|e| SampleError::Invalid(format!("`mv_student_t_chol` {e}")))?;
            sample_mv_student_t_chol(nu, &mu, &chol, rng)?
        }
        DistFamily::LkjCorrChol => {
            let (dim, eta) = if let Some(shape) = event_shape {
                let eta = sarg(0)?;
                let dim = (shape.len() == 2 && shape[0] == shape[1])
                    .then_some(shape[0])
                    .ok_or_else(|| {
                        SampleError::Invalid(
                            "lkj_corr_chol requires a square [K, K] target variable".to_owned(),
                        )
                    })?;
                (dim, eta)
            } else if args.len() == 2 {
                let dim_f = checked(0, "a whole matrix dimension K >= 1", |v| {
                    (1.0..=4096.0).contains(&v) && v.fract() == 0.0
                })?;
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let dim = dim_f as usize;
                let eta = sarg(1)?;
                (dim, eta)
            } else {
                return Err(SampleError::Invalid(
                    "lkj_corr_chol requires a square [K, K] target variable".to_owned(),
                ));
            };
            sample_lkj_corr_chol(dim, eta, rng).map_err(SampleError::Invalid)?
        }
    };
    // Extreme but valid parameters can overflow (`exp(normal(1000, 1))`) or underflow to
    // `0.0` outside strictly positive support (`exp(normal(-1000, 1))`).
    if let Some(bad) = draw.iter().find(|v| !v.is_finite()) {
        return Err(SampleError::Numerical(format!(
            "`{}` drew the value {bad}",
            family.as_str()
        )));
    }
    if has_strictly_positive_support(family) && draw.iter().any(|&v| v <= 0.0) {
        return Err(SampleError::Numerical(format!(
            "`{}` underflowed to 0 (outside strictly positive support)",
            family.as_str()
        )));
    }
    if matches!(family, DistFamily::Beta | DistFamily::BetaProportion)
        && draw.iter().any(|&v| v <= 0.0 || v >= 1.0)
    {
        return Err(SampleError::Numerical(format!(
            "`{}` drew boundary value {:?} (outside open (0, 1))",
            family.as_str(),
            draw[0]
        )));
    }
    Ok(draw)
}

fn vector_arg(
    family: DistFamily,
    args: &[Tensor],
    i: usize,
    site: SourceSpan,
) -> Result<Vec<f64>, String> {
    args.get(i)
        .ok_or_else(|| format!("missing arg {i} for {}", family.as_str()))?
        .to_f64_vec(site)
        .map_err(outcome_to_string)
}

/// Draws from the scalar `family(args...)` conditioned on `[lo, hi]` by inverting its CDF.
///
/// Explicit bounds in `lo` / `hi` must be finite; `None` represents an open endpoint.
/// The CDF is the one that normalizes `| trunc(lo, hi)` in the density. It is evaluated in log
/// space, which keeps the draw exact in tails that rejection cannot reach.
pub(crate) fn sample_truncated_by_inversion(
    family: DistFamily,
    args: &[Tensor],
    (lo, hi): (Option<f64>, Option<f64>),
    rng: &mut Substream,
    site: SourceSpan,
) -> InversionResult {
    if lo.is_some_and(|v| !v.is_finite()) || hi.is_some_and(|v| !v.is_finite()) {
        return InversionResult::Unreachable;
    }
    if let (Some(a), Some(b)) = (lo, hi)
        && a >= b
    {
        return InversionResult::Unreachable;
    }
    let Ok(args): Result<Vec<f64>, _> = args
        .iter()
        .map(|a| a.to_scalar(site).and_then(|s| s.as_f64(site)))
        .collect()
    else {
        return InversionResult::Unreachable;
    };
    if args.len() != family.arity() {
        return InversionResult::Unreachable;
    }

    // Invert `LogNormal(mu, sigma) | trunc(lo, hi)` in log-space via
    // `Normal(mu, sigma) | trunc(ln(lo), ln(hi))` so extreme locations (e.g.
    // `log_normal(1000, 1) | trunc(_, 1)`) invert cleanly without x-space overflow or
    // subnormal collapse, and underflow to `0.0` is caught cleanly.
    if family == DistFamily::LogNormal {
        if !args[0].is_finite() || !args[1].is_finite() || args[1] <= 0.0 {
            return InversionResult::Unreachable;
        }
        let log_lo = lo.filter(|&a| a > 0.0).map(f64::ln);
        let log_hi = match hi {
            Some(b) if b > 0.0 => Some(b.ln()),
            Some(_) => return InversionResult::Unreachable,
            None => None,
        };
        if let (Some(a), Some(b)) = (log_lo, log_hi)
            && a >= b
        {
            return InversionResult::Unreachable;
        }
        let InversionResult::Draw(y) =
            invert_scalar_cdf(DistFamily::Normal, &args, (log_lo, log_hi), rng, site)
        else {
            return InversionResult::Unreachable;
        };
        let mut x = y.exp();
        if !x.is_finite() || x <= 0.0 {
            return InversionResult::Unreachable;
        }
        // Guard against 1-ULP round-trip drift from `exp(ln(bound))` at the endpoints.
        if let Some(a) = lo
            && a > 0.0
        {
            x = x.max(a);
        }
        if let Some(b) = hi {
            x = x.min(b);
        }
        return if x.is_finite() && x > 0.0 {
            InversionResult::Draw(x)
        } else {
            InversionResult::Unreachable
        };
    }

    invert_scalar_cdf(family, &args, (lo, hi), rng, site)
}

fn invert_scalar_cdf(
    family: DistFamily,
    args: &[f64],
    (lo, hi): (Option<f64>, Option<f64>),
    rng: &mut Substream,
    site: SourceSpan,
) -> InversionResult {
    let total = match scalar_interval_log_prob(family, args, lo, hi, site) {
        Ok(v) if v.is_finite() => v,
        Err(Outcome::Fault {
            kind: FaultKind::UnsupportedOperation,
            ..
        }) => return InversionResult::Unsupported,
        _ => return InversionResult::Unreachable,
    };
    let target = total + rng.uniform_f64().ln();
    if !target.is_finite() {
        return InversionResult::Unreachable;
    }
    let below = |x: f64| {
        scalar_interval_log_prob(family, args, lo, Some(x), site).unwrap_or(f64::NEG_INFINITY)
            < target
    };

    // Bracket the quantile, stepping away from the finite bound if the other one is open.
    let (mut left, mut right) = match (lo, hi) {
        (Some(a), Some(b)) => (a, b),
        (Some(a), None) => {
            let Some((l, r)) = bracket_upward(a, &below) else {
                return InversionResult::Unreachable;
            };
            (l, r)
        }
        (None, Some(b)) => {
            if has_strictly_positive_support(family) {
                if b <= 0.0 {
                    return InversionResult::Unreachable;
                }
                (0.0, b)
            } else {
                let Some((l, r)) = bracket_downward(b, &below) else {
                    return InversionResult::Unreachable;
                };
                (l, r)
            }
        }
        (None, None) => {
            let bracket = if below(0.0) {
                bracket_upward(0.0, &below)
            } else {
                bracket_downward(0.0, &below)
            };
            let Some((l, r)) = bracket else {
                return InversionResult::Unreachable;
            };
            (l, r)
        }
    };

    if !left.is_finite() || !right.is_finite() || left >= right {
        return InversionResult::Unreachable;
    }

    for _ in 0..MAX_BISECT_STEPS {
        let mid = f64::midpoint(left, right);
        if !mid.is_finite() || mid <= left || mid >= right {
            break;
        }
        if below(mid) {
            left = mid;
        } else {
            right = mid;
        }
    }

    if !right.is_finite()
        || (has_strictly_positive_support(family) && right <= 0.0)
        || lo.is_some_and(|a| right < a)
        || hi.is_some_and(|b| right > b)
    {
        return InversionResult::Unreachable;
    }
    InversionResult::Draw(right)
}

fn bracket_upward(start: f64, below: &impl Fn(f64) -> bool) -> Option<(f64, f64)> {
    let mut left = start;
    let mut step = (start.abs() * 1e-12).max(1.0);
    for _ in 0..MAX_BRACKET_STEPS {
        let x = start + step;
        if !x.is_finite() {
            return None;
        }
        if below(x) {
            left = x;
        } else {
            return Some((left, x));
        }
        step *= 2.0;
    }
    None
}

fn bracket_downward(start: f64, below: &impl Fn(f64) -> bool) -> Option<(f64, f64)> {
    let mut right = start;
    let mut step = (start.abs() * 1e-12).max(1.0);
    for _ in 0..MAX_BRACKET_STEPS {
        let x = start - step;
        if !x.is_finite() {
            return None;
        }
        if below(x) {
            return Some((x, right));
        }
        right = x;
        step *= 2.0;
    }
    None
}

fn sample_student_t(nu: f64, rng: &mut Substream) -> Result<f64, SampleError> {
    let z = rng.normal_f64();
    let g = sample_gamma(0.5 * nu, 0.5, rng)?;
    Ok(z / (g / nu).sqrt())
}

fn sample_cauchy(rng: &mut Substream) -> f64 {
    let u = rng.uniform_f64_half_open().clamp(1e-12, 1.0 - 1e-12);
    (PI * (u - 0.5)).tan()
}

/// Numerically stable inverse CDF `(1 - (1 - u)^(1/b))^(1/a)` for `Kumaraswamy(a, b)`.
///
/// Uses `exp(log_diff_exp(0, ln_1p(-u) / b) / a)` (pudding `kumaraswamy_icdf_logDiffExp`),
/// keeping full precision across both Mächler branches, then clamps strictly inside the open
/// support `(0, 1)` (`[f64::MIN_POSITIVE, 1.0_f64.next_down()]`) so extreme shape parameters
/// (e.g. `a = 2, b = 0.05`) never round to exact `0.0` or `1.0`.
fn kumaraswamy_icdf(u: f64, a: f64, b: f64) -> f64 {
    let t = (-u).ln_1p() / b;
    let log_inner = log_diff_exp(0.0, t);
    (log_inner / a)
        .exp()
        .clamp(f64::MIN_POSITIVE, 1.0_f64.next_down())
}

/// Exact Stirling correction `delta(k) = ln(k!) - (k + 0.5) ln(k) + k - 0.5 ln(2 pi)` for `k >= 1`.
fn stirling_correction(k: f64) -> f64 {
    if k < 20.0 {
        return lgamma(k + 1.0) - (k + 0.5) * k.ln() + k - HALF_LN_2PI;
    }
    let inv = 1.0 / k;
    let inv2 = inv * inv;
    inv * (1.0 / 12.0
        - inv2 * (1.0 / 360.0 - inv2 * (1.0 / 1260.0 - inv2 * (1.0 / 1680.0 - inv2 / 1188.0))))
}

/// Cancellation-free exact `ln(P(X = y) / P(X = m))` for `X ~ Binomial(n, r)` (`q = 1 - r`)
/// using Loader's (2000) deviance decomposition (`poisson_deviance`) and `stirling_correction`,
/// maintaining full binary64 precision up to `n = MAX_COUNT = 2^53`.
#[allow(clippy::many_single_char_names)]
fn binomial_ln_pmf_ratio(n: f64, r: f64, q: f64, m: f64, y: f64) -> f64 {
    let nr = n * r;
    let nq = n * q;
    if y > 0.0 && y < n {
        return (poisson_deviance(m, nr) - poisson_deviance(y, nr))
            + (poisson_deviance(n - m, nq) - poisson_deviance(n - y, nq))
            + f64::midpoint((m / y).ln(), ((n - m) / (n - y)).ln())
            + (stirling_correction(m) - stirling_correction(y))
            + (stirling_correction(n - m) - stirling_correction(n - y));
    }
    let ln_pmf_y = if y <= 0.0 {
        n * (-r).ln_1p()
    } else {
        n * r.ln()
    };
    let ln_pmf_m = -poisson_deviance(m, nr) - poisson_deviance(n - m, nq)
        + 0.5 * (n.ln() - m.ln() - (n - m).ln())
        - HALF_LN_2PI
        + stirling_correction(n)
        - stirling_correction(m)
        - stirling_correction(n - m);
    ln_pmf_y - ln_pmf_m
}

/// BTPE log-space acceptance test for `|cand - m| > 20`.
///
/// The Kachitvichyanukul & Schmeiser (1988) squeeze bounds are only guaranteed valid when
/// `20 < |cand - m| < npq / 2 - 1`; outside that interval, falls straight through to the
/// exact cancellation-free Loader log-PMF ratio [`binomial_ln_pmf_ratio`].
#[allow(clippy::many_single_char_names)]
fn btpe_accept_log_v(trials: f64, r: f64, q: f64, npq: f64, m: f64, cand: f64, log_v: f64) -> bool {
    let k = (cand - m).abs();
    if k > 20.0 && k < npq * 0.5 - 1.0 {
        let rho = (k / npq) * ((k * (k / 3.0 + 0.625) + 1.0 / 6.0) / npq + 0.5);
        let t = -(k * k) / (2.0 * npq);
        if log_v < t - rho {
            return true;
        }
        if log_v > t + rho {
            return false;
        }
    }
    log_v <= binomial_ln_pmf_ratio(trials, r, q, m, cand)
}

/// Exact `O(1)` expected-time sampler for `Binomial(trials, p)` up to `trials <= MAX_COUNT (2^53)`:
/// - `trials * min(p, 1 - p) < 10`: exact inverse-CDF (`BINV`) using `exp(n * ln_1p(-r))`.
/// - `trials * min(p, 1 - p) >= 10`: exact BTPE (Kachitvichyanukul & Schmeiser 1988) with
///   Loader's cancellation-free log-PMF ratio fallback.
#[allow(
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::similar_names
)]
fn sample_binomial(trials: f64, p: f64, rng: &mut Substream) -> f64 {
    if trials <= 0.0 || p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return trials;
    }
    if trials <= 1.0 {
        return if rng.uniform_f64_half_open() < p {
            1.0
        } else {
            0.0
        };
    }

    let flipped = p > 0.5;
    let r = if flipped { 1.0 - p } else { p };
    let q = 1.0 - r;
    let np = trials * r;

    let y = if np < 10.0 {
        // BINV: exact sequential inverse-CDF search (O(1) expected iterations for np < 10).
        let p0 = (trials * (-r).ln_1p()).exp();
        let s = r / q;
        let k_limit = trials.min(110.0);
        let mut draw = 0.0;
        for _ in 0..1_000 {
            let mut prob = p0;
            let mut u = rng.uniform_f64_half_open();
            let mut k = 0.0_f64;
            while u > prob && k < k_limit {
                u -= prob;
                prob *= ((trials - k) / (k + 1.0)) * s;
                k += 1.0;
                if prob == 0.0 {
                    break;
                }
            }
            if u <= prob || k >= trials {
                draw = k;
                break;
            }
        }
        draw
    } else {
        // BTPE (Kachitvichyanukul & Schmeiser 1988): O(1) expected time for all np >= 10.
        let npq = np * q;
        let fm = np + r;
        let m = fm.floor();
        let p1 = (2.195 * npq.sqrt() - 4.6 * q).floor() + 0.5;
        let xm = m + 0.5;
        let xl = xm - p1;
        let xr = xm + p1;
        let c = 0.134 + 20.5 / (15.3 + m);
        let a_l = (fm - xl) / (fm - xl * r);
        let lambda_l = a_l * (1.0 + 0.5 * a_l);
        let a_r = (xr - fm) / (xr * q);
        let lambda_r = a_r * (1.0 + 0.5 * a_r);
        let p2 = p1 * (1.0 + 2.0 * c);
        let p3 = p2 + c / lambda_l;
        let p4 = p3 + c / lambda_r;
        let s = r / q;

        loop {
            let u = rng.uniform_f64_half_open() * p4;
            let mut v = rng.uniform_f64_half_open();
            let cand = if u <= p1 {
                // Region 1: triangular center — immediate accept.
                break (xm - p1 * v + u).floor();
            } else if u <= p2 {
                // Region 2: parallelograms.
                let x = xl + (u - p1) / c;
                v = v * c + 1.0 - (m - x + 0.5).abs() / p1;
                if v > 1.0 {
                    continue;
                }
                x.floor()
            } else if u <= p3 {
                // Region 3: left exponential tail.
                if v <= 0.0 {
                    continue;
                }
                let y_left = (xl + v.ln() / lambda_l).floor();
                if y_left < 0.0 {
                    continue;
                }
                v *= (u - p2) * lambda_l;
                y_left
            } else {
                // Region 4: right exponential tail.
                if v <= 0.0 {
                    continue;
                }
                let y_right = (xr - v.ln() / lambda_r).floor();
                if y_right > trials {
                    continue;
                }
                v *= (u - p3) * lambda_r;
                y_right
            };

            let k = (cand - m).abs();
            if k <= 20.0 {
                let mut f = 1.0;
                if m < cand {
                    let mut i = m;
                    while i < cand {
                        f *= ((trials - i) / (i + 1.0)) * s;
                        i += 1.0;
                    }
                    if v <= f {
                        break cand;
                    }
                } else if m > cand {
                    let mut i = cand;
                    while i < m {
                        f *= ((trials - i) / (i + 1.0)) * s;
                        i += 1.0;
                    }
                    if v * f <= 1.0 {
                        break cand;
                    }
                } else if v <= 1.0 {
                    break cand;
                }
                continue;
            }

            if v <= 0.0 {
                break cand;
            }
            if btpe_accept_log_v(trials, r, q, npq, m, cand, v.ln()) {
                break cand;
            }
        }
    };

    if flipped { trials - y } else { y }
}

/// Index drawn with the given probabilities, which sum to 1 up to rounding.
fn sample_category(probs: &[f64], rng: &mut Substream) -> f64 {
    let u = rng.uniform_f64_half_open();
    let mut acc = 0.0_f64;
    let index = probs
        .iter()
        .position(|p| {
            acc += p;
            u < acc
        })
        .unwrap_or(probs.len().saturating_sub(1));
    #[allow(clippy::cast_precision_loss)]
    {
        index as f64
    }
}

/// Max-shifted softmax normalization `exp(l_i - max_l) / sum_j exp(l_j - max_l)`.
///
/// Avoids floating-point loss of `log(k)` in `max_l + log(k)` when large shifted logits
/// (e.g. `1e20`) would otherwise cause `l_i - log_sum_exp(l) == 0.0` across tied modes and
/// yield unnormalized unit weights.
fn softmax_checked(logits: &[f64], family_name: &str) -> Result<Vec<f64>, SampleError> {
    if logits.is_empty() || logits.iter().any(|l| !l.is_finite()) {
        return Err(SampleError::Invalid(format!(
            "`{family_name}` needs non-empty finite logits, got {logits:?}"
        )));
    }
    let max_logit = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = logits.iter().map(|&l| (l - max_logit).exp()).collect();
    let sum: f64 = weights.iter().sum();
    if !sum.is_finite() || sum <= 0.0 || weights.iter().any(|w| !w.is_finite()) {
        return Err(SampleError::Numerical(format!(
            "`{family_name}` logit normalization produced non-finite weights"
        )));
    }
    let probs: Vec<f64> = weights.into_iter().map(|w| w / sum).collect();
    if probs.iter().any(|p| !p.is_finite() || *p < 0.0) {
        return Err(SampleError::Numerical(format!(
            "`{family_name}` produced non-finite probabilities"
        )));
    }
    Ok(probs)
}

/// Samples a `dim x dim` lower-triangular Cholesky correlation factor from
/// `LKJ_corr_chol(eta)` via the exact onion-method polar/Beta decomposition
/// (Lewandowski, Kurowicka, and Joe 2009, Section 3.2).
fn sample_lkj_corr_chol(dim: usize, eta: f64, rng: &mut Substream) -> Result<Vec<f64>, String> {
    if dim == 0 {
        return Err("lkj_corr_chol requires dimension k >= 1".to_owned());
    }
    if !eta.is_finite() || eta <= 0.0 {
        return Err(format!("lkj_corr_chol requires finite eta > 0, got {eta}"));
    }
    let mut chol = vec![0.0_f64; dim * dim];
    chol[0] = 1.0;
    for row in 1..dim {
        #[allow(clippy::cast_precision_loss)]
        let shape_a = 0.5 * (row as f64);
        #[allow(clippy::cast_precision_loss)]
        let shape_b = 0.5 * ((dim - 1 - row) as f64) + eta;
        let gamma_a = sample_gamma(shape_a, 1.0, rng).map_err(SampleError::into_message)?;
        let gamma_b = sample_gamma(shape_b, 1.0, rng).map_err(SampleError::into_message)?;
        let gamma_sum = gamma_a + gamma_b;
        let sq_radius = if gamma_sum > 0.0 {
            (gamma_a / gamma_sum).clamp(0.0, 1.0 - 1e-15)
        } else {
            0.0
        };
        let radius = sq_radius.sqrt();

        // Sample a unit direction uniformly on S^{row - 1}.
        let mut dir = vec![0.0_f64; row];
        let mut norm_sq = 0.0_f64;
        for entry in &mut dir {
            let draw = rng.normal_f64();
            *entry = draw;
            norm_sq += draw * draw;
        }
        let norm = norm_sq.sqrt();
        if norm > 0.0 {
            for (col, &entry) in dir.iter().enumerate() {
                chol[row * dim + col] = radius * (entry / norm);
            }
        } else {
            chol[row * dim] = radius;
        }
        chol[row * dim + row] = (1.0 - sq_radius).max(1e-15).sqrt();
    }
    Ok(chol)
}

/// Largest rounding error of an entry of a matrix argument, relative to the scale of its row
/// and column.
const MATRIX_TOL: f64 = 1e-8;

/// Cholesky factor of a covariance matrix.
///
/// The factorization reads the lower triangle only, so a matrix that is not symmetric has to
/// be refused first.
fn covariance_factor(cov: &[f64]) -> Result<Vec<f64>, String> {
    let k = square_dim("covariance matrix", cov)?;
    for i in 0..k {
        for j in 0..i {
            let (lower, upper) = (cov[i * k + j], cov[j * k + i]);
            // Take square roots before multiplying so large diagonals (e.g. `1e200`) never
            // overflow `scale` to `+inf` and admit asymmetric matrices.
            let scale = cov[i * k + i].abs().sqrt() * cov[j * k + j].abs().sqrt();
            if (lower - upper).abs() > MATRIX_TOL * scale {
                return Err(format!(
                    "needs a symmetric covariance matrix, but entry [{i}, {j}] is {lower} and \
                     [{j}, {i}] is {upper}"
                ));
            }
        }
    }
    cholesky_lower(k, cov).ok_or_else(|| "needs a positive definite covariance matrix".to_owned())
}

/// Checks that `chol` is lower triangular with a positive diagonal.
fn check_cholesky_factor(chol: &[f64]) -> Result<(), String> {
    let k = square_dim("Cholesky factor", chol)?;
    for (i, row) in chol.chunks(k.max(1)).enumerate() {
        if row[i] <= 0.0 {
            return Err(format!(
                "needs a Cholesky factor with diagonal > 0, but entry [{i}, {i}] is {}",
                row[i]
            ));
        }
        // Scale by `max_abs` before squaring so entries near `1e200` (or `f64::MAX`) never
        // overflow the row norm to `+inf` and admit non-triangular matrices.
        let max_abs = row[..=i].iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let scaled_norm = row[..=i]
            .iter()
            .map(|v| {
                let r = v / max_abs;
                r * r
            })
            .sum::<f64>()
            .sqrt();
        if let Some(j) = (i + 1..k).find(|&j| row[j].abs() / max_abs > MATRIX_TOL * scaled_norm) {
            return Err(format!(
                "needs a lower triangular Cholesky factor, but entry [{i}, {j}] is {}",
                row[j]
            ));
        }
    }
    Ok(())
}

/// Dimension of a non-empty square matrix of finite entries in row-major order.
fn square_dim(what: &str, matrix: &[f64]) -> Result<usize, String> {
    if matrix.is_empty() {
        return Err(format!("needs a non-empty square {what}, got 0 entries"));
    }
    let k = matrix.len().isqrt();
    if k * k != matrix.len() {
        return Err(format!(
            "needs a square {what}, got {} entries",
            matrix.len()
        ));
    }
    if let Some(bad) = matrix.iter().find(|v| !v.is_finite()) {
        return Err(format!("needs a finite {what}, got an entry {bad}"));
    }
    Ok(k)
}

/// `mu + L z`; a length-one `mu` broadcasts over the event dimension of `chol`.
fn sample_mv_normal_chol(
    mu: &[f64],
    chol: &[f64],
    rng: &mut Substream,
) -> Result<Vec<f64>, String> {
    if mu.is_empty() {
        return Err("location vector must be non-empty".to_owned());
    }
    if let Some(bad) = mu.iter().find(|v| !v.is_finite()) {
        return Err(format!("needs a finite location vector, got {bad}"));
    }
    let d = if mu.len() == 1 {
        chol.len().isqrt()
    } else {
        mu.len()
    };
    if d == 0 || chol.len() != d * d {
        return Err(format!(
            "Cholesky factor expected len {}, got {}",
            d * d,
            chol.len()
        ));
    }
    let z: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
    let mut out = if mu.len() == 1 {
        vec![mu[0]; d]
    } else {
        mu.to_vec()
    };
    for i in 0..d {
        let mut acc = 0.0_f64;
        for j in 0..=i {
            acc += chol[i * d + j] * z[j];
        }
        out[i] += acc;
    }
    Ok(out)
}

fn sample_mv_student_t_chol(
    nu: f64,
    mu: &[f64],
    chol: &[f64],
    rng: &mut Substream,
) -> Result<Vec<f64>, SampleError> {
    if mu.is_empty() {
        return Err(SampleError::Invalid(
            "location vector must be non-empty".to_owned(),
        ));
    }
    if let Some(bad) = mu.iter().find(|v| !v.is_finite()) {
        return Err(SampleError::Invalid(format!(
            "needs a finite location vector, got {bad}"
        )));
    }
    let d = if mu.len() == 1 {
        chol.len().isqrt()
    } else {
        mu.len()
    };
    if d == 0 || chol.len() != d * d {
        return Err(SampleError::Invalid(format!(
            "Cholesky factor expected len {}, got {}",
            d * d,
            chol.len()
        )));
    }
    let chi2_over_nu = sample_gamma(0.5 * nu, 0.5 * nu, rng)?;
    if !chi2_over_nu.is_finite() || chi2_over_nu <= 0.0 {
        return Err(SampleError::Numerical(
            "`mv_student_t` chi-square scale draw underflowed".to_owned(),
        ));
    }
    let scale = 1.0 / chi2_over_nu.sqrt();
    let z: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
    let mut out = if mu.len() == 1 {
        vec![mu[0]; d]
    } else {
        mu.to_vec()
    };
    for i in 0..d {
        let mut acc = 0.0_f64;
        for j in 0..=i {
            acc += chol[i * d + j] * z[j];
        }
        out[i] += scale * acc;
    }
    Ok(out)
}

/// Exact zero-truncated Poisson sampler on `{1, 2, ...}` for `lambda > 0`.
///
/// Uses rejection sampling from `Poisson(lambda)` for `lambda >= 1.0` (acceptance rate >= 63.2%)
/// and exact inverse-CDF iteration for `lambda < 1.0` (O(1) even as `lambda -> 0+`).
fn sample_zero_truncated_poisson(lambda: f64, rng: &mut Substream) -> Result<f64, SampleError> {
    if !(lambda.is_finite() && lambda > 0.0) {
        return Err(SampleError::Invalid(format!(
            "`hurdle_poisson` needs rate > 0, got {lambda}"
        )));
    }
    if lambda >= 1.0 {
        for _ in 0..10_000 {
            let k = sample_poisson(lambda, rng).map_err(SampleError::Numerical)?;
            if k >= 1.0 {
                return Ok(k);
            }
        }
        return Err(SampleError::Numerical(format!(
            "`hurdle_poisson` zero-truncated rejection exceeded 10000 draws for lambda={lambda}"
        )));
    }
    // Exact inverse-CDF on k >= 1: p(1 | k >= 1) = lambda / expm1(lambda) > 0.582 for lambda < 1.
    let u = rng.uniform_f64_half_open();
    let expm1_lam = lambda.exp_m1();
    let mut p = if expm1_lam == 0.0 {
        1.0
    } else {
        lambda / expm1_lam
    };
    let mut cdf = p;
    let mut k = 1.0_f64;
    for _ in 0..1_000 {
        if u <= cdf {
            return Ok(k);
        }
        k += 1.0;
        p *= lambda / k;
        cdf += p;
    }
    Err(SampleError::Numerical(format!(
        "`hurdle_poisson` zero-truncated inverse-CDF exceeded 1000 terms for lambda={lambda}"
    )))
}

/// Exact zero-truncated Negative-Binomial-2 sampler on `{1, 2, ...}` for `mu > 0, phi > 0`.
///
/// Covers the entire `(mu, phi) in (0, +inf)^2` parameter space in O(1) expected time with
/// zero tail truncation and zero `phi / mu` overflow:
/// 1. Poisson limit when `phi >= 1e16 && mu / phi <= 1e-16` (both `1 / phi` and `mu / phi`
///    below machine epsilon, matching `ZeroTruncatedPoisson(mu)` to `< 1e-15` everywhere).
/// 2. When `p(0) <= 0.9` (`-ln p(0) >= -ln(0.9)`): plain rejection on `NB2(mu, phi)`
///    (acceptance rate >= 10%, expected <= 10 trials, exact for arbitrarily heavy tails).
/// 3. When `p(0) > 0.9` and `q = mu / (mu + phi) <= 0.9`: exact inverse-CDF on `k >= 1`
///    (exponentially decaying geometric tail `q^k <= 0.9^k`).
/// 4. When `p(0) > 0.9` and `q > 0.9` (which guarantees `phi < 0.05 < 1` and
///    `beta = phi / mu < 1/9 < 1`): exact 3-region Gamma-mixture rejection for
///    `lambda | (Y >= 1) ~ lambda^(phi-1) (1 - exp(-lambda)) exp(-beta * lambda)`
///    (uniform acceptance rate >= 23%), followed by exact `ZeroTruncatedPoisson(lambda)`.
#[allow(clippy::too_many_lines, clippy::many_single_char_names)]
fn sample_zero_truncated_neg_binomial_2(
    mu: f64,
    phi: f64,
    rng: &mut Substream,
) -> Result<f64, SampleError> {
    if !(mu.is_finite() && mu > 0.0 && phi.is_finite() && phi > 0.0) {
        return Err(SampleError::Invalid(format!(
            "`hurdle_neg_binomial` needs mu > 0 and phi > 0, got ({mu}, {phi})"
        )));
    }
    // Exact Poisson limit: requires BOTH `1/phi <= 1e-16` AND `mu/phi <= 1e-16` so that
    // `p(k+1)/p(k) = (mu/(k+1)) * ((1 + k/phi) / (1 + mu/phi))` matches ZeroTruncatedPoisson(mu)
    // to full f64 precision (< 1e-15) for every k >= 1 and avoids `phi / mu` overflow.
    if phi >= 1e16 && mu / phi <= 1e-16 {
        return sample_zero_truncated_poisson(mu, rng);
    }
    // Overflow- and cancellation-free `-ln p(0) = phi * ln(1 + mu / phi)`.
    let neg_log_p0 = if mu <= phi {
        let r = mu / phi;
        if r < 1e-16 { mu } else { phi * r.ln_1p() }
    } else {
        phi * (mu.ln() - phi.ln() + (phi / mu).ln_1p())
    };
    // -ln(0.9) = 0.10536051565782628: whenever p(0) <= 0.9, plain NB2 rejection accepts >= 10%.
    let neg_ln_09 = -(0.9_f64.ln());
    if neg_log_p0 >= neg_ln_09 {
        for _ in 0..100_000 {
            let k = sample_neg_binomial_2(mu, phi, rng).map_err(SampleError::Numerical)?;
            if k >= 1.0 {
                return Ok(k);
            }
        }
        return Err(SampleError::Numerical(format!(
            "`hurdle_neg_binomial` zero-truncated rejection exceeded 100000 draws for mu={mu}, phi={phi}"
        )));
    }
    // Overflow- and underflow-free `q = mu / (mu + phi)` and `phi * q = mu * phi / (mu + phi)`.
    let (q, phi_q) = if mu <= phi {
        let r = mu / phi;
        let inv = 1.0 / (1.0 + r);
        (r * inv, mu * inv)
    } else {
        let inv = 1.0 / (1.0 + phi / mu);
        (inv, phi * inv)
    };
    if q <= 0.9 {
        // Light geometric tail (q <= 0.9): exact inverse-CDF on k >= 1.
        //   p(1 | k >= 1) = (phi * q * p(0)) / (1 - p(0)) = (phi * q) / expm1(neg_log_p0).
        // Only fall back to the exact phi -> 0+ limit `q / (-ln(1 - q))` when `expm1(neg_log_p0)`
        // underflows to 0 (neg_log_p0 < 1e-308, error << 1e-15).
        let denom_expm1 = neg_log_p0.exp_m1();
        let mut p = if denom_expm1 > 0.0 && denom_expm1.is_finite() {
            phi_q / denom_expm1
        } else {
            let denom = -(-q).ln_1p();
            if denom > 0.0 && denom.is_finite() {
                q / denom
            } else {
                1.0
            }
        };
        let u = rng.uniform_f64_half_open();
        let mut cdf = p;
        let mut k = 1.0_f64;
        for _ in 0..100_000 {
            if u <= cdf {
                return Ok(k);
            }
            p *= (k * q + phi_q) / (k + 1.0);
            k += 1.0;
            cdf += p;
            if p == 0.0 && u > cdf {
                break;
            }
        }
        return Err(SampleError::Numerical(format!(
            "`hurdle_neg_binomial` zero-truncated inverse-CDF did not converge for mu={mu}, phi={phi}"
        )));
    }
    // Heavy tail with p(0) > 0.9 and q > 0.9 => beta = phi/mu < 1/9 < 1 and phi < 0.05 < 1.
    // Sample exact conditional Gamma rate lambda | (Y >= 1) using exact 3-piece majorizing
    // envelope h(lam) >= g(lam) = lam^(phi-1) * (1 - exp(-lam)) * exp(-beta * lam):
    //   R1: lam in (0, 1],       h1(lam) = lam^phi
    //   R2: lam in (1, 1/beta],  h2(lam) = lam^(phi-1)
    //   R3: lam in (1/beta, inf), h3(lam) = beta^(1-phi) * exp(-beta * lam)
    let beta = phi / mu;
    let log_inv_beta = -beta.ln();
    let x = phi * log_inv_beta;
    let a1 = 1.0 / (phi + 1.0);
    // `expm1(x) / x = 1 + x/2 + ...`; only use the x -> 0 limit when x < 1e-16 (error < 0.5 ULP).
    let a2 = if x < 1e-16 {
        log_inv_beta
    } else {
        x.exp_m1() / phi
    };
    let a3 = x.exp() * (-1.0_f64).exp();
    let total = a1 + a2 + a3;
    for _ in 0..100_000 {
        let w = rng.uniform_f64_half_open() * total;
        let (lam, accept_prob) = if w < a1 {
            let u = rng.uniform_f64();
            let lam = u.powf(1.0 / (phi + 1.0));
            let ratio = (-(-lam).exp_m1() / lam) * (-beta * lam).exp();
            (lam, ratio)
        } else if w < a1 + a2 {
            let u = rng.uniform_f64();
            let lam = if x < 1e-16 {
                (u * log_inv_beta).exp()
            } else {
                ((u * x.exp_m1()).ln_1p() / phi).exp()
            };
            let ratio = (-(-lam).exp_m1()) * (-beta * lam).exp();
            (lam, ratio)
        } else {
            let e = -rng.uniform_f64().ln();
            let lam = (1.0 + e) / beta;
            let ratio = (-(-lam).exp_m1()) * (1.0 + e).powf(phi - 1.0);
            (lam, ratio)
        };
        if rng.uniform_f64_half_open() <= accept_prob {
            return sample_zero_truncated_poisson(lam, rng);
        }
    }
    Err(SampleError::Numerical(format!(
        "`hurdle_neg_binomial` zero-truncated Gamma-mixture rejection exceeded 100000 draws for mu={mu}, phi={phi}"
    )))
}

/// Marsaglia-Tsang sampler for `Gamma(shape, rate)` with bounded rejection iterations.
#[allow(clippy::many_single_char_names)]
fn sample_gamma(shape: f64, rate: f64, rng: &mut Substream) -> Result<f64, SampleError> {
    const MAX_GAMMA_ITERS: usize = 100_000;
    if !shape.is_finite() || shape <= 0.0 || !rate.is_finite() || rate <= 0.0 {
        return Err(SampleError::Invalid(format!(
            "`gamma` requires finite shape > 0 and rate > 0, got ({shape}, {rate})"
        )));
    }
    if shape < 1.0 {
        let g = sample_gamma(shape + 1.0, 1.0, rng)?;
        let u = rng.uniform_f64_half_open().max(1e-300);
        return Ok(g * u.powf(1.0 / shape) / rate);
    }
    let d = shape - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    for _ in 0..MAX_GAMMA_ITERS {
        let x = rng.normal_f64();
        let v = (1.0 + c * x).powi(3);
        if v <= 0.0 {
            continue;
        }
        let u = rng.uniform_f64_half_open();
        let x2 = x * x;
        if u < 1.0 - 0.0331 * x2 * x2 {
            return Ok(d * v / rate);
        }
        if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
            return Ok(d * v / rate);
        }
    }
    Err(SampleError::Numerical(format!(
        "`gamma` rejection sampler exceeded {MAX_GAMMA_ITERS} iterations for shape={shape}"
    )))
}

/// Largest count whose neighbours are all exact in `f64`.
const MAX_COUNT: f64 = 9_007_199_254_740_992.0;

/// Exact sampler for `Poisson(rate)`: multiplication of uniforms below rate 10, otherwise
/// the transformed rejection algorithm PTRS (Hörmann 1993, "The transformed rejection
/// method for generating Poisson random variables"), with bounded iterations.
fn sample_poisson(rate: f64, rng: &mut Substream) -> Result<f64, String> {
    const MAX_POISSON_ITERS: usize = 100_000;
    if !(0.0..=MAX_COUNT).contains(&rate) {
        return Err(format!(
            "a Poisson draw needs a rate in [0, 2^53], got {rate}"
        ));
    }
    if rate < 10.0 {
        let limit = (-rate).exp();
        let mut count = 0.0;
        let mut product = rng.uniform_f64_half_open();
        for _ in 0..MAX_POISSON_ITERS {
            if product <= limit {
                return Ok(count);
            }
            count += 1.0;
            product *= rng.uniform_f64_half_open();
        }
        return Err(format!(
            "`poisson` small-rate sampler exceeded {MAX_POISSON_ITERS} iterations for rate={rate}"
        ));
    }
    let b = 0.931 + 2.53 * rate.sqrt();
    let a = -0.059 + 0.024_83 * b;
    let inv_alpha = 1.1239 + 1.1328 / (b - 3.4);
    let v_r = 0.9277 - 3.6224 / (b - 2.0);
    for _ in 0..MAX_POISSON_ITERS {
        let u = rng.uniform_f64_half_open() - 0.5;
        let v = rng.uniform_f64_half_open();
        let us = 0.5 - u.abs();
        let count = ((2.0 * a / us + b) * u + rate + 0.43).floor();
        if us >= 0.07 && v <= v_r {
            return Ok(count);
        }
        if count < 0.0 || (us < 0.013 && v > us) {
            continue;
        }
        if (v * inv_alpha / (a / (us * us) + b)).ln() <= poisson_ln_pmf(count, rate) {
            return Ok(count);
        }
    }
    Err(format!(
        "`poisson` PTRS rejection sampler exceeded {MAX_POISSON_ITERS} iterations for rate={rate}"
    ))
}

/// Zero-cancellation Poisson deviance `k * ln(k / rate) + rate - k` (Loader 2000 `bd0`).
///
/// When `|k - rate| < 0.1 * (k + rate)`, direct evaluation cancels leading digits as
/// `k -> rate` (especially at `rate >= 1e6`). Expanding in `v = (k - rate) / (k + rate)`
/// gives `D_0(k, rate) = (k - rate) * v + 2 * k * sum_{j >= 1} v^{2j + 1} / (2j + 1)`,
/// converging in a handful of terms with full 53-bit precision up to `2^53`.
fn poisson_deviance(count: f64, rate: f64) -> f64 {
    let diff = count - rate;
    let sum = count + rate;
    if diff.abs() < 0.1 * sum {
        let v = diff / sum;
        let v2 = v * v;
        let mut s = diff * v;
        let mut ej = 2.0 * count * v;
        let mut denom = 1.0;
        for _ in 0..64 {
            ej *= v2;
            denom += 2.0;
            let next = s + ej / denom;
            if next.to_bits() == s.to_bits() {
                return s;
            }
            s = next;
        }
        return s;
    }
    count * (count / rate).ln() + rate - count
}

/// `ln Poisson(count | rate)`.
///
/// For large counts `count ln(rate) - rate - ln(count!)` loses digits to cancellation, so it
/// uses Loader's (2000) saddlepoint decomposition
/// `-D_0(count, rate) - ln(2 pi count) / 2 - 1/(12 count) + 1/(360 count^3) - 1/(1260 count^5)`.
fn poisson_ln_pmf(count: f64, rate: f64) -> f64 {
    if rate == 0.0 {
        return if count == 0.0 { 0.0 } else { f64::NEG_INFINITY };
    }
    if count < 1e4 {
        return count * rate.ln() - rate - lgamma(count + 1.0);
    }
    let inv = 1.0 / count;
    let inv2 = inv * inv;
    let stirling_err = inv * (1.0 / 12.0 - inv2 * (1.0 / 360.0 - inv2 / 1260.0));
    -poisson_deviance(count, rate) - HALF_LN_2PI - 0.5 * count.ln() - stirling_err
}

/// Overflow-free unit-mean Gamma sampler returning `Gamma(shape, 1.0) / shape` for all
/// finite `shape > 0` up to `f64::MAX` (never forms `rate = shape / mu` or `9 * shape`).
#[allow(clippy::many_single_char_names)]
fn sample_gamma_unit_mean(shape: f64, rng: &mut Substream) -> Result<f64, SampleError> {
    const MAX_GAMMA_ITERS: usize = 100_000;
    if !(shape.is_finite() && shape > 0.0) {
        return Err(SampleError::Invalid(format!(
            "`gamma` requires finite shape > 0, got {shape}"
        )));
    }
    if shape <= 1e100 {
        return Ok(sample_gamma(shape, 1.0, rng)? / shape);
    }
    // For huge `shape > 1e100`, Marsaglia-Tsang in scale-normalized coordinates avoids
    // overflowing `9 * shape` while remaining exact to binary64 precision.
    let d_over_shape = 1.0 - 1.0 / (3.0 * shape);
    let c = 1.0 / (3.0 * shape.sqrt() * d_over_shape.sqrt());
    for _ in 0..MAX_GAMMA_ITERS {
        let x = rng.normal_f64();
        let cx = c * x;
        let base = 1.0 + cx;
        if base <= 0.0 {
            continue;
        }
        let v = base.powi(3);
        let u = rng.uniform_f64_half_open();
        let x2 = x * x;
        if u < 1.0 - 0.0331 * x2 * x2 {
            return Ok(d_over_shape * v);
        }
        let w = cx * (3.0 + cx * (3.0 + cx));
        let log1p_minus_w = if w.abs() < 1e-4 {
            -w * w * (0.5 - w * (1.0 / 3.0 - w * (0.25 - w * 0.2)))
        } else {
            w.ln_1p() - w
        };
        if u.ln() < 0.5 * x2 + (shape * d_over_shape) * log1p_minus_w {
            return Ok(d_over_shape * v);
        }
    }
    Err(SampleError::Numerical(format!(
        "`gamma` rejection sampler exceeded {MAX_GAMMA_ITERS} iterations for shape={shape}"
    )))
}

/// Gamma-Poisson mixture sampler for `NegBinomial2(mu, phi)`.
///
/// Uses the scale form `lambda = mu * (Gamma(phi, 1) / phi)` (and the exact `Poisson(mu)`
/// limit when `phi >= 1e16 && mu / phi <= 1e-16`) so huge `phi` (e.g. `mu = 0.5, phi = 1e308`)
/// never overflows `phi / mu`.
fn sample_neg_binomial_2(mu: f64, phi: f64, rng: &mut Substream) -> Result<f64, String> {
    if !(mu.is_finite() && mu >= 0.0 && phi.is_finite() && phi > 0.0) {
        return Err(format!(
            "`neg_binomial_2` requires finite mu >= 0 and phi > 0, got ({mu}, {phi})"
        ));
    }
    if mu == 0.0 {
        return Ok(0.0);
    }
    if phi >= 1e16 && mu / phi <= 1e-16 {
        return sample_poisson(mu, rng);
    }
    let unit_g = sample_gamma_unit_mean(phi, rng).map_err(SampleError::into_message)?;
    sample_poisson(mu * unit_g, rng)
}

/// Exact conditional-binomial decomposition for `Multinomial(probs, n)` using suffix sums
/// to avoid catastrophic cancellation in remaining probability mass.
fn sample_multinomial(probs: &[f64], n: f64, rng: &mut Substream) -> Vec<f64> {
    let k = probs.len();
    let mut counts = vec![0.0_f64; k];
    if k == 0 || n == 0.0 {
        return counts;
    }
    let mut suffix_probs = vec![0.0_f64; k];
    let mut acc = 0.0_f64;
    for i in (0..k).rev() {
        acc += probs[i].max(0.0);
        suffix_probs[i] = acc;
    }
    let mut remaining = n;
    for i in 0..k - 1 {
        if remaining <= 0.0 {
            break;
        }
        let pi = probs[i];
        let rem_prob = suffix_probs[i];
        if rem_prob <= 0.0 || pi <= 0.0 {
            continue;
        }
        let tail_prob = suffix_probs[i + 1];
        if pi > tail_prob {
            // When the current category dominates the remaining suffix, draw the complementary
            // tail count so `pi / (pi + tail_prob)` rounding up to `1.0` cannot erase ultra-rare
            // tail categories at large `n` (e.g. `n = 2^53`).
            let p_tail = (tail_prob / rem_prob).clamp(0.0, 1.0);
            let rem_next = sample_binomial(remaining, p_tail, rng);
            counts[i] = remaining - rem_next;
            remaining = rem_next;
        } else {
            let p_cond = (pi / rem_prob).clamp(0.0, 1.0);
            let c = sample_binomial(remaining, p_cond, rng);
            counts[i] = c;
            remaining -= c;
        }
    }
    counts[k - 1] = remaining.max(0.0);
    counts
}

/// `mu + L^{-T} z` where `P = L L^T` is the precision matrix; a length-one `mu` broadcasts
/// over the event dimension of `chol`.
fn sample_mv_normal_prec_chol(
    mu: &[f64],
    chol: &[f64],
    rng: &mut Substream,
) -> Result<Vec<f64>, String> {
    if mu.is_empty() {
        return Err("location vector must be non-empty".to_owned());
    }
    if let Some(bad) = mu.iter().find(|v| !v.is_finite()) {
        return Err(format!("needs a finite location vector, got {bad}"));
    }
    let d = if mu.len() == 1 {
        chol.len().isqrt()
    } else {
        mu.len()
    };
    if d == 0 || chol.len() != d * d {
        return Err(format!(
            "precision Cholesky factor expected len {}, got {}",
            d * d,
            chol.len()
        ));
    }
    let z: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
    // Back-substitute `L^T w = z`.
    let mut w = vec![0.0_f64; d];
    for i in (0..d).rev() {
        let mut rhs = z[i];
        for j in (i + 1)..d {
            rhs -= chol[j * d + i] * w[j];
        }
        let diag = chol[i * d + i];
        if !diag.is_finite() || diag <= 0.0 {
            return Err("precision matrix is not positive definite".to_owned());
        }
        w[i] = rhs / diag;
    }
    let mut out = if mu.len() == 1 {
        vec![mu[0]; d]
    } else {
        mu.to_vec()
    };
    for (o, wi) in out.iter_mut().zip(w) {
        *o += wi;
    }
    Ok(out)
}

/// Cancellation-free Michael-Schucany-Haas (1976) exact sampler for `InvGaussian(mu, lambda)`.
fn sample_inv_gaussian(mu: f64, lambda: f64, rng: &mut Substream) -> f64 {
    let v = rng.normal_f64();
    let y = v * v;
    let t = (mu * y) / (2.0 * lambda);
    // Rationalized root `mu * (1 + t - sqrt(t(2 + t))) = mu / (1 + t + sqrt(t(2 + t)))`
    // avoids subtractive cancellation at large `t`.
    let x1 = mu / (1.0 + t + (t * (2.0 + t)).sqrt());
    if rng.uniform_f64_half_open() <= mu / (mu + x1) {
        x1
    } else {
        (mu * mu) / x1
    }
}

/// Wraps `mu + delta` onto `[-pi, pi]` without overflowing or losing angular precision
/// for huge finite `mu` (e.g. `±f64::MAX`), relying on `sin`/`cos` Payne-Hanek range reduction.
fn wrap_angle_pi(mu: f64, delta: f64) -> Result<f64, SampleError> {
    if !mu.is_finite() || !delta.is_finite() {
        return Err(SampleError::Invalid(format!(
            "`von_mises` requires finite angle terms, got mu={mu}, delta={delta}"
        )));
    }
    let mu_red = if (-PI..=PI).contains(&mu) {
        mu
    } else {
        mu.sin().atan2(mu.cos())
    };
    let delta_red = if (-PI..=PI).contains(&delta) {
        delta
    } else {
        delta.sin().atan2(delta.cos())
    };
    let sum = mu_red + delta_red;
    let wrapped = if sum > PI {
        sum - 2.0 * PI
    } else if sum < -PI {
        sum + 2.0 * PI
    } else {
        sum
    };
    Ok(wrapped.clamp(-PI, PI))
}

/// Exact Best & Fisher (1979) wrapped-Cauchy rejection sampler for `VonMises(mu, kappa)`
/// returning values wrapped onto `[-pi, pi]`, with cancellation-free small-`kappa`,
/// overflow-safe large-`kappa` (`kappa > 1e8`), and bounded rejection loops.
fn sample_von_mises(mu: f64, kappa: f64, rng: &mut Substream) -> Result<f64, SampleError> {
    const MAX_VON_MISES_ITERS: usize = 100_000;
    if !mu.is_finite() {
        return Err(SampleError::Invalid(format!(
            "`von_mises` requires finite location mu, got {mu}"
        )));
    }
    if kappa == 0.0 {
        return wrap_angle_pi(mu, (2.0 * rng.uniform_f64_half_open() - 1.0) * PI);
    }
    if kappa < 1e-4 {
        // Exact uniform rejection (`acceptance rate > 99.98%`) avoids `r -> inf` as `kappa -> 0`.
        for _ in 0..MAX_VON_MISES_ITERS {
            let delta = (2.0 * rng.uniform_f64_half_open() - 1.0) * PI;
            if rng.uniform_f64().ln() <= kappa * (delta.cos() - 1.0) {
                return wrap_angle_pi(mu, delta);
            }
        }
        return Err(SampleError::Numerical(
            "`von_mises` small-kappa rejection sampler exceeded maximum iterations".to_owned(),
        ));
    }
    if kappa > 1e8 {
        // Overflow-safe high-concentration asymptotic normal branch (`TV distance < 1/(4*kappa) < 2.5e-9`):
        // avoids `2.0 * kappa` overflow for huge finite `kappa` up to `f64::MAX`, wrapping `mu + delta`
        // onto `[-pi, pi]`.
        let delta = rng.normal_f64() / kappa.sqrt();
        return wrap_angle_pi(mu, delta);
    }
    let hyp = (2.0 * kappa).hypot(1.0);
    let tau = 1.0 + hyp;
    let sqrt_2tau = (2.0 * tau).sqrt();
    // Exact rationalized identities: `tau^2 - 2*tau = 4*kappa^2` => `rho = 2*kappa / (tau + sqrt(2*tau))`,
    // and `1 - rho = (1 + 1/(hyp + 2*kappa) + sqrt(2*tau)) / (tau + sqrt(2*tau))`.
    let denom = tau + sqrt_2tau;
    let rho = (2.0 * kappa) / denom;
    let one_minus_rho = (1.0 + 1.0 / (hyp + 2.0 * kappa) + sqrt_2tau) / denom;
    let r_minus_1 = (one_minus_rho * one_minus_rho) / (2.0 * rho);
    let r = 1.0 + r_minus_1;
    let r_sq_minus_1 = r_minus_1 * (r + 1.0);
    if !r.is_finite() || !r_sq_minus_1.is_finite() {
        return Err(SampleError::Numerical(format!(
            "`von_mises` envelope parameters overflowed for kappa={kappa}"
        )));
    }
    for _ in 0..MAX_VON_MISES_ITERS {
        let u1 = rng.uniform_f64();
        let z = (PI * u1).cos();
        let r_plus_z = r + z;
        let c = kappa * (r_sq_minus_1 / r_plus_z);
        let u2 = rng.uniform_f64();
        if c * (2.0 - c) - u2 > 0.0 || (c / u2).ln() + 1.0 - c >= 0.0 {
            let one_minus_f = (r_minus_1 * (1.0 - z)) / r_plus_z;
            let theta = 2.0 * (0.5 * one_minus_f).clamp(0.0, 1.0).sqrt().asin();
            let delta = if rng.uniform_f64_half_open() < 0.5 {
                -theta
            } else {
                theta
            };
            return wrap_angle_pi(mu, delta);
        }
    }
    Err(SampleError::Numerical(
        "`von_mises` rejection sampler exceeded maximum iterations".to_owned(),
    ))
}

/// Exact sampler for `Z ~ Normal(0, 1) | Z >= a` (`a >= 0`) via Robert (1995) optimal
/// exponential proposal for `a > 0.5` and direct half-normal rejection for `a <= 0.5`,
/// with explicit iteration bounds on both rejection loops.
fn sample_trunc_half_normal(a: f64, rng: &mut Substream) -> Result<f64, SampleError> {
    const MAX_TRUNC_HALF_NORMAL_ITERS: usize = 100_000;
    if !a.is_finite() || a < 0.0 {
        return Err(SampleError::Invalid(format!(
            "`sample_trunc_half_normal` requires finite a >= 0, got {a}"
        )));
    }
    if a <= 0.5 {
        for _ in 0..MAX_TRUNC_HALF_NORMAL_ITERS {
            let z = rng.normal_f64().abs();
            if z >= a {
                return Ok(z);
            }
        }
        return Err(SampleError::Invalid(format!(
            "`sample_trunc_half_normal` exceeded {MAX_TRUNC_HALF_NORMAL_ITERS} iterations for a={a}"
        )));
    }
    let lambda = f64::midpoint(a, a.hypot(2.0));
    if !lambda.is_finite() || lambda <= 0.0 {
        return Err(SampleError::Invalid(format!(
            "`sample_trunc_half_normal` overflowed proposal rate for a={a}"
        )));
    }
    for _ in 0..MAX_TRUNC_HALF_NORMAL_ITERS {
        let z = a - rng.uniform_f64().ln() / lambda;
        let diff = z - lambda;
        if z.is_finite() && diff.is_finite() && rng.uniform_f64().ln() <= -0.5 * diff * diff {
            return Ok(z);
        }
    }
    Err(SampleError::Invalid(format!(
        "`sample_trunc_half_normal` exceeded {MAX_TRUNC_HALF_NORMAL_ITERS} iterations for a={a}"
    )))
}

/// Evaluates `ln f_0(t_star | w)` (Navarro & Fuss 2009 zero-drift unit-boundary density at
/// the lower boundary starting at `w in (0, 1)`), matching `numenomics_ref::math::wiener_logp`.
fn wiener_f0_log(t_star: f64, w: f64) -> Option<f64> {
    if t_star < 0.2 {
        let pref = -HALF_LN_2PI - 1.5 * t_star.ln();
        let base = w * w / (2.0 * t_star);
        let total = if w <= 0.5 {
            let mut acc = w;
            for k in 1..=300 {
                let offset = 2.0 * f64::from(k);
                let shifted_neg = offset - w;
                let log_ratio = (w * w - shifted_neg * shifted_neg) / (2.0 * t_star);
                if log_ratio < -50.0 {
                    break;
                }
                let eps = 2.0 * offset * w / t_star;
                let pair = (offset + w) * (-eps).exp_m1() + 2.0 * w;
                acc += log_ratio.exp() * pair;
            }
            acc
        } else {
            let one_minus_w = 1.0 - w;
            let delta0 = 2.0 * one_minus_w / t_star;
            let mut acc = w * (-(-delta0).exp_m1()) - 2.0 * one_minus_w * (-delta0).exp();
            for k in 1..=300 {
                let kf = f64::from(k);
                let upper = w + 2.0 * kf;
                let log_ratio = (w * w - upper * upper) / (2.0 * t_star);
                if log_ratio < -50.0 {
                    break;
                }
                let dk = 2.0 * one_minus_w * (2.0 * kf + 1.0) / t_star;
                let pair = upper * (-(-dk).exp_m1()) - 2.0 * one_minus_w * (-dk).exp();
                acc += log_ratio.exp() * pair;
            }
            acc
        };
        if !total.is_finite() || total <= 0.0 {
            return None;
        }
        let val = pref - base + total.ln();
        val.is_finite().then_some(val)
    } else {
        let base = 0.5 * PI * PI * t_star;
        let one_minus_w = 1.0 - w;
        let mut peak_log = 0.0_f64;
        let mut total = 0.0_f64;
        for k in 1..=500 {
            let kf = f64::from(k);
            let exponent = -0.5 * (kf * kf - 1.0) * PI * PI * t_star;
            let log_env = kf.ln() + exponent;
            if log_env > peak_log {
                peak_log = log_env;
            } else if log_env - peak_log < -45.0 {
                break;
            }
            let sin_term = if w <= 0.5 {
                (kf * PI * w).sin()
            } else {
                let sign = if k % 2 == 1 { 1.0 } else { -1.0 };
                sign * (kf * PI * one_minus_w).sin()
            };
            total += kf * sin_term * exponent.exp();
        }
        if !total.is_finite() || total <= 0.0 {
            return None;
        }
        let val = PI.ln() - base + total.ln();
        val.is_finite().then_some(val)
    }
}

/// Exact two-regime acceptance-rejection sampler for the conditional upper-boundary Wiener
/// first-passage time `wiener(alpha, tau, beta, delta)` on `(tau, +inf)`.
///
/// Exploits the drift-sign invariance of conditioned first-passage times
/// (`f_+(t | delta) / P(upper | delta)` depends on `delta` only through `delta^2`), bounding
/// `f_0(t | w) * exp(-0.5 * mu^2 * t)` on `(0, t_c]` by the exact one-boundary Lévy / Inverse
/// Gaussian envelope and on `(t_c, +inf)` by the exact spectral exponential bound
/// `M(t_c) * pi * sin(pi * w) * exp(-0.5 * (pi^2 + mu^2) * t)` where
/// `M(0.25) = 1 + sum_{k >= 2} k^2 exp(-0.5 (k^2 - 1) pi^2 * 0.25) < 1.10`.
#[allow(clippy::too_many_lines)]
fn sample_wiener(
    alpha: f64,
    tau: f64,
    beta: f64,
    delta: f64,
    rng: &mut Substream,
) -> Result<f64, SampleError> {
    const T_C: f64 = 0.25;
    const M_TC: f64 = 1.10;
    const MAX_WIENER_ITERS: usize = 100_000;
    const MAX_IG_TRUNC_ITERS: usize = 1_024;
    const MAX_DENSITY_FAILS: usize = 1_024;

    let w = 1.0 - beta;
    if !(beta > 0.0 && beta < 1.0 && w > 0.0 && w < 1.0) {
        return Err(SampleError::Invalid(format!(
            "`wiener` relative starting point beta={beta} is not representably inside open (0, 1) (1 - beta = {w})"
        )));
    }
    let alpha_sq = alpha * alpha;
    let mu = (delta * alpha).abs();
    if !alpha_sq.is_finite() || alpha_sq <= 0.0 || !mu.is_finite() {
        return Err(SampleError::Invalid(format!(
            "`wiener` parameters (alpha={alpha}, delta={delta}) overflowed or underflowed"
        )));
    }
    let sqrt_tc = T_C.sqrt();
    let lambda1 = f64::midpoint(PI * PI, mu * mu);
    let sin_pi_w = (PI * w.min(beta)).sin();
    if !lambda1.is_finite() || !sin_pi_w.is_finite() || sin_pi_w <= 0.0 {
        return Err(SampleError::Invalid(format!(
            "`wiener` parameters (alpha={alpha}, beta={beta}, delta={delta}) yield degenerate upper-boundary mass"
        )));
    }
    let log_tail_pref = (M_TC * PI * sin_pi_w).ln();
    let log_mass_large = log_tail_pref - lambda1.ln() - lambda1 * T_C;

    let use_ig_small = mu > 4.0;
    let log_mass_small = if use_ig_small {
        let log_a = -mu * w + std_normal_lcdf((mu * T_C - w) / sqrt_tc);
        let log_b = mu * w + std_normal_lcdf(-(mu * T_C + w) / sqrt_tc);
        log_sum_exp(&[log_a, log_b])
    } else {
        let z = w / (2.0 * T_C).sqrt();
        -z * z + erfcx_fn(z).ln()
    };
    if !log_mass_small.is_finite() && !log_mass_large.is_finite() {
        return Err(SampleError::Invalid(format!(
            "`wiener` envelope mass underflowed for (alpha={alpha}, beta={beta}, delta={delta})"
        )));
    }
    let p1 = sigmoid(log_mass_small - log_mass_large);

    let mut density_fails = 0usize;
    for _ in 0..MAX_WIENER_ITERS {
        let (t, log_accept) = if rng.uniform_f64_half_open() < p1 {
            let t = if use_ig_small {
                let mut found = None;
                for _ in 0..MAX_IG_TRUNC_ITERS {
                    let draw = sample_inv_gaussian(w / mu, w * w, rng);
                    if draw.is_finite() && draw > 0.0 && draw <= T_C {
                        found = Some(draw);
                        break;
                    }
                }
                let Some(draw) = found else {
                    return Err(SampleError::Invalid(format!(
                        "`wiener` truncated inverse-Gaussian proposal exceeded {MAX_IG_TRUNC_ITERS} iterations"
                    )));
                };
                draw
            } else {
                let z = sample_trunc_half_normal(w / sqrt_tc, rng)?;
                (w * w) / (z * z)
            };
            let Some(log_density) = wiener_f0_log(t, w) else {
                density_fails += 1;
                if density_fails >= MAX_DENSITY_FAILS {
                    return Err(SampleError::Invalid(format!(
                        "`wiener` density evaluation underflowed repeatedly for (alpha={alpha}, beta={beta}, delta={delta})"
                    )));
                }
                continue;
            };
            let log_env = w.ln() - HALF_LN_2PI - 1.5 * t.ln() - (w * w) / (2.0 * t);
            let log_target = if use_ig_small {
                log_density
            } else {
                log_density - 0.5 * mu * mu * t
            };
            (t, log_target - log_env)
        } else {
            let t = T_C - rng.uniform_f64().ln() / lambda1;
            let Some(log_density) = wiener_f0_log(t, w) else {
                density_fails += 1;
                if density_fails >= MAX_DENSITY_FAILS {
                    return Err(SampleError::Invalid(format!(
                        "`wiener` density evaluation underflowed repeatedly for (alpha={alpha}, beta={beta}, delta={delta})"
                    )));
                }
                continue;
            };
            let log_env = log_tail_pref - 0.5 * PI * PI * t;
            (t, log_density - log_env)
        };
        if log_accept.is_finite() && rng.uniform_f64().ln() <= log_accept {
            let y = tau + alpha_sq * t;
            if y.is_finite() && y > tau {
                return Ok(y);
            }
            return Err(SampleError::Numerical(format!(
                "`wiener` drew boundary value {y} (outside open ({tau}, +inf))"
            )));
        }
    }
    Err(SampleError::Invalid(format!(
        "`wiener` rejection sampler exceeded {MAX_WIENER_ITERS} iterations for (alpha={alpha}, beta={beta}, delta={delta})"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_core::rng::PhaseDomain;
    use numenomics_model::DimId;
    use numenomics_ref::tensor::Scalar;

    fn draw(family: DistFamily, args: &[f64]) -> Result<Vec<f64>, String> {
        let args: Vec<Tensor> = args
            .iter()
            .map(|&v| Tensor::scalar(Scalar::Real(v)))
            .collect();
        let mut rng = Substream::new(1, PhaseDomain::Production, 0, 0);
        sample_dist(family, &args, None, &mut rng, SourceSpan::SYNTHETIC)
    }

    /// Pearson statistic of `n` draws against the exact pmf, over cells expecting >= 5 draws.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    fn chi_square_z(rate: f64, n: u32) -> f64 {
        let mut rng = Substream::new(20_241, PhaseDomain::Production, 0, 0);
        let half = (6.0 * rate.sqrt()).ceil() + 6.0;
        let lo = (rate - half).max(0.0).floor();
        let mut cells = vec![0.0_f64; 2 * half as usize + 2];
        for _ in 0..n {
            let k = sample_poisson(rate, &mut rng).expect("valid rate");
            cells[((k - lo).max(0.0) as usize).min(2 * half as usize + 1)] += 1.0;
        }
        let (mut stat, mut dof) = (0.0, -1.0);
        let (mut rest_seen, mut rest_expected) = (0.0, f64::from(n));
        for (i, &seen) in cells.iter().enumerate() {
            let expected = f64::from(n) * poisson_ln_pmf(lo + i as f64, rate).exp();
            if expected >= 5.0 {
                stat += (seen - expected).powi(2) / expected;
                dof += 1.0;
                rest_expected -= expected;
            } else {
                rest_seen += seen;
            }
        }
        stat += (rest_seen - rest_expected).powi(2) / rest_expected.max(1.0);
        (stat - (dof + 1.0)) / (2.0 * (dof + 1.0)).sqrt()
    }

    #[test]
    #[cfg_attr(miri, ignore = "too many draws")]
    fn poisson_draws_follow_the_exact_pmf_on_both_branches() {
        for rate in [0.3, 4.0, 9.99, 10.0, 30.0, 47.5, 1000.0, 20_000.0] {
            let z = chi_square_z(rate, 200_000);
            assert!(z.abs() < 4.0, "rate {rate}: chi-square z = {z}");
        }
    }

    #[test]
    fn poisson_pmf_is_continuous_across_its_two_forms() {
        let rate = 1e4_f64;
        for k in [9_990.0, 9_999.0, 10_000.0, 10_100.0_f64] {
            let direct = k * rate.ln() - rate - lgamma(k + 1.0);
            assert!((poisson_ln_pmf(k, rate) - direct).abs() < 1e-9, "{k}");
        }
        // Here the direct form is off by more than 1.
        let mode = poisson_ln_pmf(1e15, 1e15);
        assert!((mode + HALF_LN_2PI + 0.5 * 1e15_f64.ln()).abs() < 1e-9);
    }

    #[test]
    fn poisson_moments_hold_at_huge_rates() {
        let mut rng = Substream::new(3, PhaseDomain::Production, 0, 0);
        let rate = 1e12_f64;
        let n = 400_u32;
        let z: Vec<f64> = (0..n)
            .map(|_| (sample_poisson(rate, &mut rng).expect("rate") - rate) / rate.sqrt())
            .collect();
        let mean = z.iter().sum::<f64>() / f64::from(n);
        let var = z.iter().map(|x| x * x).sum::<f64>() / f64::from(n);
        assert!(mean.abs() < 0.2 && (var - 1.0).abs() < 0.3, "{mean} {var}");
    }

    #[test]
    #[cfg_attr(miri, ignore = "too many draws")]
    fn poisson_moments_skewness_tails_and_gof_across_rate_grid() {
        // Zero rate always yields exact 0.0 (both +0.0 and -0.0).
        for zero in [0.0_f64, -0.0_f64] {
            let mut rng = Substream::new(187, PhaseDomain::Production, 0, 0);
            for _ in 0..100 {
                assert_eq!(sample_poisson(zero, &mut rng), Ok(0.0));
            }
        }

        // Exact moments (mean = lambda, variance = lambda, skewness = 1 / sqrt(lambda))
        // plus integer-valuedness and non-negativity across small, boundary, and huge rates.
        let n = 100_000_u32;
        for (idx, &rate) in [0.01_f64, 1.0, 5.0, 10.0, 30.0, 100.0, 1e4, 1e6]
            .iter()
            .enumerate()
        {
            let mut rng = Substream::new(18_700 + idx as u64, PhaseDomain::Production, 0, 0);
            let mut sum_d = 0.0_f64;
            let mut sum_d2 = 0.0_f64;
            let mut sum_d3 = 0.0_f64;
            let mut tail_hi = 0_u32;
            let mut tail_lo = 0_u32;
            let sd = rate.sqrt();
            for _ in 0..n {
                let k = sample_poisson(rate, &mut rng).expect("valid rate");
                assert!(k >= 0.0 && k.fract() == 0.0, "non-integer count {k}");
                let d = k - rate;
                sum_d += d;
                sum_d2 += d * d;
                sum_d3 += d * d * d;
                if d > 2.0 * sd {
                    tail_hi += 1;
                }
                if d < -2.0 * sd {
                    tail_lo += 1;
                }
            }
            let nf = f64::from(n);
            let mean_err = sum_d / nf;
            let sample_var = (sum_d2 - sum_d * sum_d / nf) / (nf - 1.0);
            let m3 = sum_d3 / nf - 3.0 * mean_err * (sum_d2 / nf) + 2.0 * mean_err.powi(3);
            let skew = m3 / sample_var.powf(1.5);
            let expected_skew = 1.0 / sd;

            // Mean within 4.5 SE (`sqrt(rate / n)`).
            let mean_se = sd / nf.sqrt();
            assert!(
                mean_err.abs() < 4.5 * mean_se,
                "rate {rate}: mean_err={mean_err}, se={mean_se}"
            );
            // Variance within 5 SE (`sqrt((2*rate^2 + rate) / n)`).
            let var_se = ((2.0 * rate * rate + rate) / nf).sqrt();
            assert!(
                (sample_var - rate).abs() < 5.0 * var_se,
                "rate {rate}: var={sample_var}, expected={rate}, se={var_se}"
            );
            // Skewness tolerance scales with 1/sqrt(n) and excess kurtosis for tiny lambda.
            let skew_tol = if rate < 0.1 {
                1.5
            } else {
                (6.0 + 12.0 / rate).sqrt() * 5.0 / nf.sqrt()
            };
            assert!(
                (skew - expected_skew).abs() < skew_tol,
                "rate {rate}: skew={skew}, expected={expected_skew}, tol={skew_tol}"
            );

            // Chi-squared goodness-of-fit for small/medium rates; 2-sigma tail checks for huge rates.
            if rate <= 1e4 {
                let z = chi_square_z(rate, 100_000);
                assert!(z.abs() < 4.5, "rate {rate}: chi-square z = {z}");
            } else {
                // At lambda = 1e6, P((K - lambda)/sqrt(lambda) > 2) and < -2 are ~0.02275 +/- 0.0005.
                let p_hi = f64::from(tail_hi) / nf;
                let p_lo = f64::from(tail_lo) / nf;
                assert!(
                    (p_hi - 0.02275).abs() < 0.003 && (p_lo - 0.02275).abs() < 0.003,
                    "rate {rate}: tails p_hi={p_hi}, p_lo={p_lo}"
                );
            }
        }
    }

    #[test]
    fn poisson_determinism_and_invalid_rate_rejection() {
        for rate in [0.5_f64, 10.0, 1e6] {
            let mut rng_a = Substream::new(999, PhaseDomain::Production, 0, 0);
            let mut rng_b = Substream::new(999, PhaseDomain::Production, 0, 0);
            let mut rng_c = Substream::new(1000, PhaseDomain::Production, 0, 0);
            let seq_a: Vec<f64> = (0..16)
                .map(|_| sample_poisson(rate, &mut rng_a).expect("valid"))
                .collect();
            let seq_b: Vec<f64> = (0..16)
                .map(|_| sample_poisson(rate, &mut rng_b).expect("valid"))
                .collect();
            let seq_c: Vec<f64> = (0..16)
                .map(|_| sample_poisson(rate, &mut rng_c).expect("valid"))
                .collect();
            assert_eq!(seq_a, seq_b, "Philox determinism failed at rate {rate}");
            assert_ne!(seq_a, seq_c, "distinct seeds collided at rate {rate}");
        }

        let mut rng = Substream::new(7, PhaseDomain::Production, 0, 0);
        for bad in [
            f64::NAN,
            -1e-12,
            -1.0,
            f64::NEG_INFINITY,
            f64::INFINITY,
            MAX_COUNT + 2.0,
        ] {
            assert!(
                sample_poisson(bad, &mut rng).is_err(),
                "must reject invalid Poisson rate {bad:?}"
            );
        }

        // Zero-cancellation deviance accuracy at huge lambda near 1-sigma from mode.
        let rate = 1e15_f64;
        let delta = 31_622_776.0_f64; // ~sqrt(1e15)
        let k = rate + delta;
        let dev = poisson_deviance(k, rate);
        // Exact Taylor: delta^2 / (2*rate) - delta^3 / (6*rate^2) + delta^4 / (12*rate^3)
        let d = delta / rate;
        let expected_dev = rate * d * d * (0.5 - d * (1.0 / 6.0 - d / 12.0));
        assert!(
            (dev - expected_dev).abs() < 1e-12,
            "poisson_deviance({k}, {rate}) = {dev}, expected {expected_dev}"
        );
    }

    #[test]
    fn invalid_parameters_are_errors_and_boundary_ones_are_not() {
        use DistFamily as F;
        for (family, args) in [
            (F::Normal, vec![0.0, 0.0]),
            (F::Normal, vec![0.0, -1.0]),
            (F::Normal, vec![f64::NAN, 1.0]),
            (F::HalfNormal, vec![-1.0]),
            (F::StudentT, vec![0.0, 0.0, 1.0]),
            (F::HalfStudentT, vec![3.0, -1.0]),
            (F::Cauchy, vec![0.0, 0.0]),
            (F::HalfCauchy, vec![-2.0]),
            (F::Exponential, vec![0.0]),
            (F::Gamma, vec![-1.0, 1.0]),
            (F::InvGamma, vec![1.0, 0.0]),
            (F::Beta, vec![1.0, 0.0]),
            (F::Uniform, vec![1.0, 1.0]),
            (F::LogNormal, vec![0.0, -1.0]),
            (F::Bernoulli, vec![2.0]),
            (F::Bernoulli, vec![-0.1]),
            (F::BernoulliLogit, vec![f64::INFINITY]),
            (F::Binomial, vec![-1.0, 0.5]),
            (F::Binomial, vec![2.5, 0.5]),
            (F::Binomial, vec![3.0, 1.5]),
            (F::BinomialLogit, vec![-3.0, 0.0]),
            (F::Poisson, vec![-1.0]),
            (F::Poisson, vec![f64::INFINITY]),
            (F::PoissonLog, vec![800.0]),
            (F::NegBinomial2, vec![-1.0, 1.0]),
            (F::NegBinomial2, vec![1.0, 0.0]),
            (F::NegBinomial2Log, vec![0.0, -1.0]),
            (F::Laplace, vec![0.0, 0.0]),
            (F::LkjCorrChol, vec![1.0]),
        ] {
            assert!(draw(family, &args).is_err(), "{family:?} {args:?}");
        }
        assert_eq!(draw(F::Bernoulli, &[1.0]), Ok(vec![1.0]));
        assert_eq!(draw(F::Bernoulli, &[0.0]), Ok(vec![0.0]));
        assert_eq!(draw(F::Binomial, &[0.0, 0.5]), Ok(vec![0.0]));
        assert_eq!(draw(F::Poisson, &[0.0]), Ok(vec![0.0]));
        assert_eq!(draw(F::PoissonLog, &[-800.0]), Ok(vec![0.0]));
        let err = draw(F::Normal, &[0.0, -1.0]).expect_err("scale");
        assert_eq!(err, "`normal` needs a finite scale > 0, got -1");
    }

    #[test]
    fn invalid_vector_parameters_are_errors() {
        use DistFamily as F;
        let vector = |v: &[f64]| Tensor::from_f64(vec![DimId(0)], vec![v.len()], v);
        let mut rng = Substream::new(1, PhaseDomain::Production, 0, 0);
        let mut sample = |family, args: &[Tensor]| {
            sample_dist(family, args, None, &mut rng, SourceSpan::SYNTHETIC)
        };
        let zero = Tensor::scalar(Scalar::Real(0.0));
        assert!(sample(F::Categorical, &[vector(&[0.5, 0.6])]).is_err());
        assert!(sample(F::Categorical, &[vector(&[1.5, -0.5])]).is_err());
        assert!(sample(F::Categorical, &[vector(&[0.4, 0.6])]).is_ok());
        assert!(sample(F::CategoricalLogit, &[vector(&[f64::NAN, 0.0])]).is_err());
        assert!(sample(F::Dirichlet, &[vector(&[1.0, 0.0])]).is_err());
        assert!(sample(F::OrderedLogistic, &[zero.clone(), vector(&[1.0, 0.0])]).is_err());
        assert!(sample(F::MvNormalChol, &[vector(&[0.0]), vector(&[-1.0])]).is_err());
    }

    #[test]
    fn matrix_parameters_are_validated() {
        use DistFamily as F;
        let mut rng = Substream::new(1, PhaseDomain::Production, 0, 0);
        let mut sample = |family, matrix: &[f64]| {
            let mean = Tensor::from_f64(vec![DimId(0)], vec![2], &[0.0, 0.0]);
            let matrix = Tensor::from_f64(vec![DimId(0)], vec![matrix.len()], matrix);
            sample_dist(
                family,
                &[mean, matrix],
                None,
                &mut rng,
                SourceSpan::SYNTHETIC,
            )
        };
        for (family, matrix, why) in [
            (F::MvNormal, vec![1.0, 99.0, 0.0, 1.0], "symmetric"),
            (F::MvNormal, vec![1.0, 0.0, 99.0, 1.0], "symmetric"),
            (F::MvNormal, vec![1e-12, 1e-12, 0.0, 4e-12], "symmetric"),
            (F::MvNormal, vec![1e200, 1e195, 0.0, 1e200], "symmetric"),
            (F::MvNormal, vec![1.0, 2.0, 2.0, 1.0], "positive definite"),
            (F::MvNormal, vec![1.0, 1.0, 1.0, 1.0], "positive definite"),
            (F::MvNormal, vec![-1.0, 0.0, 0.0, 1.0], "positive definite"),
            (F::MvNormal, vec![0.0; 4], "positive definite"),
            (F::MvNormal, vec![1.0, f64::NAN, 0.0, 1.0], "finite"),
            (F::MvNormal, vec![1.0, 0.0, 1.0], "square"),
            (F::MvNormalChol, vec![1.0, 99.0, 0.0, 1.0], "triangular"),
            (F::MvNormalChol, vec![1e-9, 1e-9, 0.0, 1e-9], "triangular"),
            (
                F::MvNormalChol,
                vec![1e200, 1e195, 0.0, 1e200],
                "triangular",
            ),
            (F::MvNormalChol, vec![1.0, 0.0, 0.5, 0.0], "diagonal"),
            (F::MvNormalChol, vec![1.0, 0.0, 0.5, -1.0], "diagonal"),
            (F::MvNormalChol, vec![1.0, f64::NAN, 0.5, 1.0], "finite"),
            (F::MvNormalChol, vec![1.0, 0.0, 0.5], "square"),
        ] {
            let err = sample(family, &matrix).expect_err(why);
            assert!(err.contains(why), "{family:?} {matrix:?}: {err}");
        }
        // Rounding in the triangle that is not read, and badly scaled but valid matrices.
        for (family, matrix) in [
            (F::MvNormal, vec![2.0, 0.3, 0.3 + 1e-15, 1.0]),
            (F::MvNormal, vec![1e12, 1e-2, 1e-2 + 1e-9, 1e-12]),
            (F::MvNormal, vec![1e200, 0.0, 0.0, 1e200]),
            (F::MvNormalChol, vec![1.0, 1e-17, 0.5, 1.0]),
            (F::MvNormalChol, vec![1e6, 0.0, 1e-6, 1e-6]),
            (F::MvNormalChol, vec![1e200, 1e185, 0.0, 1e200]),
        ] {
            assert!(sample(family, &matrix).is_ok(), "{family:?} {matrix:?}");
        }
    }

    #[test]
    fn kumaraswamy_small_b_draws_stay_strictly_inside_open_unit_interval() {
        let mut rng = Substream::new(270, PhaseDomain::Production, 0, 0);
        let args = [
            Tensor::scalar(Scalar::Real(2.0)),
            Tensor::scalar(Scalar::Real(0.05)),
        ];
        for i in 0..10_000 {
            let draw = sample_dist(
                DistFamily::Kumaraswamy,
                &args,
                None,
                &mut rng,
                SourceSpan::SYNTHETIC,
            )
            .expect("kumaraswamy draw");
            let x = draw[0];
            assert!(
                x.is_finite() && x > 0.0 && x < 1.0,
                "draw {i}: Kumaraswamy(2, 0.05) escaped open (0, 1): {x:?}"
            );
            // Every draw must also evaluate to a finite log-density in `numenomics-ref`.
            let lp = numenomics_ref::math::scalar_dist_logp(
                DistFamily::Kumaraswamy,
                x,
                &[2.0, 0.05],
                SourceSpan::SYNTHETIC,
            );
            assert!(
                matches!(lp, numenomics_model::Outcome::Finite(_)),
                "draw {i} (x={x:?}) failed kumaraswamy_lpdf: {lp:?}"
            );
        }
        // Direct icdf accuracy near u -> 0 (where 1 - u loses precision if not using ln_1p).
        let x_tiny = kumaraswamy_icdf(1e-15, 0.1, 0.1);
        let want = 1e-140_f64;
        assert!(
            ((x_tiny - want) / want).abs() < 1e-12,
            "kumaraswamy_icdf(1e-15, 0.1, 0.1) = {x_tiny:e}, want {want:e}"
        );
        // Extreme upper tail for small b must stay strictly below 1.0.
        for u in [0.85, 0.9, 0.99, 1.0 - 1e-15] {
            let x = kumaraswamy_icdf(u, 2.0, 0.05);
            assert!(x > 0.0 && x < 1.0, "u={u}: got {x:?}");
        }
    }

    /// Kolmogorov-Smirnov distance of inverted draws from the closed-form truncated CDF.
    #[test]
    #[cfg_attr(miri, ignore = "too many draws")]
    fn inversion_follows_the_truncated_distribution() {
        use DistFamily as F;
        type Case<'a> = (
            F,
            Vec<f64>,
            (Option<f64>, Option<f64>),
            &'a dyn Fn(f64) -> f64,
        );
        let exp_cdf = |x: f64| -(-x).exp_m1();
        let cases: [Case<'_>; 7] = [
            // Memoryless: the excess over any lower bound is exponential again.
            (F::Exponential, vec![1.0], (Some(300.0), None), &|x| {
                exp_cdf(x - 300.0)
            }),
            (F::Laplace, vec![0.0, 1.0], (None, Some(-200.0)), &|x| {
                (x + 200.0).exp()
            }),
            (F::Laplace, vec![0.0, 1.0], (Some(50.0), Some(51.0)), &|x| {
                exp_cdf(x - 50.0) / exp_cdf(1.0)
            }),
            (F::Uniform, vec![0.0, 1.0], (Some(0.25), Some(0.5)), &|x| {
                4.0 * (x - 0.25)
            }),
            // `P(C > x) = atan(1 / x) / pi` for `x > 0`.
            (F::Cauchy, vec![0.0, 1.0], (Some(1e6), None), &|x| {
                1.0 - 1e6 / x
            }),
            (F::HalfCauchy, vec![1.0], (Some(-3.0), Some(1.0)), &|x| {
                4.0 * x.atan() / PI
            }),
            // `LogNormal(1000, 1) | X <= 1`: `Y = ln(X)` has `-Y ~ Exp(1000)` to O(1e-6).
            (F::LogNormal, vec![1000.0, 1.0], (None, Some(1.0)), &|x| {
                (1000.0 * x.ln()).exp()
            }),
        ];
        for (family, args, bounds, cdf) in cases {
            let args: Vec<Tensor> = args
                .iter()
                .map(|&v| Tensor::scalar(Scalar::Real(v)))
                .collect();
            let mut rng = Substream::new(270, PhaseDomain::Production, 0, 0);
            let mut p: Vec<f64> = (0..4_000)
                .map(|_| {
                    let InversionResult::Draw(x) = sample_truncated_by_inversion(
                        family,
                        &args,
                        bounds,
                        &mut rng,
                        SourceSpan::SYNTHETIC,
                    ) else {
                        panic!("expected draw for {family:?} {bounds:?}");
                    };
                    assert!(
                        bounds.0.is_none_or(|lo| x >= lo) && bounds.1.is_none_or(|hi| x <= hi),
                        "{family:?}: {x} outside {bounds:?}"
                    );
                    cdf(x)
                })
                .collect();
            p.sort_by(f64::total_cmp);
            let distance = (p.iter().enumerate())
                .map(|(i, &p)| {
                    #[allow(clippy::cast_precision_loss)]
                    let empirical = (i as f64 + 0.5) / 4_000.0;
                    (p - empirical).abs()
                })
                .fold(0.0, f64::max);
            // The 0.1 % critical value is `1.95 / sqrt(4000)`.
            assert!(distance < 0.031, "{family:?} {bounds:?}: {distance}");
        }
    }

    #[test]
    fn inversion_refuses_a_region_without_mass_nonfinite_bounds_or_no_cdf() {
        let one = Tensor::scalar(Scalar::Real(1.0));
        let mut rng = Substream::new(1, PhaseDomain::Production, 0, 0);
        let mut invert = |family, bounds| {
            let args = [one.clone(), one.clone()];
            sample_truncated_by_inversion(
                family,
                &args[..family.arity()],
                bounds,
                &mut rng,
                SourceSpan::SYNTHETIC,
            )
        };
        assert_eq!(
            invert(DistFamily::HalfNormal, (Some(-2.0), Some(-1.0))),
            InversionResult::Unreachable
        );
        assert_eq!(
            invert(DistFamily::Normal, (Some(2.0), Some(1.0))),
            InversionResult::Unreachable
        );
        // T1.3 added accurate regularized incomplete gamma CDFs, so deep-tail Gamma(1, 1) on
        // [100, 101] now inverts cleanly instead of returning `Unsupported`.
        match invert(DistFamily::Gamma, (Some(100.0), Some(101.0))) {
            InversionResult::Draw(x) => {
                assert!(
                    (100.0..=101.0).contains(&x),
                    "Gamma(1, 1) truncated draw {x} outside [100, 101]"
                );
            }
            other => panic!("expected InversionResult::Draw in [100, 101], got {other:?}"),
        }
        // Families without an analytic CDF still report `Unsupported`.
        assert_eq!(
            invert(DistFamily::VonMises, (Some(0.0), Some(1.0))),
            InversionResult::Unsupported
        );
        // Non-finite explicit bounds must fail immediately instead of entering bisection.
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                invert(DistFamily::Normal, (Some(bad), Some(1.0))),
                InversionResult::Unreachable
            );
            assert_eq!(
                invert(DistFamily::Normal, (Some(0.0), Some(bad))),
                InversionResult::Unreachable
            );
        }
    }

    #[test]
    fn log_normal_extreme_locations_reject_underflow_and_invert_cleanly() {
        // Untruncated extreme negative `mu` must error instead of producing `0.0`.
        let err = draw(DistFamily::LogNormal, &[-1000.0, 1.0]).expect_err("underflow");
        assert!(err.contains("underflow"), "got: {err}");

        let mut rng = Substream::new(270, PhaseDomain::Production, 0, 0);
        let pos_args = [
            Tensor::scalar(Scalar::Real(1000.0)),
            Tensor::scalar(Scalar::Real(1.0)),
        ];
        let neg_args = [
            Tensor::scalar(Scalar::Real(-1000.0)),
            Tensor::scalar(Scalar::Real(1.0)),
        ];
        // `log_normal(1000, 1) | trunc(_, 1)` has valid finite strictly positive draws in (0, 1].
        let InversionResult::Draw(x) = sample_truncated_by_inversion(
            DistFamily::LogNormal,
            &pos_args,
            (None, Some(1.0)),
            &mut rng,
            SourceSpan::SYNTHETIC,
        ) else {
            panic!("expected draw for log_normal(1000, 1) | trunc(_, 1)");
        };
        assert!(x.is_finite() && x > 0.0 && x <= 1.0, "got {x:?}");

        // `log_normal(-1000, 1) | trunc(1, _)` has valid finite strictly positive draws in [1, +inf).
        let InversionResult::Draw(x) = sample_truncated_by_inversion(
            DistFamily::LogNormal,
            &neg_args,
            (Some(1.0), None),
            &mut rng,
            SourceSpan::SYNTHETIC,
        ) else {
            panic!("expected draw for log_normal(-1000, 1) | trunc(1, _)");
        };
        assert!(x.is_finite() && x >= 1.0, "got {x:?}");

        // `log_normal(-1000, 1) | trunc(_, 1)` underflows `f64` and must not return `0.0`.
        assert_eq!(
            sample_truncated_by_inversion(
                DistFamily::LogNormal,
                &neg_args,
                (None, Some(1.0)),
                &mut rng,
                SourceSpan::SYNTHETIC,
            ),
            InversionResult::Unreachable
        );
    }

    #[test]
    fn pareto_draws_respect_open_support_and_exact_moments() {
        assert!(draw(DistFamily::Pareto, &[0.0, 2.0]).is_err());
        assert!(draw(DistFamily::Pareto, &[1.0, 0.0]).is_err());
        assert!(draw(DistFamily::Pareto, &[-1.0, 2.0]).is_err());

        let m = 2.5_f64;
        let alpha = 3.5_f64;
        let mut rng = Substream::new(365, PhaseDomain::Production, 0, 0);
        let args = [
            Tensor::scalar(Scalar::Real(m)),
            Tensor::scalar(Scalar::Real(alpha)),
        ];
        let n = 20_000_u32;
        let mut samples = Vec::with_capacity(n as usize);
        for _ in 0..n {
            let x = sample_dist(
                DistFamily::Pareto,
                &args,
                None,
                &mut rng,
                SourceSpan::SYNTHETIC,
            )
            .expect("pareto draw")[0];
            assert!(x.is_finite() && x > m, "draw out of open ({m}, +inf): {x}");
            samples.push(x);
        }
        let mean = samples.iter().sum::<f64>() / f64::from(n);
        let expected_mean = alpha * m / (alpha - 1.0);
        assert!(
            (mean - expected_mean).abs() < 0.05,
            "pareto mean={mean} expected={expected_mean}"
        );
        samples.sort_by(f64::total_cmp);
        let median = samples[(n / 2) as usize];
        let expected_median = m * 2.0_f64.powf(1.0 / alpha);
        assert!(
            (median - expected_median).abs() < 0.04,
            "pareto median={median} expected={expected_median}"
        );
    }

    fn assert_mean_var(
        draws: &[f64],
        expected_mean: f64,
        expected_var: f64,
        var_tol_rel: f64,
        label: &str,
    ) {
        #[allow(clippy::cast_precision_loss)]
        let n = draws.len() as f64;
        let mean = draws.iter().sum::<f64>() / n;
        let var = draws.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
        let mean_se = (expected_var / n).sqrt();
        assert!(
            (mean - expected_mean).abs() < 4.5 * mean_se,
            "{label}: mean={mean:.6}, expected={expected_mean:.6}, se={mean_se:.6}"
        );
        assert!(
            (var - expected_var).abs() < var_tol_rel * expected_var.max(1e-6),
            "{label}: var={var:.6}, expected={expected_var:.6}"
        );
    }

    fn assert_ks_cdf(draws: &[f64], cdf: impl Fn(f64) -> f64, max_d: f64, label: &str) {
        let mut ps: Vec<f64> = draws.iter().map(|&x| cdf(x)).collect();
        ps.sort_by(f64::total_cmp);
        #[allow(clippy::cast_precision_loss)]
        let n = ps.len() as f64;
        let d = ps
            .iter()
            .enumerate()
            .map(|(i, &p)| {
                #[allow(clippy::cast_precision_loss)]
                let emp = (i as f64 + 0.5) / n;
                (p - emp).abs()
            })
            .fold(0.0_f64, f64::max);
        assert!(d < max_d, "{label}: KS distance {d:.5} >= {max_d}");
    }

    fn assert_discrete_chi_square(
        draws: &[f64],
        k_max: usize,
        log_pmf: impl Fn(usize) -> f64,
        label: &str,
    ) {
        let mut counts = vec![0.0_f64; k_max + 1];
        for &x in draws {
            assert!(
                x.is_finite() && x >= 0.0 && x.fract() == 0.0,
                "{label}: invalid discrete draw {x}"
            );
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let k = x as usize;
            assert!(k <= k_max, "{label}: draw {k} > k_max {k_max}");
            counts[k] += 1.0;
        }
        #[allow(clippy::cast_precision_loss)]
        let n = draws.len() as f64;
        let (mut stat, mut dof) = (0.0, -1.0);
        let (mut rest_obs, mut rest_exp) = (0.0, n);
        for (k, &obs) in counts.iter().enumerate() {
            let exp = n * log_pmf(k).exp();
            if exp >= 5.0 {
                stat += (obs - exp).powi(2) / exp;
                dof += 1.0;
                rest_exp -= exp;
            } else {
                rest_obs += obs;
            }
        }
        if rest_exp >= 1.0 {
            stat += (rest_obs - rest_exp).powi(2) / rest_exp;
            dof += 1.0;
        }
        let z = (stat - dof) / (2.0 * dof.max(1.0)).sqrt();
        assert!(
            z.abs() < 4.5,
            "{label}: chi-square z = {z:.3} (stat={stat:.2}, dof={dof})"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn all_53_dist_families_have_working_generative_samplers() {
        use DistFamily as F;
        let s = |v: f64| Tensor::scalar(Scalar::Real(v));
        let vec_t = |xs: &[f64]| Tensor::from_f64(vec![DimId(0)], vec![xs.len()], xs);
        let mat2 = |xs: &[f64; 4]| Tensor::from_f64(vec![DimId(0), DimId(1)], vec![2, 2], xs);

        let all_families: [F; 62] = [
            F::Normal,
            F::HalfNormal,
            F::StudentT,
            F::HalfStudentT,
            F::Cauchy,
            F::HalfCauchy,
            F::Exponential,
            F::Gamma,
            F::InvGamma,
            F::Beta,
            F::Uniform,
            F::LogNormal,
            F::Bernoulli,
            F::BernoulliLogit,
            F::Binomial,
            F::BinomialLogit,
            F::Poisson,
            F::PoissonLog,
            F::Categorical,
            F::CategoricalLogit,
            F::Dirichlet,
            F::MvNormal,
            F::MvNormalChol,
            F::MvNormalPrec,
            F::LkjCorrChol,
            F::Weibull,
            F::ScaledInvChiSquare,
            F::NegBinomial2,
            F::NegBinomial2Log,
            F::BetaBinomial,
            F::BetaBinomialLogit,
            F::Multinomial,
            F::MultinomialLogit,
            F::OrderedLogistic,
            F::OrderedProbit,
            F::BetaPrime,
            F::Laplace,
            F::Kumaraswamy,
            F::Frechet,
            F::Gompertz,
            F::SkewNormal,
            F::ShiftedLogNormal,
            F::ExGaussian,
            F::AsymLaplace,
            F::InvGaussian,
            F::GenExtremeValue,
            F::DirichletMultinomial,
            F::VonMises,
            F::OrderedSratio,
            F::OrderedCratio,
            F::OrderedAcat,
            F::Wiener,
            F::Pareto,
            F::MvStudentT,
            F::MvStudentTChol,
            F::BetaProportion,
            F::Logistic,
            F::Gumbel,
            F::ZeroInflatedPoisson,
            F::ZeroInflatedNegBinomial,
            F::HurdlePoisson,
            F::HurdleNegBinomial,
        ];
        let mut rng = Substream::new(53_000, PhaseDomain::Production, 0, 0);
        for family in all_families {
            let (args, event_shape): (Vec<Tensor>, Option<&[usize]>) = match family {
                F::Normal | F::LogNormal | F::Laplace | F::Cauchy | F::Logistic | F::Gumbel => {
                    (vec![s(0.5), s(1.2)], None)
                }
                F::HalfNormal | F::HalfCauchy | F::Exponential => (vec![s(1.2)], None),
                F::StudentT => (vec![s(5.0), s(0.5), s(1.2)], None),
                F::HalfStudentT => (vec![s(5.0), s(1.2)], None),
                F::Gamma
                | F::InvGamma
                | F::Beta
                | F::Weibull
                | F::ScaledInvChiSquare
                | F::BetaPrime
                | F::Kumaraswamy
                | F::Frechet
                | F::Gompertz
                | F::InvGaussian
                | F::Pareto => (vec![s(2.5), s(1.5)], None),
                F::Uniform => (vec![s(-1.0), s(3.0)], None),
                F::Bernoulli => (vec![s(0.4)], None),
                F::BernoulliLogit | F::PoissonLog => (vec![s(0.2)], None),
                F::Binomial => (vec![s(10.0), s(0.4)], None),
                F::BinomialLogit => (vec![s(10.0), s(0.2)], None),
                F::Poisson => (vec![s(3.5)], None),
                F::NegBinomial2 => (vec![s(4.0), s(2.0)], None),
                F::NegBinomial2Log => (vec![s(1.0), s(2.0)], None),
                F::BetaBinomial => (vec![s(10.0), s(2.0), s(3.0)], None),
                F::BetaBinomialLogit => (vec![s(10.0), s(0.3), s(4.0)], None),
                F::Categorical => (vec![vec_t(&[0.2, 0.5, 0.3])], None),
                F::CategoricalLogit => (vec![vec_t(&[-0.5, 0.2, 0.8])], None),
                F::Dirichlet => (vec![vec_t(&[1.5, 2.5, 3.0])], None),
                F::Multinomial => (vec![vec_t(&[0.2, 0.5, 0.3]), s(12.0)], None),
                F::MultinomialLogit => (vec![vec_t(&[-0.5, 0.2, 0.8]), s(12.0)], None),
                F::DirichletMultinomial => (vec![vec_t(&[1.5, 2.5, 3.0]), s(12.0)], None),
                F::MvNormal | F::MvNormalPrec => {
                    (vec![vec_t(&[0.0, 1.0]), mat2(&[2.0, 0.4, 0.4, 1.5])], None)
                }
                F::MvNormalChol => (vec![vec_t(&[0.0, 1.0]), mat2(&[1.5, 0.0, 0.4, 1.2])], None),
                F::MvStudentT => (
                    vec![s(5.0), vec_t(&[0.0, 1.0]), mat2(&[2.0, 0.4, 0.4, 1.5])],
                    None,
                ),
                F::MvStudentTChol => (
                    vec![s(5.0), vec_t(&[0.0, 1.0]), mat2(&[1.5, 0.0, 0.4, 1.2])],
                    None,
                ),
                F::BetaProportion => (vec![s(0.35), s(8.0)], None),
                F::ZeroInflatedPoisson | F::HurdlePoisson => (vec![s(0.3), s(2.5)], None),
                F::ZeroInflatedNegBinomial | F::HurdleNegBinomial => {
                    (vec![s(0.3), s(4.0), s(2.0)], None)
                }
                F::LkjCorrChol => (vec![s(2.0)], Some(&[3, 3])),
                F::OrderedLogistic
                | F::OrderedProbit
                | F::OrderedSratio
                | F::OrderedCratio
                | F::OrderedAcat => (vec![s(0.4), vec_t(&[-1.0, 0.5, 1.8])], None),
                F::SkewNormal => (vec![s(0.5), s(1.2), s(3.0)], None),
                F::ShiftedLogNormal => (vec![s(0.2), s(0.6), s(0.3)], None),
                F::ExGaussian => (vec![s(1.0), s(0.5), s(0.8)], None),
                F::AsymLaplace => (vec![s(0.0), s(1.0), s(0.3)], None),
                F::GenExtremeValue => (vec![s(0.0), s(1.0), s(0.1)], None),
                F::VonMises => (vec![s(0.5), s(2.0)], None),
                F::Wiener => (vec![s(1.2), s(0.2), s(0.5), s(1.0)], None),
            };
            let draw = sample_dist(family, &args, event_shape, &mut rng, SourceSpan::SYNTHETIC)
                .unwrap_or_else(|e| panic!("family `{}` failed: {e}", family.as_str()));
            assert!(
                !draw.is_empty() && draw.iter().all(|v| v.is_finite()),
                "family `{}` drew non-finite values: {draw:?}",
                family.as_str()
            );
        }

        // Also verify 2-arg `lkj_corr_chol_rng(K, eta)` form used in `emit`.
        let chol = sample_dist(
            F::LkjCorrChol,
            &[s(3.0), s(2.5)],
            None,
            &mut rng,
            SourceSpan::SYNTHETIC,
        )
        .expect("2-arg lkj_corr_chol");
        assert_eq!(chol.len(), 9);
        assert!(matches!(
            numenomics_ref::math::lkj_corr_chol_logp(3, &chol, 2.5, SourceSpan::SYNTHETIC),
            Outcome::Finite(_)
        ));
    }

    #[test]
    #[cfg_attr(miri, ignore = "too many draws")]
    #[allow(clippy::too_many_lines, clippy::similar_names)]
    fn new_continuous_samplers_match_exact_support_moments_and_cdfs() {
        use DistFamily as F;
        use numenomics_ref::math::scalar_dist_logp;

        const N: usize = 20_000;
        let sample_n = |family: F, raw_args: &[f64], seed: u64| -> Vec<f64> {
            let args: Vec<Tensor> = raw_args
                .iter()
                .map(|&v| Tensor::scalar(Scalar::Real(v)))
                .collect();
            let mut rng = Substream::new(seed, PhaseDomain::Production, 0, 0);
            let mut out = Vec::with_capacity(N);
            for i in 0..N {
                let x = sample_dist(family, &args, None, &mut rng, SourceSpan::SYNTHETIC)
                    .unwrap_or_else(|e| panic!("{} draw {i}: {e}", family.as_str()))[0];
                assert!(
                    x.is_finite(),
                    "{} draw {i} non-finite: {x}",
                    family.as_str()
                );
                let lp = scalar_dist_logp(family, x, raw_args, SourceSpan::SYNTHETIC);
                assert!(
                    matches!(lp, Outcome::Finite(_)),
                    "{} draw {i} (x={x}) outside support: {lp:?}",
                    family.as_str()
                );
                out.push(x);
            }
            out
        };

        // 1. Weibull(alpha=2.5, sigma=1.8)
        let (a, s) = (2.5_f64, 1.8_f64);
        let draws = sample_n(F::Weibull, &[a, s], 101);
        assert!(draws.iter().all(|&x| x > 0.0));
        let g1 = lgamma(1.0 + 1.0 / a).exp();
        let g2 = lgamma(1.0 + 2.0 / a).exp();
        assert_mean_var(&draws, s * g1, s * s * (g2 - g1 * g1), 0.06, "weibull");
        assert_ks_cdf(&draws, |x| -(-(x / s).powf(a)).exp_m1(), 0.015, "weibull");

        // 2. ScaledInvChiSquare(nu=7.0, s=1.5)
        let (nu, sc) = (7.0_f64, 1.5_f64);
        let draws = sample_n(F::ScaledInvChiSquare, &[nu, sc], 102);
        assert!(draws.iter().all(|&x| x > 0.0));
        let mean = nu * sc * sc / (nu - 2.0);
        let var = 2.0 * nu * nu * sc.powi(4) / ((nu - 2.0).powi(2) * (nu - 4.0));
        assert_mean_var(&draws, mean, var, 0.12, "scaled_inv_chi_square");

        // 3. BetaPrime(alpha=3.0, beta=6.0)
        let (bp_a, bp_b) = (3.0_f64, 6.0_f64);
        let draws = sample_n(F::BetaPrime, &[bp_a, bp_b], 103);
        assert!(draws.iter().all(|&x| x > 0.0));
        let mean = bp_a / (bp_b - 1.0);
        let var = bp_a * (bp_a + bp_b - 1.0) / ((bp_b - 2.0) * (bp_b - 1.0).powi(2));
        assert_mean_var(&draws, mean, var, 0.12, "beta_prime");

        // 4. Frechet(alpha=4.5, sigma=1.8)
        let (fa, fs) = (4.5_f64, 1.8_f64);
        let draws = sample_n(F::Frechet, &[fa, fs], 104);
        assert!(draws.iter().all(|&x| x > 0.0));
        let g1 = lgamma(1.0 - 1.0 / fa).exp();
        let g2 = lgamma(1.0 - 2.0 / fa).exp();
        assert_mean_var(&draws, fs * g1, fs * fs * (g2 - g1 * g1), 0.12, "frechet");
        assert_ks_cdf(&draws, |x| (-(x / fs).powf(-fa)).exp(), 0.015, "frechet");

        // 5. Gompertz(eta=0.7, b=1.3)
        let (eta, b) = (0.7_f64, 1.3_f64);
        let draws = sample_n(F::Gompertz, &[eta, b], 105);
        assert!(draws.iter().all(|&x| x > 0.0));
        assert_ks_cdf(
            &draws,
            |x| -(-eta * (b * x).exp_m1()).exp_m1(),
            0.015,
            "gompertz",
        );

        // 6. SkewNormal(xi, omega, alpha) for positive & negative skewness
        for (idx, &(xi, omega, alpha)) in [(1.2, 1.5, 3.5), (-0.8, 0.9, -5.0)].iter().enumerate() {
            let draws = sample_n(F::SkewNormal, &[xi, omega, alpha], 106 + idx as u64);
            let delta = alpha / alpha.hypot(1.0);
            let mean = xi + omega * delta * (2.0 / PI).sqrt();
            let var = omega * omega * (1.0 - 2.0 * delta * delta / PI);
            assert_mean_var(&draws, mean, var, 0.06, "skew_normal");
        }

        // 7. ShiftedLogNormal(mu=0.3, sigma=0.6, ndt=0.4)
        let (mu, sigma, ndt) = (0.3_f64, 0.6_f64, 0.4_f64);
        let draws = sample_n(F::ShiftedLogNormal, &[mu, sigma, ndt], 108);
        assert!(draws.iter().all(|&x| x > ndt));
        let mean = ndt + (mu + 0.5 * sigma * sigma).exp();
        let var = (sigma * sigma).exp_m1() * (2.0 * mu + sigma * sigma).exp();
        assert_mean_var(&draws, mean, var, 0.08, "shifted_lognormal");
        assert_ks_cdf(
            &draws,
            |x| std_normal_lcdf(((x - ndt).ln() - mu) / sigma).exp(),
            0.015,
            "shifted_lognormal",
        );

        // 8. ExGaussian(mu=1.5, sigma=0.7, beta=1.2)
        let (mu, sigma, beta) = (1.5_f64, 0.7_f64, 1.2_f64);
        let draws = sample_n(F::ExGaussian, &[mu, sigma, beta], 109);
        assert_mean_var(
            &draws,
            mu + beta,
            sigma * sigma + beta * beta,
            0.08,
            "exgaussian",
        );

        // 9. AsymLaplace(mu, sigma, p) for left- and right-skewed quantiles
        for (idx, &(mu, sigma, p)) in [(0.5, 1.2, 0.25), (-1.0, 0.8, 0.8)].iter().enumerate() {
            let draws = sample_n(F::AsymLaplace, &[mu, sigma, p], 110 + idx as u64);
            let mean = mu + sigma * (1.0 - 2.0 * p) / (p * (1.0 - p));
            let var = sigma * sigma * (1.0 - 2.0 * p + 2.0 * p * p) / (p * p * (1.0 - p).powi(2));
            assert_mean_var(&draws, mean, var, 0.08, "asym_laplace");
            assert_ks_cdf(
                &draws,
                |x| {
                    if x < mu {
                        p * ((1.0 - p) * (x - mu) / sigma).exp()
                    } else {
                        1.0 - (1.0 - p) * (-p * (x - mu) / sigma).exp()
                    }
                },
                0.015,
                "asym_laplace",
            );
        }

        // 10. InvGaussian(mu, lambda)
        for (idx, &(mu, lam)) in [(2.0, 6.0), (1.5, 0.8)].iter().enumerate() {
            let draws = sample_n(F::InvGaussian, &[mu, lam], 112 + idx as u64);
            assert!(draws.iter().all(|&x| x > 0.0));
            assert_mean_var(&draws, mu, mu.powi(3) / lam, 0.12, "inv_gaussian");
        }

        // 11. GenExtremeValue(mu, sigma, xi) across Gumbel (0), Frechet (+), Weibull (-)
        for (idx, &(mu, sigma, xi)) in [(1.0, 0.8, 0.0), (0.5, 1.2, 0.2), (-0.5, 1.5, -0.25)]
            .iter()
            .enumerate()
        {
            let draws = sample_n(F::GenExtremeValue, &[mu, sigma, xi], 114 + idx as u64);
            assert_ks_cdf(
                &draws,
                |x| {
                    let z = (x - mu) / sigma;
                    if xi.abs() < 1e-8 {
                        (-(-z).exp()).exp()
                    } else {
                        (-(1.0 + xi * z).powf(-1.0 / xi)).exp()
                    }
                },
                0.015,
                "gen_extreme_value",
            );
        }

        // 12. VonMises(mu, kappa) across kappa = 0, tiny, moderate, concentrated
        for (idx, &(mu, kappa)) in [(0.7, 0.0), (0.7, 1e-5), (-1.1, 2.5), (0.3, 50.0)]
            .iter()
            .enumerate()
        {
            let draws = sample_n(F::VonMises, &[mu, kappa], 118 + idx as u64);
            for &x in &draws {
                assert!(
                    (-PI..=PI).contains(&x),
                    "von_mises({mu}, {kappa}) draw {x} outside [-pi, pi]"
                );
            }
            #[allow(clippy::cast_precision_loss)]
            let nf = N as f64;
            let mean_sin = draws.iter().map(|&x| (x - mu).sin()).sum::<f64>() / nf;
            let mean_cos = draws.iter().map(|&x| (x - mu).cos()).sum::<f64>() / nf;
            // Exact resultant length A_1(kappa) = I_1(kappa) / I_0(kappa) via numerical derivative of log I_0.
            let expected_cos = if kappa == 0.0 {
                0.0
            } else {
                let h = (kappa * 1e-6).max(1e-7);
                (numenomics_ref::math::log_bessel_i0(kappa + h)
                    - numenomics_ref::math::log_bessel_i0((kappa - h).max(0.0)))
                    / ((kappa + h) - (kappa - h).max(0.0))
            };
            assert!(
                mean_sin.abs() < 0.035,
                "von_mises({mu}, {kappa}): E[sin(X-mu)]={mean_sin}"
            );
            assert!(
                (mean_cos - expected_cos).abs() < 0.035,
                "von_mises({mu}, {kappa}): E[cos(X-mu)]={mean_cos}, expected={expected_cos}"
            );
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "too many draws")]
    #[allow(
        clippy::too_many_lines,
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::similar_names
    )]
    fn new_discrete_ordinal_and_multivariate_samplers_match_exact_distributions() {
        use DistFamily as F;
        use numenomics_ref::math::{
            dirichlet_multinomial_logp, multinomial_logit_logp, multinomial_logp,
            mv_normal_prec_logp, ordered_acat_logp, ordered_cratio_logp, ordered_probit_logp,
            ordered_sratio_logp, scalar_dist_logp,
        };

        const N: usize = 20_000;
        let s = |v: f64| Tensor::scalar(Scalar::Real(v));
        let vec_t = |xs: &[f64]| Tensor::from_f64(vec![DimId(0)], vec![xs.len()], xs);

        // 1. BetaBinomial(n=12, alpha=2.3, beta=3.7)
        let mut rng = Substream::new(201, PhaseDomain::Production, 0, 0);
        let bb_args = [s(12.0), s(2.3), s(3.7)];
        let bb_draws: Vec<f64> = (0..N)
            .map(|_| {
                sample_dist(
                    F::BetaBinomial,
                    &bb_args,
                    None,
                    &mut rng,
                    SourceSpan::SYNTHETIC,
                )
                .unwrap()[0]
            })
            .collect();
        assert_discrete_chi_square(
            &bb_draws,
            12,
            |k| match scalar_dist_logp(
                F::BetaBinomial,
                k as f64,
                &[12.0, 2.3, 3.7],
                SourceSpan::SYNTHETIC,
            ) {
                Outcome::Finite(v) => v,
                o => panic!("{o:?}"),
            },
            "beta_binomial",
        );

        // 2. BetaBinomialLogit(n=12, eta=0.4, phi=5.0)
        let mut rng = Substream::new(202, PhaseDomain::Production, 0, 0);
        let bbl_args = [s(12.0), s(0.4), s(5.0)];
        let bbl_draws: Vec<f64> = (0..N)
            .map(|_| {
                sample_dist(
                    F::BetaBinomialLogit,
                    &bbl_args,
                    None,
                    &mut rng,
                    SourceSpan::SYNTHETIC,
                )
                .unwrap()[0]
            })
            .collect();
        assert_discrete_chi_square(
            &bbl_draws,
            12,
            |k| match scalar_dist_logp(
                F::BetaBinomialLogit,
                k as f64,
                &[12.0, 0.4, 5.0],
                SourceSpan::SYNTHETIC,
            ) {
                Outcome::Finite(v) => v,
                o => panic!("{o:?}"),
            },
            "beta_binomial_logit",
        );

        // 3. OrderedProbit, OrderedSratio, OrderedCratio, OrderedAcat
        let eta = 0.45_f64;
        let cuts_sorted = [-1.1_f64, 0.2, 1.4];
        let cuts_unsorted = [0.6_f64, -0.3, 1.1];
        for (seed, family, cuts, logp_fn) in [
            (
                203_u64,
                F::OrderedProbit,
                cuts_sorted.as_slice(),
                ordered_probit_logp as fn(i64, f64, &[f64], SourceSpan) -> Outcome,
            ),
            (
                204_u64,
                F::OrderedSratio,
                cuts_unsorted.as_slice(),
                ordered_sratio_logp as fn(i64, f64, &[f64], SourceSpan) -> Outcome,
            ),
            (
                205_u64,
                F::OrderedCratio,
                cuts_unsorted.as_slice(),
                ordered_cratio_logp as fn(i64, f64, &[f64], SourceSpan) -> Outcome,
            ),
            (
                206_u64,
                F::OrderedAcat,
                cuts_unsorted.as_slice(),
                ordered_acat_logp as fn(i64, f64, &[f64], SourceSpan) -> Outcome,
            ),
        ] {
            let mut rng = Substream::new(seed, PhaseDomain::Production, 0, 0);
            let args = [s(eta), vec_t(cuts)];
            let draws: Vec<f64> = (0..N)
                .map(|_| {
                    sample_dist(family, &args, None, &mut rng, SourceSpan::SYNTHETIC).unwrap()[0]
                })
                .collect();
            assert_discrete_chi_square(
                &draws,
                cuts.len(),
                |k| match logp_fn(k as i64, eta, cuts, SourceSpan::SYNTHETIC) {
                    Outcome::Finite(v) => v,
                    o => panic!("{o:?}"),
                },
                family.as_str(),
            );
        }

        // 4. Multinomial(probs, total_n=15)
        let probs = [0.15_f64, 0.35, 0.50];
        let total_n = 15.0_f64;
        let mut rng = Substream::new(207, PhaseDomain::Production, 0, 0);
        let args = [vec_t(&probs), s(total_n)];
        let mut cols = [
            Vec::with_capacity(N),
            Vec::with_capacity(N),
            Vec::with_capacity(N),
        ];
        for _ in 0..N {
            let c =
                sample_dist(F::Multinomial, &args, None, &mut rng, SourceSpan::SYNTHETIC).unwrap();
            assert_eq!(c.len(), 3);
            let ci: Vec<i64> = c
                .iter()
                .map(|&v| {
                    assert!(v >= 0.0 && v.fract() == 0.0);
                    v as i64
                })
                .collect();
            assert_eq!(ci.iter().sum::<i64>(), 15);
            assert!(matches!(
                multinomial_logp(&ci, &probs, SourceSpan::SYNTHETIC),
                Outcome::Finite(_)
            ));
            for k in 0..3 {
                cols[k].push(c[k]);
            }
        }
        for k in 0..3 {
            assert_mean_var(
                &cols[k],
                total_n * probs[k],
                total_n * probs[k] * (1.0 - probs[k]),
                0.06,
                "multinomial",
            );
        }

        // 5. MultinomialLogit(logits, total_n=15)
        let logits = [-0.7_f64, 0.4, 1.1];
        let lse = log_sum_exp(&logits);
        let ml_probs: Vec<f64> = logits.iter().map(|&l| (l - lse).exp()).collect();
        let mut rng = Substream::new(208, PhaseDomain::Production, 0, 0);
        let args = [vec_t(&logits), s(total_n)];
        let mut cols = [
            Vec::with_capacity(N),
            Vec::with_capacity(N),
            Vec::with_capacity(N),
        ];
        for _ in 0..N {
            let c = sample_dist(
                F::MultinomialLogit,
                &args,
                None,
                &mut rng,
                SourceSpan::SYNTHETIC,
            )
            .unwrap();
            let ci: Vec<i64> = c.iter().map(|&v| v as i64).collect();
            assert_eq!(ci.iter().sum::<i64>(), 15);
            assert!(matches!(
                multinomial_logit_logp(&ci, &logits, SourceSpan::SYNTHETIC),
                Outcome::Finite(_)
            ));
            for k in 0..3 {
                cols[k].push(c[k]);
            }
        }
        for k in 0..3 {
            assert_mean_var(
                &cols[k],
                total_n * ml_probs[k],
                total_n * ml_probs[k] * (1.0 - ml_probs[k]),
                0.06,
                "multinomial_logit",
            );
        }

        // 6. DirichletMultinomial(alpha, total_n=15)
        let alpha = [1.5_f64, 2.5, 4.0];
        let alpha_sum: f64 = alpha.iter().sum();
        let mut rng = Substream::new(209, PhaseDomain::Production, 0, 0);
        let args = [vec_t(&alpha), s(total_n)];
        let mut cols = [
            Vec::with_capacity(N),
            Vec::with_capacity(N),
            Vec::with_capacity(N),
        ];
        for _ in 0..N {
            let c = sample_dist(
                F::DirichletMultinomial,
                &args,
                None,
                &mut rng,
                SourceSpan::SYNTHETIC,
            )
            .unwrap();
            let ci: Vec<i64> = c.iter().map(|&v| v as i64).collect();
            assert_eq!(ci.iter().sum::<i64>(), 15);
            assert!(matches!(
                dirichlet_multinomial_logp(&ci, &alpha, SourceSpan::SYNTHETIC),
                Outcome::Finite(_)
            ));
            for k in 0..3 {
                cols[k].push(c[k]);
            }
        }
        for k in 0..3 {
            let pk = alpha[k] / alpha_sum;
            let expected_var =
                total_n * pk * (1.0 - pk) * (total_n + alpha_sum) / (1.0 + alpha_sum);
            assert_mean_var(
                &cols[k],
                total_n * pk,
                expected_var,
                0.08,
                "dirichlet_multinomial",
            );
        }

        // 7. MvNormalPrec(mu, P) where P = [[4, 1], [1, 2]] => Sigma = P^{-1} = [[2/7, -1/7], [-1/7, 4/7]]
        let mu = [1.5_f64, -0.75];
        let prec = [4.0_f64, 1.0, 1.0, 2.0];
        let sigma_inv = [2.0 / 7.0, -1.0 / 7.0, -1.0 / 7.0, 4.0 / 7.0];
        let mut rng = Substream::new(210, PhaseDomain::Production, 0, 0);
        let args = [
            vec_t(&mu),
            Tensor::from_f64(vec![DimId(0), DimId(1)], vec![2, 2], &prec),
        ];
        let mut x0 = Vec::with_capacity(N);
        let mut x1 = Vec::with_capacity(N);
        for _ in 0..N {
            let v = sample_dist(
                F::MvNormalPrec,
                &args,
                None,
                &mut rng,
                SourceSpan::SYNTHETIC,
            )
            .unwrap();
            assert!(matches!(
                mv_normal_prec_logp(&v, &mu, &prec, SourceSpan::SYNTHETIC),
                Outcome::Finite(_)
            ));
            x0.push(v[0]);
            x1.push(v[1]);
        }
        assert_mean_var(&x0, mu[0], sigma_inv[0], 0.06, "mv_normal_prec[0]");
        assert_mean_var(&x1, mu[1], sigma_inv[3], 0.06, "mv_normal_prec[1]");
        #[allow(clippy::cast_precision_loss)]
        let nf = N as f64;
        let m0 = x0.iter().sum::<f64>() / nf;
        let m1 = x1.iter().sum::<f64>() / nf;
        let cov01 = x0
            .iter()
            .zip(&x1)
            .map(|(&a, &b)| (a - m0) * (b - m1))
            .sum::<f64>()
            / (nf - 1.0);
        assert!(
            (cov01 - sigma_inv[1]).abs() < 0.02,
            "mv_normal_prec cov01={cov01}, expected={}",
            sigma_inv[1]
        );
    }

    #[test]
    #[cfg_attr(miri, ignore = "too many draws")]
    #[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
    fn wiener_sampler_matches_exact_analytical_moments_and_wiener_logp_cdf() {
        use numenomics_ref::math::wiener_logp;

        const N: usize = 20_000;
        let cases = [
            (1.4_f64, 0.25_f64, 0.5_f64, 0.0_f64), // zero drift
            (1.2, 0.15, 0.35, 2.0),                // positive drift (mu = 2.4 <= 4)
            (1.2, 0.15, 0.35, -2.0),               // negative drift (exact drift-sign invariance!)
            (1.5, 0.10, 0.65, 4.5), // high drift (mu = 6.75 > 4, IG small-time branch)
        ];

        for (idx, &(alpha, tau, beta, delta)) in cases.iter().enumerate() {
            let args = [
                Tensor::scalar(Scalar::Real(alpha)),
                Tensor::scalar(Scalar::Real(tau)),
                Tensor::scalar(Scalar::Real(beta)),
                Tensor::scalar(Scalar::Real(delta)),
            ];
            let mut rng = Substream::new(300 + idx as u64, PhaseDomain::Production, 0, 0);
            let mut draws = Vec::with_capacity(N);
            for i in 0..N {
                let y = sample_dist(
                    DistFamily::Wiener,
                    &args,
                    None,
                    &mut rng,
                    SourceSpan::SYNTHETIC,
                )
                .unwrap_or_else(|e| panic!("wiener case {idx} draw {i}: {e}"))[0];
                assert!(y.is_finite() && y > tau, "wiener draw {y} <= tau {tau}");
                assert!(
                    matches!(
                        wiener_logp(y, alpha, tau, beta, delta, SourceSpan::SYNTHETIC),
                        Outcome::Finite(_)
                    ),
                    "wiener draw {y} failed wiener_logp"
                );
                draws.push(y);
            }

            // Exact analytical conditional mean of `Y | hit upper`:
            // `E[T*] = (1 - beta^2)/3` for `mu == 0`, else `(coth(mu) - beta * coth(mu * beta)) / mu`.
            let mu = (delta * alpha).abs();
            let e_t_star = if mu < 1e-12 {
                (1.0 - beta * beta) / 3.0
            } else {
                let coth = |x: f64| x.cosh() / x.sinh();
                (coth(mu) - beta * coth(mu * beta)) / mu
            };
            let expected_mean = tau + alpha * alpha * e_t_star;
            #[allow(clippy::cast_precision_loss)]
            let nf = N as f64;
            let emp_mean = draws.iter().sum::<f64>() / nf;
            let emp_var = draws.iter().map(|&y| (y - emp_mean).powi(2)).sum::<f64>() / (nf - 1.0);
            let mean_se = (emp_var / nf).sqrt();
            assert!(
                (emp_mean - expected_mean).abs() < 4.5 * mean_se,
                "wiener case {idx} ({alpha},{tau},{beta},{delta}): mean={emp_mean:.6}, expected={expected_mean:.6}, se={mean_se:.6}"
            );

            // Verify full-distribution KS distance against numerical CDF integrated from `wiener_logp`!
            let p_upper = if delta.abs() < 1e-12 {
                beta
            } else {
                let a2 = 2.0 * delta * alpha;
                (-a2 * beta).exp_m1() / (-a2).exp_m1()
            };
            let y_max = draws.iter().copied().fold(tau, f64::max) * 1.05;
            let grid_n = 2_000_usize;
            let dt = (y_max - tau) / (grid_n as f64);
            let mut cdf_grid = vec![0.0_f64; grid_n + 1];
            let eval_pdf = |y: f64| -> f64 {
                if y <= tau {
                    return 0.0;
                }
                match wiener_logp(y, alpha, tau, beta, delta, SourceSpan::SYNTHETIC) {
                    Outcome::Finite(lp) => lp.exp() / p_upper,
                    _ => 0.0,
                }
            };
            let mut f_prev = 0.0_f64;
            for i in 1..=grid_n {
                let y_mid = tau + (i as f64 - 0.5) * dt;
                let y_hi = tau + (i as f64) * dt;
                let f_mid = eval_pdf(y_mid);
                let f_hi = eval_pdf(y_hi);
                cdf_grid[i] = cdf_grid[i - 1] + (dt / 6.0) * (f_prev + 4.0 * f_mid + f_hi);
                f_prev = f_hi;
            }
            assert!(
                (cdf_grid[grid_n] - 1.0).abs() < 0.01,
                "wiener case {idx}: integrated density mass = {}",
                cdf_grid[grid_n]
            );
            let num_cdf = |y: f64| -> f64 {
                let pos = ((y - tau) / dt).clamp(0.0, (grid_n - 1) as f64);
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let k = pos.floor() as usize;
                let frac = pos - (k as f64);
                (cdf_grid[k] + frac * (cdf_grid[k + 1] - cdf_grid[k])).clamp(0.0, 1.0)
            };
            assert_ks_cdf(&draws, num_cdf, 0.016, &format!("wiener_case_{idx}"));
        }
    }

    /// Astra R1 P1 #5: `von_mises` at huge `kappa` (`1e308`, `1e12`) must never overflow
    /// `2.0 * kappa` or hang, and must match the high-concentration asymptotic normal limit.
    #[test]
    fn astra_r1_p1_von_mises_huge_kappa_no_overflow_and_accurate() {
        const N: usize = 20_000;
        let mut rng = Substream::new(501, PhaseDomain::Production, 0, 0);
        let args_huge = [
            Tensor::scalar(Scalar::Real(0.5)),
            Tensor::scalar(Scalar::Real(1e308)),
        ];
        for _ in 0..100 {
            let x = sample_dist(
                DistFamily::VonMises,
                &args_huge,
                None,
                &mut rng,
                SourceSpan::SYNTHETIC,
            )
            .expect("von_mises(0.5, 1e308) must succeed")[0];
            assert!(
                x.is_finite() && (x - 0.5).abs() <= PI,
                "von_mises(0.5, 1e308) drew {x}"
            );
        }

        // Astra R2 P1 #5: `mu = 4.0, kappa = 1e308` must wrap `mu + delta` into `[-pi, pi]`
        // near `4.0 - 2*pi` rather than returning `4.0` outside `[-pi, pi]`.
        let args_wrapped = [
            Tensor::scalar(Scalar::Real(4.0)),
            Tensor::scalar(Scalar::Real(1e308)),
        ];
        let expected_wrapped = 4.0 - 2.0 * PI;
        for _ in 0..100 {
            let x = sample_dist(
                DistFamily::VonMises,
                &args_wrapped,
                None,
                &mut rng,
                SourceSpan::SYNTHETIC,
            )
            .expect("von_mises(4.0, 1e308) must succeed")[0];
            assert!(
                x.is_finite() && (-PI..=PI).contains(&x),
                "von_mises(4.0, 1e308) drew {x} outside [-pi, pi]"
            );
            assert!(
                (x - expected_wrapped).abs() < 1e-12,
                "von_mises(4.0, 1e308) drew {x}, expected near {expected_wrapped}"
            );
        }

        // Astra R3 P1: extreme finite locations `±f64::MAX` must preserve full angular accuracy
        // via Payne-Hanek range reduction (`sin().atan2(cos())`), not lose precision in `rem_euclid`.
        for &extreme_mu in &[f64::MAX, -f64::MAX] {
            let expected_extreme = extreme_mu.sin().atan2(extreme_mu.cos());
            let wrapped_zero =
                wrap_angle_pi(extreme_mu, 0.0).expect("wrap_angle_pi(±f64::MAX, 0.0) must succeed");
            assert!(
                (wrapped_zero - expected_extreme).abs() < 1e-12,
                "wrap_angle_pi({extreme_mu}, 0.0) = {wrapped_zero}, expected {expected_extreme}"
            );
            let args_extreme = [
                Tensor::scalar(Scalar::Real(extreme_mu)),
                Tensor::scalar(Scalar::Real(1e308)),
            ];
            let x = sample_dist(
                DistFamily::VonMises,
                &args_extreme,
                None,
                &mut rng,
                SourceSpan::SYNTHETIC,
            )
            .expect("von_mises(±f64::MAX, 1e308) must succeed")[0];
            assert!(
                x.is_finite() && (-PI..=PI).contains(&x),
                "von_mises({extreme_mu}, 1e308) drew {x} outside [-pi, pi]"
            );
            assert!(
                (x - expected_extreme).abs() < 1e-12,
                "von_mises({extreme_mu}, 1e308) drew {x}, expected near {expected_extreme}"
            );
        }

        let mu = -1.2_f64;
        let kappa = 1e12_f64;
        let args_1e12 = [
            Tensor::scalar(Scalar::Real(mu)),
            Tensor::scalar(Scalar::Real(kappa)),
        ];
        let mut rng = Substream::new(502, PhaseDomain::Production, 0, 0);
        let draws: Vec<f64> = (0..N)
            .map(|_| {
                let x = sample_dist(
                    DistFamily::VonMises,
                    &args_1e12,
                    None,
                    &mut rng,
                    SourceSpan::SYNTHETIC,
                )
                .expect("von_mises(-1.2, 1e12)")[0];
                assert!(x.is_finite() && (-PI..=PI).contains(&x));
                x
            })
            .collect();
        assert_mean_var(&draws, mu, 1.0 / kappa, 0.06, "von_mises_1e12");
    }

    /// Astra R2 P2 #6: `sample_trunc_half_normal` validates bounds and caps rejection loops.
    #[test]
    fn astra_r2_p2_trunc_half_normal_bounded_and_valid() {
        let mut rng = Substream::new(602, PhaseDomain::Production, 0, 0);
        for &a in &[0.0_f64, 0.25, 0.5, 2.0, 10.0] {
            for _ in 0..200 {
                let z = sample_trunc_half_normal(a, &mut rng)
                    .unwrap_or_else(|e| panic!("a={a} failed: {e:?}"));
                assert!(z.is_finite() && z >= a, "a={a}: drew z={z}");
            }
        }
        for &bad_a in &[-1.0_f64, f64::NAN, f64::INFINITY] {
            assert!(
                matches!(
                    sample_trunc_half_normal(bad_a, &mut rng),
                    Err(SampleError::Invalid(_))
                ),
                "bad_a={bad_a} must fail with Invalid"
            );
        }
    }

    /// Astra R1 P2 #6: `wiener` with unrepresentably tiny `beta` (`1e-20`, where `1 - beta == 1`)
    /// or `1 - 1e-20` must fail fast with `SampleError::Invalid` instead of burning 1M x 128 iterations.
    #[test]
    fn astra_r1_p2_wiener_tiny_beta_fails_fast() {
        let mut rng = Substream::new(601, PhaseDomain::Production, 0, 0);
        for bad_beta in [1e-20_f64, 1.0 - 1e-20, 0.0, 1.0] {
            let args = [
                Tensor::scalar(Scalar::Real(1.0)),
                Tensor::scalar(Scalar::Real(0.1)),
                Tensor::scalar(Scalar::Real(bad_beta)),
                Tensor::scalar(Scalar::Real(0.5)),
            ];
            let err = sample_dist_with_redraw(
                DistFamily::Wiener,
                &args,
                None,
                &mut rng,
                SourceSpan::SYNTHETIC,
            )
            .expect_err("degenerate wiener beta must fail fast");
            assert!(
                matches!(err, SampleError::Invalid(_)),
                "beta={bad_beta}: expected immediate SampleError::Invalid, got {err:?}"
            );
        }
    }

    /// Astra R1 P2 #8: `ordered_acat`, `categorical_logit`, and `multinomial_logit` must use
    /// max-shifted softmax normalization so huge shifted logits (`~1e20`, `+-1e15`) never lose
    /// `log(k)` in `max + log(k)` and bias category probabilities.
    #[test]
    #[cfg_attr(miri, ignore = "too many draws")]
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    fn astra_r1_p2_large_shifted_logits_are_unbiased() {
        const N: usize = 20_000;
        let s = |v: f64| Tensor::scalar(Scalar::Real(v));
        let vec_t = |xs: &[f64]| Tensor::from_f64(vec![DimId(0)], vec![xs.len()], xs);

        // `ordered_acat(1e20, [0.0, 1e20])` => `unnorm = [0.0, 1e20, 1e20]` => exact [0, 0.5, 0.5].
        let mut rng = Substream::new(801, PhaseDomain::Production, 0, 0);
        let acat_args = [s(1e20), vec_t(&[0.0, 1e20])];
        let mut counts = [0_usize; 3];
        for _ in 0..N {
            let k = sample_dist(
                DistFamily::OrderedAcat,
                &acat_args,
                None,
                &mut rng,
                SourceSpan::SYNTHETIC,
            )
            .expect("ordered_acat 1e20")[0] as usize;
            counts[k] += 1;
        }
        assert_eq!(counts[0], 0);
        let p1 = counts[1] as f64 / N as f64;
        let p2 = counts[2] as f64 / N as f64;
        assert!(
            (p1 - 0.5).abs() < 0.02 && (p2 - 0.5).abs() < 0.02,
            "ordered_acat(1e20, [0, 1e20]) biased: p1={p1}, p2={p2}"
        );

        // `ordered_acat(1e15, [1e15, 1e15])` => `unnorm = [0, 0, 0]` => exact [1/3, 1/3, 1/3].
        let mut rng = Substream::new(802, PhaseDomain::Production, 0, 0);
        let acat_tie = [s(1e15), vec_t(&[1e15, 1e15])];
        let mut tie_counts = [0_usize; 3];
        for _ in 0..N {
            let k = sample_dist(
                DistFamily::OrderedAcat,
                &acat_tie,
                None,
                &mut rng,
                SourceSpan::SYNTHETIC,
            )
            .expect("ordered_acat tie")[0] as usize;
            tie_counts[k] += 1;
        }
        for (idx, &c) in tie_counts.iter().enumerate() {
            let p = c as f64 / N as f64;
            assert!(
                (p - 1.0 / 3.0).abs() < 0.02,
                "ordered_acat(1e15, [1e15, 1e15]) cat {idx}: p={p}"
            );
        }

        // `categorical_logit([1e20, 1e20])` => exact [0.5, 0.5].
        let mut rng = Substream::new(803, PhaseDomain::Production, 0, 0);
        let cat_args = [vec_t(&[1e20, 1e20])];
        let mut c0 = 0_usize;
        for _ in 0..N {
            let k = sample_dist(
                DistFamily::CategoricalLogit,
                &cat_args,
                None,
                &mut rng,
                SourceSpan::SYNTHETIC,
            )
            .expect("categorical_logit 1e20")[0] as usize;
            if k == 0 {
                c0 += 1;
            }
        }
        let p0 = c0 as f64 / N as f64;
        assert!(
            (p0 - 0.5).abs() < 0.02,
            "categorical_logit([1e20, 1e20]) biased: p0={p0}"
        );

        // `multinomial_logit([1e20, 1e20], 20)` => exact mean [10, 10].
        let mut rng = Substream::new(804, PhaseDomain::Production, 0, 0);
        let ml_args = [vec_t(&[1e20, 1e20]), s(20.0)];
        let m0: Vec<f64> = (0..N)
            .map(|_| {
                sample_dist(
                    DistFamily::MultinomialLogit,
                    &ml_args,
                    None,
                    &mut rng,
                    SourceSpan::SYNTHETIC,
                )
                .expect("multinomial_logit 1e20")[0]
            })
            .collect();
        assert_mean_var(&m0, 10.0, 5.0, 0.06, "multinomial_logit_1e20");

        // Overflowed cumulative logits in `ordered_acat` fail cleanly.
        let mut rng = Substream::new(805, PhaseDomain::Production, 0, 0);
        let bad_acat = [s(1e308), vec_t(&[-1e308, -1e308])];
        assert!(
            sample_dist(
                DistFamily::OrderedAcat,
                &bad_acat,
                None,
                &mut rng,
                SourceSpan::SYNTHETIC,
            )
            .is_err(),
            "overflowing ordered_acat cumulative logits must return error"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore = "too many draws")]
    #[allow(
        clippy::cast_precision_loss,
        clippy::float_cmp,
        clippy::similar_names,
        clippy::too_many_lines
    )]
    fn hostile_gate_p1_3_binomial_btpe_and_multinomial_accuracy_and_speed() {
        const N_DRAWS: usize = 30_000;

        // 1. Statistical accuracy across BINV (< 10), BTPE boundary (= 10), flipped (p > 0.5),
        //    medium, and huge N = 1e9 (including rare-event p = 1e-8 and p = 1 - 1e-8).
        let cases: &[(f64, f64, &str)] = &[
            (20.0, 0.2, "binv_small"),
            (25.0, 0.85, "binv_flipped"),
            (20.0, 0.5, "btpe_boundary_10"),
            (100.0, 0.8, "btpe_flipped"),
            (500.0, 0.37, "btpe_medium"),
            (1_000_000_000.0, 0.5, "btpe_1e9_half"),
            (1_000_000_000.0, 1e-8, "btpe_1e9_rare"),
            (1_000_000_000.0, 1.0 - 1e-8, "btpe_1e9_rare_flipped"),
            (1_000_000_000.0, 5e-9, "binv_1e9_rare"),
        ];
        for (idx, &(n, p, label)) in cases.iter().enumerate() {
            let mut rng = Substream::new(900 + idx as u64, PhaseDomain::Production, 0, 0);
            let draws: Vec<f64> = (0..N_DRAWS)
                .map(|_| {
                    let x = sample_binomial(n, p, &mut rng);
                    assert!(
                        x.is_finite() && x.fract() == 0.0 && (0.0..=n).contains(&x),
                        "{label}: out-of-range draw {x} for Binomial({n}, {p})"
                    );
                    x
                })
                .collect();
            let expected_mean = n * p;
            let expected_var = n * p * (1.0 - p);
            assert_mean_var(&draws, expected_mean, expected_var, 0.06, label);
        }

        // 2. Extreme count N = MAX_COUNT = 2^53: exact finite integer draws within tight z-band.
        let mut rng_max = Substream::new(950, PhaseDomain::Production, 0, 0);
        let n_max = MAX_COUNT;
        let sd_max = (n_max * 0.25).sqrt();
        for _ in 0..256 {
            let x = sample_binomial(n_max, 0.5, &mut rng_max);
            assert!(
                x.is_finite() && x.fract() == 0.0 && (0.0..=n_max).contains(&x),
                "MAX_COUNT draw invalid: {x}"
            );
            assert!(
                (x - 0.5 * n_max).abs() < 10.0 * sd_max,
                "MAX_COUNT draw {x} too far from mean {}",
                0.5 * n_max
            );
        }

        // 3. Performance regression: 1,000 draws of Binomial(1e9, 0.5) MUST complete in milliseconds
        //    (microseconds per draw), never hanging in an O(N) loop!
        let mut rng_perf = Substream::new(951, PhaseDomain::Production, 0, 0);
        let start = std::time::Instant::now();
        let mut acc = 0.0_f64;
        for _ in 0..1_000 {
            acc += sample_binomial(1_000_000_000.0, 0.5, &mut rng_perf);
        }
        let elapsed = start.elapsed();
        assert!(acc > 0.0);
        assert!(
            elapsed < std::time::Duration::from_secs(1),
            "1,000 draws of Binomial(1e9, 0.5) took {elapsed:?} (expected << 1s)"
        );

        // 4. Multinomial with N = 1_000_000_000 across K = 5 categories: instantaneous + accurate.
        let probs = [0.05, 0.15, 0.35, 0.449_999_99, 1e-8];
        let mut rng_mn = Substream::new(952, PhaseDomain::Production, 0, 0);
        let mn_start = std::time::Instant::now();
        let mut sums = [0.0_f64; 5];
        let n_mn_draws = 5_000usize;
        let n_trials = 1_000_000_000.0_f64;
        for _ in 0..n_mn_draws {
            let counts = sample_multinomial(&probs, n_trials, &mut rng_mn);
            assert_eq!(counts.len(), 5);
            let total: f64 = counts.iter().sum();
            assert_eq!(total, n_trials, "multinomial counts must sum exactly to N");
            for (i, &c) in counts.iter().enumerate() {
                assert!(c.is_finite() && c >= 0.0 && c.fract() == 0.0);
                sums[i] += c;
            }
        }
        let mn_elapsed = mn_start.elapsed();
        assert!(
            mn_elapsed < std::time::Duration::from_secs(2),
            "5,000 draws of Multinomial(1e9, K=5) took {mn_elapsed:?}"
        );
        for (i, &p) in probs.iter().enumerate() {
            let emp_mean = sums[i] / (n_mn_draws as f64);
            let exp_mean = n_trials * p;
            let se = (n_trials * p * (1.0 - p) / (n_mn_draws as f64)).sqrt();
            assert!(
                (emp_mean - exp_mean).abs() < 6.0 * se.max(1.0),
                "multinomial cat {i}: emp_mean={emp_mean}, exp_mean={exp_mean}, se={se}"
            );
        }

        // 5. [Astra R1 P1 #1] BTPE squeeze domain restriction: at (n=1000, p=0.03, m=30, cand=0),
        //    k = 30 >= npq/2 - 1 = 13.55; log_v = -27.564892 lies below the invalid squeeze
        //    t - rho = -27.277666 yet above the exact log-PMF ratio (-27.852120) and MUST be rejected.
        let n_sq = 1_000.0;
        let r_sq = 0.03;
        let q_sq = 1.0 - r_sq;
        let npq_sq = n_sq * r_sq * q_sq;
        let exact_ratio = binomial_ln_pmf_ratio(n_sq, r_sq, q_sq, 30.0, 0.0);
        assert!(
            (exact_ratio - (-27.852_120)).abs() < 1e-4,
            "unexpected exact log-PMF ratio: {exact_ratio}"
        );
        assert!(
            !btpe_accept_log_v(n_sq, r_sq, q_sq, npq_sq, 30.0, 0.0, -27.564_892),
            "BTPE must reject (n=1000, p=0.03, m=30, cand=0, log_v=-27.564892) outside squeeze domain"
        );
        assert!(
            btpe_accept_log_v(n_sq, r_sq, q_sq, npq_sq, 30.0, 0.0, exact_ratio - 1e-6),
            "BTPE must accept log_v strictly below exact log-PMF ratio"
        );

        // 6. [Astra R1 P1 #2] Dominant-category multinomial tail preservation at n = 2^53:
        //    category 2 has prob 2^-54 (expected count 0.5, P(c2 > 0) ≈ 39.35%) and must NOT
        //    be erased by `0.5 / (0.5 + 2^-54)` rounding to 1.0.
        let dom_probs = [
            0.499_999_999_999_999_94_f64,
            0.5_f64,
            5.551_115_123_125_783e-17,
        ];
        let n_max_mn = MAX_COUNT;
        let mut rng_dom = Substream::new(953, PhaseDomain::Production, 0, 0);
        let mut nonzero_cat2 = 0usize;
        let mut sum_cat2 = 0.0_f64;
        let draws_dom = 2_000usize;
        for _ in 0..draws_dom {
            let counts = sample_multinomial(&dom_probs, n_max_mn, &mut rng_dom);
            assert_eq!(counts.iter().sum::<f64>(), n_max_mn);
            if counts[2] > 0.0 {
                nonzero_cat2 += 1;
                sum_cat2 += counts[2];
            }
        }
        let emp_mean_cat2 = sum_cat2 / (draws_dom as f64);
        let emp_pos_frac = (nonzero_cat2 as f64) / (draws_dom as f64);
        assert!(
            nonzero_cat2 > 500 && (emp_mean_cat2 - 0.5).abs() < 0.08,
            "dominant-category multinomial erased rare tail cat 2: nonzero={nonzero_cat2}/{draws_dom} (frac={emp_pos_frac:.3}), mean={emp_mean_cat2:.4}"
        );
    }

    #[test]
    fn hostile_gate_p2_mv_nonfinite_mu_and_empty_matrix_fail_as_invalid() {
        let mut rng = Substream::new(960, PhaseDomain::Production, 0, 0);
        let vec_t = |xs: &[f64]| Tensor::from_f64(vec![DimId(0)], vec![xs.len()], xs);
        let mat_t =
            |k: usize, xs: &[f64]| Tensor::from_f64(vec![DimId(0), DimId(1)], vec![k, k], xs);
        let eye2 = mat_t(2, &[1.0, 0.0, 0.0, 1.0]);
        let empty_mat = mat_t(0, &[]);

        // Empty k == 0 matrix rejected up front by square_dim / covariance_factor / check_cholesky_factor.
        assert!(square_dim("matrix", &[]).is_err());
        assert!(covariance_factor(&[]).is_err());
        assert!(check_cholesky_factor(&[]).is_err());
        assert!(matches!(
            sample_dist_checked(
                DistFamily::MvNormal,
                &[vec_t(&[]), empty_mat.clone()],
                None,
                &mut rng,
                SourceSpan::SYNTHETIC,
            ),
            Err(SampleError::Invalid(_))
        ));

        // Non-finite `mu` rejected immediately as `SampleError::Invalid` (zero wasted retries).
        for bad_mu in [
            vec_t(&[f64::NAN, 0.0]),
            vec_t(&[f64::INFINITY, 0.0]),
            vec_t(&[0.0, f64::NEG_INFINITY]),
        ] {
            for fam in [
                DistFamily::MvNormal,
                DistFamily::MvNormalChol,
                DistFamily::MvNormalPrec,
            ] {
                assert!(
                    matches!(
                        sample_dist_checked(
                            fam,
                            &[bad_mu.clone(), eye2.clone()],
                            None,
                            &mut rng,
                            SourceSpan::SYNTHETIC,
                        ),
                        Err(SampleError::Invalid(_))
                    ),
                    "{fam:?} must reject non-finite mu as SampleError::Invalid"
                );
            }
            for fam in [DistFamily::MvStudentT, DistFamily::MvStudentTChol] {
                assert!(
                    matches!(
                        sample_dist_checked(
                            fam,
                            &[
                                Tensor::scalar(Scalar::Real(4.0)),
                                bad_mu.clone(),
                                eye2.clone()
                            ],
                            None,
                            &mut rng,
                            SourceSpan::SYNTHETIC,
                        ),
                        Err(SampleError::Invalid(_))
                    ),
                    "{fam:?} must reject non-finite mu as SampleError::Invalid"
                );
            }
        }
    }
}
