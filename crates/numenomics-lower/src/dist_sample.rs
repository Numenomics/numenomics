//! Deterministic Philox-seeded forward samplers for every generative [`DistFamily`],
//! shared by [`crate::PriorPredictive`], posterior prediction, and `emit` `*_rng` calls.

use crate::effects::outcome_to_string;
use numenomics_core::rng::Substream;
use numenomics_core::special::{HALF_LN_2PI, lgamma, log_diff_exp};
use numenomics_model::{DistFamily, FaultKind, Outcome, SourceSpan};
use numenomics_ref::math::{cholesky_lower, log_sum_exp, scalar_interval_log_prob, sigmoid};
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
            vec![mu + sigma * sample_student_t(nu, rng)]
        }
        DistFamily::HalfStudentT => {
            let (nu, sigma) = (positive(0, "degrees of freedom")?, positive(1, "scale")?);
            vec![(sigma * sample_student_t(nu, rng)).abs()]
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
            )]
        }
        DistFamily::InvGamma => {
            let gamma = sample_gamma(positive(0, "shape")?, positive(1, "scale")?, rng);
            vec![1.0 / gamma.max(1e-300)]
        }
        DistFamily::Beta => {
            let x = sample_gamma(positive(0, "first shape")?, 1.0, rng);
            let y = sample_gamma(positive(1, "second shape")?, 1.0, rng);
            vec![x / (x + y)]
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
        DistFamily::Pareto => {
            let (m, alpha) = (positive(0, "scale")?, positive(1, "shape")?);
            let u = rng.uniform_f64();
            let x = m * (-u.ln() / alpha).exp();
            if !x.is_finite() || x <= m {
                return Err(SampleError::Numerical(format!(
                    "`pareto` drew boundary value {x} (outside open ({m}, +inf))"
                )));
            }
            vec![x]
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
            if cuts.iter().any(|c| !c.is_finite()) || cuts.windows(2).any(|w| w[0] >= w[1]) {
                return Err(SampleError::Invalid(format!(
                    "`ordered_logistic` needs finite, increasing cutpoints, got {cuts:?}"
                )));
            }
            let u = rng.uniform_f64_half_open();
            let category = cuts.iter().take_while(|&&cut| u >= sigmoid(cut - eta));
            #[allow(clippy::cast_precision_loss)]
            {
                vec![category.count() as f64]
            }
        }
        DistFamily::Categorical => {
            let probs = vector_arg(family, args, 0, site).map_err(SampleError::Invalid)?;
            let total: f64 = probs.iter().sum();
            if !probs.iter().all(|&p| p >= 0.0) || (total - 1.0).abs() > 1e-6 {
                return Err(SampleError::Invalid(format!(
                    "`categorical` needs probabilities that sum to 1, got {probs:?}"
                )));
            }
            vec![sample_category(&probs, rng)]
        }
        DistFamily::CategoricalLogit => {
            let logits = vector_arg(family, args, 0, site).map_err(SampleError::Invalid)?;
            let total = log_sum_exp(&logits);
            if !total.is_finite() {
                return Err(SampleError::Invalid(format!(
                    "`categorical_logit` needs finite logits, got {logits:?}"
                )));
            }
            let probs: Vec<f64> = logits.iter().map(|l| (l - total).exp()).collect();
            vec![sample_category(&probs, rng)]
        }
        DistFamily::Dirichlet => {
            let alphas = vector_arg(family, args, 0, site).map_err(SampleError::Invalid)?;
            if !alphas.iter().all(|&a| a.is_finite() && a > 0.0) {
                return Err(SampleError::Invalid(format!(
                    "`dirichlet` needs finite concentrations > 0, got {alphas:?}"
                )));
            }
            let mut gs: Vec<f64> = alphas.iter().map(|&a| sample_gamma(a, 1.0, rng)).collect();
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
        DistFamily::LkjCorrChol => {
            let eta = sarg(0)?;
            let dim = event_shape
                .and_then(|s| (s.len() == 2 && s[0] == s[1]).then_some(s[0]))
                .ok_or_else(|| {
                    SampleError::Invalid(
                        "lkj_corr_chol requires a square [K, K] target variable".to_owned(),
                    )
                })?;
            sample_lkj_corr_chol(dim, eta, rng).map_err(SampleError::Invalid)?
        }
        other => {
            return Err(SampleError::Invalid(format!(
                "sampling from `{}` is not supported",
                other.as_str()
            )));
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
    if family == DistFamily::Beta && draw.iter().any(|&v| v <= 0.0 || v >= 1.0) {
        return Err(SampleError::Numerical(format!(
            "`beta` drew boundary value {:?} (outside open (0, 1))",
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

fn sample_student_t(nu: f64, rng: &mut Substream) -> f64 {
    let z = rng.normal_f64();
    let g = sample_gamma(0.5 * nu, 0.5, rng);
    z / (g / nu).sqrt()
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

fn sample_binomial(trials: f64, p: f64, rng: &mut Substream) -> f64 {
    let mut done = 0.0;
    let mut successes = 0.0;
    while done < trials {
        done += 1.0;
        if rng.uniform_f64_half_open() < p {
            successes += 1.0;
        }
    }
    successes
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
        let gamma_a = sample_gamma(shape_a, 1.0, rng);
        let gamma_b = sample_gamma(shape_b, 1.0, rng);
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

/// Dimension of a square matrix of finite entries in row-major order.
fn square_dim(what: &str, matrix: &[f64]) -> Result<usize, String> {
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
    let d = if mu.len() == 1 {
        chol.len().isqrt()
    } else {
        mu.len()
    };
    if chol.len() != d * d {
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

/// Marsaglia-Tsang sampler for `Gamma(shape, rate)`.
#[allow(clippy::many_single_char_names)]
fn sample_gamma(shape: f64, rate: f64, rng: &mut Substream) -> f64 {
    if shape < 1.0 {
        let g = sample_gamma(shape + 1.0, 1.0, rng);
        let u = rng.uniform_f64_half_open().max(1e-300);
        return g * u.powf(1.0 / shape) / rate;
    }
    let d = shape - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let x = rng.normal_f64();
        let v = (1.0 + c * x).powi(3);
        if v <= 0.0 {
            continue;
        }
        let u = rng.uniform_f64_half_open();
        let x2 = x * x;
        if u < 1.0 - 0.0331 * x2 * x2 {
            return d * v / rate;
        }
        if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
            return d * v / rate;
        }
    }
}

/// Largest count whose neighbours are all exact in `f64`.
const MAX_COUNT: f64 = 9_007_199_254_740_992.0;

/// Exact sampler for `Poisson(rate)`: multiplication of uniforms below rate 10, otherwise
/// the transformed rejection algorithm PTRS (Hörmann 1993, "The transformed rejection
/// method for generating Poisson random variables").
fn sample_poisson(rate: f64, rng: &mut Substream) -> Result<f64, String> {
    if !(0.0..=MAX_COUNT).contains(&rate) {
        return Err(format!(
            "a Poisson draw needs a rate in [0, 2^53], got {rate}"
        ));
    }
    if rate < 10.0 {
        let limit = (-rate).exp();
        let mut count = 0.0;
        let mut product = rng.uniform_f64_half_open();
        while product > limit {
            count += 1.0;
            product *= rng.uniform_f64_half_open();
        }
        return Ok(count);
    }
    let b = 0.931 + 2.53 * rate.sqrt();
    let a = -0.059 + 0.024_83 * b;
    let inv_alpha = 1.1239 + 1.1328 / (b - 3.4);
    let v_r = 0.9277 - 3.6224 / (b - 2.0);
    loop {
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
        loop {
            ej *= v2;
            denom += 2.0;
            let next = s + ej / denom;
            if next.to_bits() == s.to_bits() {
                return s;
            }
            s = next;
        }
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

/// Gamma-Poisson mixture sampler for `NegBinomial2(mu, phi)`.
fn sample_neg_binomial_2(mu: f64, phi: f64, rng: &mut Substream) -> Result<f64, String> {
    if mu == 0.0 {
        return Ok(0.0);
    }
    sample_poisson(sample_gamma(phi, phi / mu, rng), rng)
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
        assert_eq!(
            invert(DistFamily::Gamma, (Some(100.0), Some(101.0))),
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
}
