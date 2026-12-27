//! Deterministic Philox-seeded forward samplers for every generative [`DistFamily`],
//! shared by [`crate::PriorPredictive`], posterior prediction, and `emit` `*_rng` calls.

use crate::effects::outcome_to_string;
use numenomics_core::rng::Substream;
use numenomics_model::{DistFamily, SourceSpan};
use numenomics_ref::math::{cholesky_lower, log_sum_exp, sigmoid};
use numenomics_ref::tensor::Tensor;
use std::f64::consts::PI;

/// Draws one event from `family(args...)`.
///
/// `target_shape` is the shape of the variable being sampled; only `lkj_corr_chol`,
/// whose arguments do not determine its dimension, reads it.
///
/// # Errors
/// Returns an error string on missing/non-scalar arguments, an invalid scale matrix, or a
/// family without a generative sampler.
#[allow(clippy::too_many_lines)]
pub(crate) fn sample_dist(
    family: DistFamily,
    args: &[Tensor],
    target_shape: Option<&[usize]>,
    rng: &mut Substream,
    site: SourceSpan,
) -> Result<Vec<f64>, String> {
    let sarg = |i: usize| -> Result<f64, String> {
        args.get(i)
            .ok_or_else(|| format!("missing arg {i} for {}", family.as_str()))?
            .to_scalar(site)
            .and_then(|s| s.as_f64(site))
            .map_err(outcome_to_string)
    };

    match family {
        DistFamily::Normal => Ok(vec![sarg(0)? + sarg(1)? * rng.normal_f64()]),
        DistFamily::HalfNormal => Ok(vec![(sarg(0)? * rng.normal_f64()).abs()]),
        DistFamily::StudentT => {
            let (nu, mu, sigma) = (sarg(0)?, sarg(1)?, sarg(2)?);
            let z = rng.normal_f64();
            let g = sample_gamma(0.5 * nu, 0.5, rng);
            Ok(vec![mu + sigma * z / (g / nu).sqrt()])
        }
        DistFamily::HalfStudentT => {
            let (nu, sigma) = (sarg(0)?, sarg(1)?);
            let z = rng.normal_f64();
            let g = sample_gamma(0.5 * nu, 0.5, rng);
            Ok(vec![(sigma * z / (g / nu).sqrt()).abs()])
        }
        DistFamily::Cauchy => {
            let u = rng.uniform_f64_half_open().clamp(1e-12, 1.0 - 1e-12);
            Ok(vec![sarg(0)? + sarg(1)? * (PI * (u - 0.5)).tan()])
        }
        DistFamily::HalfCauchy => {
            let u = rng.uniform_f64_half_open().clamp(1e-12, 1.0 - 1e-12);
            Ok(vec![(sarg(0)? * (PI * (u - 0.5)).tan()).abs()])
        }
        DistFamily::Exponential => {
            let rate = sarg(0)?;
            let u = (1.0 - rng.uniform_f64_half_open()).max(1e-15);
            Ok(vec![-u.ln() / rate])
        }
        DistFamily::Gamma => Ok(vec![sample_gamma(sarg(0)?, sarg(1)?, rng)]),
        DistFamily::InvGamma => Ok(vec![
            1.0 / sample_gamma(sarg(0)?, sarg(1)?, rng).max(1e-300),
        ]),
        DistFamily::Beta => {
            let x = sample_gamma(sarg(0)?, 1.0, rng);
            let y = sample_gamma(sarg(1)?, 1.0, rng);
            Ok(vec![x / (x + y)])
        }
        DistFamily::Uniform => {
            let (lo, hi) = (sarg(0)?, sarg(1)?);
            Ok(vec![lo + (hi - lo) * rng.uniform_f64_half_open()])
        }
        DistFamily::LogNormal => Ok(vec![(sarg(0)? + sarg(1)? * rng.normal_f64()).exp()]),
        DistFamily::Bernoulli => {
            let p = sarg(0)?;
            Ok(vec![if rng.uniform_f64_half_open() < p {
                1.0
            } else {
                0.0
            }])
        }
        DistFamily::BernoulliLogit => {
            let p = sigmoid(sarg(0)?);
            Ok(vec![if rng.uniform_f64_half_open() < p {
                1.0
            } else {
                0.0
            }])
        }
        DistFamily::Binomial => {
            let (n, p) = (sarg(0)?, sarg(1)?);
            #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
            let trials = n.round() as usize;
            let mut k = 0usize;
            for _ in 0..trials {
                if rng.uniform_f64_half_open() < p {
                    k += 1;
                }
            }
            #[allow(clippy::cast_precision_loss)]
            Ok(vec![k as f64])
        }
        DistFamily::BinomialLogit => {
            let (n, p) = (sarg(0)?, sigmoid(sarg(1)?));
            #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
            let trials = n.round() as usize;
            let mut k = 0usize;
            for _ in 0..trials {
                if rng.uniform_f64_half_open() < p {
                    k += 1;
                }
            }
            #[allow(clippy::cast_precision_loss)]
            Ok(vec![k as f64])
        }
        DistFamily::Poisson =>
        {
            #[allow(clippy::cast_precision_loss)]
            Ok(vec![sample_poisson(sarg(0)?, rng) as f64])
        }
        DistFamily::PoissonLog =>
        {
            #[allow(clippy::cast_precision_loss)]
            Ok(vec![sample_poisson(sarg(0)?.exp(), rng) as f64])
        }
        DistFamily::NegBinomial2 => {
            let mu = sarg(0)?;
            let phi = sarg(1)?;
            Ok(vec![sample_neg_binomial_2(mu, phi, rng)])
        }
        DistFamily::NegBinomial2Log => {
            let mu = sarg(0)?.exp();
            let phi = sarg(1)?;
            Ok(vec![sample_neg_binomial_2(mu, phi, rng)])
        }
        DistFamily::Laplace => {
            let loc = sarg(0)?;
            let scale = sarg(1)?;
            let centered = rng.uniform_f64_half_open() - 0.5;
            let draw =
                loc - scale * centered.signum() * (1.0 - 2.0 * centered.abs()).max(1e-15).ln();
            Ok(vec![draw])
        }
        DistFamily::OrderedLogistic => {
            let eta = sarg(0)?;
            let cuts = args
                .get(1)
                .ok_or_else(|| "missing cutpoints arg for ordered_logistic".to_owned())?
                .to_f64_vec(site)
                .map_err(outcome_to_string)?;
            let draw = rng.uniform_f64_half_open();
            for (cat, &cut) in cuts.iter().enumerate() {
                if draw < sigmoid(cut - eta) {
                    #[allow(clippy::cast_precision_loss)]
                    return Ok(vec![cat as f64]);
                }
            }
            #[allow(clippy::cast_precision_loss)]
            Ok(vec![cuts.len() as f64])
        }
        DistFamily::Categorical => {
            let probs = args[0].to_f64_vec(site).map_err(outcome_to_string)?;
            let u = rng.uniform_f64_half_open();
            let mut acc = 0.0_f64;
            for (k, &p) in probs.iter().enumerate() {
                acc += p;
                if u < acc {
                    #[allow(clippy::cast_precision_loss)]
                    return Ok(vec![k as f64]);
                }
            }
            #[allow(clippy::cast_precision_loss)]
            Ok(vec![(probs.len().saturating_sub(1)) as f64])
        }
        DistFamily::CategoricalLogit => {
            let logits = args[0].to_f64_vec(site).map_err(outcome_to_string)?;
            let lse = log_sum_exp(&logits);
            let u = rng.uniform_f64_half_open();
            let mut acc = 0.0_f64;
            for (k, &l) in logits.iter().enumerate() {
                acc += (l - lse).exp();
                if u < acc {
                    #[allow(clippy::cast_precision_loss)]
                    return Ok(vec![k as f64]);
                }
            }
            #[allow(clippy::cast_precision_loss)]
            Ok(vec![(logits.len().saturating_sub(1)) as f64])
        }
        DistFamily::Dirichlet => {
            let alphas = args[0].to_f64_vec(site).map_err(outcome_to_string)?;
            let mut gs: Vec<f64> = alphas.iter().map(|&a| sample_gamma(a, 1.0, rng)).collect();
            let sum: f64 = gs.iter().sum();
            for v in &mut gs {
                *v /= sum;
            }
            Ok(gs)
        }
        DistFamily::MvNormal => {
            let mu = args[0].to_f64_vec(site).map_err(outcome_to_string)?;
            let cov = args[1].to_f64_vec(site).map_err(outcome_to_string)?;
            let chol = cholesky_lower(cov.len().isqrt(), &cov)
                .ok_or_else(|| "MvNormal covariance is not positive definite".to_owned())?;
            sample_mv_normal_chol(&mu, &chol, rng)
        }
        DistFamily::MvNormalChol => {
            let mu = args[0].to_f64_vec(site).map_err(outcome_to_string)?;
            let chol = args[1].to_f64_vec(site).map_err(outcome_to_string)?;
            sample_mv_normal_chol(&mu, &chol, rng)
        }
        DistFamily::LkjCorrChol => {
            let eta = sarg(0)?;
            let dim = target_shape
                .and_then(|s| (s.len() == 2 && s[0] == s[1]).then_some(s[0]))
                .ok_or_else(|| {
                    "lkj_corr_chol requires a square [K, K] target variable".to_owned()
                })?;
            sample_lkj_corr_chol(dim, eta, rng)
        }
        other => Err(format!(
            "sampling from `{}` is not supported",
            other.as_str()
        )),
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

/// Knuth / transformed rejection sampler for `Poisson(lambda)`.
fn sample_poisson(lambda: f64, rng: &mut Substream) -> u64 {
    if lambda <= 0.0 {
        return 0;
    }
    if lambda < 30.0 {
        let l = (-lambda).exp();
        let mut k = 0_u64;
        let mut p = 1.0_f64;
        loop {
            k += 1;
            p *= rng.uniform_f64_half_open();
            if p <= l {
                return k - 1;
            }
        }
    }
    // Normal approximation fallback for very large lambda in prior predictive checks.
    let draw = lambda + lambda.sqrt() * rng.normal_f64();
    #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
    {
        draw.max(0.0).round() as u64
    }
}

/// Gamma-Poisson mixture sampler for `NegBinomial2(mu, phi)`.
fn sample_neg_binomial_2(mu: f64, phi: f64, rng: &mut Substream) -> f64 {
    if !mu.is_finite() || mu <= 0.0 || !phi.is_finite() || phi <= 0.0 {
        return 0.0;
    }
    let lambda = sample_gamma(phi, phi / mu, rng);
    #[allow(clippy::cast_precision_loss)]
    {
        sample_poisson(lambda, rng) as f64
    }
}
