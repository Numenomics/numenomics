//! Reproducible task families. Each task draws one latent coefficient vector
//! and new observation noise per event, with separate Philox addresses for
//! design, parameters and measurement noise.
use super::{BankCandidate, Context, PhaseDomain, Query, Substream, TrainingTask, VisibleSpec, nn};
use numenomics_core::simd::dot;
use std::f64::consts::TAU;

fn stream(seed: u64, chain: u32) -> Substream {
    Substream::new(seed, PhaseDomain::Pilot, chain, 0)
}

fn task(
    seed: u64,
    spec: VisibleSpec,
    design: Vec<Vec<f64>>,
    n: usize,
    actual: usize,
) -> TrainingTask {
    let mut latent = stream(seed, 1);
    let mut noise = stream(seed, 2);
    let sd = spec
        .known_noise_sd
        .unwrap_or_else(|| (spec.nig_b0 / nn::sample_gamma(spec.nig_a0, &mut latent)).sqrt());
    let beta: Vec<_> = (0..spec.feature_dim)
        .map(|i| {
            let precision = spec.prior_precision_diag.get(i).copied().unwrap_or(1.);
            spec.prior_mean.get(i).copied().unwrap_or(0.)
                + sd * latent.normal_f64() / precision.sqrt()
        })
        .collect();
    let mut context = Context::default();
    let mut queries = vec![];
    let mut outcomes = vec![];
    for (i, x) in design.into_iter().enumerate() {
        let row = spec.bank_candidates.get(actual).map_or(&x, |h| {
            if i < n {
                &h.context_features[i]
            } else {
                &h.query_features[i - n]
            }
        });
        let y = dot(&beta, row) + sd * noise.normal_f64();
        if i < n {
            context.features.push(x);
            context.outcomes.push(y);
            context.timestamps.push(i as f64);
        } else {
            let mut query = Query::new(x);
            query.timestamp = i as f64;
            query.event_id = Some(i as u64);
            queries.push(query);
            outcomes.push(y);
        }
    }
    TrainingTask {
        spec,
        context,
        queries,
        outcomes,
    }
}

/// NIG regression with an intercept, three Gaussian predictors and four
/// held-out rows. The last two are extrapolating sign reversals.
#[must_use]
pub fn nig(seed: u64) -> TrainingTask {
    let mut rng = stream(seed, 0);
    let mut design: Vec<Vec<f64>> = (0..34)
        .map(|_| vec![1., rng.normal_f64(), rng.normal_f64(), rng.normal_f64()])
        .collect();
    design.push(vec![1., 3., 1., -2.]);
    design.push(vec![1., -3., -1., 2.]);
    task(
        seed,
        VisibleSpec {
            feature_dim: 4,
            ..VisibleSpec::default()
        },
        design,
        32,
        0,
    )
}

fn candidate(rows: &[Vec<f64>], n: usize, weight: f64, warp_params: Vec<f64>) -> BankCandidate {
    BankCandidate {
        prior_weight: weight,
        context_features: rows[..n].to_vec(),
        query_features: rows[n..].to_vec(),
        warp_params,
        ..BankCandidate::default()
    }
}

fn regression_prior(mean: Vec<f64>) -> VisibleSpec {
    VisibleSpec {
        feature_dim: mean.len(),
        prior_mean: mean,
        nig_a0: 3.,
        nig_b0: 0.5,
        ..VisibleSpec::default()
    }
}

/// Bimodal Bayesian model averaging, a shared hidden sign on a quadratic
/// term, and a nonzero prior mean that makes the two designs distinguishable.
#[must_use]
pub fn bimodal_bma(seed: u64) -> TrainingTask {
    let mut rng = stream(seed, 0);
    let design: Vec<_> = (0..16)
        .map(|_| 0.4 * rng.uniform_f64() - 0.2)
        .chain([-1.5, 1.5, -2., 2.])
        .map(|x| vec![1., x, x * x])
        .collect();
    let mut spec = regression_prior(vec![0., 0., 1.]);
    spec.prior_precision_diag = vec![1., 1., 25.];
    for sign in [-1., 1.] {
        let rows: Vec<_> = design.iter().map(|x| vec![1., x[1], sign * x[2]]).collect();
        spec.bank_candidates
            .push(candidate(&rows, 16, 0.5, vec![sign]));
    }
    task(
        seed,
        spec,
        design,
        16,
        usize::from(stream(seed, 3).uniform_f64() < 0.5),
    )
}

fn hill(spend: &[[f64; 2]], t: usize, channel: usize, decay: f64, half: f64) -> f64 {
    let mut total = 0.;
    let mut mass = 0.;
    let mut weight = 1.;
    for lag in 0..=8 {
        total += weight * spend[t - lag][channel];
        mass += weight;
        weight *= decay;
    }
    let adstock = total / mass;
    adstock / (adstock + half)
}

/// Noisy sales forecast under a 20% spend increase for four weeks. Calling
/// with the same seed and `false` pairs latent coefficients and shocks across
/// policies. The 16 designs share an eight-week warmup and 104 observed weeks.
#[must_use]
pub fn adstock_hill(seed: u64, increase: bool) -> TrainingTask {
    let mut rng = stream(seed, 0);
    let spend: Vec<[f64; 2]> = (0..124)
        .map(|t| {
            let common = 0.3 * (TAU * f64::from(t) / 52.).sin();
            let mut row = std::array::from_fn(|_| (common + 0.4 * rng.normal_f64()).exp());
            if increase && (112..116).contains(&t) {
                row[0] *= 1.2;
            }
            row
        })
        .collect();
    let design: Vec<_> = (8_usize..124)
        .map(|t| {
            let time = (t - 8) as f64 / 52.;
            vec![
                1.,
                time,
                (TAU * time).sin(),
                (TAU * time).cos(),
                spend[t][0],
                spend[t][1],
            ]
        })
        .collect();
    let mut spec = regression_prior(vec![0., 0., 0., 0., 1., 1.]);
    let warps = [(0.25, 0.6), (0.25, 1.4), (0.75, 0.6), (0.75, 1.4)];
    for (d0, k0) in warps {
        for (d1, k1) in warps {
            let mut rows = design.clone();
            for (i, row) in rows.iter_mut().enumerate() {
                row[4] = hill(&spend, i + 8, 0, d0, k0);
                row[5] = hill(&spend, i + 8, 1, d1, k1);
            }
            spec.bank_candidates
                .push(candidate(&rows, 104, 1. / 16., vec![d0, k0, d1, k1]));
        }
    }
    task(
        seed,
        spec,
        design,
        104,
        (stream(seed, 3).next_u32() & 15) as usize,
    )
}

/// Retrospective interrupted time series. Only the pre-period responses and
/// unaffected donors are visible. The labels are the untreated counterfactual.
#[must_use]
pub fn its(seed: u64) -> TrainingTask {
    let mut rng = stream(seed, 0);
    let mut donors = [0.; 4];
    let design = (0..76)
        .map(|t| {
            for v in &mut donors {
                *v = 0.6 * *v + rng.normal_f64();
            }
            let time = f64::from(t);
            let phase = TAU * time / 12.;
            let mut row = vec![1., time / 64., phase.sin(), phase.cos()];
            row.extend(donors);
            row
        })
        .collect();
    let spec = VisibleSpec {
        feature_dim: 8,
        known_noise_sd: Some(0.4),
        prior_precision_diag: vec![0.4_f64.powi(2); 8],
        ..VisibleSpec::default()
    };
    task(seed, spec, design, 64, 0)
}
