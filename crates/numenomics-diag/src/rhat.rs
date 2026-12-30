//! Scale-invariant, uncapped rank-normalized split-`Rhat` (Vehtari et al. 2021).
//!
//! Uses exact `all(x == x[0])` constancy detection so rescaling draws by `1e-200`
//! preserves exact finite `Rhat`. Distinct constant chains report `f64::INFINITY`
//! (`RhatStatus::DivergentConstantChains`); identical constant chains report `f64::NAN`
//! (`RhatStatus::UndefinedIdenticalConstants`).

use numenomics_core::result::RhatStatus;
use serde::{Deserialize, Serialize};

use numenomics_core::stats::median_pair;

use crate::rank_normalize;
use crate::split::{SplitDraws, split_into};

/// Result of computing uncapped rank-normalized split-`Rhat`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RhatResult {
    /// Uncapped `max(rhat_bulk, rhat_folded)`, or `f64::INFINITY` / `f64::NAN` for constant cases.
    pub value: f64,
    /// Bulk rank-normalized split-`Rhat`.
    pub rhat_bulk: f64,
    /// Folded rank-normalized split-`Rhat`.
    pub rhat_folded: f64,
    /// Structured status classification.
    pub status: RhatStatus,
}

/// Classic split-`Rhat` on flat row-major equal-length split chains
/// (`m` chains of length `n`, stored contiguously as `flat[c * n..(c + 1) * n]`),
/// reusing `chain_means` scratch to avoid heap allocations.
#[allow(clippy::cast_precision_loss, clippy::float_cmp)]
pub(crate) fn split_rhat_raw_with_scratch(
    flat: &[f64],
    m: usize,
    n: usize,
    chain_means: &mut Vec<f64>,
) -> f64 {
    debug_assert_eq!(flat.len(), m * n);
    let m_f = m as f64;
    let n_f = n as f64;

    chain_means.clear();
    if chain_means.capacity() < m {
        chain_means.reserve(m);
    }
    let mut sum_vars = 0.0;

    for ch in flat.chunks_exact(n) {
        let mean = ch.iter().sum::<f64>() / n_f;
        let var = ch.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / (n_f - 1.0);
        chain_means.push(mean);
        sum_vars += var;
    }

    let grand_mean = chain_means.iter().sum::<f64>() / m_f;
    let b = n_f
        * chain_means
            .iter()
            .map(|&mu| (mu - grand_mean) * (mu - grand_mean))
            .sum::<f64>()
        / (m_f - 1.0);
    let w = sum_vars / m_f;

    if w == 0.0 {
        if b == 0.0 {
            return f64::NAN;
        }
        return f64::INFINITY;
    }

    let var_hat = ((n_f - 1.0) / n_f) * w + (1.0 / n_f) * b;
    (var_hat / w).sqrt()
}

/// Classic split-`Rhat` on flat row-major equal-length split chains
/// (`m` chains of length `n`, stored contiguously as `flat[c * n..(c + 1) * n]`).
fn split_rhat_raw(flat: &[f64], m: usize, n: usize) -> f64 {
    let mut chain_means = Vec::with_capacity(m);
    split_rhat_raw_with_scratch(flat, m, n, &mut chain_means)
}

/// Compute scale-invariant uncapped rank-normalized split-`Rhat` across `chains`.
///
/// Each element of `chains` is one chain of draws for a single parameter. All chains
/// must have equal length `>= 4` and at least `1` chain must be provided.
#[must_use]
pub fn rank_split_rhat(chains: &[&[f64]]) -> RhatResult {
    match SplitDraws::new(chains) {
        Ok(split) => split_rhat(chains, &split),
        Err(status) => undefined(status),
    }
}

/// [`rank_split_rhat`] and [`bulk_ess`](crate::ess::bulk_ess) for the price of one ranking.
#[must_use]
pub fn rank_split_rhat_and_bulk_ess(chains: &[&[f64]]) -> (RhatResult, f64) {
    match SplitDraws::new(chains) {
        Ok(split) => (split_rhat(chains, &split), split.bulk_ess()),
        Err(status) => (undefined(status), 0.0),
    }
}

/// Result for chains that have no finite `Rhat`.
pub(crate) fn undefined(status: RhatStatus) -> RhatResult {
    let value = if status == RhatStatus::DivergentConstantChains {
        f64::INFINITY
    } else {
        f64::NAN
    };
    RhatResult {
        value,
        rhat_bulk: value,
        rhat_folded: value,
        status,
    }
}

fn split_rhat(chains: &[&[f64]], split: &SplitDraws) -> RhatResult {
    let rhat_bulk = split_rhat_raw(&split.scores, split.m, split.n);

    // Folded draws `|x - median|`, with the median over all draws, as in `posterior`.
    // With an even count, the median is `(lo + hi) / 2` for the two middle order statistics, so
    // `|lo - median| == |hi - median|` mathematically. `|(x/4 - lo/4) + (x/4 - hi/4)|` never
    // rounds `(lo + hi) / 2`: that keeps the tie under any positive rescaling (e.g. `1e-200`),
    // and the exact power-of-two scaling prevents overflow on `±f64::MAX`.
    let (lo, hi) = if chains[0].len().is_multiple_of(2) {
        split.middle
    } else {
        // The draws are finite and there are some, or `split` would not exist.
        median_pair(&mut chains.concat()).unwrap_or((f64::NAN, f64::NAN))
    };
    let (lo, hi) = (lo * 0.25, hi * 0.25);
    let mut folded = Vec::with_capacity(split.scores.len());
    split_into(&mut folded, chains, |x| {
        let x = x * 0.25;
        ((x - lo) + (x - hi)).abs()
    });
    let rhat_folded = split_rhat_raw(&rank_normalize(&folded).0, split.m, split.n);

    let value = if rhat_bulk.is_infinite() || rhat_folded.is_infinite() {
        f64::INFINITY
    } else {
        // `max` ignores a NaN on either side.
        rhat_bulk.max(rhat_folded)
    };
    let status = if value.is_infinite() {
        RhatStatus::DivergentConstantChains
    } else if value.is_nan() {
        RhatStatus::UndefinedIdenticalConstants
    } else {
        RhatStatus::Finite
    };
    RhatResult {
        value,
        rhat_bulk,
        rhat_folded,
        status,
    }
}
