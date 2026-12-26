//! Scale-invariant, uncapped rank-normalized split-`Rhat` (Vehtari et al. 2021).
//!
//! Uses exact `all(x == x[0])` constancy detection so rescaling draws by `1e-200`
//! preserves exact finite `Rhat`. Distinct constant chains report `f64::INFINITY`
//! (`RhatStatus::DivergentConstantChains`); identical constant chains report `f64::NAN`
//! (`RhatStatus::UndefinedIdenticalConstants`).

use numenomics_core::result::RhatStatus;
use serde::{Deserialize, Serialize};

use crate::{is_exact_constant, median_pair, rank_normalize};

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
/// (`m` chains of length `n`, stored contiguously as `flat[c * n..(c + 1) * n]`).
#[allow(clippy::cast_precision_loss, clippy::float_cmp)]
fn split_rhat_raw(flat: &[f64], m: usize, n: usize) -> f64 {
    debug_assert_eq!(flat.len(), m * n);
    let m_f = m as f64;
    let n_f = n as f64;

    let mut chain_means = Vec::with_capacity(m);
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

/// Compute scale-invariant uncapped rank-normalized split-`Rhat` across `chains`.
///
/// Each element of `chains` is one chain of draws for a single parameter. All chains
/// must have equal length `>= 4` and at least `1` chain must be provided.
#[must_use]
#[allow(clippy::float_cmp)]
pub fn rank_split_rhat(chains: &[&[f64]]) -> RhatResult {
    if chains.is_empty() || chains[0].len() < 4 || chains.iter().any(|c| c.len() != chains[0].len())
    {
        return RhatResult {
            value: f64::NAN,
            rhat_bulk: f64::NAN,
            rhat_folded: f64::NAN,
            status: RhatStatus::InsufficientDraws,
        };
    }

    // Check for any NaN/Inf.
    if chains.iter().any(|c| c.iter().any(|x| !x.is_finite())) {
        return RhatResult {
            value: f64::NAN,
            rhat_bulk: f64::NAN,
            rhat_folded: f64::NAN,
            status: RhatStatus::InsufficientDraws,
        };
    }

    // Exact constancy check (NO epsilon threshold: 1e-200 rescaling stays finite!).
    let all_chains_constant = chains.iter().all(|c| is_exact_constant(c));
    if all_chains_constant {
        let first_val = chains[0][0];
        let all_identical = chains.iter().all(|c| c[0] == first_val);
        if all_identical {
            return RhatResult {
                value: f64::NAN,
                rhat_bulk: f64::NAN,
                rhat_folded: f64::NAN,
                status: RhatStatus::UndefinedIdenticalConstants,
            };
        }
        return RhatResult {
            value: f64::INFINITY,
            rhat_bulk: f64::INFINITY,
            rhat_folded: f64::INFINITY,
            status: RhatStatus::DivergentConstantChains,
        };
    }

    let n = chains[0].len();
    let half = n / 2;
    let second_start = n - half;
    let m = chains.len() * 2;

    // Flatten split draws directly for global rank normalization (dropping middle draw if odd).
    let mut flat = Vec::with_capacity(m * half);
    for ch in chains {
        flat.extend_from_slice(&ch[..half]);
        flat.extend_from_slice(&ch[second_start..]);
    }

    // 1. Bulk rank-normalized split-Rhat (flat layout, zero Vec<Vec<f64>> copies)
    let z_bulk = rank_normalize(&flat);
    let rhat_bulk = split_rhat_raw(&z_bulk, m, half);

    // 2. Folded rank-normalized split-Rhat on |x - median(x)|.
    // For even-length `flat`, `median = (lo + hi) / 2` where `(lo, hi)` are the two middle order
    // statistics, so `|lo - median| == |hi - median|` mathematically. Computing
    // `|(0.25 * x - 0.25 * lo) + (0.25 * x - 0.25 * hi)|` avoids rounding `(lo + hi) / 2`,
    // preserving that exact tie under arbitrary positive rescaling (e.g. `1e-200`) while also
    // preventing overflow on `±f64::MAX` via exact power-of-two scaling.
    let (med_lo, med_hi) = median_pair(&flat);
    let q_lo = med_lo * 0.25;
    let q_hi = med_hi * 0.25;
    for x in &mut flat {
        let qx = *x * 0.25;
        *x = ((qx - q_lo) + (qx - q_hi)).abs();
    }
    let z_folded = rank_normalize(&flat);
    let rhat_folded = split_rhat_raw(&z_folded, m, half);

    let value = if rhat_bulk.is_infinite() || rhat_folded.is_infinite() {
        f64::INFINITY
    } else if rhat_bulk.is_nan() && rhat_folded.is_nan() {
        f64::NAN
    } else if rhat_folded.is_nan() {
        rhat_bulk
    } else if rhat_bulk.is_nan() {
        rhat_folded
    } else {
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
