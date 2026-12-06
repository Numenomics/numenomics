//! Scale-invariant, uncapped rank-normalized split-`Rhat` (Vehtari et al. 2021).
//!
//! Uses exact `all(x == x[0])` constancy detection so rescaling draws by `1e-200`
//! preserves exact finite `Rhat`. Distinct constant chains report `f64::INFINITY`
//! (`RhatStatus::DivergentConstantChains`); identical constant chains report `f64::NAN`
//! (`RhatStatus::UndefinedIdenticalConstants`).

use numenomics_core::result::RhatStatus;
use serde::{Deserialize, Serialize};

use crate::{is_exact_constant, median, rank_normalize};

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

/// Split each chain in half (dropping the middle draw if odd length) into `2 * M` chains of length `S`.
fn split_chains<'a>(chains: &'a [&'a [f64]]) -> Vec<&'a [f64]> {
    let n = chains[0].len();
    let half = n / 2;
    let second_start = n - half;
    let mut out = Vec::with_capacity(chains.len() * 2);
    for chain in chains {
        out.push(&chain[..half]);
        out.push(&chain[second_start..]);
    }
    out
}

/// Classic split-`Rhat` on already-transformed equal-length split chains.
#[allow(clippy::cast_precision_loss, clippy::float_cmp)]
fn split_rhat_raw(split: &[Vec<f64>]) -> f64 {
    let m = split.len();
    let n = split[0].len();
    let m_f = m as f64;
    let n_f = n as f64;

    let mut chain_means = Vec::with_capacity(m);
    let mut chain_vars = Vec::with_capacity(m);

    for ch in split {
        let mean = ch.iter().sum::<f64>() / n_f;
        let var = ch.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / (n_f - 1.0);
        chain_means.push(mean);
        chain_vars.push(var);
    }

    let grand_mean = chain_means.iter().sum::<f64>() / m_f;
    let b = n_f
        * chain_means
            .iter()
            .map(|&mu| (mu - grand_mean) * (mu - grand_mean))
            .sum::<f64>()
        / (m_f - 1.0);
    let w = chain_vars.iter().sum::<f64>() / m_f;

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

    let splits = split_chains(chains);
    let m = splits.len();
    let s = splits[0].len();

    // Flatten split draws for global rank normalization.
    let mut flat = Vec::with_capacity(m * s);
    for ch in &splits {
        flat.extend_from_slice(ch);
    }

    // 1. Bulk rank-normalized split-Rhat
    let z_bulk = rank_normalize(&flat);
    let bulk_chains: Vec<Vec<f64>> = (0..m).map(|i| z_bulk[i * s..(i + 1) * s].to_vec()).collect();
    let rhat_bulk = split_rhat_raw(&bulk_chains);

    // 2. Folded rank-normalized split-Rhat on |x - median(x)|.
    // Scale both terms by 0.5 before subtracting so extreme finite inputs (f64::MAX / -f64::MAX)
    // never overflow to INFINITY; rank order is strictly preserved under positive scaling.
    let med = median(&flat);
    let half_med = med * 0.5;
    let folded_flat: Vec<f64> = flat.iter().map(|&x| (x * 0.5 - half_med).abs()).collect();
    let z_folded = rank_normalize(&folded_flat);
    let folded_chains: Vec<Vec<f64>> = (0..m)
        .map(|i| z_folded[i * s..(i + 1) * s].to_vec())
        .collect();
    let rhat_folded = split_rhat_raw(&folded_chains);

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
