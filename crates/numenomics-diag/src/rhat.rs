//! Scale-invariant, uncapped rank-normalized split-`Rhat` (Vehtari et al. 2021).
//!
//! Uses exact `all(x == x[0])` constancy detection so rescaling draws by `1e-200`
//! preserves exact finite `Rhat`. Distinct constant chains report `f64::INFINITY`
//! (`RhatStatus::DivergentConstantChains`); identical constant chains report `f64::NAN`
//! (`RhatStatus::UndefinedIdenticalConstants`).

use numenomics_core::result::RhatStatus;
use serde::{Deserialize, Serialize};

use crate::DiagWorkspace;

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
pub(crate) fn split_rhat_raw(flat: &[f64], m: usize, n: usize, chain_means: &mut Vec<f64>) -> f64 {
    debug_assert_eq!(flat.len(), m * n);
    let m_f = m as f64;
    let n_f = n as f64;

    chain_means.clear();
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
pub fn rank_split_rhat(chains: &[&[f64]]) -> RhatResult {
    let n_draws = chains.first().map_or(0, |c| c.len());
    let mut ws = DiagWorkspace::new(chains.len(), n_draws);
    ws.rank_split_rhat(chains)
}
