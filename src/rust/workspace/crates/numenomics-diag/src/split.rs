//! Validated, split and rank-normalized draws: the shared first half of R-hat and ESS.

use numenomics_core::result::RhatStatus;

use crate::ess::split_chain_ess;
use crate::{is_exact_constant, rank_normalize};

/// Write both halves of every chain into `out`, mapped by `f`. An odd length drops the middle draw.
pub(crate) fn split_into(out: &mut Vec<f64>, chains: &[&[f64]], f: impl Fn(f64) -> f64) {
    out.clear();
    for chain in chains {
        let half = chain.len() / 2;
        out.extend(chain[..half].iter().map(|&x| f(x)));
        out.extend(chain[chain.len() - half..].iter().map(|&x| f(x)));
    }
}

/// Draws of one quantity, split into `m` half chains of length `n` and rank-normalized.
pub(crate) struct SplitDraws {
    pub(crate) m: usize,
    pub(crate) n: usize,
    /// Rank-normalized draws, one half chain after the other.
    pub(crate) scores: Vec<f64>,
    /// The two middle order statistics of the split draws.
    pub(crate) middle: (f64, f64),
}

impl SplitDraws {
    /// Split and rank-normalize `chains`, or say why they have no diagnostics.
    #[allow(clippy::float_cmp)]
    pub(crate) fn new(chains: &[&[f64]]) -> Result<Self, RhatStatus> {
        let len = chains.first().map_or(0, |c| c.len());
        if len < 4
            || chains
                .iter()
                .any(|c| c.len() != len || c.iter().any(|x| !x.is_finite()))
        {
            return Err(RhatStatus::InsufficientDraws);
        }
        // Exact, with no epsilon, so that draws rescaled by `1e-200` keep their diagnostics.
        if chains.iter().all(|c| is_exact_constant(c)) {
            return Err(if chains.iter().all(|c| c[0] == chains[0][0]) {
                RhatStatus::UndefinedIdenticalConstants
            } else {
                RhatStatus::DivergentConstantChains
            });
        }
        let mut flat = Vec::with_capacity(chains.len() * len);
        split_into(&mut flat, chains, |x| x);
        let (scores, middle) = rank_normalize(&flat);
        Ok(Self {
            m: 2 * chains.len(),
            n: len / 2,
            scores,
            middle,
        })
    }

    pub(crate) fn bulk_ess(&self) -> f64 {
        split_chain_ess(&self.scores, self.m, self.n)
    }
}
