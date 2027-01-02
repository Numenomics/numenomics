//! Layer 1 (`numenomics-diag`): Native pure-Rust empirical statistical diagnostics (portable to `wasm32`).
//!
//! Depends strictly on Layer 0 (`numenomics-core`). Re-exports `numenomics_core::cert::*`
//! for ergonomic access alongside empirical diagnostics.

pub use numenomics_core::cert::*;
use numenomics_core::special::normal_quantile;

pub mod cascade_audit;
pub mod ess;
pub mod nested_rhat;
pub mod psis;
pub mod rhat;
mod split;
pub mod straggler;
pub mod workspace;

pub use nested_rhat::{
    NestedRhatResult, nested_rhat, nested_rhat_from_chains, nested_rhat_untransformed,
};
pub use workspace::{DiagnosticWorkspace, ParamDiagnostics};

/// Average-rank (midrank) Blom normal scores `Phi^{-1}((r - 3/8) / (N + 1/4))` of the values in
/// `flat`, and their two middle order statistics (see [`median_pair`](numenomics_core::stats::median_pair)). The scores depend only on
/// the order of the values, so they are strictly scale-invariant.
#[allow(clippy::cast_precision_loss, clippy::float_cmp)]
pub(crate) fn rank_normalize(flat: &[f64]) -> (Vec<f64>, (f64, f64)) {
    let n = flat.len();
    let mut sorted: Vec<(f64, usize)> = flat.iter().copied().zip(0..).collect();
    sorted.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

    let mut scores = vec![0.0; n];
    let denom = (n as f64) + 0.25;
    let mut i = 0;
    for tied in sorted.chunk_by(|a, b| a.0 == b.0) {
        // Average 1-based rank of the tied range.
        let avg_rank = i as f64 + 0.5 * (tied.len() + 1) as f64;
        let z = normal_quantile((avg_rank - 0.375) / denom);
        for &(_, idx) in tied {
            scores[idx] = z;
        }
        i += tied.len();
    }
    (scores, (sorted[(n - 1) / 2].0, sorted[n / 2].0))
}

/// Exact constancy check: returns `true` iff every element equals `slice[0]` bitwise/numerically.
/// Never uses an absolute epsilon threshold, preserving scale invariance down to `1e-300`.
#[allow(clippy::float_cmp)]
pub(crate) fn is_exact_constant(slice: &[f64]) -> bool {
    let Some(&first) = slice.first() else {
        return true;
    };
    slice.iter().all(|&x| x == first)
}
