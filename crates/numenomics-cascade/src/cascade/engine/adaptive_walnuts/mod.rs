//! Layer-1 Black-Box **Adaptive-WALNUTS** engine.
//!
//! Combines:
//! - Expanding-window synchronized multi-chain warmup governed by `cargo-anneal` verified
//!   control kernels (`v06_warmup_stage_end`, `v06_dplr_rank_budget`,
//!   `v06_effective_halving_cap`, `v06_divergences_escalate`, `v06_early_warmup_exit`,
//!   `v06_walnuts_smooth_disable`),
//! - A warmup-only tournament (`basin_explorers`) whenever the scout saw more than one basin
//!   and `d <= 80`. It weighs the basins by bridge sampling and drops one only if its share of
//!   the mass is provably negligible (`basin_evidence`, `BasinEvidence.lean`),
//! - Continuous draw+gradient Fisher geometric-mean adaptation with **zero `d > 64` diagonal cliff**:
//!   regularized dense Fisher SPD (`d <= 100` when `n >= 6 * d`), exchangeable plate-shared
//!   block metric (`I_K ⊗ B` for `d > 100` when uniform plates are supplied), and balanced
//!   high-rank Block-Diagonal + Low-Rank (`BdLr`, `max_rank = 36` or `48` for `d > 100`),
//! - Warmup-only black-box conditional-Gaussian transport ([`CondGaussianTransport`]) and
//!   subspace funnel flattening ([`SubspaceFunnel`]), strictly metered and gated on held-out draws,
//! - Optional Stage-1 white-box partial non-centering hook via `&mut T`,
//! - Strictly frozen metric, transform, step size, and bounded WALNUTS policy in production
//!   (`AdaptiveWalnutsV06.lean`) with straight-through per-chain Rayon parallelism and
//!   identity SIMD fast path when no black-box transform is active.

mod eval;
mod metric;
mod sampling;
#[cfg(test)]
mod tests;
mod transforms;
mod windows;

use numenomics_algo::nuts::PooledChainState;

use crate::cascade::engine::CascadeDiagnostics;
#[doc(hidden)]
pub use crate::cascade::engine::coordinate_symmetry::{CoordinateSymmetry, SignedPermutation};
use crate::cascade::engine::frozen_transport::{FrozenTransport, FrozenTransportCoords};
use crate::cascade::plan::{Deadline, EvalBudget};

pub(super) use eval::{CascadeTargetEval, ConditionalTransport, mix};
#[allow(unused_imports)]
pub(crate) use metric::collect_pooled_histories;
pub(super) use metric::{clamp_relative_scales, fit_structured_metric};
pub(crate) use sampling::run_adaptive_walnuts_mut;
pub use sampling::{run_adaptive_walnuts, run_adaptive_walnuts_with_counter};

/// Default uncapped warmup transitions per chain (fast 4-chain pooled convergence).
pub(super) const UNCAPPED_WARMUP_STEPS: usize = 640;
/// Re-equilibration steps after installing a black-box funnel transform mid-warmup.
pub(super) const FUNNEL_REEQUIL_STEPS: usize = 120;

/// Output of [`run_adaptive_walnuts`].
#[derive(Debug)]
pub struct AdaptiveWalnutsOutput {
    /// Draws `[C][N][D]` pushed forward into original `theta` coordinates.
    pub chains: Vec<Vec<Vec<f64>>>,
    /// Updated diagnostics.
    pub diagnostics: CascadeDiagnostics,
    /// Honest abstention reason if production failed to yield >= 2 draws/chain.
    pub abstain_reason: Option<String>,
    /// True if draws of the warmup refute the symmetry. There are no chains then.
    pub symmetry_refuted: bool,
    /// Permanently frozen warmup transport (`T_cg o T_0 o ... o T_{m-1}`), kept alive for
    /// frozen-coordinate `BridgeLogZ` (`None` when identity or on abort/abstention).
    pub frozen_transport: Option<FrozenTransport>,
    /// Production draws certified to reside in `frozen_transport`'s `z`-coordinates
    /// (populated when `frozen_transport` is `Some` and `OutputContract::IntegralEstimate` is
    /// active so `BridgeLogZ` evaluates directly in `z`-space without extra inverse work).
    pub frozen_z_chains: Option<FrozenTransportCoords>,
}

/// Optional Stage-1 white-box partial non-centering hook invoked with exclusive `&mut T`
/// at the end of Stage 1 (when no worker thread holds `&T`). Returns the coordinate indices
/// of all newly whitened children (non-empty iff `target` was reparameterized and all chains
/// were atomically remapped; untouched coordinates retain their existing parameterization).
pub(crate) type Stage1RecenterFn<T> =
    fn(&mut T, &mut [PooledChainState], &EvalBudget, u64, Option<Deadline>, bool) -> Vec<usize>;
