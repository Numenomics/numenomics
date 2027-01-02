//! Numenomics Cascade Phase 1: Frozen Geometry Plan & Bijective Flattening (`T_nc o T_aff o T_qtm`).
//!
//! Implements:
//! - Bounded typical-set scout (`STAGE_SCOUT`) with unit-equivariant coordinate scales
//! - Eval-capped black-box funnel non-centering (`FunnelTransform`, `STAGE_FUNNEL`) with
//!   Laplace-marginalized anchors, independent deep-neck location couplings, overflow-proof
//!   `logaddexp`/`sigmoid` scaling, and reverse-topological VJP adjoints
//! - Pulled-back multi-start L-BFGS charting (`STAGE_CHART`) with valley-barrier merging
//! - Unit-equivariant affine whitening (`AffineWhitening`, `STAGE_WHITEN`): dense SPD for
//!   `d <= 128` and diagonal whitening for `d > 128`, paired with multi-path Pathfinder
//!   typical-set starts and safe damped diagonal scale estimation
//! - Strictly isolated mode-centered ridge shear (`QuadraticShear`, `STAGE_QTM`) on post-affine
//!   `U_free` validated on held-out physical points
//! - Single-definition `FlattenedEvaluator<'a, E: GradEvaluator>`
//!
//! 100% WASM-clean (`std` only; zero OS threads, I/O, or `std::time`).

#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop,
    clippy::cast_possible_truncation
)]

mod affine;
mod builder;
mod charting;
mod discovery;
mod frozen;
mod funnel;
mod shear;
#[cfg(test)]
mod tests;

pub use affine::{AffineOperator, AffineWhitening};
pub use builder::build_frozen_transform;
pub use discovery::Phase1Options;
pub use frozen::{FlattenedEvaluator, FrozenTransform, LocalChart, TransformWorkspace};
pub use funnel::{FunnelChild, FunnelTransform, fit_funnel_from_warmup_draws};
pub use shear::QuadraticShear;

use numenomics_core::oracle::{EvalOutcome, GradEvaluator, OracleError};

// ============================================================================
// Disjoint Philox Counter-Lane Stage Tags (14 stages)
// ============================================================================

/// Stage 1: Bounded typical-set scout.
pub const STAGE_SCOUT: u32 = 1;
/// Stage 2: Black-box funnel scale & location discovery.
pub const STAGE_FUNNEL: u32 = 2;
/// Stage 3: Pulled-back L-BFGS charting.
pub const STAGE_CHART: u32 = 3;
/// Stage 4: Affine whitening / Lanczos DPLR probing.
pub const STAGE_WHITEN: u32 = 4;
/// Stage 5: Post-affine quadratic ridge shear fitting & validation.
pub const STAGE_QTM: u32 = 5;
/// Stage 6: Independent pilot routing gate (`M_gate = 128`).
pub const STAGE_GATE_PILOT: u32 = 6;
/// Stage 7: Route A fresh Tier-0 defensive IS production.
pub const STAGE_TIER0_PROD: u32 = 7;
/// Stage 8: Route B Tier-1 radial jet pilot.
pub const STAGE_TIER1_PILOT: u32 = 8;
/// Stage 9: Route B Tier-1 radial jet production.
pub const STAGE_TIER1_PROD: u32 = 9;
/// Stage 10: Route C tempered SMC pilot tuning.
pub const STAGE_SMC_PILOT: u32 = 10;
/// Stage 11: Route C tempered SMC fresh production.
pub const STAGE_SMC_PROD: u32 = 11;
/// Stage 12: Route D flattened NUTS chains.
pub const STAGE_NUTS: u32 = 12;
/// Stage 13: Optional split-half Warp-III / Meng-Wong evidence bridge.
pub const STAGE_BRIDGE: u32 = 13;
/// Stage 14: Dimension-independent basin audit (`dim <= 32`).
pub const STAGE_BASIN: u32 = 14;

/// Pack `(stage_tag, local_id)` into the disjoint `chain_id` counter lane of `Substream`,
/// keeping `root_seed` intact as the full 64-bit Philox key.
///
/// Injective on the domain `stage_tag < 2^12` (`0..4096`, upper 12 bits) and
/// `local_id < 2^20` (`0..1_048_576`, lower 20 bits). Asserts these bounds to
/// prevent silent counter-lane aliasing.
///
/// # Panics
/// Panics if `stage_tag >= 4096` or `local_id >= 1_048_576`.
#[inline]
#[must_use]
pub const fn stage_chain_id(stage_tag: u32, local_id: u32) -> u32 {
    assert!(
        stage_tag < (1 << 12),
        "stage_chain_id: stage_tag must be < 2^12 (4096)"
    );
    assert!(
        local_id < (1 << 20),
        "stage_chain_id: local_id must be < 2^20 (1048576)"
    );
    numenomics_kernels::stage::stage_chain_id(stage_tag, local_id)
}

// ============================================================================
// Counting Wrapper for Eval Budgets
// ============================================================================

/// Lightweight evaluator wrapper tracking gradient/density evaluation counts and non-finite
/// domain rejections without altering `OracleError` propagation.
pub(crate) struct CountingEval<'a, E> {
    pub(crate) inner: &'a mut E,
    pub(crate) eval_count: usize,
    pub(crate) n_nonfinite: usize,
}

impl<'a, E: GradEvaluator> CountingEval<'a, E> {
    pub(crate) fn new(inner: &'a mut E) -> Self {
        Self {
            inner,
            eval_count: 0,
            n_nonfinite: 0,
        }
    }

    pub(crate) fn eval_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        if !theta.iter().all(|v| v.is_finite()) {
            self.n_nonfinite += 1;
            return Ok(EvalOutcome::OutsideSupport);
        }
        self.eval_count += 1;
        match self.inner.log_density_grad(theta, grad_out) {
            Ok(EvalOutcome::Finite(lp)) => {
                if lp.is_finite() && grad_out.iter().all(|g| g.is_finite()) {
                    Ok(EvalOutcome::Finite(lp))
                } else {
                    self.n_nonfinite += 1;
                    Ok(EvalOutcome::OutsideSupport)
                }
            }
            Ok(EvalOutcome::OutsideSupport) => Ok(EvalOutcome::OutsideSupport),
            Err(OracleError::DomainError { .. } | OracleError::NonFiniteOutput { .. }) => {
                self.n_nonfinite += 1;
                Ok(EvalOutcome::OutsideSupport)
            }
            Err(e) => Err(e),
        }
    }

    pub(crate) fn eval_lp(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        if !theta.iter().all(|v| v.is_finite()) {
            self.n_nonfinite += 1;
            return Ok(EvalOutcome::OutsideSupport);
        }
        self.eval_count += 1;
        match self.inner.log_density(theta) {
            Ok(EvalOutcome::Finite(lp)) if lp.is_finite() => Ok(EvalOutcome::Finite(lp)),
            Ok(EvalOutcome::Finite(_))
            | Err(OracleError::DomainError { .. } | OracleError::NonFiniteOutput { .. }) => {
                self.n_nonfinite += 1;
                Ok(EvalOutcome::OutsideSupport)
            }
            Ok(EvalOutcome::OutsideSupport) => Ok(EvalOutcome::OutsideSupport),
            Err(e) => Err(e),
        }
    }
}
