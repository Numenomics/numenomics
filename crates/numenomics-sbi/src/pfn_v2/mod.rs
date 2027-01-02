//! Next-generation pure-Rust Prior-Fitted Network (`pfn_v2`) engines for `numenomics-sbi`.
//!
//! WASM-clean, deterministic (`numenomics_core::rng::Substream`), zero GPU/Burn/CubeCL dependencies,
//! preserving all Lean/Anneal-verified scalar kernels in `numenomics_kernels::pfn` (wiring
//! `conformal_rank` directly into H7 split-conformal calibration).
//!
//! ## Tracks
//! - **Track A (`PFN-Param`):** [`FrozenPfnV2`] combines the H6b [`HeavyTailMeasureOpEncoder`]
//!   (`GOAT` OT-Prior sink + Huber `O(N)` Gram + Edgeworth `N^{-1/2}`), H1+H2
//!   [`ScoreNewtonMesaFiber`] (weight-tied `K`-loop Newton-Raphson with `loop_residuals` OOD
//!   certificates), and H3+H7 [`BoundedTailBijectiveFlow`] (`asinh` conditioner + split-conformal
//!   calibration via `conformal_rank`). [`BaggedMartingalePosterior`] provides a prior-free /
//!   extreme-outlier `PosteriorSampler` fallback (H5).
//! - **Track B (`PFN-Raw`):** [`RawPredictivePfn`] unifies H4 basis-free Neural-LoFi + LOO
//!   Rank-Copula + exact Schur/VFE + dual-start positive-part Student-t Hessian product-t
//!   defensive IS with a strictly BIC-gated H6a [`BornRuleFtt`] multimodal projective head.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::many_single_char_names,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::similar_names,
    clippy::too_many_lines
)]

pub mod bijective_flow;
pub mod born_ftt;
pub(crate) mod linalg;
pub mod lofi_schur;
pub mod martingale;
pub mod measure_op;
pub mod mesa_newton;

#[cfg(test)]
mod tests;

pub use bijective_flow::{
    BoundedTailBijectiveFlow, ConditionedPfnV2, CouplingLayer, DirectMesaHead, FROZEN_SCHEMA_V2,
    FallbackPrecondHead, FrozenPfnV2, calibrate_split_conformal_tau, exact_conformal_radius,
    exact_conformal_radius_dyadic,
};
pub use born_ftt::{BornRuleFtt, FttCore, detect_bimodal_regime_ftt};
pub use linalg::{LayerNormWeights, LinearWeights};
pub use lofi_schur::{
    BinaryLaplaceLaw, PredictiveLawV2, RawPfnConfig, RawPredictivePfn, SchurStudentTLaw,
};
pub use martingale::{BaggedMartingalePosterior, MartingaleConfig};
pub use measure_op::HeavyTailMeasureOpEncoder;
pub use mesa_newton::{MesaState, ScoreNewtonMesaFiber};

use serde::{Deserialize, Serialize};

/// Explicit fail-closed density capability contract matching `apin_eval.pfn_v2.contracts`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PosteriorCapability {
    /// Emits a normalized probability density (algebraically exact for Track A bijective flows,
    /// `BornRuleFtt`, Gaussian or rank-<=1 `SchurStudentTLaw`, and `BinaryLaplaceGp`; deterministic
    /// antithetic defensive IS estimator of the exact normalized convolution for rank >= 2 heavy-tailed
    /// Student-t `SchurStudentTLaw`, subject to fail-closed Monte Carlo normalization checks).
    NormalizedPosterior,
    /// Emits posterior draws only; must never fabricate an unnormalized density.
    PosteriorSampler,
}

/// Zero-leakage visible context for Track A (`PFN-Param`) inference.
#[derive(Clone, Copy, Debug)]
pub struct VisiblePosteriorContext<'a> {
    pub n_context: usize,
    pub x_dim: usize,
    pub y_dim: usize,
    pub theta_dim: usize,
    /// Row-major `(n_context, x_dim)`.
    pub context_x: &'a [f64],
    /// Row-major `(n_context, y_dim)`.
    pub context_y: &'a [f64],
    /// Optional row-major `(n_context, x_dim)` observation mask (`1.0` = observed, `0.0` = missing).
    pub context_mask: Option<&'a [f64]>,
    /// Optional group IDs of length `n_context`.
    pub group_ids: Option<&'a [i64]>,
}

/// Zero-leakage visible request for Track B (`PFN-Raw`) joint posterior predictive inference.
#[derive(Clone, Copy, Debug)]
pub struct VisiblePredictiveRequest<'a> {
    pub n_context: usize,
    pub m_queries: usize,
    pub p_dim: usize,
    /// Row-major `(n_context, p_dim)`.
    pub x_ctx: &'a [f64],
    /// Length `n_context`.
    pub y_ctx: &'a [f64],
    /// Row-major `(m_queries, p_dim)`.
    pub x_query: &'a [f64],
    pub binary: bool,
    /// Optional row-major `(n_context, p_dim)` observation mask (`1.0` = observed, `0.0` = missing).
    pub x_ctx_mask: Option<&'a [f64]>,
    /// Optional row-major `(m_queries, p_dim)` observation mask (`1.0` = observed, `0.0` = missing).
    pub x_query_mask: Option<&'a [f64]>,
}

/// Output of Track A (`PFN-Param`) inference.
#[derive(Clone, Debug)]
pub struct PosteriorEstimateV2 {
    /// Row-major posterior draws of shape `(n_draws, theta_dim)`.
    pub draws: Vec<f64>,
    pub n_draws: usize,
    pub theta_dim: usize,
    pub capability: PosteriorCapability,
    pub ood_score: Option<f64>,
    pub loop_residuals: Vec<f64>,
}

/// Output of Track B (`PFN-Raw`) joint predictive inference.
#[derive(Clone, Debug)]
pub struct PredictiveEstimateV2 {
    /// Row-major predictive draws of shape `(n_draws, m_queries)`.
    pub draws: Vec<f64>,
    pub n_draws: usize,
    pub m_queries: usize,
    pub capability: PosteriorCapability,
    pub ood_score: Option<f64>,
    pub branch: String,
    pub nu_hat: Option<f64>,
}
