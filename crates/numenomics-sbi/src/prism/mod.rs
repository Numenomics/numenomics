//! **Prism** — Numenomics's flagship amortized & simulation-based inference engine.
//!
//! Combines five core mechanisms in a WASM-clean, deterministic, `faer`-accelerated pure-Rust stack:
//! 1. [`support`]: Exact $C^2$ support bijections ([`ParamSupport`]) + train-split shrinkage
//!    Cholesky whitening ([`SupportTransform`]).
//! 2. [`encoder`]: Structure-aware observation encoders ([`ObservationSchema`], [`PrismEncoder`])
//!    for dense vectors (with CV ridge compression for `dim > 16`), variable-`N` exchangeable sets
//!    (`DeepSet++` 2nd-moment + multi-scale `SiLU` feature bank), and variable-length 1D sequences.
//! 3. [`chart_mixture_rqs`]: Batched `faer` GEMM neural density heads — [`PrismMdn`],
//!    [`PrismHaarRqs`], and Prism's signature 2-stage warm-started [`ChartMixtureRqs`] (`CM-RQS`).
//! 4. [`local_kde`]: Normalized Local-Bank Shrinkage KDE ([`LocalBankKde`]) with Epanechnikov
//!    weights and local ridge linear adjustment.
//! 5. [`portfolio`]: Strict 3-way disjoint split (Train / Selection / Calibration), 50-step
//!    monotone EM log-score stacking with defensive prior floor, untouched held-out split-conformal
//!    HPD & Energy Score calibration, summary-space OOD detection, zero-retrain HZ-PSIS prior
//!    shift, and [`crate::ExternalProposalAdapter`] integration for exact TCE oracle debiasing.

pub mod chart_mixture_rqs;
pub mod encoder;
pub mod local_kde;
pub mod portfolio;
pub mod support;

pub use chart_mixture_rqs::{
    ChartMixtureRqs, ChartMixtureRqsConfig, PRISM_MAX_CHARTS, PrismHaarRqs, PrismHaarRqsConfig,
    PrismLinearGaussian, PrismMdn, PrismMdnConfig,
};
pub use encoder::{ObservationSchema, PrismEncoder};
pub use local_kde::{LocalBankKde, LocalKdeQuery};
pub use portfolio::{
    ConditionedPrism, PriorShiftDraws, Prism, PrismArtifact, PrismCalibrationSummary, PrismConfig,
    PrismMember, PrismPortfolioSummary,
};
pub use support::{ParamSupport, SupportTransform};
