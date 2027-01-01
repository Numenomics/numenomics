//! Decoupled Burn `0.22.1` + CubeCL `0.11.4` GPU training engine for Numenomics Prism SBI.
//!
//! Isolated in its own Cargo workspace (`exclude`d from root `Cargo.toml`) so `burn 0.22.1` +
//! `cubecl 0.11.4` (`wgpu 30`) never pollutes root `Cargo.lock` or `numenomics-gpu` (`wgpu 31`),
//! while `numenomics-sbi` remains 100% pure-Rust / WASM-clean for portable `f64` inference.
//!
//! Supports arbitrary scales and topologies without fixed-summary-vector assumptions:
//! - [`rqs`]: Batched differentiable 1D RQS (`Autodiff`) + native `#[cube(launch)]` SPIR-V/MSL/PTX kernel.
//! - [`gmm_coupling`]: Conditional Student-$t$/GMM base + RQS Coupling Flow (`NormalizedPosterior`, `d = 2..100+`).
//! - [`jet_vit`]: `Jet` Coupling-ViT over variable-length [`ConditioningRep::TokenSequence`] (`NormalizedPosterior`).
//! - [`hierarchical`]: GPU-batched `[B * J]` weight-shared multilevel flow (`NormalizedPosterior`).
//! - [`set_transformer`]: Length-bucketed count-aware `SetTransformerEncoder` (zero per-shape JIT cliffs).
//! - [`uhfm`]: Collapse-guarded JVP-free Semigroup Flow Map (`PosteriorSampler`, exact `I-CFM`).
//! - [`ema`]: Post-hoc `EDM2` Power-Law EMA (`gamma_1 = 16.9721986`, `gamma_2 = 5.2537650`).
//! - [`parity`]: Typed `ParityEvidence` + `GradParityReceipt` verifiers matching `SbiGpuArtifactRef.lean`.

pub mod ema;
pub mod gmm_coupling;
pub mod hierarchical;
pub mod jet_vit;
pub mod optimizers;
pub mod parity;
pub mod rqs;
pub mod set_transformer;
pub mod uhfm;

pub use ema::{EDM2_GAMMA_SHARP, EDM2_GAMMA_SMOOTH, PowerLawEma, edm2_beta};
pub use gmm_coupling::{
    CpuCouplingFlowSnapshot, GmmCouplingConfig, GmmCouplingFlow, GmmCouplingTrainReport,
    fit_gmm_coupling_flow,
};
pub use hierarchical::{HierarchicalFactorizedFlow, HierarchicalFlowConfig};
pub use jet_vit::{ConditioningRep, JetCouplingConfig, JetCouplingFlow};
pub use optimizers::{
    ParamGroupKind, cautious_update_mask, classify_param_group, polar_express_muon_update,
    soda_anchor_step,
};
pub use parity::{
    build_grad_parity_receipt, build_log_density_parity_evidence, quantiles_abs_diff,
};
pub use rqs::{rqs_forward_burn, rqs_inverse_burn, rqs_params_per_dim};
pub use set_transformer::{
    BucketedSetBatch, SET_BUCKETS, SetTransformerConfig, SetTransformerEncoder, bucket_set_len,
};
pub use uhfm::{UhfmConfig, UhfmFlowMap};
