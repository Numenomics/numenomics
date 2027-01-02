//! End-to-end portable Burn GPU SBI trainer -> `.numsbi/v1` exporter -> pure-Rust CPU `f64`
//! posterior evaluator (`NormalizedPosterior`).
//!
//! Orchestrates the complete `SbiGpuArtifactRef.lean`-aligned pipeline across `ndarray`, `wgpu`,
//! and `cuda` backends:
//! 1. **CPU `f64` shell:** Train-only support bijection (`SupportBoundSpec`), isotropic RMS
//!    observation scaling (`IsotropicRmsScaler`), and LOO-GCV Ridge-Cholesky Stage-0 residual
//!    transport (`Stage0RidgeTransport`, with `Stage0SchurTransport` retained for arbitrary-mask
//!    compatibility).
//! 2. **Hardware-neutral architecture routing:** [`select_gpu_sbi_architecture`] selects an
//!    `M`-member `GmmCouplingFlow` RQS ensemble (`D <= 6`) or `BatchedDualCouplingEnsemble` with
//!    exact $O(D)$ `Spin+(D, 1)` `ConformalMobius` and conditional Woodbury `LowRankDiagGaussianBase`
//!    (`D >= 7`), trained with cosine-LR Cautious-WD `AdamW`, inner-validation early stopping /
//!    best-checkpoint restore, and convex EM simplex stacking.
//! 3. **Post-export parity & grad receipts:** Probes `n_probe >= 64` evaluations across active
//!    Burn `f32`, CPU `f32`, and CPU `f64` runtimes ([`build_log_density_parity_evidence`]) plus
//!    op-level and full-batch VJP checks ([`build_grad_parity_receipt`]).
//! 4. **Portable `.numsbi/v1` export & pure-Rust CPU `f64` reload:** Serializes backend-free
//!    `f64` [`NamedTensorBlob`]s inside [`NumsbiArtifactV1`] (`ArtifactPayloadV1::GraphIr`) and
//!    verifies [`NumsbiArtifactV1::verify_contract`].

use std::time::Instant;

use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::special::log_sum_exp;
use numenomics_sbi::SbiError;
use numenomics_sbi::prism::artifact_v1::{
    ArtifactCapability, ArtifactPayloadV1, GpuArchTier, GraphTopologyKind, NUMSBI_MIN_PROBE_COUNT,
    NUMSBI_SCHEMA_V1, NamedTensorBlob, NumsbiArtifactV1, NumsbiProvenanceV1, TrainBackendKind,
    TrainPrecisionMode, TypedGraphIrArtifact,
};
pub use numenomics_sbi::prism::graph_ir_dense::{
    CpuRqsEnsembleSnapshot, ExportedDensePosterior, ExportedFlowCore, ExportedStage0,
    SupportBoundSpec, support_forward_vec, support_inverse_vec,
};
use serde::{Deserialize, Serialize};

use crate::arch_router::{
    DEFAULT_PORTABLE_MAX_VRAM_MIB, GpuSbiArchitecturePlan, GpuSbiFlowPlan, GpuSbiObsModality,
    GpuSbiRoutingRequest, select_gpu_sbi_architecture,
};
use crate::batched_ensemble::{
    BatchedDualCouplingConfig, BatchedDualCouplingEnsemble, CpuDualCouplingEnsembleSnapshot,
    IsotropicRmsScaler, fit_log_score_stacking_weights_f64, shifted_softplus_arcsinh_burn,
};
use crate::gmm_coupling::{BatchedRqsCouplingEnsemble, CpuCouplingFlowF32Ext, GmmCouplingConfig};
use crate::parity::{build_grad_parity_receipt, build_log_density_parity_evidence};
use crate::rqs::rqs_forward_burn;
use crate::set_transformer::CpuSetTransformerSnapshot;
use crate::spectral_seq::CpuSpectralSequenceSnapshot;
use crate::stage0_transport::{Stage0MarginalTransport, Stage0RidgeTransport};
use crate::tarflow::{CpuTarFlowSnapshot, TarFlowCausalTransformer, TarFlowConfig};

/// JSON-serializable training (and optional held-out test) bank for `fit_and_export` / `numsbi-train`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TrainDataset {
    pub model_id: String,
    pub simulator_version: String,
    pub modality: GpuSbiObsModality,
    pub param_dim: usize,
    pub obs_dim: usize,
    pub bounds: Vec<SupportBoundSpec>,
    pub thetas: Vec<Vec<f64>>,
    #[serde(default)]
    pub ys: Vec<Vec<f64>>,
    /// Variable-length structured observations `[N][L_i][obs_dim]` for `ExchangeableSet` and `Sequence1D`.
    #[serde(default)]
    pub ys_structured: Option<Vec<Vec<Vec<f64>>>>,
    #[serde(default)]
    pub test_thetas: Option<Vec<Vec<f64>>>,
    #[serde(default)]
    pub test_ys: Option<Vec<Vec<f64>>>,
    /// Held-out structured test observations `[N_test][L_i][obs_dim]` for `ExchangeableSet` and `Sequence1D`.
    #[serde(default)]
    pub test_ys_structured: Option<Vec<Vec<Vec<f64>>>>,
}

/// Options controlling [`fit_and_export`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TrainOptions {
    pub artifact_id: String,
    pub backend: TrainBackendKind,
    pub arch: GpuArchTier,
    pub driver_build_id: String,
    pub max_vram_mib: usize,
    pub epochs: usize,
    pub patience: usize,
    pub batch_size: Option<usize>,
    pub learning_rate: Option<f64>,
    pub weight_decay: Option<f32>,
    pub seed: u64,
    /// When `true` on `burn 0.22.1` `BurnCuda` (`sm_80+`), records `burn_ge_023 = false` honestly
    /// and skips failing on the Lean `burn >= 0.23` CUDA gate for local dev benchmarking only.
    pub allow_dev_cuda_022: bool,
    /// Number of posterior draws per test observation for pure-Rust CPU `f64` Energy Score.
    pub eval_n_draws: usize,
}

impl Default for TrainOptions {
    fn default() -> Self {
        Self {
            artifact_id: "numsbi-gpu-v1".to_owned(),
            backend: default_train_backend(),
            arch: default_gpu_arch(),
            driver_build_id: default_driver_build_id().to_owned(),
            max_vram_mib: DEFAULT_PORTABLE_MAX_VRAM_MIB,
            epochs: 120,
            patience: 22,
            batch_size: None,
            learning_rate: None,
            weight_decay: None,
            seed: 2027_0102,
            allow_dev_cuda_022: false,
            eval_n_draws: 256,
        }
    }
}

/// Detect compiled Burn backend provenance tag.
#[must_use]
pub const fn default_train_backend() -> TrainBackendKind {
    #[cfg(feature = "cuda")]
    {
        TrainBackendKind::BurnCuda
    }
    #[cfg(all(not(feature = "cuda"), feature = "wgpu"))]
    {
        TrainBackendKind::BurnWgpuVulkan
    }
    #[cfg(all(not(feature = "cuda"), not(feature = "wgpu")))]
    {
        TrainBackendKind::BurnNdarrayF32
    }
}

/// Detect default hardware tier matching the compiled backend.
#[must_use]
pub const fn default_gpu_arch() -> GpuArchTier {
    #[cfg(feature = "cuda")]
    {
        GpuArchTier::NvidiaSm120Blackwell
    }
    #[cfg(all(not(feature = "cuda"), feature = "wgpu"))]
    {
        GpuArchTier::OtherVulkan
    }
    #[cfg(all(not(feature = "cuda"), not(feature = "wgpu")))]
    {
        GpuArchTier::CpuOnly
    }
}

/// Default driver/backend build identifier for `GradParityReceipt`.
#[must_use]
pub const fn default_driver_build_id() -> &'static str {
    #[cfg(feature = "cuda")]
    {
        "burn-0.22.1-cubecl-0.11.4-cuda"
    }
    #[cfg(all(not(feature = "cuda"), feature = "wgpu"))]
    {
        "burn-0.22.1-cubecl-0.11.4-wgpu"
    }
    #[cfg(all(not(feature = "cuda"), not(feature = "wgpu")))]
    {
        "burn-0.22.1-ndarray-f32"
    }
}

/// Burn-side `f32` intrinsic parity reference extension for [`CpuRqsEnsembleSnapshot`].
pub trait CpuRqsEnsembleF32Ext {
    /// Intrinsic CPU `f32` stacked mixture `log q(z | cond)` for `ParityEvidence` calibration.
    fn log_prob_u_cpu_f32(&self, u: &[f32], cond: &[f32]) -> f64;
}

impl CpuRqsEnsembleF32Ext for CpuRqsEnsembleSnapshot {
    fn log_prob_u_cpu_f32(&self, u: &[f32], cond: &[f32]) -> f64 {
        let w_sum: f32 = self.stack_weights.iter().map(|&w| w as f32).sum();
        if !(w_sum > 0.0 && w_sum.is_finite()) {
            return f64::NEG_INFINITY;
        }
        let terms: Vec<f32> = self
            .members
            .iter()
            .zip(self.stack_weights.iter())
            .map(|(mem, &w)| {
                let wf = w as f32;
                if wf <= 0.0 {
                    f32::NEG_INFINITY
                } else {
                    (wf / w_sum).ln() + (mem.log_prob_u_cpu_f32(u, cond) as f32)
                }
            })
            .collect();
        let m = terms.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if !m.is_finite() {
            return f64::from(m);
        }
        let s: f32 = terms.iter().map(|&v| (v - m).exp()).sum();
        f64::from(m + s.ln())
    }
}

/// Convenience extension for decoding a validated [`ExportedDensePosterior`] directly from
/// a `.numsbi/v1` `GraphIr` artifact.
pub trait ExportedDensePosteriorExt: Sized {
    /// Reconstruct and validate a pure-Rust CPU `f64` evaluator directly from a `.numsbi/v1`
    /// `GraphIr` artifact.
    ///
    /// # Errors
    /// Returns [`SbiError`] if the payload is not a supported `GraphIr` snapshot or fails validation.
    fn from_numsbi_artifact(artifact: &NumsbiArtifactV1) -> Result<Self, SbiError>;
}

impl ExportedDensePosteriorExt for ExportedDensePosterior {
    fn from_numsbi_artifact(artifact: &NumsbiArtifactV1) -> Result<Self, SbiError> {
        match &artifact.payload {
            ArtifactPayloadV1::GraphIr(ir) => {
                let post = serde_json::from_str::<Self>(&ir.config_json).map_err(|e| {
                    SbiError::InvalidConfig {
                        detail: format!(
                            "failed to decode ExportedDensePosterior from GraphIr config_json: {e}"
                        ),
                    }
                })?;
                if post.param_dim != ir.param_dim {
                    return Err(SbiError::DimensionMismatch {
                        expected: ir.param_dim,
                        actual: post.param_dim,
                    });
                }
                post.validate()?;
                Ok(post)
            }
            ArtifactPayloadV1::Prism(_) => Err(SbiError::InvalidConfig {
                detail: "expected GraphIr payload for ExportedDensePosterior".to_owned(),
            }),
        }
    }
}

/// Backend-free CPU `f64` structured observation encoder inside [`ExportedStructuredPosterior`].
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExportedStructuredEncoder {
    SetTransformer(CpuSetTransformerSnapshot),
    SpectralSequence(CpuSpectralSequenceSnapshot),
}

impl ExportedStructuredEncoder {
    /// Output embedding dimension conditioned into the downstream flow core.
    #[must_use]
    pub fn embed_dim(&self) -> usize {
        match self {
            Self::SetTransformer(enc) => enc.embed_dim,
            Self::SpectralSequence(enc) => enc.embed_dim,
        }
    }

    /// Fail-closed structural and finiteness validation.
    ///
    /// # Errors
    /// Returns [`SbiError`] if encoder dimensions or parameters are invalid.
    pub fn validate(&self, obs_dim: usize) -> Result<(), SbiError> {
        match self {
            Self::SetTransformer(enc) => enc.validate(obs_dim),
            Self::SpectralSequence(enc) => enc.validate(obs_dim),
        }
    }

    /// Pure-Rust CPU `f64` forward pass over scaled structured observation rows.
    #[must_use]
    pub fn forward_f64(&self, scaled_rows: &[Vec<f64>]) -> Vec<f64> {
        match self {
            Self::SetTransformer(enc) => enc.forward_f64(scaled_rows),
            Self::SpectralSequence(enc) => enc.forward_f64(scaled_rows),
        }
    }
}

/// Complete backend-free CPU `f64` structured (`ExchangeableSet` / `Sequence1D`) posterior snapshot
/// embedded inside `.numsbi/v1` `GraphIr`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExportedStructuredPosterior {
    pub param_dim: usize,
    pub obs_dim: usize,
    pub bounds: Vec<SupportBoundSpec>,
    pub scaler: IsotropicRmsScaler,
    pub stage0: Stage0MarginalTransport,
    pub encoder: ExportedStructuredEncoder,
    pub flow: ExportedFlowCore,
}

fn pick_positive_weight_member(weights: &[f64], rng: &mut Substream) -> Result<usize, SbiError> {
    let w_sum: f64 = weights.iter().copied().filter(|&w| w > 0.0).sum();
    if !(w_sum > 0.0 && w_sum.is_finite()) {
        return Err(SbiError::InvalidConfig {
            detail: "ensemble stack_weights must have finite positive sum".to_owned(),
        });
    }
    let u = rng.uniform_f64() * w_sum;
    let mut cdf = 0.0_f64;
    let mut chosen =
        weights
            .iter()
            .rposition(|&w| w > 0.0)
            .ok_or_else(|| SbiError::InvalidConfig {
                detail: "no positive stack weight available".to_owned(),
            })?;
    for (mi, &w) in weights.iter().enumerate() {
        if w <= 0.0 {
            continue;
        }
        cdf += w;
        if u < cdf {
            chosen = mi;
            break;
        }
    }
    Ok(chosen)
}

impl ExportedStructuredPosterior {
    /// Fail-closed structural, SPD, encoder, and flow validation for untrusted serialized snapshots.
    ///
    /// # Errors
    /// Returns [`SbiError`] if any dimension, bound, scaler, Stage-0, encoder, or flow field is invalid.
    pub fn validate(&self) -> Result<(), SbiError> {
        if self.param_dim == 0 || self.obs_dim == 0 {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "ExportedStructuredPosterior requires param_dim/obs_dim >= 1 (got {}/{})",
                    self.param_dim, self.obs_dim
                ),
            });
        }
        if self.bounds.len() != self.param_dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.param_dim,
                actual: self.bounds.len(),
            });
        }
        for (j, &b) in self.bounds.iter().enumerate() {
            if !b.is_valid() {
                return Err(SbiError::InvalidConfig {
                    detail: format!("invalid support bound at coord {j}: {b:?}"),
                });
            }
        }
        if self.scaler.mean.len() != self.obs_dim || self.scaler.scale.len() != self.obs_dim {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "scaler length mismatch: mean={} scale={} expected obs_dim={}",
                    self.scaler.mean.len(),
                    self.scaler.scale.len(),
                    self.obs_dim
                ),
            });
        }
        if !self.scaler.mean.iter().all(|v| v.is_finite())
            || !self.scaler.scale.iter().all(|&s| s.is_finite() && s > 0.0)
        {
            return Err(SbiError::InvalidConfig {
                detail: "scaler mean/scale must be finite with scale > 0".to_owned(),
            });
        }
        self.stage0.validate(self.param_dim)?;
        self.encoder.validate(self.obs_dim)?;
        let cond_dim = self.encoder.embed_dim();
        match &self.flow {
            ExportedFlowCore::GmmRqs(snap) => {
                if snap.dim != self.param_dim || snap.cond_dim != cond_dim {
                    return Err(SbiError::InvalidConfig {
                        detail: format!(
                            "GmmRqs dims ({}, {}) != ({}, {})",
                            snap.dim, snap.cond_dim, self.param_dim, cond_dim
                        ),
                    });
                }
                snap.validate()?;
            }
            ExportedFlowCore::GmmRqsEnsemble(ens) => {
                ens.validate(self.param_dim, cond_dim)?;
            }
            ExportedFlowCore::DualCouplingEnsemble(snap) => {
                if snap.dim != self.param_dim || snap.cond_dim != cond_dim {
                    return Err(SbiError::InvalidConfig {
                        detail: format!(
                            "DualCouplingEnsemble dims ({}, {}) != ({}, {})",
                            snap.dim, snap.cond_dim, self.param_dim, cond_dim
                        ),
                    });
                }
                snap.validate()?;
            }
        }
        Ok(())
    }

    /// Reconstruct and validate a pure-Rust CPU `f64` structured posterior from `.numsbi/v1`.
    ///
    /// # Errors
    /// Returns [`SbiError`] if the payload is not a valid structured `GraphIr` snapshot.
    pub fn from_numsbi_artifact(artifact: &NumsbiArtifactV1) -> Result<Self, SbiError> {
        match &artifact.payload {
            ArtifactPayloadV1::GraphIr(ir) => {
                let post = serde_json::from_str::<Self>(&ir.config_json).map_err(|e| {
                    SbiError::InvalidConfig {
                        detail: format!(
                            "failed to decode ExportedStructuredPosterior from GraphIr config_json: {e}"
                        ),
                    }
                })?;
                if post.param_dim != ir.param_dim {
                    return Err(SbiError::DimensionMismatch {
                        expected: ir.param_dim,
                        actual: post.param_dim,
                    });
                }
                post.validate()?;
                Ok(post)
            }
            ArtifactPayloadV1::Prism(_) => Err(SbiError::InvalidConfig {
                detail: "expected GraphIr payload for ExportedStructuredPosterior".to_owned(),
            }),
        }
    }

    fn encode_structured_f64(&self, obs_rows: &[Vec<f64>]) -> Result<Vec<f64>, SbiError> {
        if obs_rows.is_empty() {
            return Err(SbiError::InvalidConfig {
                detail: "structured observation cannot be empty".to_owned(),
            });
        }
        let mut scaled = Vec::with_capacity(obs_rows.len());
        for (row_idx, row) in obs_rows.iter().enumerate() {
            if row.len() != self.obs_dim {
                return Err(SbiError::InvalidConfig {
                    detail: format!(
                        "structured observation row {row_idx} length mismatch: expected {}, got {}",
                        self.obs_dim,
                        row.len()
                    ),
                });
            }
            if !row.iter().all(|v| v.is_finite()) {
                return Err(SbiError::NumericalFailure {
                    detail: format!("non-finite entry in structured observation row {row_idx}"),
                });
            }
            scaled.push(self.scaler.transform_row(row));
        }
        let ctx = self.encoder.forward_f64(&scaled);
        if !ctx.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: "non-finite structured encoder embedding".to_owned(),
            });
        }
        Ok(ctx)
    }

    /// Exact pure-Rust CPU `f64` normalized `log q(theta | obs_rows)` for `ExchangeableSet` / `Sequence1D`.
    /// Returns `-inf` on invalid lengths, non-finite inputs, numerical overflow, or out-of-support `theta`.
    #[must_use]
    pub fn log_prob_structured_f64(&self, theta: &[f64], obs_rows: &[Vec<f64>]) -> f64 {
        if self.validate().is_err() || theta.len() != self.param_dim {
            return f64::NEG_INFINITY;
        }
        let Ok(ctx) = self.encode_structured_f64(obs_rows) else {
            return f64::NEG_INFINITY;
        };
        let Some((u, ld_sup)) = support_forward_vec(&self.bounds, theta, false) else {
            return f64::NEG_INFINITY;
        };
        let Ok((z, ld_stage0)) = self.stage0.whiten_f64(&u) else {
            return f64::NEG_INFINITY;
        };
        let lp_z = match &self.flow {
            ExportedFlowCore::GmmRqs(snap) => snap.log_prob_u_f64(&z, &ctx),
            ExportedFlowCore::GmmRqsEnsemble(ens) => ens.log_prob_u_f64(&z, &ctx),
            ExportedFlowCore::DualCouplingEnsemble(snap) => snap.log_prob_z_f64(&z, &ctx),
        };
        let total = lp_z + ld_stage0 + ld_sup;
        if total.is_finite() {
            total
        } else {
            f64::NEG_INFINITY
        }
    }

    /// Exact pure-Rust CPU `f64` posterior sampling `theta ~ q(theta | obs_rows)` for structured modalities.
    ///
    /// # Errors
    /// Returns [`SbiError`] if snapshot validation fails, `obs_rows` is malformed/non-finite,
    /// or sampling encounters numerical failure.
    pub fn sample_structured_f64(
        &self,
        obs_rows: &[Vec<f64>],
        n_draws: usize,
        rng: &mut Substream,
    ) -> Result<Vec<Vec<f64>>, SbiError> {
        self.validate()?;
        let ctx = self.encode_structured_f64(obs_rows)?;
        let mut draws = Vec::with_capacity(n_draws);
        for _ in 0..n_draws {
            let z = match &self.flow {
                ExportedFlowCore::GmmRqs(snap) => snap.sample_u_f64(&ctx, rng),
                ExportedFlowCore::GmmRqsEnsemble(ens) => {
                    let chosen = pick_positive_weight_member(&ens.stack_weights, rng)?;
                    ens.members[chosen].sample_u_f64(&ctx, rng)
                }
                ExportedFlowCore::DualCouplingEnsemble(snap) => {
                    let chosen = pick_positive_weight_member(&snap.stack_weights, rng)?;
                    let single = CpuDualCouplingEnsembleSnapshot {
                        dim: snap.dim,
                        cond_dim: snap.cond_dim,
                        stack_weights: vec![1.0],
                        members: vec![snap.members[chosen].clone()],
                    };
                    single.sample_z_f64(&ctx, rng)
                }
            };
            if !z.iter().all(|v| v.is_finite()) {
                return Err(SbiError::NumericalFailure {
                    detail: "non-finite latent sample in ExportedStructuredPosterior".to_owned(),
                });
            }
            let (u, _) = self.stage0.unwhiten_f64(&z)?;
            let th = support_inverse_vec(&self.bounds, &u);
            if !th.iter().all(|v| v.is_finite()) {
                return Err(SbiError::NumericalFailure {
                    detail: "non-finite parameter draw in ExportedStructuredPosterior".to_owned(),
                });
            }
            draws.push(th);
        }
        Ok(draws)
    }
}

/// Complete backend-free CPU `f64` high-dimensional `TarFlow` posterior snapshot embedded inside
/// `.numsbi/v1` `GraphIr`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExportedTarFlowPosterior {
    pub param_dim: usize,
    pub obs_dim: usize,
    pub bounds: Vec<SupportBoundSpec>,
    pub scaler: IsotropicRmsScaler,
    pub stage0: Stage0RidgeTransport,
    pub tarflow: CpuTarFlowSnapshot,
}

impl ExportedTarFlowPosterior {
    /// Fail-closed structural, SPD, and `TarFlow` parameter validation for untrusted snapshots.
    ///
    /// # Errors
    /// Returns [`SbiError`] if any dimension, bound, scaler, Stage-0, or `TarFlow` field is invalid.
    pub fn validate(&self) -> Result<(), SbiError> {
        if self.param_dim < 4 || self.obs_dim == 0 {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "ExportedTarFlowPosterior requires param_dim >= 4, obs_dim >= 1 (got {}/{})",
                    self.param_dim, self.obs_dim
                ),
            });
        }
        if self.bounds.len() != self.param_dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.param_dim,
                actual: self.bounds.len(),
            });
        }
        for (j, &b) in self.bounds.iter().enumerate() {
            if !b.is_valid() {
                return Err(SbiError::InvalidConfig {
                    detail: format!("invalid support bound at coord {j}: {b:?}"),
                });
            }
        }
        if self.scaler.mean.len() != self.obs_dim || self.scaler.scale.len() != self.obs_dim {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "scaler length mismatch: mean={} scale={} expected obs_dim={}",
                    self.scaler.mean.len(),
                    self.scaler.scale.len(),
                    self.obs_dim
                ),
            });
        }
        if !self.scaler.mean.iter().all(|v| v.is_finite())
            || !self.scaler.scale.iter().all(|&s| s.is_finite() && s > 0.0)
        {
            return Err(SbiError::InvalidConfig {
                detail: "scaler mean/scale must be finite with scale > 0".to_owned(),
            });
        }
        self.stage0.validate(self.param_dim, self.obs_dim)?;
        self.tarflow.validate(self.param_dim, self.obs_dim)?;
        Ok(())
    }

    /// Reconstruct and validate a pure-Rust CPU `f64` `TarFlow` posterior from `.numsbi/v1`.
    ///
    /// # Errors
    /// Returns [`SbiError`] if the payload is not a valid `TarFlow` `GraphIr` snapshot.
    pub fn from_numsbi_artifact(artifact: &NumsbiArtifactV1) -> Result<Self, SbiError> {
        match &artifact.payload {
            ArtifactPayloadV1::GraphIr(ir) => {
                let post = serde_json::from_str::<Self>(&ir.config_json).map_err(|e| {
                    SbiError::InvalidConfig {
                        detail: format!(
                            "failed to decode ExportedTarFlowPosterior from GraphIr config_json: {e}"
                        ),
                    }
                })?;
                if post.param_dim != ir.param_dim {
                    return Err(SbiError::DimensionMismatch {
                        expected: ir.param_dim,
                        actual: post.param_dim,
                    });
                }
                post.validate()?;
                Ok(post)
            }
            ArtifactPayloadV1::Prism(_) => Err(SbiError::InvalidConfig {
                detail: "expected GraphIr payload for ExportedTarFlowPosterior".to_owned(),
            }),
        }
    }

    /// Exact pure-Rust CPU `f64` normalized `log q(theta | y)`.
    /// Returns `-inf` on invalid lengths, non-finite inputs, numerical overflow, or out-of-support `theta`.
    #[must_use]
    pub fn log_prob_theta_f64(&self, theta: &[f64], y: &[f64]) -> f64 {
        if self.validate().is_err()
            || theta.len() != self.param_dim
            || y.len() != self.obs_dim
            || !y.iter().all(|v| v.is_finite())
        {
            return f64::NEG_INFINITY;
        }
        let Some((u, ld_sup)) = support_forward_vec(&self.bounds, theta, false) else {
            return f64::NEG_INFINITY;
        };
        let x = self.scaler.transform_row(y);
        let Ok((z, ld_stage0)) = self.stage0.whiten_f64(&u, &x) else {
            return f64::NEG_INFINITY;
        };
        let total = self.tarflow.log_prob_z_f64(&z, &x) + ld_stage0 + ld_sup;
        if total.is_finite() {
            total
        } else {
            f64::NEG_INFINITY
        }
    }

    /// Exact pure-Rust CPU `f64` posterior sampling `theta ~ q(theta | y)` via O(K) KV-cached inversion.
    ///
    /// # Errors
    /// Returns [`SbiError`] if snapshot validation fails, `y` is malformed/non-finite, or
    /// sampling produces non-finite or out-of-support draws.
    pub fn sample_theta_f64(
        &self,
        y: &[f64],
        n_draws: usize,
        rng: &mut Substream,
    ) -> Result<Vec<Vec<f64>>, SbiError> {
        self.validate()?;
        if y.len() != self.obs_dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.obs_dim,
                actual: y.len(),
            });
        }
        if !y.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: "non-finite observation in ExportedTarFlowPosterior::sample_theta_f64"
                    .to_owned(),
            });
        }
        let x = self.scaler.transform_row(y);
        let mut draws = Vec::with_capacity(n_draws);
        for _ in 0..n_draws {
            let z = self.tarflow.sample_z_f64(&x, rng);
            if !z.iter().all(|v| v.is_finite()) {
                return Err(SbiError::NumericalFailure {
                    detail: "non-finite latent sample in ExportedTarFlowPosterior".to_owned(),
                });
            }
            let (u, _) = self.stage0.unwhiten_f64(&z, &x)?;
            let th = support_inverse_vec(&self.bounds, &u);
            if !th.iter().all(|v| v.is_finite())
                || !self
                    .bounds
                    .iter()
                    .zip(th.iter())
                    .all(|(&b, &t)| b.is_in_strict_support(t))
            {
                return Err(SbiError::NumericalFailure {
                    detail: "out-of-support or non-finite draw in ExportedTarFlowPosterior"
                        .to_owned(),
                });
            }
            draws.push(th);
        }
        Ok(draws)
    }
}

/// Unified pure-Rust CPU `f64` posterior returned by [`fit_and_export`] or decoded from `.numsbi/v1`.
#[derive(Clone, Debug)]
pub enum ExportedPosterior {
    Dense(Box<ExportedDensePosterior>),
    Structured(Box<ExportedStructuredPosterior>),
    TarFlow(Box<ExportedTarFlowPosterior>),
}

impl ExportedPosterior {
    /// Reconstruct and validate a dense, structured, or high-D `TarFlow` `GraphIr` posterior from `.numsbi/v1`.
    ///
    /// # Errors
    /// Returns [`SbiError`] if decoding or validation fails.
    pub fn from_numsbi_artifact(artifact: &NumsbiArtifactV1) -> Result<Self, SbiError> {
        let ArtifactPayloadV1::GraphIr(ir) = &artifact.payload else {
            return Err(SbiError::InvalidConfig {
                detail: "expected GraphIr payload for ExportedPosterior".to_owned(),
            });
        };
        let raw: serde_json::Value =
            serde_json::from_str(&ir.config_json).map_err(|e| SbiError::InvalidConfig {
                detail: format!("failed to parse GraphIr config_json: {e}"),
            })?;
        if raw.get("tarflow").is_some() {
            Ok(Self::TarFlow(Box::new(
                ExportedTarFlowPosterior::from_numsbi_artifact(artifact)?,
            )))
        } else if raw.get("encoder").is_some() {
            Ok(Self::Structured(Box::new(
                ExportedStructuredPosterior::from_numsbi_artifact(artifact)?,
            )))
        } else {
            Ok(Self::Dense(Box::new(
                ExportedDensePosterior::from_numsbi_artifact(artifact)?,
            )))
        }
    }

    /// Borrow the dense posterior variant, if applicable.
    #[must_use]
    pub fn as_dense(&self) -> Option<&ExportedDensePosterior> {
        match self {
            Self::Dense(p) => Some(p.as_ref()),
            Self::Structured(_) | Self::TarFlow(_) => None,
        }
    }

    /// Borrow the structured posterior variant, if applicable.
    #[must_use]
    pub fn as_structured(&self) -> Option<&ExportedStructuredPosterior> {
        match self {
            Self::Structured(p) => Some(p.as_ref()),
            Self::Dense(_) | Self::TarFlow(_) => None,
        }
    }

    /// Borrow the high-D `TarFlow` posterior variant, if applicable.
    #[must_use]
    pub fn as_tarflow(&self) -> Option<&ExportedTarFlowPosterior> {
        match self {
            Self::TarFlow(p) => Some(p.as_ref()),
            Self::Dense(_) | Self::Structured(_) => None,
        }
    }

    /// Evaluate dense `log q(theta | y)`; returns `-inf` for structured posteriors.
    #[must_use]
    pub fn log_prob_theta_f64(&self, theta: &[f64], y: &[f64]) -> f64 {
        match self {
            Self::Dense(p) => p.log_prob_theta_f64(theta, y),
            Self::TarFlow(p) => p.log_prob_theta_f64(theta, y),
            Self::Structured(_) => f64::NEG_INFINITY,
        }
    }

    /// Sample from dense `q(theta | y)`.
    ///
    /// # Errors
    /// Returns [`SbiError`] for structured posteriors or invalid observations.
    pub fn sample_theta_f64(
        &self,
        y: &[f64],
        n_draws: usize,
        rng: &mut Substream,
    ) -> Result<Vec<Vec<f64>>, SbiError> {
        match self {
            Self::Dense(p) => p.sample_theta_f64(y, n_draws, rng),
            Self::TarFlow(p) => p.sample_theta_f64(y, n_draws, rng),
            Self::Structured(_) => Err(SbiError::InvalidConfig {
                detail: "sample_theta_f64 requires a dense posterior; use sample_structured_f64"
                    .to_owned(),
            }),
        }
    }

    /// Evaluate structured `log q(theta | obs_rows)`; returns `-inf` for dense posteriors.
    #[must_use]
    pub fn log_prob_structured_f64(&self, theta: &[f64], obs_rows: &[Vec<f64>]) -> f64 {
        match self {
            Self::Structured(p) => p.log_prob_structured_f64(theta, obs_rows),
            Self::Dense(_) | Self::TarFlow(_) => f64::NEG_INFINITY,
        }
    }

    /// Sample from structured `q(theta | obs_rows)`.
    ///
    /// # Errors
    /// Returns [`SbiError`] for dense posteriors or invalid structured observations.
    pub fn sample_structured_f64(
        &self,
        obs_rows: &[Vec<f64>],
        n_draws: usize,
        rng: &mut Substream,
    ) -> Result<Vec<Vec<f64>>, SbiError> {
        match self {
            Self::Structured(p) => p.sample_structured_f64(obs_rows, n_draws, rng),
            Self::Dense(_) | Self::TarFlow(_) => Err(SbiError::InvalidConfig {
                detail:
                    "sample_structured_f64 requires a structured posterior; use sample_theta_f64"
                        .to_owned(),
            }),
        }
    }
}

/// Optional held-out evaluation summary computed purely on CPU `f64` from the exported `.numsbi/v1`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HeldoutEvalMetrics {
    pub n_eval: usize,
    pub n_draws: usize,
    pub mean_heldout_log_q: f64,
    pub mean_energy_score: f64,
    /// Mean pure-Rust CPU `f64` posterior inference wall time per observation (`log_prob_theta_f64`
    /// + `sample_theta_f64` for `n_draws`, excluding post-hoc `energy_score` computation).
    pub cpu_infer_ms_per_obs: f64,
}

/// End-to-end training, parity, contract-verification, and held-out report.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FitExportReport {
    pub plan: GpuSbiArchitecturePlan,
    pub backend: TrainBackendKind,
    pub arch: GpuArchTier,
    pub epochs_run: usize,
    pub best_val_log_q: f64,
    pub train_wall_s: f64,
    pub contract_verified: bool,
    pub parity_median_nats: f64,
    pub parity_p90_nats: f64,
    pub parity_max_nats: f64,
    pub grad_max_rel_err: f64,
    pub stack_weights: Vec<f64>,
    pub heldout: Option<HeldoutEvalMetrics>,
}

/// Complete output of [`fit_and_export`].
pub struct FitExportOutput {
    pub artifact: NumsbiArtifactV1,
    pub posterior: ExportedPosterior,
    pub report: FitExportReport,
}

fn euclidean_dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = x - y;
            d * d
        })
        .sum::<f64>()
        .sqrt()
}

/// Unbiased finite-sample Energy Score: `E||X - y|| - 0.5 * E||X - X'||` (lower is better).
pub(crate) fn energy_score(draws: &[Vec<f64>], truth: &[f64]) -> f64 {
    let m = draws.len();
    if m < 2 {
        return f64::NAN;
    }
    let term1 = draws.iter().map(|d| euclidean_dist(d, truth)).sum::<f64>() / (m as f64);
    let mut pair_sum = 0.0_f64;
    for i in 0..m {
        for j in (i + 1)..m {
            pair_sum += euclidean_dist(&draws[i], &draws[j]);
        }
    }
    let term2 = pair_sum / ((m * (m - 1)) as f64);
    term1 - term2
}

/// Measure op-family VJP parity on `ad_dev` covering:
/// 1. `shifted_softplus_arcsinh_burn` (including `raw == 0`),
/// 2. `rqs_forward_burn` w.r.t. BOTH input `x` AND spline `raw` parameters (`rqs_backward_1d`),
/// 3. dense `Tensor::matmul` w.r.t. BOTH operands `A` and `B` (`C @ B^T` and `A^T @ C`).
pub(crate) fn measure_op_vjp_parity(ad_dev: &Device) -> (Vec<f64>, Vec<f64>) {
    // 1) shifted_softplus_arcsinh_burn VJP at 8 points including 0.0
    let xs = [-4.0_f32, -1.5, -0.25, 0.0, 0.25, 1.5, 4.0, 8.0];
    let t = Tensor::<1>::from_floats(xs.as_slice(), ad_dev)
        .reshape([1, 2, 4])
        .require_grad();
    let y = shifted_softplus_arcsinh_burn(t.clone());
    let g_map = y.sum().backward();
    let g_sp: Vec<f32> = t.grad(&g_map).unwrap().into_data().try_to_vec().unwrap();

    let mut gpu_g = Vec::with_capacity(128);
    let mut ref_g = Vec::with_capacity(128);
    let sp_f64 = |raw: f64| {
        let z = raw.asinh() + f64::from(0.541_324_85_f32);
        let sp = if z > 0.0 {
            z + (-z).exp().ln_1p()
        } else {
            z.exp().ln_1p()
        };
        sp.max(1e-5)
    };
    let eps = 1e-6_f64;
    for (&xv, &gv) in xs.iter().zip(g_sp.iter()) {
        let x64 = f64::from(xv);
        let fd = (sp_f64(x64 + eps) - sp_f64(x64 - eps)) / (2.0 * eps);
        gpu_g.push(f64::from(gv));
        ref_g.push(fd);
    }

    // 2) rqs_forward_burn VJP w.r.t. BOTH `x` and `raw` spline parameters (`rqs_backward_1d`)
    let mut rng = Substream::new(2027_0102, PhaseDomain::Pilot, 0x564A_504F, 0);
    let rqs_x = [-1.2_f32, -0.3, 0.4, 1.5];
    let n_bins = 6_usize;
    let p_dim = 3 * n_bins - 1;
    let bound = 5.0_f32;
    let raw_p: Vec<f32> = (0..(4 * p_dim))
        .map(|_| (0.35 * rng.normal_f64()) as f32)
        .collect();
    let tx = Tensor::<1>::from_floats(rqs_x.as_slice(), ad_dev)
        .reshape([2, 2])
        .require_grad();
    let tr = Tensor::<1>::from_floats(raw_p.as_slice(), ad_dev)
        .reshape([2, 2, p_dim])
        .require_grad();
    let (ry, rld) = rqs_forward_burn(tx.clone(), tr.clone(), n_bins, bound);
    let g_rqs_map = (ry.mul_scalar(0.7) - rld.mul_scalar(1.3)).sum().backward();
    let g_rqs_x: Vec<f32> = tx
        .grad(&g_rqs_map)
        .unwrap()
        .into_data()
        .try_to_vec()
        .unwrap();
    let g_rqs_raw: Vec<f32> = tr
        .grad(&g_rqs_map)
        .unwrap()
        .into_data()
        .try_to_vec()
        .unwrap();
    let mut graw_ref = vec![0.0_f64; p_dim];
    for idx in 0..4 {
        let raw_f64: Vec<f64> = raw_p[idx * p_dim..(idx + 1) * p_dim]
            .iter()
            .map(|&v| f64::from(v))
            .collect();
        let gx_ref = numenomics_sbi::rqs_ref::rqs_backward_1d(
            f64::from(rqs_x[idx]),
            &raw_f64,
            n_bins,
            f64::from(bound),
            0.7,
            -1.3,
            &mut graw_ref,
        );
        gpu_g.push(f64::from(g_rqs_x[idx]));
        ref_g.push(gx_ref);
        for k in 0..p_dim {
            gpu_g.push(f64::from(g_rqs_raw[idx * p_dim + k]));
            ref_g.push(graw_ref[k]);
        }
    }

    // 3) Dense matmul VJP w.r.t. BOTH `A` (`C @ B^T`) and `B` (`A^T @ C`)
    let a_v: Vec<f32> = (0..16).map(|_| rng.normal_f64() as f32).collect();
    let b_v: Vec<f32> = (0..16).map(|_| rng.normal_f64() as f32).collect();
    let c_v: Vec<f32> = (0..16).map(|_| rng.normal_f64() as f32).collect();
    let a_t = Tensor::<1>::from_floats(a_v.as_slice(), ad_dev)
        .reshape([4, 4])
        .require_grad();
    let b_t = Tensor::<1>::from_floats(b_v.as_slice(), ad_dev)
        .reshape([4, 4])
        .require_grad();
    let c_t = Tensor::<1>::from_floats(c_v.as_slice(), ad_dev).reshape([4, 4]);
    let mm_grads = (a_t.clone().matmul(b_t.clone()) * c_t).sum().backward();
    let ga: Vec<f32> = a_t
        .grad(&mm_grads)
        .unwrap()
        .into_data()
        .try_to_vec()
        .unwrap();
    let gb: Vec<f32> = b_t
        .grad(&mm_grads)
        .unwrap()
        .into_data()
        .try_to_vec()
        .unwrap();
    for i in 0..4 {
        for k in 0..4 {
            let mut ref_a = 0.0_f64;
            let mut ref_b = 0.0_f64;
            for j in 0..4 {
                ref_a += f64::from(c_v[i * 4 + j]) * f64::from(b_v[k * 4 + j]);
                ref_b += f64::from(a_v[j * 4 + i]) * f64::from(c_v[j * 4 + k]);
            }
            gpu_g.push(f64::from(ga[i * 4 + k]));
            ref_g.push(ref_a);
            gpu_g.push(f64::from(gb[i * 4 + k]));
            ref_g.push(ref_b);
        }
    }

    (gpu_g, ref_g)
}

/// Measure full-batch input-gradient AND model-parameter VJP parity on `ad_dev` vs central
/// finite-difference CPU `f64`.
fn measure_full_batch_vjp_parity(
    ad_dev: &Device,
    z_probe: &[Vec<f64>],
    x_probe: &[Vec<f64>],
    gpu_eval: impl Fn(Tensor<2>, Tensor<2>) -> Tensor<1>,
    extract_param_grads: impl Fn(&burn::tensor::Gradients) -> Vec<f64>,
    cpu64_eval: impl Fn(&[f64], &[f64]) -> f64,
    cpu64_param_fd: impl Fn(&[Vec<f64>], &[Vec<f64>]) -> Vec<f64>,
) -> (Vec<f64>, Vec<f64>) {
    let n = z_probe.len().min(4);
    let d = z_probe[0].len();
    let dx = x_probe[0].len();
    let z_flat: Vec<f32> = z_probe[..n]
        .iter()
        .flat_map(|r| r.iter().map(|&v| v as f32))
        .collect();
    let x_flat: Vec<f32> = x_probe[..n]
        .iter()
        .flat_map(|r| r.iter().map(|&v| v as f32))
        .collect();
    let tz = Tensor::<1>::from_floats(z_flat.as_slice(), ad_dev)
        .reshape([n, d])
        .require_grad();
    let tx = Tensor::<1>::from_floats(x_flat.as_slice(), ad_dev).reshape([n, dx]);
    let lp = gpu_eval(tz.clone(), tx);
    let grads = lp.sum().backward();
    let g_gpu: Vec<f32> = tz.grad(&grads).unwrap().into_data().try_to_vec().unwrap();
    let g_param_gpu = extract_param_grads(&grads);
    let g_param_ref = cpu64_param_fd(&z_probe[..n], &x_probe[..n]);
    assert_eq!(
        g_param_gpu.len(),
        g_param_ref.len(),
        "parameter VJP parity vector length mismatch"
    );

    let eps = 1e-5_f64;
    let mut out_gpu = Vec::with_capacity(n * d + g_param_gpu.len());
    let mut out_ref = Vec::with_capacity(n * d + g_param_ref.len());
    for i in 0..n {
        let mut zp = z_probe[i].clone();
        let mut zm = z_probe[i].clone();
        for j in 0..d {
            let orig = z_probe[i][j];
            zp[j] = orig + eps;
            zm[j] = orig - eps;
            let fd = (cpu64_eval(&zp, &x_probe[i]) - cpu64_eval(&zm, &x_probe[i])) / (2.0 * eps);
            zp[j] = orig;
            zm[j] = orig;
            out_gpu.push(f64::from(g_gpu[i * d + j]));
            out_ref.push(fd);
        }
    }
    out_gpu.extend_from_slice(&g_param_gpu);
    out_ref.extend_from_slice(&g_param_ref);
    (out_gpu, out_ref)
}

/// Cosine learning rate schedule with 5% linear warmup.
pub(crate) fn cosine_lr(base_lr: f64, step: usize, total_steps: usize) -> f64 {
    let warmup = (total_steps / 20).max(1);
    if step < warmup {
        base_lr * (0.1 + 0.9 * ((step + 1) as f64) / (warmup as f64))
    } else {
        let prog =
            ((step - warmup) as f64 / (total_steps.saturating_sub(warmup).max(1)) as f64).min(1.0);
        base_lr * 0.5 * (1.0 + (core::f64::consts::PI * prog).cos())
    }
}

/// End-to-end portable Burn GPU SBI trainer -> `.numsbi/v1` exporter -> pure-Rust CPU `f64` evaluator.
///
/// # Errors
/// Returns [`SbiError`] on malformed dataset, failed Stage-0 Cholesky, or `.numsbi/v1` contract failure.
#[allow(clippy::too_many_lines)]
pub fn fit_and_export(
    dataset: &TrainDataset,
    opts: &TrainOptions,
    device: &Device,
) -> Result<FitExportOutput, SbiError> {
    match dataset.modality {
        GpuSbiObsModality::ExchangeableSet | GpuSbiObsModality::Sequence1D => {
            return crate::trainer_structured::fit_and_export_structured(dataset, opts, device);
        }
        GpuSbiObsModality::ArbitraryMask => {
            return Err(SbiError::InvalidConfig {
                detail: "fit_and_export does not yet support GpuSbiObsModality::ArbitraryMask"
                    .to_owned(),
            });
        }
        GpuSbiObsModality::Dense => {}
    }
    let n_total = dataset.thetas.len();
    if n_total < 80 || dataset.ys.len() != n_total {
        return Err(SbiError::InsufficientData {
            detail: format!(
                "fit_and_export requires >= 80 matched (theta, y) pairs, got thetas={n_total}, ys={}",
                dataset.ys.len()
            ),
        });
    }
    if dataset.param_dim < 2 || dataset.obs_dim < 1 || dataset.bounds.len() != dataset.param_dim {
        return Err(SbiError::InvalidConfig {
            detail: format!(
                "invalid dimensions: param_dim={}, obs_dim={}, bounds={}",
                dataset.param_dim,
                dataset.obs_dim,
                dataset.bounds.len()
            ),
        });
    }

    if opts.max_vram_mib < 256 {
        return Err(SbiError::InvalidConfig {
            detail: format!("max_vram_mib must be >= 256 MiB, got {}", opts.max_vram_mib),
        });
    }
    for (row_idx, (th, y)) in dataset.thetas.iter().zip(dataset.ys.iter()).enumerate() {
        if th.len() != dataset.param_dim {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "training theta length mismatch at row {row_idx}: expected {}, got {}",
                    dataset.param_dim,
                    th.len()
                ),
            });
        }
        if y.len() != dataset.obs_dim {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "training observation length mismatch at row {row_idx}: expected {}, got {}",
                    dataset.obs_dim,
                    y.len()
                ),
            });
        }
        if !y.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: format!("non-finite training observation at row {row_idx}"),
            });
        }
    }
    match (&dataset.test_thetas, &dataset.test_ys) {
        (Some(tt), Some(ty)) => {
            if tt.len() != ty.len() {
                return Err(SbiError::InvalidConfig {
                    detail: format!(
                        "held-out test array length mismatch: test_thetas={}, test_ys={}",
                        tt.len(),
                        ty.len()
                    ),
                });
            }
            for (row_idx, (th, y)) in tt.iter().zip(ty.iter()).enumerate() {
                if th.len() != dataset.param_dim || y.len() != dataset.obs_dim {
                    return Err(SbiError::InvalidConfig {
                        detail: format!(
                            "held-out test row {row_idx} dimension mismatch: theta={} (expected {}), y={} (expected {})",
                            th.len(),
                            dataset.param_dim,
                            y.len(),
                            dataset.obs_dim
                        ),
                    });
                }
                if !th.iter().all(|v| v.is_finite()) || !y.iter().all(|v| v.is_finite()) {
                    return Err(SbiError::NumericalFailure {
                        detail: format!("non-finite held-out test entry at row {row_idx}"),
                    });
                }
            }
        }
        (None, None) => {}
        _ => {
            return Err(SbiError::InvalidConfig {
                detail: "test_thetas and test_ys must either both be present or both be omitted"
                    .to_owned(),
            });
        }
    }

    let mut plan = select_gpu_sbi_architecture(GpuSbiRoutingRequest {
        theta_dim: dataset.param_dim,
        n_sim: n_total,
        modality: dataset.modality,
        max_vram_mib: opts.max_vram_mib,
    });

    // 1) Deterministic 90/10 train/val split + CPU f64 support, IsotropicRmsScaler, Stage-0 Schur
    let mut split_rng = Substream::new(opts.seed, PhaseDomain::Pilot, 0x5350_4C54, 0);
    let mut perm: Vec<usize> = (0..n_total).collect();
    for i in (1..n_total).rev() {
        let j = (split_rng.uniform_f64().clamp(0.0, 1.0 - 1e-12) * ((i + 1) as f64)) as usize;
        perm.swap(i, j);
    }
    let n_val = (n_total / 10).max(16).min(n_total / 3);
    let idx_val = &perm[..n_val];
    let idx_tr = &perm[n_val..];
    let n_tr = idx_tr.len();

    let mut u_tr = Vec::with_capacity(n_tr);
    let mut y_tr_raw = Vec::with_capacity(n_tr);
    for &idx in idx_tr {
        let (u, _) =
            support_forward_vec(&dataset.bounds, &dataset.thetas[idx], true).ok_or_else(|| {
                SbiError::NumericalFailure {
                    detail: format!("non-finite or out-of-support training theta at row {idx}"),
                }
            })?;
        u_tr.push(u);
        y_tr_raw.push(dataset.ys[idx].clone());
    }

    let scaler = IsotropicRmsScaler::fit_train_only(&y_tr_raw, 100.0);
    let x_tr: Vec<Vec<f64>> = y_tr_raw.iter().map(|r| scaler.transform_row(r)).collect();

    let stage0 = Stage0RidgeTransport::fit_train_only(&u_tr, &x_tr, 1e-4)?;

    let mut z_tr = Vec::with_capacity(n_tr);
    for i in 0..n_tr {
        let (z, _) = stage0.whiten_f64(&u_tr[i], &x_tr[i])?;
        z_tr.push(z);
    }

    let mut z_val = Vec::with_capacity(n_val);
    let mut x_val = Vec::with_capacity(n_val);
    for &idx in idx_val {
        let (u, _) =
            support_forward_vec(&dataset.bounds, &dataset.thetas[idx], true).ok_or_else(|| {
                SbiError::NumericalFailure {
                    detail: format!("non-finite validation theta at row {idx}"),
                }
            })?;
        let x = scaler.transform_row(&dataset.ys[idx]);
        let (z, _) = stage0.whiten_f64(&u, &x)?;
        z_val.push(z);
        x_val.push(x);
    }

    // Build deterministic n_probe >= 64 parity probe set (validation first, topped up from train if n_val < 64)
    let n_probe = NUMSBI_MIN_PROBE_COUNT;
    let mut z_probe = Vec::with_capacity(n_probe);
    let mut x_probe = Vec::with_capacity(n_probe);
    for i in 0..n_val.min(n_probe) {
        z_probe.push(z_val[i].clone());
        x_probe.push(x_val[i].clone());
    }
    for i in 0..n_probe.saturating_sub(z_probe.len()) {
        z_probe.push(z_tr[i].clone());
        x_probe.push(x_tr[i].clone());
    }

    let ad_dev = device.clone().autodiff();
    let t_start = Instant::now();
    // On GPU backends, use >=128/256 batch size by default to minimize host/VMBus dispatch overhead
    // while keeping VRAM well below the 8 GB portability ceiling.
    let default_bs = if matches!(
        opts.backend,
        TrainBackendKind::BurnCuda | TrainBackendKind::BurnWgpuVulkan
    ) {
        if n_tr >= 2048 {
            plan.batch_size.max(256)
        } else {
            plan.batch_size.max(128)
        }
    } else {
        plan.batch_size
    };
    let bs = opts.batch_size.unwrap_or(default_bs).min(n_tr).max(1);
    plan.batch_size = bs;
    let steps_per_epoch = (n_tr / bs).max(1);
    let total_steps = opts.epochs.max(1) * steps_per_epoch;

    // Upload training set ONCE to device to avoid per-step host-to-device transfer overhead
    let z_tr_f32: Vec<f32> = z_tr
        .iter()
        .flat_map(|r| r.iter().map(|&v| v as f32))
        .collect();
    let x_tr_f32: Vec<f32> = x_tr
        .iter()
        .flat_map(|r| r.iter().map(|&v| v as f32))
        .collect();
    let z_tr_dev =
        Tensor::<1>::from_floats(z_tr_f32.as_slice(), &ad_dev).reshape([n_tr, dataset.param_dim]);
    let x_tr_dev =
        Tensor::<1>::from_floats(x_tr_f32.as_slice(), &ad_dev).reshape([n_tr, dataset.obs_dim]);

    enum TrainedDenseCore {
        Dense(ExportedFlowCore),
        TarFlow(CpuTarFlowSnapshot),
    }

    // 2) Router-driven Burn GPU training + parity probing
    let (
        topology,
        trained_core,
        coupling_visits,
        req_depth,
        mut blobs,
        stack_weights,
        epochs_run,
        best_val_log_q,
        parity_ev,
        grad_receipt,
    ) = match plan.flow {
        GpuSbiFlowPlan::BatchedRqsSpline {
            num_members,
            depth,
            hidden_width,
            num_bins,
        } => {
            let lr = opts.learning_rate.unwrap_or(2.0e-3);
            let wd = opts.weight_decay.unwrap_or(1.0e-3);
            let cfg = GmmCouplingConfig {
                dim: dataset.param_dim,
                cond_dim: dataset.obs_dim,
                n_blocks: depth,
                n_bins: num_bins,
                bound: 5.0,
                hidden_dim: hidden_width,
                n_components: 4,
                base_df: Some(7.0),
                epochs: opts.epochs,
                batch_size: bs,
                learning_rate: lr,
                weight_decay: wd,
                cautious_weight_decay: true,
            };

            let mut ens = BatchedRqsCouplingEnsemble::new(&cfg, num_members, opts.seed, &ad_dev);
            let mut optim = AdamWConfig::new()
                .with_weight_decay(wd)
                .with_cautious_weight_decay(true)
                .init();
            let mut step_rng = Substream::new(opts.seed, PhaseDomain::Pilot, 0x5251_5342, 0);
            let mut order: Vec<usize> = (0..n_tr).collect();

            let z_val_f32: Vec<f32> = z_val
                .iter()
                .flat_map(|r| r.iter().map(|&v| v as f32))
                .collect();
            let x_val_f32: Vec<f32> = x_val
                .iter()
                .flat_map(|r| r.iter().map(|&v| v as f32))
                .collect();
            let tz_val_m = Tensor::<1>::from_floats(z_val_f32.as_slice(), &ad_dev)
                .reshape([1, n_val, dataset.param_dim])
                .expand([num_members, n_val, dataset.param_dim]);
            let tx_val_m = Tensor::<1>::from_floats(x_val_f32.as_slice(), &ad_dev)
                .reshape([1, n_val, dataset.obs_dim])
                .expand([num_members, n_val, dataset.obs_dim]);

            let eval_val_mat = |m: &BatchedRqsCouplingEnsemble| -> Vec<Vec<f64>> {
                let flat: Vec<f32> = m
                    .log_prob_members(tz_val_m.clone(), tx_val_m.clone())
                    .into_data()
                    .try_to_vec()
                    .unwrap();
                (0..num_members)
                    .map(|mi| {
                        flat[mi * n_val..(mi + 1) * n_val]
                            .iter()
                            .map(|&v| f64::from(v))
                            .collect()
                    })
                    .collect()
            };
            let uniform_ens_score = |mat: &[Vec<f64>]| -> f64 {
                let log_inv_m = -(num_members as f64).ln();
                let mut sum = 0.0_f64;
                for n in 0..n_val {
                    let mut m_max = f64::NEG_INFINITY;
                    for row in mat {
                        m_max = m_max.max(row[n]);
                    }
                    let s: f64 = mat.iter().map(|row| (row[n] - m_max).exp()).sum();
                    sum += m_max + s.ln() + log_inv_m;
                }
                sum / (n_val as f64)
            };

            let mut best_val = uniform_ens_score(&eval_val_mat(&ens));
            let mut best_ens = ens.clone();
            let mut no_improve = 0_usize;
            let mut step_idx = 0_usize;
            let mut epochs_done = 0_usize;

            for ep in 0..opts.epochs {
                for i in (1..n_tr).rev() {
                    let j = (step_rng.uniform_f64().clamp(0.0, 1.0 - 1e-12) * ((i + 1) as f64))
                        as usize;
                    order.swap(i, j);
                }
                let order_i32: Vec<i32> = order.iter().map(|&v| v as i32).collect();
                let order_dev =
                    Tensor::<1, Int>::from_data(TensorData::new(order_i32, [n_tr]), &ad_dev);
                for blk in 0..steps_per_epoch {
                    let idx = order_dev.clone().slice(blk * bs..(blk + 1) * bs);
                    let tz_m = z_tr_dev
                        .clone()
                        .select(0, idx.clone())
                        .unsqueeze_dim::<3>(0)
                        .expand([num_members, bs, dataset.param_dim]);
                    let tx_m = x_tr_dev
                        .clone()
                        .select(0, idx)
                        .unsqueeze_dim::<3>(0)
                        .expand([num_members, bs, dataset.obs_dim]);
                    let loss = ens.log_prob_members(tz_m, tx_m).mean_dim(1).sum().neg();
                    let grads = GradientsParams::from_grads(loss.backward(), &ens);
                    let cur_lr = cosine_lr(lr, step_idx, total_steps);
                    ens = optim.step(cur_lr, ens, grads);
                    step_idx += 1;
                }
                epochs_done = ep + 1;
                let v = uniform_ens_score(&eval_val_mat(&ens));
                if v.is_finite() && v > best_val + 1e-4 {
                    best_val = v;
                    best_ens = ens.clone();
                    no_improve = 0;
                } else {
                    no_improve += 1;
                    if no_improve >= opts.patience {
                        break;
                    }
                }
            }

            let val_mat = eval_val_mat(&best_ens);
            let stack_w = fit_log_score_stacking_weights_f64(&val_mat, 100);
            let stack_w_f32: Vec<f32> = stack_w.iter().map(|&w| w as f32).collect();
            let w_sum_f64: f64 = stack_w.iter().sum();
            let stacked_val_log_q: f64 = (0..n_val)
                .map(|i| {
                    let terms: Vec<f64> = val_mat
                        .iter()
                        .zip(stack_w.iter())
                        .map(|(row, &w)| {
                            if w <= 0.0 {
                                f64::NEG_INFINITY
                            } else {
                                (w / w_sum_f64).ln() + row[i]
                            }
                        })
                        .collect();
                    log_sum_exp(&terms)
                })
                .sum::<f64>()
                / (n_val as f64);

            let ens_snap = CpuRqsEnsembleSnapshot {
                members: best_ens.export_cpu_snapshots(),
                stack_weights: stack_w.clone(),
            };

            // Parity probe on n_probe = 64 deterministic points
            let zp_f32: Vec<f32> = z_probe
                .iter()
                .flat_map(|r| r.iter().map(|&v| v as f32))
                .collect();
            let xp_f32: Vec<f32> = x_probe
                .iter()
                .flat_map(|r| r.iter().map(|&v| v as f32))
                .collect();
            let gpu_lp: Vec<f64> = best_ens
                .log_prob_stacked(
                    Tensor::<1>::from_floats(zp_f32.as_slice(), &ad_dev)
                        .reshape([n_probe, dataset.param_dim]),
                    Tensor::<1>::from_floats(xp_f32.as_slice(), &ad_dev)
                        .reshape([n_probe, dataset.obs_dim]),
                    &stack_w_f32,
                )
                .into_data()
                .try_to_vec::<f32>()
                .unwrap()
                .into_iter()
                .map(f64::from)
                .collect();
            let cpu32_lp: Vec<f64> = (0..n_probe)
                .map(|i| {
                    ens_snap.log_prob_u_cpu_f32(
                        &zp_f32[i * dataset.param_dim..(i + 1) * dataset.param_dim],
                        &xp_f32[i * dataset.obs_dim..(i + 1) * dataset.obs_dim],
                    )
                })
                .collect();
            let cpu64_lp: Vec<f64> = (0..n_probe)
                .map(|i| ens_snap.log_prob_u_f64(&z_probe[i], &x_probe[i]))
                .collect();
            let parity_ev = build_log_density_parity_evidence(&gpu_lp, &cpu32_lp, &cpu64_lp);

            let (op_g, op_r) = measure_op_vjp_parity(&ad_dev);
            // Select dominant ensemble member (weight >= 1/M) for parameter VJP parity
            let dom_mi = stack_w
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(idx, _)| idx);
            let l2_len = ens_snap.members[dom_mi].blocks[0].l2.bias.len();
            let base_len = ens_snap.members[dom_mi].base_l1.bias.len();
            let n_l2_chk = l2_len.min(8);
            let n_base_chk = base_len.min(8);
            let (bat_g, bat_r) = measure_full_batch_vjp_parity(
                &ad_dev,
                &z_probe,
                &x_probe,
                |tz, tx| best_ens.log_prob_stacked(tz, tx, &stack_w_f32),
                |grads| {
                    let mut out = Vec::with_capacity(n_l2_chk + n_base_chk);
                    let g_l2 = best_ens
                        .first_block_l2_bias_grad_f64(grads)
                        .expect("missing blocks[0].l2.bias grad");
                    let g_base = best_ens
                        .base_l1_bias_grad_f64(grads)
                        .expect("missing base.l1.bias grad");
                    out.extend_from_slice(&g_l2[dom_mi * l2_len..dom_mi * l2_len + n_l2_chk]);
                    out.extend_from_slice(
                        &g_base[dom_mi * base_len..dom_mi * base_len + n_base_chk],
                    );
                    out
                },
                |z, x| ens_snap.log_prob_u_f64(z, x),
                |zs, xs| {
                    let eps = 1e-5_f64;
                    let mut out = Vec::with_capacity(n_l2_chk + n_base_chk);
                    let mut s_mut = ens_snap.clone();
                    for k in 0..n_l2_chk {
                        let orig = s_mut.members[dom_mi].blocks[0].l2.bias[k];
                        s_mut.members[dom_mi].blocks[0].l2.bias[k] = orig + eps;
                        let lp_p: f64 = zs
                            .iter()
                            .zip(xs.iter())
                            .map(|(z, x)| s_mut.log_prob_u_f64(z, x))
                            .sum();
                        s_mut.members[dom_mi].blocks[0].l2.bias[k] = orig - eps;
                        let lp_m: f64 = zs
                            .iter()
                            .zip(xs.iter())
                            .map(|(z, x)| s_mut.log_prob_u_f64(z, x))
                            .sum();
                        s_mut.members[dom_mi].blocks[0].l2.bias[k] = orig;
                        out.push((lp_p - lp_m) / (2.0 * eps));
                    }
                    for k in 0..n_base_chk {
                        let orig = s_mut.members[dom_mi].base_l1.bias[k];
                        s_mut.members[dom_mi].base_l1.bias[k] = orig + eps;
                        let lp_p: f64 = zs
                            .iter()
                            .zip(xs.iter())
                            .map(|(z, x)| s_mut.log_prob_u_f64(z, x))
                            .sum();
                        s_mut.members[dom_mi].base_l1.bias[k] = orig - eps;
                        let lp_m: f64 = zs
                            .iter()
                            .zip(xs.iter())
                            .map(|(z, x)| s_mut.log_prob_u_f64(z, x))
                            .sum();
                        s_mut.members[dom_mi].base_l1.bias[k] = orig;
                        out.push((lp_p - lp_m) / (2.0 * eps));
                    }
                    out
                },
            );
            let grad_rec = build_grad_parity_receipt(
                opts.driver_build_id.clone(),
                &op_g,
                &op_r,
                &bat_g,
                &bat_r,
                5.0e-2,
            );
            let visits = ens_snap.members[0].coupling_visits();
            let req_depth = visits.len();
            let mut blobs = Vec::new();
            blobs.push(NamedTensorBlob {
                name: "ensemble.stack_weights".to_owned(),
                shape: vec![stack_w.len()],
                data: stack_w.clone(),
            });
            for (mi, mem) in ens_snap.members.iter().enumerate() {
                for mut b in mem.to_named_tensor_blobs() {
                    b.name = format!("m{mi}.{}", b.name);
                    blobs.push(b);
                }
            }
            (
                GraphTopologyKind::GmmCouplingFlow,
                TrainedDenseCore::Dense(ExportedFlowCore::GmmRqsEnsemble(ens_snap)),
                visits,
                req_depth,
                blobs,
                stack_w,
                epochs_done,
                stacked_val_log_q,
                parity_ev,
                grad_rec,
            )
        }
        GpuSbiFlowPlan::BatchedDualCoupling {
            num_members,
            depth,
            hidden_width,
            use_conformal_mobius,
            use_low_rank_base,
            low_rank_dim,
        } => {
            let lr = opts.learning_rate.unwrap_or(1.0e-3);
            let wd = opts.weight_decay.unwrap_or(3.0e-3);
            let eff_low_rank = if use_low_rank_base {
                low_rank_dim.min(dataset.param_dim)
            } else {
                0
            };
            let cfg = BatchedDualCouplingConfig {
                num_members,
                dim: dataset.param_dim,
                cond_dim: dataset.obs_dim,
                depth,
                hidden_dim: hidden_width,
                seed: opts.seed,
                use_conformal_mobius,
                mobius_max_ball_norm: 0.85,
                low_rank_dim: eff_low_rank,
            };
            let mut ens = BatchedDualCouplingEnsemble::new(&cfg, &ad_dev);
            let mut optim = AdamWConfig::new()
                .with_weight_decay(wd)
                .with_cautious_weight_decay(true)
                .init();
            plan.ensemble_members = num_members;
            plan.flow = GpuSbiFlowPlan::BatchedDualCoupling {
                num_members,
                depth,
                hidden_width,
                use_conformal_mobius,
                use_low_rank_base: eff_low_rank > 0,
                low_rank_dim: eff_low_rank,
            };
            let mut step_rng = Substream::new(opts.seed, PhaseDomain::Pilot, 0x4443_454E, 0);
            let mut order: Vec<usize> = (0..n_tr).collect();

            let z_val_f32: Vec<f32> = z_val
                .iter()
                .flat_map(|r| r.iter().map(|&v| v as f32))
                .collect();
            let x_val_f32: Vec<f32> = x_val
                .iter()
                .flat_map(|r| r.iter().map(|&v| v as f32))
                .collect();
            let tz_val_m = Tensor::<1>::from_floats(z_val_f32.as_slice(), &ad_dev)
                .reshape([1, n_val, dataset.param_dim])
                .expand([num_members, n_val, dataset.param_dim]);
            let tx_val_m = Tensor::<1>::from_floats(x_val_f32.as_slice(), &ad_dev)
                .reshape([1, n_val, dataset.obs_dim])
                .expand([num_members, n_val, dataset.obs_dim]);

            let eval_val_mat = |m: &BatchedDualCouplingEnsemble| -> Vec<Vec<f64>> {
                let flat: Vec<f32> = m
                    .log_prob_members(tz_val_m.clone(), tx_val_m.clone())
                    .into_data()
                    .try_to_vec()
                    .unwrap();
                (0..num_members)
                    .map(|mi| {
                        flat[mi * n_val..(mi + 1) * n_val]
                            .iter()
                            .map(|&v| f64::from(v))
                            .collect()
                    })
                    .collect()
            };
            let uniform_ens_score = |mat: &[Vec<f64>]| -> f64 {
                let log_inv_m = -(num_members as f64).ln();
                let mut sum = 0.0_f64;
                for n in 0..n_val {
                    let mut m_max = f64::NEG_INFINITY;
                    for row in mat {
                        m_max = m_max.max(row[n]);
                    }
                    let s: f64 = mat.iter().map(|row| (row[n] - m_max).exp()).sum();
                    sum += m_max + s.ln() + log_inv_m;
                }
                sum / (n_val as f64)
            };

            let mut best_val = uniform_ens_score(&eval_val_mat(&ens));
            let mut best_ens = ens.clone();
            let mut no_improve = 0_usize;
            let mut step_idx = 0_usize;
            let mut epochs_done = 0_usize;

            for ep in 0..opts.epochs {
                for i in (1..n_tr).rev() {
                    let j = (step_rng.uniform_f64().clamp(0.0, 1.0 - 1e-12) * ((i + 1) as f64))
                        as usize;
                    order.swap(i, j);
                }
                let order_i32: Vec<i32> = order.iter().map(|&v| v as i32).collect();
                let order_dev =
                    Tensor::<1, Int>::from_data(TensorData::new(order_i32, [n_tr]), &ad_dev);
                for blk in 0..steps_per_epoch {
                    let idx = order_dev.clone().slice(blk * bs..(blk + 1) * bs);
                    let tz_m = z_tr_dev
                        .clone()
                        .select(0, idx.clone())
                        .unsqueeze_dim::<3>(0)
                        .expand([num_members, bs, dataset.param_dim]);
                    let tx_m = x_tr_dev
                        .clone()
                        .select(0, idx)
                        .unsqueeze_dim::<3>(0)
                        .expand([num_members, bs, dataset.obs_dim]);
                    let loss = ens.log_prob_members(tz_m, tx_m).mean_dim(1).sum().neg();
                    let grads = GradientsParams::from_grads(loss.backward(), &ens);
                    let cur_lr = cosine_lr(lr, step_idx, total_steps);
                    ens = optim.step(cur_lr, ens, grads);
                    step_idx += 1;
                }
                epochs_done = ep + 1;
                let v = uniform_ens_score(&eval_val_mat(&ens));
                if v.is_finite() && v > best_val + 1e-4 {
                    best_val = v;
                    best_ens = ens.clone();
                    no_improve = 0;
                } else {
                    no_improve += 1;
                    if no_improve >= opts.patience {
                        break;
                    }
                }
            }

            let best_val_mat = eval_val_mat(&best_ens);
            let stack_w = fit_log_score_stacking_weights_f64(&best_val_mat, 100);
            let stack_w_f32: Vec<f32> = stack_w.iter().map(|&w| w as f32).collect();
            let snap = best_ens.to_cpu_snapshot(stack_w.clone());

            let zp_f32: Vec<f32> = z_probe
                .iter()
                .flat_map(|r| r.iter().map(|&v| v as f32))
                .collect();
            let xp_f32: Vec<f32> = x_probe
                .iter()
                .flat_map(|r| r.iter().map(|&v| v as f32))
                .collect();
            let gpu_lp: Vec<f64> = best_ens
                .log_prob_stacked(
                    Tensor::<1>::from_floats(zp_f32.as_slice(), &ad_dev)
                        .reshape([n_probe, dataset.param_dim]),
                    Tensor::<1>::from_floats(xp_f32.as_slice(), &ad_dev)
                        .reshape([n_probe, dataset.obs_dim]),
                    &stack_w_f32,
                )
                .into_data()
                .try_to_vec::<f32>()
                .unwrap()
                .into_iter()
                .map(f64::from)
                .collect();
            let cpu32_lp: Vec<f64> = (0..n_probe)
                .map(|i| {
                    snap.log_prob_z_cpu_f32(
                        &zp_f32[i * dataset.param_dim..(i + 1) * dataset.param_dim],
                        &xp_f32[i * dataset.obs_dim..(i + 1) * dataset.obs_dim],
                    )
                })
                .collect();
            let cpu64_lp: Vec<f64> = (0..n_probe)
                .map(|i| snap.log_prob_z_f64(&z_probe[i], &x_probe[i]))
                .collect();
            let parity_ev = build_log_density_parity_evidence(&gpu_lp, &cpu32_lp, &cpu64_lp);

            let (op_g, op_r) = measure_op_vjp_parity(&ad_dev);
            let d_param = dataset.param_dim;
            let dom_mi = stack_w
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(idx, _)| idx);
            let n_act_chk = d_param.min(8);
            let n_mob_chk = if use_conformal_mobius {
                d_param.min(4)
            } else {
                0
            };
            let n_base_chk = if eff_low_rank > 0 { d_param.min(4) } else { 0 };
            let (bat_g, bat_r) = measure_full_batch_vjp_parity(
                &ad_dev,
                &z_probe,
                &x_probe,
                |tz, tx| best_ens.log_prob_stacked(tz, tx, &stack_w_f32),
                |grads| {
                    let mut out = Vec::with_capacity(n_act_chk + n_mob_chk + n_base_chk);
                    let g_act = best_ens
                        .first_actnorm_bias_grad_f64(grads)
                        .expect("missing acts[0].bias grad");
                    out.extend_from_slice(&g_act[dom_mi * d_param..dom_mi * d_param + n_act_chk]);
                    if n_mob_chk > 0 {
                        let g_mob = best_ens
                            .mobius_out_bias_grad_f64(grads)
                            .expect("missing mobius.mlp.out.bias grad");
                        out.extend_from_slice(
                            &g_mob[dom_mi * d_param..dom_mi * d_param + n_mob_chk],
                        );
                    }
                    if n_base_chk > 0 {
                        let g_base = best_ens
                            .low_rank_mu_bias_grad_f64(grads)
                            .expect("missing low_rank_base.out_mu.bias grad");
                        out.extend_from_slice(
                            &g_base[dom_mi * d_param..dom_mi * d_param + n_base_chk],
                        );
                    }
                    out
                },
                |z, x| snap.log_prob_z_f64(z, x),
                |zs, xs| {
                    let eps = 1e-5_f64;
                    let mut out = Vec::with_capacity(n_act_chk + n_mob_chk + n_base_chk);
                    let mut s_mut = snap.clone();
                    for j in 0..n_act_chk {
                        let orig = s_mut.members[dom_mi].blocks[0].act_bias[j];
                        s_mut.members[dom_mi].blocks[0].act_bias[j] = orig + eps;
                        let lp_p: f64 = zs
                            .iter()
                            .zip(xs.iter())
                            .map(|(z, x)| s_mut.log_prob_z_f64(z, x))
                            .sum();
                        s_mut.members[dom_mi].blocks[0].act_bias[j] = orig - eps;
                        let lp_m: f64 = zs
                            .iter()
                            .zip(xs.iter())
                            .map(|(z, x)| s_mut.log_prob_z_f64(z, x))
                            .sum();
                        s_mut.members[dom_mi].blocks[0].act_bias[j] = orig;
                        out.push((lp_p - lp_m) / (2.0 * eps));
                    }
                    for j in 0..n_mob_chk {
                        let orig = s_mut.members[dom_mi].mobius.as_ref().unwrap().mlp.out.bias[j];
                        s_mut.members[dom_mi].mobius.as_mut().unwrap().mlp.out.bias[j] = orig + eps;
                        let lp_p: f64 = zs
                            .iter()
                            .zip(xs.iter())
                            .map(|(z, x)| s_mut.log_prob_z_f64(z, x))
                            .sum();
                        s_mut.members[dom_mi].mobius.as_mut().unwrap().mlp.out.bias[j] = orig - eps;
                        let lp_m: f64 = zs
                            .iter()
                            .zip(xs.iter())
                            .map(|(z, x)| s_mut.log_prob_z_f64(z, x))
                            .sum();
                        s_mut.members[dom_mi].mobius.as_mut().unwrap().mlp.out.bias[j] = orig;
                        out.push((lp_p - lp_m) / (2.0 * eps));
                    }
                    for j in 0..n_base_chk {
                        let orig = s_mut.members[dom_mi]
                            .low_rank_base
                            .as_ref()
                            .unwrap()
                            .out_mu
                            .bias[j];
                        s_mut.members[dom_mi]
                            .low_rank_base
                            .as_mut()
                            .unwrap()
                            .out_mu
                            .bias[j] = orig + eps;
                        let lp_p: f64 = zs
                            .iter()
                            .zip(xs.iter())
                            .map(|(z, x)| s_mut.log_prob_z_f64(z, x))
                            .sum();
                        s_mut.members[dom_mi]
                            .low_rank_base
                            .as_mut()
                            .unwrap()
                            .out_mu
                            .bias[j] = orig - eps;
                        let lp_m: f64 = zs
                            .iter()
                            .zip(xs.iter())
                            .map(|(z, x)| s_mut.log_prob_z_f64(z, x))
                            .sum();
                        s_mut.members[dom_mi]
                            .low_rank_base
                            .as_mut()
                            .unwrap()
                            .out_mu
                            .bias[j] = orig;
                        out.push((lp_p - lp_m) / (2.0 * eps));
                    }
                    out
                },
            );
            let grad_rec = build_grad_parity_receipt(
                opts.driver_build_id.clone(),
                &op_g,
                &op_r,
                &bat_g,
                &bat_r,
                5.0e-2,
            );
            let visits = snap.coupling_visits();
            let req_depth = visits.len();
            let blobs = snap.to_named_tensor_blobs();
            (
                GraphTopologyKind::GmmCouplingFlow,
                TrainedDenseCore::Dense(ExportedFlowCore::DualCouplingEnsemble(snap)),
                visits,
                req_depth,
                blobs,
                stack_w,
                epochs_done,
                best_val,
                parity_ev,
                grad_rec,
            )
        }
        GpuSbiFlowPlan::TarFlowCausal {
            patch_dim,
            d_model,
            n_heads,
            n_blocks,
            n_layers,
        } => {
            let lr = opts.learning_rate.unwrap_or(8.0e-4);
            let wd = opts.weight_decay.unwrap_or(3.0e-3);
            let (eff_dm, eff_blocks, eff_layers) = if opts.max_vram_mib < 1024 {
                (d_model.min(64), n_blocks.min(2), n_layers.min(1))
            } else {
                (d_model, n_blocks, n_layers)
            };
            let cfg = TarFlowConfig {
                dim: dataset.param_dim,
                cond_dim: dataset.obs_dim,
                patch_dim,
                d_model: eff_dm,
                n_heads,
                n_blocks: eff_blocks,
                n_layers: eff_layers,
            };
            plan.flow = GpuSbiFlowPlan::TarFlowCausal {
                patch_dim,
                d_model: eff_dm,
                n_heads,
                n_blocks: eff_blocks,
                n_layers: eff_layers,
            };
            plan.ensemble_members = 1;

            let mut model = TarFlowCausalTransformer::new(cfg, &ad_dev);
            let mut optim = AdamWConfig::new()
                .with_weight_decay(wd)
                .with_cautious_weight_decay(true)
                .init();
            let mut step_rng = Substream::new(opts.seed, PhaseDomain::Pilot, 0x5441_5246, 0);
            let mut order: Vec<usize> = (0..n_tr).collect();

            let z_val_f32: Vec<f32> = z_val
                .iter()
                .flat_map(|r| r.iter().map(|&v| v as f32))
                .collect();
            let x_val_f32: Vec<f32> = x_val
                .iter()
                .flat_map(|r| r.iter().map(|&v| v as f32))
                .collect();
            let tz_val = Tensor::<1>::from_floats(z_val_f32.as_slice(), &ad_dev)
                .reshape([n_val, dataset.param_dim]);
            let tx_val = Tensor::<1>::from_floats(x_val_f32.as_slice(), &ad_dev)
                .reshape([n_val, dataset.obs_dim]);

            let eval_val_mean = |m: &TarFlowCausalTransformer| -> f64 {
                let mut sum = 0.0_f64;
                let chunk = 128_usize;
                let mut off = 0_usize;
                while off < n_val {
                    let end = (off + chunk).min(n_val);
                    let lps: Vec<f32> = m
                        .log_prob(
                            tz_val.clone().slice([off..end, 0..dataset.param_dim]),
                            tx_val.clone().slice([off..end, 0..dataset.obs_dim]),
                        )
                        .into_data()
                        .try_to_vec()
                        .unwrap();
                    sum += lps.iter().map(|&v| f64::from(v)).sum::<f64>();
                    off = end;
                }
                sum / (n_val as f64)
            };

            let mut best_val = eval_val_mean(&model);
            let mut best_model = model.clone();
            let mut no_improve = 0_usize;
            let mut step_idx = 0_usize;
            let mut epochs_done = 0_usize;

            for ep in 0..opts.epochs {
                for i in (1..n_tr).rev() {
                    let j = (step_rng.uniform_f64().clamp(0.0, 1.0 - 1e-12) * ((i + 1) as f64))
                        as usize;
                    order.swap(i, j);
                }
                let order_i32: Vec<i32> = order.iter().map(|&v| v as i32).collect();
                let order_dev =
                    Tensor::<1, Int>::from_data(TensorData::new(order_i32, [n_tr]), &ad_dev);
                for blk in 0..steps_per_epoch {
                    let idx = order_dev.clone().slice(blk * bs..(blk + 1) * bs);
                    let tz_b = z_tr_dev.clone().select(0, idx.clone());
                    let tx_b = x_tr_dev.clone().select(0, idx);
                    let loss = model.log_prob(tz_b, tx_b).mean().neg();
                    let grads = GradientsParams::from_grads(loss.backward(), &model);
                    let cur_lr = cosine_lr(lr, step_idx, total_steps);
                    model = optim.step(cur_lr, model, grads);
                    step_idx += 1;
                }
                epochs_done = ep + 1;
                let v = eval_val_mean(&model);
                if v.is_finite() && v > best_val + 1e-4 {
                    best_val = v;
                    best_model = model.clone();
                    no_improve = 0;
                } else {
                    no_improve += 1;
                    if no_improve >= opts.patience {
                        break;
                    }
                }
            }

            let snap = best_model.export_cpu_snapshot();
            let zp_f32: Vec<f32> = z_probe
                .iter()
                .flat_map(|r| r.iter().map(|&v| v as f32))
                .collect();
            let xp_f32: Vec<f32> = x_probe
                .iter()
                .flat_map(|r| r.iter().map(|&v| v as f32))
                .collect();
            let gpu_lp: Vec<f64> = best_model
                .log_prob(
                    Tensor::<1>::from_floats(zp_f32.as_slice(), &ad_dev)
                        .reshape([n_probe, dataset.param_dim]),
                    Tensor::<1>::from_floats(xp_f32.as_slice(), &ad_dev)
                        .reshape([n_probe, dataset.obs_dim]),
                )
                .into_data()
                .try_to_vec::<f32>()
                .unwrap()
                .into_iter()
                .map(f64::from)
                .collect();
            let cpu32_lp: Vec<f64> = (0..n_probe)
                .map(|i| {
                    snap.log_prob_z_cpu_f32(
                        &zp_f32[i * dataset.param_dim..(i + 1) * dataset.param_dim],
                        &xp_f32[i * dataset.obs_dim..(i + 1) * dataset.obs_dim],
                    )
                })
                .collect();
            let cpu64_lp: Vec<f64> = (0..n_probe)
                .map(|i| snap.log_prob_z_f64(&z_probe[i], &x_probe[i]))
                .collect();
            let parity_ev = build_log_density_parity_evidence(&gpu_lp, &cpu32_lp, &cpu64_lp);

            let (op_g, op_r) = measure_op_vjp_parity(&ad_dev);
            let n_head_chk = snap.blocks[0].head.bias.len().min(6);
            let n_cond_chk = snap.cond_fc2.bias.len().min(4);
            let (bat_g, bat_r) = measure_full_batch_vjp_parity(
                &ad_dev,
                &z_probe,
                &x_probe,
                |tz, tx| best_model.log_prob(tz, tx),
                |grads| {
                    let mut out = Vec::with_capacity(n_head_chk + n_cond_chk);
                    let g_h = best_model
                        .first_head_bias_grad_f64(grads)
                        .expect("missing tarflow blocks[0].head.bias grad");
                    out.extend_from_slice(&g_h[..n_head_chk]);
                    let g_c = best_model
                        .cond_fc2_bias_grad_f64(grads)
                        .expect("missing tarflow cond_fc2.bias grad");
                    out.extend_from_slice(&g_c[..n_cond_chk]);
                    out
                },
                |z, x| snap.log_prob_z_f64(z, x),
                |zs, xs| {
                    let eps = 1e-5_f64;
                    let mut out = Vec::with_capacity(n_head_chk + n_cond_chk);
                    let mut s_mut = snap.clone();
                    for k in 0..n_head_chk {
                        let orig = s_mut.blocks[0].head.bias[k];
                        s_mut.blocks[0].head.bias[k] = orig + eps;
                        let lp_p: f64 = zs
                            .iter()
                            .zip(xs.iter())
                            .map(|(z, x)| s_mut.log_prob_z_f64(z, x))
                            .sum();
                        s_mut.blocks[0].head.bias[k] = orig - eps;
                        let lp_m: f64 = zs
                            .iter()
                            .zip(xs.iter())
                            .map(|(z, x)| s_mut.log_prob_z_f64(z, x))
                            .sum();
                        s_mut.blocks[0].head.bias[k] = orig;
                        out.push((lp_p - lp_m) / (2.0 * eps));
                    }
                    for k in 0..n_cond_chk {
                        let orig = s_mut.cond_fc2.bias[k];
                        s_mut.cond_fc2.bias[k] = orig + eps;
                        let lp_p: f64 = zs
                            .iter()
                            .zip(xs.iter())
                            .map(|(z, x)| s_mut.log_prob_z_f64(z, x))
                            .sum();
                        s_mut.cond_fc2.bias[k] = orig - eps;
                        let lp_m: f64 = zs
                            .iter()
                            .zip(xs.iter())
                            .map(|(z, x)| s_mut.log_prob_z_f64(z, x))
                            .sum();
                        s_mut.cond_fc2.bias[k] = orig;
                        out.push((lp_p - lp_m) / (2.0 * eps));
                    }
                    out
                },
            );
            let grad_rec = build_grad_parity_receipt(
                opts.driver_build_id.clone(),
                &op_g,
                &op_r,
                &bat_g,
                &bat_r,
                5.0e-2,
            );
            let visits = snap.coupling_visits();
            let req_depth = visits.len();
            let blobs = snap.to_named_tensor_blobs();
            (
                GraphTopologyKind::GmmCouplingFlow,
                TrainedDenseCore::TarFlow(snap),
                visits,
                req_depth,
                blobs,
                vec![1.0],
                epochs_done,
                best_val,
                parity_ev,
                grad_rec,
            )
        }
    };

    let train_wall_s = t_start.elapsed().as_secs_f64();

    // Include CPU f64 preprocessing blobs (scaler + LOO-GCV Ridge-Cholesky Stage-0) in GraphIr tensors
    blobs.push(NamedTensorBlob {
        name: "preprocess.scaler.mean".to_owned(),
        shape: vec![scaler.mean.len()],
        data: scaler.mean.clone(),
    });
    blobs.push(NamedTensorBlob {
        name: "preprocess.scaler.scale".to_owned(),
        shape: vec![scaler.scale.len()],
        data: scaler.scale.clone(),
    });
    blobs.push(NamedTensorBlob {
        name: "preprocess.stage0.mean_u".to_owned(),
        shape: vec![stage0.mean_u.len()],
        data: stage0.mean_u.clone(),
    });
    blobs.push(NamedTensorBlob {
        name: "preprocess.stage0.mean_x".to_owned(),
        shape: vec![stage0.mean_x.len()],
        data: stage0.mean_x.clone(),
    });
    blobs.push(NamedTensorBlob {
        name: "preprocess.stage0.weight".to_owned(),
        shape: vec![stage0.obs_dim, stage0.param_dim],
        data: stage0.weight.clone(),
    });
    blobs.push(NamedTensorBlob {
        name: "preprocess.stage0.chol_lower".to_owned(),
        shape: vec![stage0.param_dim, stage0.param_dim],
        data: stage0.chol_lower.clone(),
    });

    let config_json = match trained_core {
        TrainedDenseCore::Dense(flow_core) => {
            let posterior = ExportedDensePosterior {
                param_dim: dataset.param_dim,
                obs_dim: dataset.obs_dim,
                bounds: dataset.bounds.clone(),
                scaler,
                stage0: ExportedStage0::Ridge(stage0),
                flow: flow_core,
            };
            serde_json::to_string(&posterior).map_err(|e| SbiError::InvalidConfig {
                detail: format!("failed to serialize ExportedDensePosterior config_json: {e}"),
            })?
        }
        TrainedDenseCore::TarFlow(tarflow) => {
            let posterior = ExportedTarFlowPosterior {
                param_dim: dataset.param_dim,
                obs_dim: dataset.obs_dim,
                bounds: dataset.bounds.clone(),
                scaler,
                stage0,
                tarflow,
            };
            serde_json::to_string(&posterior).map_err(|e| SbiError::InvalidConfig {
                detail: format!("failed to serialize ExportedTarFlowPosterior config_json: {e}"),
            })?
        }
    };

    let (parity_median_nats, parity_p90_nats, parity_max_nats, parity_n_nonfinite) =
        match &parity_ev {
            numenomics_sbi::prism::artifact_v1::ParityEvidence::LogDensity {
                median_nats,
                p90_nats,
                max_nats,
                n_nonfinite,
                ..
            } => (*median_nats, *p90_nats, *max_nats, *n_nonfinite),
            _ => (f64::NAN, f64::NAN, f64::NAN, usize::MAX),
        };
    let grad_max_rel_err = grad_receipt.max_rel_err;

    let provenance = NumsbiProvenanceV1 {
        schema: NUMSBI_SCHEMA_V1.to_owned(),
        artifact_id: opts.artifact_id.clone(),
        model_id: dataset.model_id.clone(),
        simulator_version: dataset.simulator_version.clone(),
        backend: opts.backend,
        arch: opts.arch,
        precision: TrainPrecisionMode::NativeF32,
        burn_ge_023: false, // Honest version tag for burn 0.22.1 (never spoofed!)
        cuda_tf32_opt_out: false,
        shared_autotune_cache: false,
        capability: ArtifactCapability::NormalizedPosterior,
        support_charts_fitted_in_f64: true,
        calibration_computed_in_f64: true,
        parity_evidence: parity_ev,
        grad_receipt,
    };
    let artifact = NumsbiArtifactV1 {
        provenance,
        payload: ArtifactPayloadV1::GraphIr(TypedGraphIrArtifact {
            topology,
            param_dim: dataset.param_dim,
            causal_edges: Vec::new(),
            coupling_visits,
            required_inversion_depth: req_depth,
            inversion_depth_executed: req_depth,
            config_json,
            tensors: blobs,
        }),
    };

    let contract_verified = match artifact.verify_contract() {
        Ok(()) => true,
        Err(err) => {
            let is_cuda_022_gate = opts.allow_dev_cuda_022
                && opts.backend == TrainBackendKind::BurnCuda
                && err.to_string().contains("NUMSBI_DISALLOWED_GPU_CONFIG");
            if is_cuda_022_gate {
                // On burn 0.22.1 CUDA (sm_80+), silent TF32 matmul truncation (burn#6140) can push
                // p90 slightly above 1e-3 nats; still require zero non-finite probes, bounded
                // median/p90 parity, and valid grad receipt while honestly marking
                // `contract_verified = false`.
                let grad_ok = numenomics_sbi::prism::artifact_v1::grad_receipt_admissible(
                    opts.backend,
                    &artifact.provenance.grad_receipt,
                );
                let dim_scale = 1.0 + (dataset.param_dim as f64 / 32.0);
                if parity_n_nonfinite != 0
                    || !parity_median_nats.is_finite()
                    || parity_median_nats > 1.0e-2 * dim_scale
                    || !parity_p90_nats.is_finite()
                    || parity_p90_nats > 2.5e-2 * dim_scale
                    || !grad_ok
                {
                    return Err(SbiError::InvalidConfig {
                        detail: format!(
                            "NUMSBI_DEV_CUDA_PARITY_FAILED: n_nonfinite={parity_n_nonfinite}, parity_median={parity_median_nats:.3e}, p90={parity_p90_nats:.3e}, grad_err={grad_max_rel_err:.3e}"
                        ),
                    });
                }
                false
            } else {
                return Err(err);
            }
        }
    };

    // 3) Pure-Rust CPU f64 reload roundtrip & optional held-out evaluation
    let reloaded = ExportedPosterior::from_numsbi_artifact(&artifact)?;
    let heldout = match (&dataset.test_thetas, &dataset.test_ys) {
        (Some(tt), Some(ty)) if !tt.is_empty() => {
            let mut eval_rng = Substream::new(opts.seed, PhaseDomain::Pilot, 0x4556_414C, 0);
            let mut lq_sum = 0.0_f64;
            let mut es_sum = 0.0_f64;
            let mut infer_elapsed_s = 0.0_f64;
            for i in 0..tt.len() {
                let t_obs = Instant::now();
                lq_sum += reloaded.log_prob_theta_f64(&tt[i], &ty[i]);
                let draws = reloaded.sample_theta_f64(&ty[i], opts.eval_n_draws, &mut eval_rng)?;
                infer_elapsed_s += t_obs.elapsed().as_secs_f64();
                es_sum += energy_score(&draws, &tt[i]);
            }
            Some(HeldoutEvalMetrics {
                n_eval: tt.len(),
                n_draws: opts.eval_n_draws,
                mean_heldout_log_q: lq_sum / (tt.len() as f64),
                mean_energy_score: es_sum / (tt.len() as f64),
                cpu_infer_ms_per_obs: (infer_elapsed_s * 1000.0) / (tt.len() as f64),
            })
        }
        _ => None,
    };

    let report = FitExportReport {
        plan,
        backend: opts.backend,
        arch: opts.arch,
        epochs_run,
        best_val_log_q,
        train_wall_s,
        contract_verified,
        parity_median_nats,
        parity_p90_nats,
        parity_max_nats,
        grad_max_rel_err,
        stack_weights,
        heldout,
    };

    Ok(FitExportOutput {
        artifact,
        posterior: reloaded,
        report,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_synthetic_dataset(param_dim: usize, obs_dim: usize, n: usize) -> TrainDataset {
        let mut rng = Substream::new(2027_0102, PhaseDomain::Pilot, 0x5452_4E54, param_dim as u64);
        let mut thetas = Vec::with_capacity(n);
        let mut ys = Vec::with_capacity(n);
        for _ in 0..n {
            let th: Vec<f64> = (0..param_dim).map(|_| rng.normal_f64()).collect();
            let y: Vec<f64> = (0..obs_dim)
                .map(|j| {
                    let s = th[j % param_dim];
                    0.8 * s + 0.15 * s * s + 0.35 * rng.normal_f64()
                })
                .collect();
            thetas.push(th);
            ys.push(y);
        }
        let mut test_thetas = Vec::with_capacity(8);
        let mut test_ys = Vec::with_capacity(8);
        for _ in 0..8 {
            let th: Vec<f64> = (0..param_dim).map(|_| rng.normal_f64()).collect();
            let y: Vec<f64> = (0..obs_dim)
                .map(|j| {
                    let s = th[j % param_dim];
                    0.8 * s + 0.15 * s * s + 0.35 * rng.normal_f64()
                })
                .collect();
            test_thetas.push(th);
            test_ys.push(y);
        }
        TrainDataset {
            model_id: format!("synthetic_{param_dim}d"),
            simulator_version: "test-v1".to_owned(),
            modality: GpuSbiObsModality::Dense,
            param_dim,
            obs_dim,
            bounds: vec![SupportBoundSpec::Unbounded; param_dim],
            thetas,
            ys,
            ys_structured: None,
            test_thetas: Some(test_thetas),
            test_ys: Some(test_ys),
            test_ys_structured: None,
        }
    }

    fn make_synthetic_structured_dataset(
        modality: GpuSbiObsModality,
        param_dim: usize,
        feat_dim: usize,
        n: usize,
        min_len: usize,
        max_len: usize,
    ) -> TrainDataset {
        let mut rng = Substream::new(2027_0102, PhaseDomain::Pilot, 0x5354_5255, param_dim as u64);
        let gen_obs = |th: &[f64], rng: &mut Substream, idx: usize| -> Vec<Vec<f64>> {
            let span = (max_len - min_len).max(1);
            let len = min_len + (idx % (span + 1));
            (0..len)
                .map(|t| {
                    let tf = (t as f64) * 0.2;
                    (0..feat_dim)
                        .map(|c| {
                            let s = th[c % param_dim];
                            let s2 = th[(c + 1) % param_dim];
                            match modality {
                                GpuSbiObsModality::ExchangeableSet => {
                                    0.7 * s + 0.3 * s2 + 0.35 * rng.normal_f64()
                                }
                                _ => {
                                    let freq = 0.6 + 0.2 * s.clamp(-2.0, 2.0);
                                    (freq * tf + 0.4 * s2).sin() + 0.25 * rng.normal_f64()
                                }
                            }
                        })
                        .collect()
                })
                .collect()
        };
        let mut thetas = Vec::with_capacity(n);
        let mut ys_structured = Vec::with_capacity(n);
        for i in 0..n {
            let th: Vec<f64> = (0..param_dim).map(|_| rng.normal_f64()).collect();
            let obs = gen_obs(&th, &mut rng, i);
            thetas.push(th);
            ys_structured.push(obs);
        }
        let mut test_thetas = Vec::with_capacity(6);
        let mut test_ys_structured = Vec::with_capacity(6);
        for i in 0..6 {
            let th: Vec<f64> = (0..param_dim).map(|_| rng.normal_f64()).collect();
            let obs = gen_obs(&th, &mut rng, i);
            test_thetas.push(th);
            test_ys_structured.push(obs);
        }
        TrainDataset {
            model_id: format!("synthetic_{modality:?}_{param_dim}d"),
            simulator_version: "test-v1".to_owned(),
            modality,
            param_dim,
            obs_dim: feat_dim,
            bounds: vec![SupportBoundSpec::Unbounded; param_dim],
            thetas,
            ys: Vec::new(),
            ys_structured: Some(ys_structured),
            test_thetas: Some(test_thetas),
            test_ys: None,
            test_ys_structured: Some(test_ys_structured),
        }
    }

    #[test]
    fn end_to_end_low_dim_rqs_trains_exports_verified_numsbi_and_reloads_on_cpu_f64() {
        let ds = make_synthetic_dataset(4, 6, 160);
        let opts = TrainOptions {
            artifact_id: "e2e-4d-rqs".to_owned(),
            epochs: 6,
            patience: 6,
            eval_n_draws: 32,
            max_vram_mib: 512, // M = 2 RQS ensemble members for fast unit test
            allow_dev_cuda_022: cfg!(feature = "cuda"),
            ..TrainOptions::default()
        };
        let out = fit_and_export(&ds, &opts, &Device::default()).expect("fit_and_export 4D failed");
        assert!(matches!(
            out.report.plan.flow,
            GpuSbiFlowPlan::BatchedRqsSpline { num_members: 2, .. }
        ));
        assert_eq!(out.report.plan.ensemble_members, 2);
        assert_eq!(out.report.stack_weights.len(), 2);
        assert!(out.report.parity_median_nats < 1e-2);
        assert!(out.report.grad_max_rel_err < 5e-2);
        if !cfg!(feature = "cuda") {
            assert!(out.report.contract_verified);
        }
        // Full JSON roundtrip of `.numsbi/v1`
        let json = serde_json::to_string(&out.artifact).unwrap();
        let parsed: NumsbiArtifactV1 = serde_json::from_str(&json).unwrap();
        let post = ExportedDensePosterior::from_numsbi_artifact(&parsed).unwrap();
        assert!(matches!(post.stage0, ExportedStage0::Ridge(_)));
        assert!(matches!(post.flow, ExportedFlowCore::GmmRqsEnsemble(_)));
        let lp = post.log_prob_theta_f64(
            &ds.test_thetas.as_ref().unwrap()[0],
            &ds.test_ys.as_ref().unwrap()[0],
        );
        assert!(lp.is_finite(), "reloaded 4D log_q must be finite: {lp}");
        // Malformed lengths return -inf / Err instead of panicking
        assert_eq!(post.log_prob_theta_f64(&[0.0], &[0.0]), f64::NEG_INFINITY);
        let mut bad_rng = Substream::new(1, PhaseDomain::Pilot, 0x4241_4459, 0);
        assert!(post.sample_theta_f64(&[0.0], 4, &mut bad_rng).is_err());
        assert!(
            post.sample_theta_f64(&[f64::NAN; 6], 4, &mut bad_rng)
                .is_err()
        );
        assert!(
            out.report
                .heldout
                .as_ref()
                .unwrap()
                .mean_heldout_log_q
                .is_finite()
        );
    }

    #[test]
    fn end_to_end_high_dim_dual_coupling_trains_exports_verified_numsbi_and_reloads_on_cpu_f64() {
        let ds = make_synthetic_dataset(8, 10, 160);
        let opts = TrainOptions {
            artifact_id: "e2e-8d-dual".to_owned(),
            epochs: 6,
            patience: 6,
            eval_n_draws: 32,
            max_vram_mib: 512, // M = 2 members for fast unit test
            allow_dev_cuda_022: cfg!(feature = "cuda"),
            ..TrainOptions::default()
        };
        let out = fit_and_export(&ds, &opts, &Device::default()).expect("fit_and_export 8D failed");
        assert!(matches!(
            out.report.plan.flow,
            GpuSbiFlowPlan::BatchedDualCoupling {
                num_members: 2,
                use_conformal_mobius: true,
                use_low_rank_base: true,
                low_rank_dim: 2,
                ..
            }
        ));
        if let ArtifactPayloadV1::GraphIr(ir) = &out.artifact.payload {
            assert_eq!(ir.required_inversion_depth, ir.coupling_visits.len());
            assert_eq!(ir.required_inversion_depth, 12); // 2 * depth (depth = 6)
        } else {
            panic!("expected GraphIr payload");
        }
        assert!(out.report.parity_median_nats < 1e-2);
        assert!(out.report.grad_max_rel_err < 5e-2);
        if !cfg!(feature = "cuda") {
            assert!(out.report.contract_verified);
        }
        let json = serde_json::to_string(&out.artifact).unwrap();
        let parsed: NumsbiArtifactV1 = serde_json::from_str(&json).unwrap();
        let post = ExportedDensePosterior::from_numsbi_artifact(&parsed).unwrap();
        let lp = post.log_prob_theta_f64(
            &ds.test_thetas.as_ref().unwrap()[0],
            &ds.test_ys.as_ref().unwrap()[0],
        );
        assert!(lp.is_finite(), "reloaded 8D log_q must be finite: {lp}");
        let held = out.report.heldout.as_ref().unwrap();
        assert!(held.mean_heldout_log_q.is_finite() && held.mean_energy_score.is_finite());
    }

    #[test]
    fn end_to_end_high_dim_tarflow_trains_exports_verified_numsbi_and_reloads_on_cpu_f64() {
        let ds = make_synthetic_dataset(128, 32, 120);
        let opts = TrainOptions {
            artifact_id: "e2e-128d-tarflow".to_owned(),
            epochs: 3,
            patience: 3,
            eval_n_draws: 8,
            max_vram_mib: 512,
            allow_dev_cuda_022: cfg!(feature = "cuda"),
            ..TrainOptions::default()
        };
        let out = fit_and_export(&ds, &opts, &Device::default())
            .expect("fit_and_export 128D TarFlow failed");
        assert!(matches!(
            out.report.plan.flow,
            GpuSbiFlowPlan::TarFlowCausal {
                patch_dim: 8,
                d_model: 64,
                n_heads: 4,
                n_blocks: 2,
                n_layers: 1,
            }
        ));
        assert_eq!(out.report.plan.ensemble_members, 1);
        assert!(out.report.parity_median_nats < 2e-2);
        assert!(out.report.grad_max_rel_err < 5e-2);
        if !cfg!(feature = "cuda") {
            assert!(out.report.contract_verified);
        }
        let json = serde_json::to_string(&out.artifact).unwrap();
        let parsed: NumsbiArtifactV1 = serde_json::from_str(&json).unwrap();
        let unified = ExportedPosterior::from_numsbi_artifact(&parsed).unwrap();
        let post = unified.as_tarflow().expect("expected TarFlow posterior");
        let th0 = &ds.test_thetas.as_ref().unwrap()[0];
        let y0 = &ds.test_ys.as_ref().unwrap()[0];
        let lp = post.log_prob_theta_f64(th0, y0);
        assert!(
            lp.is_finite(),
            "reloaded 128D TarFlow log_q must be finite: {lp}"
        );
        assert_eq!(post.log_prob_theta_f64(&[0.0], y0), f64::NEG_INFINITY);
        let mut bad_rng = Substream::new(5, PhaseDomain::Pilot, 0x5441_5247, 0);
        assert!(post.sample_theta_f64(&[0.0], 4, &mut bad_rng).is_err());
        let held = out.report.heldout.as_ref().unwrap();
        assert!(held.mean_heldout_log_q.is_finite() && held.mean_energy_score.is_finite());
    }

    #[test]
    fn trainer_rejects_unsupported_modality_out_of_support_and_malformed_inputs() {
        let mut ds_mask = make_synthetic_dataset(4, 6, 100);
        ds_mask.modality = GpuSbiObsModality::ArbitraryMask;
        let opts = TrainOptions {
            epochs: 2,
            ..TrainOptions::default()
        };
        assert!(fit_and_export(&ds_mask, &opts, &Device::default()).is_err());

        // Structured modality missing ys_structured must fail closed
        let mut ds_seq_missing = make_synthetic_dataset(4, 6, 100);
        ds_seq_missing.modality = GpuSbiObsModality::Sequence1D;
        assert!(fit_and_export(&ds_seq_missing, &opts, &Device::default()).is_err());

        // Strictly out-of-support training theta must error even with clamp_interior=true
        let mut ds_oob = make_synthetic_dataset(4, 6, 100);
        ds_oob.bounds[0] = SupportBoundSpec::Bounded { lo: -1.0, hi: 1.0 };
        ds_oob.thetas[0][0] = 2.5;
        assert!(fit_and_export(&ds_oob, &opts, &Device::default()).is_err());

        // Malformed test array length must error rather than silently drop
        let mut ds_bad_test = make_synthetic_dataset(4, 6, 100);
        ds_bad_test.test_ys.as_mut().unwrap().pop();
        assert!(fit_and_export(&ds_bad_test, &opts, &Device::default()).is_err());

        // Malformed observation row length must error rather than panic
        let mut ds_bad_y = make_synthetic_dataset(4, 6, 100);
        ds_bad_y.ys[0].pop();
        assert!(fit_and_export(&ds_bad_y, &opts, &Device::default()).is_err());
    }

    #[test]
    fn end_to_end_exchangeable_set_trains_exports_verified_numsbi_and_reloads_on_cpu_f64() {
        for (dim, expect_rqs) in [(4usize, true), (8usize, false)] {
            let ds = make_synthetic_structured_dataset(
                GpuSbiObsModality::ExchangeableSet,
                dim,
                2,
                120,
                3,
                7,
            );
            let opts = TrainOptions {
                artifact_id: format!("e2e-set-{dim}d"),
                epochs: 4,
                patience: 4,
                eval_n_draws: 16,
                max_vram_mib: 512,
                allow_dev_cuda_022: cfg!(feature = "cuda"),
                ..TrainOptions::default()
            };
            let out =
                fit_and_export(&ds, &opts, &Device::default()).expect("fit_and_export Set failed");
            if expect_rqs {
                assert!(matches!(
                    out.report.plan.flow,
                    GpuSbiFlowPlan::BatchedRqsSpline { num_members: 2, .. }
                ));
            } else {
                assert!(matches!(
                    out.report.plan.flow,
                    GpuSbiFlowPlan::BatchedDualCoupling {
                        num_members: 2,
                        use_conformal_mobius: true,
                        use_low_rank_base: true,
                        ..
                    }
                ));
            }
            assert!(out.report.parity_median_nats < 1e-2);
            assert!(out.report.grad_max_rel_err < 5e-2);
            if !cfg!(feature = "cuda") {
                assert!(out.report.contract_verified);
            }
            let json = serde_json::to_string(&out.artifact).unwrap();
            let parsed: NumsbiArtifactV1 = serde_json::from_str(&json).unwrap();
            let unified = ExportedPosterior::from_numsbi_artifact(&parsed).unwrap();
            let post = unified
                .as_structured()
                .expect("expected structured posterior");
            assert!(matches!(
                post.encoder,
                ExportedStructuredEncoder::SetTransformer(_)
            ));

            let th0 = &ds.test_thetas.as_ref().unwrap()[0];
            let obs0 = &ds.test_ys_structured.as_ref().unwrap()[0];
            let mut obs0_rev = obs0.clone();
            obs0_rev.reverse();
            let lp_a = post.log_prob_structured_f64(th0, obs0);
            let lp_b = post.log_prob_structured_f64(th0, &obs0_rev);
            assert!(lp_a.is_finite() && (lp_a - lp_b).abs() < 1e-10);
            // Cross-modality dense API fails closed on structured posterior
            assert_eq!(
                unified.log_prob_theta_f64(th0, &[0.0, 0.0]),
                f64::NEG_INFINITY
            );
            let mut rng = Substream::new(7, PhaseDomain::Pilot, 0x5345_5431, 0);
            assert!(unified.sample_theta_f64(&[0.0, 0.0], 4, &mut rng).is_err());
            // Malformed deserialized snapshot fails closed without panicking
            let mut bad_post = post.clone();
            bad_post.stage0.chol_lower[0] = -1.0;
            assert!(bad_post.validate().is_err());
            assert_eq!(
                bad_post.log_prob_structured_f64(th0, obs0),
                f64::NEG_INFINITY
            );
            assert!(bad_post.sample_structured_f64(obs0, 4, &mut rng).is_err());
            assert!(
                out.report
                    .heldout
                    .as_ref()
                    .unwrap()
                    .mean_heldout_log_q
                    .is_finite()
            );
        }
    }

    #[test]
    fn end_to_end_sequence_1d_trains_exports_verified_numsbi_and_reloads_on_cpu_f64() {
        let ds =
            make_synthetic_structured_dataset(GpuSbiObsModality::Sequence1D, 4, 2, 120, 12, 18);
        let opts = TrainOptions {
            artifact_id: "e2e-seq-4d".to_owned(),
            epochs: 4,
            patience: 4,
            eval_n_draws: 16,
            max_vram_mib: 512,
            allow_dev_cuda_022: cfg!(feature = "cuda"),
            ..TrainOptions::default()
        };
        let out =
            fit_and_export(&ds, &opts, &Device::default()).expect("fit_and_export Seq failed");
        assert!(matches!(
            out.report.plan.flow,
            GpuSbiFlowPlan::BatchedRqsSpline { num_members: 2, .. }
        ));
        assert!(out.report.parity_median_nats < 1e-2);
        assert!(out.report.grad_max_rel_err < 5e-2);
        if !cfg!(feature = "cuda") {
            assert!(out.report.contract_verified);
        }
        let json = serde_json::to_string(&out.artifact).unwrap();
        let parsed: NumsbiArtifactV1 = serde_json::from_str(&json).unwrap();
        let unified = ExportedPosterior::from_numsbi_artifact(&parsed).unwrap();
        let post = unified
            .as_structured()
            .expect("expected structured posterior");
        assert!(matches!(
            post.encoder,
            ExportedStructuredEncoder::SpectralSequence(_)
        ));
        let th0 = &ds.test_thetas.as_ref().unwrap()[0];
        let obs0 = &ds.test_ys_structured.as_ref().unwrap()[0];
        let lp = post.log_prob_structured_f64(th0, obs0);
        assert!(lp.is_finite(), "reloaded seq log_q must be finite: {lp}");
        // Positive-weight member selection never picks zero-weight member
        let mut rng = Substream::new(11, PhaseDomain::Pilot, 0x5A45_524F, 0);
        for _ in 0..32 {
            assert_eq!(
                pick_positive_weight_member(&[0.0, 1.0, 0.0], &mut rng).unwrap(),
                1
            );
        }
        assert!(
            out.report
                .heldout
                .as_ref()
                .unwrap()
                .mean_heldout_log_q
                .is_finite()
        );
    }

    #[test]
    fn support_bounds_roundtrip_and_strict_out_of_support_rejection() {
        let b = SupportBoundSpec::Bounded { lo: -2.0, hi: 5.0 };
        assert!(b.forward_f64(-2.1, true).is_none());
        assert!(b.forward_f64(5.1, true).is_none());
        assert!(b.forward_f64(-2.0, false).is_none());
        assert!(b.forward_f64(-2.0, true).is_some());
        // Extreme u stays strictly interior so forward_f64(..., false) stays finite
        for u in [-60.0_f64, -10.0, 0.0, 10.0, 60.0] {
            let th = b.inverse_f64(u);
            assert!(
                th > -2.0 && th < 5.0,
                "bounded inverse saturated at u={u}: {th}"
            );
            assert!(b.forward_f64(th, false).is_some());
        }

        let lo_b = SupportBoundSpec::Lower { lo: 0.0 };
        assert!(lo_b.forward_f64(-1e-6, true).is_none());
        assert!(lo_b.forward_f64(0.0, false).is_none());
        assert!(lo_b.forward_f64(0.0, true).is_some());
        for u in [-60.0_f64, 0.0, 60.0] {
            let th = lo_b.inverse_f64(u);
            let (u_rt, _) = lo_b.forward_f64(th, false).unwrap();
            assert!((u_rt - u).abs() < 1e-10, "Lower roundtrip u={u} -> {u_rt}");
        }

        let hi_b = SupportBoundSpec::Upper { hi: 0.0 };
        assert!(hi_b.forward_f64(1e-6, true).is_none());
        assert!(hi_b.forward_f64(0.0, false).is_none());
        assert!(hi_b.forward_f64(0.0, true).is_some());
        for u in [-60.0_f64, 0.0, 60.0] {
            let th = hi_b.inverse_f64(u);
            let (u_rt, _) = hi_b.forward_f64(th, false).unwrap();
            assert!((u_rt - u).abs() < 1e-10, "Upper roundtrip u={u} -> {u_rt}");
        }
    }
}
