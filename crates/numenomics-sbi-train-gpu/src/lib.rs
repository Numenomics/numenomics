//! Decoupled Burn `0.22.1` + CubeCL `0.11.4` GPU SBI training crate for Numenomics Prism.
//!
//! Isolated in its own Cargo workspace (`exclude`d from root `Cargo.toml`) so `burn 0.22.1` +
//! `cubecl 0.11.4` (`wgpu 30`) remain separate from root `Cargo.lock` and `numenomics-gpu`
//! (`wgpu 31`), while `numenomics-sbi` stays pure Rust without GPU dependencies.
//!
//! Modules:
//! - [`rqs`]: Batched differentiable 1D RQS (`Autodiff`) + `#[cube(launch)]` forward kernel (`wgpu` / `cuda`).
//! - [`gmm_coupling`]: Conditional Student-$t$/GMM base + RQS coupling flow (`NormalizedPosterior`).
//! - [`jet_vit`]: `Jet` cross-attention coupling flow over [`ConditioningRep::TokenSequence`] (`NormalizedPosterior`).
//! - [`hierarchical`]: Batched `[B * J]` weight-shared two-level flow (`NormalizedPosterior`).
//! - [`set_transformer`]: Length-bucketed count-aware `SetTransformerEncoder` with outlier-gated
//!   `GOAT` sink lane, per-key reliability logit, and bounded value projections.
//! - [`spectral_seq`]: Masked 1D spectral Conv + `FNSE` lag channels + `SWA(w, 4)` sequence encoder.
//! - [`uhfm`]: JVP-free conditional flow map (`PosteriorSampler`, `Velocity` & `EndpointX` with
//!   collapse-guarded curriculum warmup).
//! - [`orthogonal_basis`]: Fixed real orthonormal DCT-II / IDCT-II basis (`Q^T Q = I`, `log|det Q| = 0`).
//! - [`ortho_affine`]: High-D ActNorm + Householder Orthogonal-Mixed Affine Coupling flow (`NormalizedPosterior`).
//! - [`stage0_transport`]: Train-only Ridge-Cholesky Stage-0 transport & Schur-complement arbitrary-mask conditioning (`NormalizedPosterior`).
//! - [`low_rank_base`]: Low-rank + diagonal precision Gaussian base (`Lambda = D + U U^T`, Woodbury exact `log_prob` & sampling).
//! - [`huginn_loop`]: Weight-tied Huginn Prelude-Core-Coda recurrent coupling flow & `Sequence1D`-gated Gilbert-damped RoPE.
//! - [`mask_encoder`]: Mask-invariant coordinate-token encoder strictly invariant to unobserved `NaN`/`±inf` entries.
//! - [`conformal_mobius`]: Exact $O(D)$ cancellation-free `Spin+(D, 1)` Conformal Möbius Bijection (`NormalizedPosterior`).
//! - [`batched_ensemble`]: Portable `M`-member batched `bmm` compact `DualCoupling` ensemble,
//!   isotropic RMS observation standardizer, unbounded `shifted_softplus(arcsinh)` scale, and
//!   inner-val log-score stacking (`NormalizedPosterior`).
//! - [`ar_simformer`]: Causal Parameter-Token Self-Attention 1D Gaussian Mixture Flow (`NormalizedPosterior`).
//! - [`arch_router`]: Hardware-neutral `D`-threshold & modality GPU SBI architecture router (`NormalizedPosterior`, `<= 8 GB` VRAM).
//! - [`ema`]: Post-hoc `EDM2` power-law EMA (`gamma_1 = 16.9721986`, `gamma_2 = 5.2537650`).
//! - [`optimizers`]: Parameter-group-routed GPU optimizer building blocks (single & shape-batched
//!   `Muon`, `C-AdamW`, `SODA`, guarded `Val_inner` L-BFGS).
//! - [`robust_dense`]: Train-only median/IQR + `asinh` scaler and proximal L2,1 group-lasso shrinkage.
//! - [`parity`]: `ParityEvidence` and `GradParityReceipt` builders aligned with `SbiGpuArtifactRef.lean`.
//! - [`trainer`]: End-to-end portable Burn trainer (`fit_and_export`) -> `.numsbi/v1` exporter ->
//!   pure-Rust CPU `f64` posterior evaluator.

pub mod ar_simformer;
pub mod arch_router;
pub mod batched_ensemble;
pub mod conformal_mobius;
pub mod ema;
pub mod gmm_coupling;
pub mod hierarchical;
pub mod huginn_loop;
pub mod jet_vit;
pub mod low_rank_base;
pub mod mask_encoder;
pub mod optimizers;
pub mod ortho_affine;
pub mod orthogonal_basis;
pub mod parity;
pub mod robust_dense;
pub mod rqs;
pub mod set_transformer;
pub mod spectral_multiscale;
pub mod spectral_seq;
pub mod stage0_transport;
pub mod tarflow;
pub mod trainer;
pub(crate) mod trainer_structured;
pub mod uhfm;

pub use ar_simformer::{ArSimformerConfig, ArSimformerTokenAttn};
pub use arch_router::{
    DEFAULT_PORTABLE_MAX_VRAM_MIB, GpuSbiArchitecturePlan, GpuSbiEncoderPlan, GpuSbiFlowPlan,
    GpuSbiObsModality, GpuSbiRoutingRequest, RQS_SPLINE_MAX_DIM, SPECTRAL_MULTISCALE_MIN_DIM,
    TARFLOW_MIN_DIM, select_gpu_sbi_architecture,
};
pub use batched_ensemble::{
    BatchedDualCouplingConfig, BatchedDualCouplingEnsemble, CpuCompactMlpMember,
    CpuDualCouplingBlockMember, CpuDualCouplingEnsembleSnapshot, CpuDualCouplingMemberSnapshot,
    CpuLinearMember, CpuLowRankBaseMember, CpuMobiusMember, IsotropicRmsScaler,
    fit_log_score_stacking_weights_f64, scale_shared_context_grad, shifted_softplus_arcsinh_burn,
};
pub use conformal_mobius::{
    ConformalMobiusConfig, ConformalMobiusLayer, conformal_mobius_forward_burn,
    conformal_mobius_forward_f32, conformal_mobius_forward_f64, conformal_mobius_inverse_f64,
};
pub use ema::{EDM2_GAMMA_SHARP, EDM2_GAMMA_SMOOTH, PowerLawEma, edm2_beta};
pub use gmm_coupling::{
    BatchedRqsCouplingEnsemble, CpuCouplingFlowF32Ext, CpuCouplingFlowSnapshot, GmmCouplingConfig,
    GmmCouplingFlow, GmmCouplingTrainReport, fit_gmm_coupling_flow,
};
pub use hierarchical::{HierarchicalFactorizedFlow, HierarchicalFlowConfig};
pub use huginn_loop::{
    GilbertDampedRope, GilbertDampedRopeConfig, HuginnFlowConfig, HuginnRecurrentFlow,
};
pub use jet_vit::{ConditioningRep, JetCouplingConfig, JetCouplingFlow};
pub use low_rank_base::{
    LowRankBaseConfig, LowRankDiagGaussianBase, low_rank_diag_log_prob_f64,
    low_rank_diag_sample_f64,
};
pub use mask_encoder::{MaskEncoderConfig, MaskInvariantTokenEncoder};
pub use optimizers::{
    GuardedLbfgsConfig, GuardedLbfgsOutcome, MUON_MIN_FROB_NORM, ParamGroupKind, PsgdKronConfig,
    PsgdKronPreconditioner, batched_polar_express_muon_update, cautious_update_mask,
    classify_param_group, guarded_val_inner_lbfgs_polish, polar_express_muon_update,
    routed_batched_muon_update, routed_muon_update, soda_anchor_step,
};
pub use ortho_affine::{OrthoAffineConfig, OrthoAffineFlow};
pub use orthogonal_basis::OrthonormalDctBasis;
pub use parity::{
    build_grad_parity_receipt, build_log_density_parity_evidence, quantiles_abs_diff,
};
pub use robust_dense::{TrainNonlinearRankGate, TrainRobustScaler, proximal_group_soft_threshold};
pub use rqs::{rqs_forward_1d_f32, rqs_forward_burn, rqs_inverse_burn, rqs_params_per_dim};
pub use set_transformer::{
    BucketedSetBatch, CpuFullSabSnapshot, CpuSetLinear, CpuSetTransformerSnapshot, SET_BUCKETS,
    SetTransformerConfig, SetTransformerEncoder, bucket_set_len,
};
pub use spectral_multiscale::{
    CpuRealDctEncoderSnapshot, CpuSpecLinear, CpuSpectralMultiscaleSnapshot,
    SpectralMultiscaleConfig, SpectralMultiscaleFlow, make_dct1d_f64, make_dct2d_radial_f64,
    make_dct2d_radial_modes, multiscale_band_dims,
};
pub use spectral_seq::{
    CpuSeqConv1d, CpuSeqLinear, CpuSpectralSequenceSnapshot, SpectralSequenceConfig,
    SpectralSequenceEncoder,
};
pub use stage0_transport::{
    SchurConditionalBurnExt, SchurConditionalTransform, Stage0MarginalTransport,
    Stage0RidgeTransport, Stage0SchurTransport, Stage0TransportConfig,
};
pub use tarflow::{
    CpuTarFlowBlockSnapshot, CpuTarFlowLayerSnapshot, CpuTarFlowLinear, CpuTarFlowSnapshot,
    TarFlowCausalTransformer, TarFlowConfig, default_tarflow_patch_dim,
};
pub use trainer::{
    CpuRqsEnsembleF32Ext, CpuRqsEnsembleSnapshot, ExportedDensePosterior,
    ExportedDensePosteriorExt, ExportedFlowCore, ExportedPosterior,
    ExportedSpectralMultiscalePosterior, ExportedStage0, ExportedStructuredEncoder,
    ExportedStructuredPosterior, ExportedStructuredPosteriorExt, ExportedTarFlowPosterior,
    FitExportOutput, FitExportReport, HeldoutEvalMetrics, SupportBoundSpec, TrainDataset,
    TrainOptions, default_driver_build_id, default_gpu_arch, default_train_backend, fit_and_export,
};
pub use uhfm::{UhfmConfig, UhfmFlowMap, UhfmPredictionKind, semigroup_warmup_weight};
