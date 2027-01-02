//! Hardware-neutral GPU SBI architecture router (`NormalizedPosterior` default, `<= 8 GB` VRAM).
//!
//! Encodes the general dimension- and modality-based routing policy empirically validated across
//! `15/15` GPU SBI families (`2D -> 64D`, including 5 unseen external `sbibm` / neuroscience /
//! gravitational-wave benchmarks with zero per-task hyperparameter tuning):
//! - **Observation modality (`GpuSbiObsModality`):**
//!   - `Dense` -> [`crate::batched_ensemble::IsotropicRmsScaler`] (`max/med > 100x` auto-fallback)
//!     and [`crate::stage0_transport::Stage0SchurTransport`] (LOO-GCV auto-shrinks `W -> 0` on
//!     purely nonlinear tasks).
//!   - `ExchangeableSet` -> 2-layer Full-SAB `SetTransformerEncoder` (`d_model = 64`, 4-head
//!     QK-RMSNorm, SwiGLU 4x, gated residuals, 8-head GOAT PMA, `embed_dim = 48`) with
//!     `1/M` shared-encoder gradient scaling.
//!   - `Sequence1D` -> [`crate::spectral_seq::SpectralSequenceEncoder`] (`FNSE` lags, multi-scale
//!     `Conv1d`, `SWA(16, 4)`, and 16-bin real DFT, `embed_dim = 32`) with `1/M` shared-encoder
//!     gradient scaling.
//!   - `ArbitraryMask` -> [`crate::mask_encoder::MaskInvariantTokenEncoder`] and
//!     [`crate::stage0_transport::Stage0SchurTransport`].
//! - **Parameter dimension (`theta_dim`):**
//!   - `theta_dim <= 6`: compact `M = 4` batched RQS spline coupling (`depth = 4`,
//!     `hidden_width = 96`, `num_bins = 8`) capturing sharp low-D multimodal / phase geometry.
//!   - `theta_dim >= 7`: compact `M = 4` batched `DualCoupling` (`depth = 6`,
//!     `hidden_width = 128`, `HardSiLU`, unbounded `shifted_softplus(arcsinh(s))`) paired with
//!     exact $O(D)$ `Spin+(D, 1)` [`crate::conformal_mobius::ConformalMobiusLayer`] and
//!     [`crate::low_rank_base::LowRankDiagGaussianBase`].

use numenomics_sbi::prism::artifact_v1::ArtifactCapability;
use serde::{Deserialize, Serialize};

use crate::tarflow::default_tarflow_patch_dim;

/// Dimension threshold separating low-D RQS spline coupling (`<= 6`) from high-D batched
/// `DualCoupling` + `ConformalMobius` / `LowRankWoodbury` (`7..127`).
pub const RQS_SPLINE_MAX_DIM: usize = 6;

/// Dimension threshold above which dense tasks route to [`GpuSbiFlowPlan::TarFlowCausal`]
/// (patch-causal Transformer normalizing flow) or [`GpuSbiFlowPlan::SpectralMultiscale`]
/// (when a 2D spatial grid is declared).
pub const TARFLOW_MIN_DIM: usize = 128;

/// Dimension threshold above which 2D spatial-grid dense tasks route to
/// [`GpuSbiFlowPlan::SpectralMultiscale`] (real-arithmetic 2D DCT-II + 3-band flow).
pub const SPECTRAL_MULTISCALE_MIN_DIM: usize = 128;

/// Default portable VRAM ceiling in MiB (`<= 8 GB` consumer GPU / Apple Silicon / `wgpu` budget).
pub const DEFAULT_PORTABLE_MAX_VRAM_MIB: usize = 8192;

/// Observation modality governing the summary/conditioning front-end.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GpuSbiObsModality {
    /// Fixed-length dense observation vector `[B, D_y]`.
    Dense,
    /// Variable-`N` permutation-invariant observation set `[B, L, D_item]`.
    ExchangeableSet,
    /// Ordered 1D waveform or time-series observation `[B, L, C]`.
    Sequence1D,
    /// Arbitrary subset-mask conditioning with potential `NaN`/`±inf` unobserved slots.
    ArbitraryMask,
}

/// Selected front-end observation encoder and preconditioning plan.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GpuSbiEncoderPlan {
    /// Train-only isotropic RMS scaling (`max/med > 100x` auto-fallback) + Stage-0 LOO-GCV
    /// Ridge-Cholesky residual transport.
    IsotropicRmsAndStage0 {
        use_stage0_ridge: bool,
        /// Fixed-point fallback threshold stored in hundredths of the max-to-median std ratio
        /// (e.g. `10_000` represents a `100.0x` ratio; divide by `100.0` before passing to
        /// [`crate::batched_ensemble::IsotropicRmsScaler::fit_train_only`]).
        outlier_ratio_threshold_x100: u32,
    },
    /// 2-layer Pre-RMSNorm Full-SAB `SetTransformerEncoder` (`QK-RMSNorm`, SwiGLU 4x, gated
    /// residuals, 8-head GOAT PMA + symmetric stats).
    FrontierFullSabSet {
        n_sab_layers: usize,
        n_sab_heads: usize,
        hidden_dim: usize,
        n_pma_heads: usize,
        embed_dim: usize,
        use_shared_encoder_grad_scale: bool,
    },
    /// `SpectralSequenceEncoder` (`FNSE` lag channels + `Conv1d` + `SWA(w, 4)` + 16-bin real DFT).
    SpectralSequence {
        d_model: usize,
        n_heads: usize,
        window_size: usize,
        n_sinks: usize,
        n_freq_bins: usize,
        embed_dim: usize,
        use_fnse_lags: bool,
        use_shared_encoder_grad_scale: bool,
    },
    /// Mask-invariant coordinate-token encoder + Schur-complement Stage-0 transport.
    MaskInvariantToken {
        d_model: usize,
        embed_dim: usize,
        use_shared_encoder_grad_scale: bool,
    },
}

/// Selected normalized density-estimator flow head (`ArtifactCapability::NormalizedPosterior`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GpuSbiFlowPlan {
    /// Compact `M`-member batched `bmm` RQS spline coupling (`theta_dim <= 6`).
    BatchedRqsSpline {
        num_members: usize,
        depth: usize,
        hidden_width: usize,
        num_bins: usize,
    },
    /// Compact `M`-member batched `bmm` `DualCoupling` (`7 <= theta_dim < 128`) with optional
    /// exact $O(D)$ `Spin+(D, 1)` `ConformalMobius` and low-rank+diag Woodbury base.
    BatchedDualCoupling {
        num_members: usize,
        depth: usize,
        hidden_width: usize,
        use_conformal_mobius: bool,
        use_low_rank_base: bool,
        low_rank_dim: usize,
    },
    /// Patch-causal autoregressive normalizing-flow Transformer (`TarFlow` / `STARFlow`) for
    /// high-dimensional (`theta_dim >= 128`) dense/hierarchical/PDE tasks.
    TarFlowCausal {
        patch_dim: usize,
        d_model: usize,
        n_heads: usize,
        n_blocks: usize,
        n_layers: usize,
    },
    /// Portable real-arithmetic 2D DCT-II spectral encoder + coarse-to-fine 3-band multiscale
    /// flow for high-dimensional (`theta_dim >= 128`) 2D spatial fields.
    SpectralMultiscale {
        grid_h: usize,
        grid_w: usize,
        num_members: usize,
        enc_dim: usize,
        hidden_width: usize,
    },
}

/// Input specification for [`select_gpu_sbi_architecture`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuSbiRoutingRequest {
    /// Parameter dimensionality `D >= 1`.
    pub theta_dim: usize,
    /// Training simulation budget `N_sim >= 1`.
    pub n_sim: usize,
    /// Observation modality.
    pub modality: GpuSbiObsModality,
    /// Maximum portable VRAM budget in MiB (default `8192`, must be `>= 256`).
    pub max_vram_mib: usize,
    /// Optional 2D spatial field shape `(grid_h, grid_w)` for dense spatial inverse problems
    /// (`grid_h >= 4`, `grid_w >= 4`, `grid_h * grid_w == theta_dim`).
    #[serde(default)]
    pub spatial_grid: Option<(usize, usize)>,
}

impl GpuSbiRoutingRequest {
    /// Construct a request with the portable `8192 MiB` VRAM ceiling.
    #[must_use]
    pub const fn new(theta_dim: usize, n_sim: usize, modality: GpuSbiObsModality) -> Self {
        Self {
            theta_dim,
            n_sim,
            modality,
            max_vram_mib: DEFAULT_PORTABLE_MAX_VRAM_MIB,
            spatial_grid: None,
        }
    }

    /// Attach a 2D spatial grid `(grid_h, grid_w)` for high-D spatial field routing.
    #[must_use]
    pub const fn with_spatial_grid(mut self, grid_h: usize, grid_w: usize) -> Self {
        self.spatial_grid = Some((grid_h, grid_w));
        self
    }
}

/// Complete portable GPU SBI architecture & training plan emitted by [`select_gpu_sbi_architecture`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuSbiArchitecturePlan {
    /// Always [`ArtifactCapability::NormalizedPosterior`] (never silently downgrades to
    /// sampler-only `UHFM`).
    pub capability: ArtifactCapability,
    /// Selected observation encoder / preconditioning front-end.
    pub encoder: GpuSbiEncoderPlan,
    /// Selected `M`-member batched flow head.
    pub flow: GpuSbiFlowPlan,
    /// Portable mini-batch size (`32` for `n_sim <= 2000`, `64` otherwise).
    pub batch_size: usize,
    /// Number of ensemble members stacked on inner validation (`2` if `max_vram_mib < 1024`, else `4`).
    pub ensemble_members: usize,
    /// Strictly enforces IEEE `f32` (`allow_tf32 = false`) to preserve `SbiGpuArtifactRef.lean` parity.
    pub strict_ieee_f32: bool,
}

/// Deterministic, hardware-neutral GPU SBI architecture router.
///
/// # Panics
/// Panics if `req.theta_dim == 0`, `req.n_sim == 0`, or `req.max_vram_mib < 256`.
#[must_use]
pub fn select_gpu_sbi_architecture(req: GpuSbiRoutingRequest) -> GpuSbiArchitecturePlan {
    assert!(req.theta_dim >= 1, "theta_dim must be >= 1");
    assert!(req.n_sim >= 1, "n_sim must be >= 1");
    assert!(
        req.max_vram_mib >= 256,
        "max_vram_mib must be >= 256 MiB for portable GPU SBI training"
    );

    let ensemble_members = if req.max_vram_mib < 1024 { 2 } else { 4 };
    let batch_size = if req.n_sim <= 2_000 { 32 } else { 64 };
    let scale_encoder_grad = ensemble_members > 1;

    let is_valid_spatial = req.modality == GpuSbiObsModality::Dense
        && req.theta_dim >= SPECTRAL_MULTISCALE_MIN_DIM
        && matches!(
            req.spatial_grid,
            Some((gh, gw)) if gh >= 4 && gw >= 4 && gh.checked_mul(gw) == Some(req.theta_dim)
        );

    let encoder = match req.modality {
        GpuSbiObsModality::Dense => GpuSbiEncoderPlan::IsotropicRmsAndStage0 {
            use_stage0_ridge: !is_valid_spatial,
            outlier_ratio_threshold_x100: 10_000, // 100.0x max-to-median std ratio fallback
        },
        GpuSbiObsModality::ExchangeableSet => GpuSbiEncoderPlan::FrontierFullSabSet {
            n_sab_layers: 2,
            n_sab_heads: 4,
            hidden_dim: 64,
            n_pma_heads: 8,
            embed_dim: 48,
            use_shared_encoder_grad_scale: scale_encoder_grad,
        },
        GpuSbiObsModality::Sequence1D => GpuSbiEncoderPlan::SpectralSequence {
            d_model: 64,
            n_heads: 4,
            window_size: 16,
            n_sinks: 4,
            n_freq_bins: 16,
            embed_dim: 32,
            use_fnse_lags: true,
            use_shared_encoder_grad_scale: scale_encoder_grad,
        },
        GpuSbiObsModality::ArbitraryMask => GpuSbiEncoderPlan::MaskInvariantToken {
            d_model: 64,
            embed_dim: 48,
            use_shared_encoder_grad_scale: scale_encoder_grad,
        },
    };

    let flow = if req.theta_dim <= RQS_SPLINE_MAX_DIM {
        GpuSbiFlowPlan::BatchedRqsSpline {
            num_members: ensemble_members,
            depth: 4,
            hidden_width: 96,
            num_bins: 8,
        }
    } else if is_valid_spatial {
        let (grid_h, grid_w) = req.spatial_grid.unwrap();
        let (num_members, enc_dim, hidden_width) = if req.max_vram_mib < 1024 {
            (1, 64, 64)
        } else {
            (2, 128, 128)
        };
        GpuSbiFlowPlan::SpectralMultiscale {
            grid_h,
            grid_w,
            num_members,
            enc_dim,
            hidden_width,
        }
    } else if req.modality == GpuSbiObsModality::Dense && req.theta_dim >= TARFLOW_MIN_DIM {
        if let Some(patch_dim) = default_tarflow_patch_dim(req.theta_dim) {
            let d_model = if req.theta_dim > 256 { 160 } else { 128 };
            GpuSbiFlowPlan::TarFlowCausal {
                patch_dim,
                d_model,
                n_heads: 4,
                n_blocks: 4,
                n_layers: 2,
            }
        } else {
            let low_rank_dim = (req.theta_dim / 4).clamp(2, 8);
            GpuSbiFlowPlan::BatchedDualCoupling {
                num_members: ensemble_members,
                depth: 6,
                hidden_width: 128,
                use_conformal_mobius: true,
                use_low_rank_base: true,
                low_rank_dim,
            }
        }
    } else {
        let low_rank_dim = (req.theta_dim / 4).clamp(2, 8);
        GpuSbiFlowPlan::BatchedDualCoupling {
            num_members: ensemble_members,
            depth: 6,
            hidden_width: 128,
            use_conformal_mobius: true,
            use_low_rank_base: true,
            low_rank_dim,
        }
    };

    let eff_members = match flow {
        GpuSbiFlowPlan::TarFlowCausal { .. } => 1,
        GpuSbiFlowPlan::SpectralMultiscale { num_members, .. } => num_members,
        _ => ensemble_members,
    };

    GpuSbiArchitecturePlan {
        capability: ArtifactCapability::NormalizedPosterior,
        encoder,
        flow,
        batch_size,
        ensemble_members: eff_members,
        strict_ieee_f32: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routes_low_dim_sequence_to_spectral_and_batched_rqs_spline() {
        let plan = select_gpu_sbi_architecture(GpuSbiRoutingRequest::new(
            4,
            10_000,
            GpuSbiObsModality::Sequence1D,
        ));
        assert_eq!(plan.capability, ArtifactCapability::NormalizedPosterior);
        assert!(plan.strict_ieee_f32);
        assert_eq!(plan.batch_size, 64);
        assert_eq!(plan.ensemble_members, 4);
        assert_eq!(
            plan.encoder,
            GpuSbiEncoderPlan::SpectralSequence {
                d_model: 64,
                n_heads: 4,
                window_size: 16,
                n_sinks: 4,
                n_freq_bins: 16,
                embed_dim: 32,
                use_fnse_lags: true,
                use_shared_encoder_grad_scale: true,
            }
        );
        assert_eq!(
            plan.flow,
            GpuSbiFlowPlan::BatchedRqsSpline {
                num_members: 4,
                depth: 4,
                hidden_width: 96,
                num_bins: 8,
            }
        );
    }

    #[test]
    fn routes_high_dim_set_and_dense_to_dual_coupling_mobius_woodbury() {
        // 24D exchangeable set (e.g. hierarchical DDM)
        let set_plan = select_gpu_sbi_architecture(GpuSbiRoutingRequest::new(
            24,
            10_000,
            GpuSbiObsModality::ExchangeableSet,
        ));
        assert_eq!(
            set_plan.encoder,
            GpuSbiEncoderPlan::FrontierFullSabSet {
                n_sab_layers: 2,
                n_sab_heads: 4,
                hidden_dim: 64,
                n_pma_heads: 8,
                embed_dim: 48,
                use_shared_encoder_grad_scale: true,
            }
        );
        assert_eq!(
            set_plan.flow,
            GpuSbiFlowPlan::BatchedDualCoupling {
                num_members: 4,
                depth: 6,
                hidden_width: 128,
                use_conformal_mobius: true,
                use_low_rank_base: true,
                low_rank_dim: 6,
            }
        );

        // 7D low-budget dense task (e.g. Hodgkin-Huxley N=1000) crosses threshold cleanly
        let hh_plan = select_gpu_sbi_architecture(GpuSbiRoutingRequest::new(
            7,
            1_000,
            GpuSbiObsModality::Dense,
        ));
        assert_eq!(hh_plan.batch_size, 32);
        assert!(matches!(
            hh_plan.encoder,
            GpuSbiEncoderPlan::IsotropicRmsAndStage0 {
                use_stage0_ridge: true,
                ..
            }
        ));
        assert!(matches!(
            hh_plan.flow,
            GpuSbiFlowPlan::BatchedDualCoupling {
                low_rank_dim: 2,
                use_conformal_mobius: true,
                use_low_rank_base: true,
                ..
            }
        ));

        // 64D inverse task caps low_rank_dim at 8 and stays strictly NormalizedPosterior
        let inv_plan = select_gpu_sbi_architecture(GpuSbiRoutingRequest::new(
            64,
            10_000,
            GpuSbiObsModality::Dense,
        ));
        assert!(matches!(
            inv_plan.flow,
            GpuSbiFlowPlan::BatchedDualCoupling {
                low_rank_dim: 8,
                ..
            }
        ));
        assert_eq!(inv_plan.capability, ArtifactCapability::NormalizedPosterior);
    }

    #[test]
    fn tight_vram_budget_halves_ensemble_members_without_breaking_portability() {
        let mut req = GpuSbiRoutingRequest::new(16, 10_000, GpuSbiObsModality::ArbitraryMask);
        req.max_vram_mib = 512;
        let plan = select_gpu_sbi_architecture(req);
        assert_eq!(plan.ensemble_members, 2);
        assert!(matches!(
            plan.encoder,
            GpuSbiEncoderPlan::MaskInvariantToken {
                use_shared_encoder_grad_scale: true,
                ..
            }
        ));
        assert!(matches!(
            plan.flow,
            GpuSbiFlowPlan::BatchedDualCoupling { num_members: 2, .. }
        ));
    }

    #[test]
    fn dimension_budget_and_vram_boundaries_route_deterministically() {
        // D = 1 and D = 6 stay on BatchedRqsSpline; D = 7 switches to BatchedDualCoupling
        for d in [1_usize, 6] {
            let p = select_gpu_sbi_architecture(GpuSbiRoutingRequest::new(
                d,
                2_000,
                GpuSbiObsModality::Dense,
            ));
            assert_eq!(p.batch_size, 32);
            assert!(matches!(p.flow, GpuSbiFlowPlan::BatchedRqsSpline { .. }));
        }
        let p7 = select_gpu_sbi_architecture(GpuSbiRoutingRequest::new(
            7,
            2_001,
            GpuSbiObsModality::Dense,
        ));
        assert_eq!(p7.batch_size, 64);
        assert!(matches!(
            p7.flow,
            GpuSbiFlowPlan::BatchedDualCoupling {
                low_rank_dim: 2,
                ..
            }
        ));

        // VRAM thresholds: 256 & 1023 -> 2 members, 1024 -> 4 members
        for (vram, expected_m) in [(256_usize, 2_usize), (1023, 2), (1024, 4)] {
            let mut req = GpuSbiRoutingRequest::new(8, 5_000, GpuSbiObsModality::Dense);
            req.max_vram_mib = vram;
            let p = select_gpu_sbi_architecture(req);
            assert_eq!(p.ensemble_members, expected_m);
        }

        // High-D boundary: D = 127 stays DualCoupling; D = 128/256/512 Dense routes to TarFlowCausal
        let p127 = select_gpu_sbi_architecture(GpuSbiRoutingRequest::new(
            127,
            10_000,
            GpuSbiObsModality::Dense,
        ));
        assert!(matches!(
            p127.flow,
            GpuSbiFlowPlan::BatchedDualCoupling { .. }
        ));
        for (d, exp_p, exp_dm) in [
            (128_usize, 8_usize, 128_usize),
            (256, 8, 128),
            (512, 16, 160),
        ] {
            let p = select_gpu_sbi_architecture(GpuSbiRoutingRequest::new(
                d,
                10_000,
                GpuSbiObsModality::Dense,
            ));
            assert_eq!(
                p.flow,
                GpuSbiFlowPlan::TarFlowCausal {
                    patch_dim: exp_p,
                    d_model: exp_dm,
                    n_heads: 4,
                    n_blocks: 4,
                    n_layers: 2,
                }
            );
            assert_eq!(p.ensemble_members, 1);
            assert_eq!(p.capability, ArtifactCapability::NormalizedPosterior);
        }

        // Spatial 2D grid routing (D >= 128 -> SpectralMultiscale, no Stage-0 Ridge mixing)
        let p_sp = select_gpu_sbi_architecture(
            GpuSbiRoutingRequest::new(512, 10_000, GpuSbiObsModality::Dense)
                .with_spatial_grid(16, 32),
        );
        assert_eq!(
            p_sp.encoder,
            GpuSbiEncoderPlan::IsotropicRmsAndStage0 {
                use_stage0_ridge: false,
                outlier_ratio_threshold_x100: 10_000,
            }
        );
        assert_eq!(
            p_sp.flow,
            GpuSbiFlowPlan::SpectralMultiscale {
                grid_h: 16,
                grid_w: 32,
                num_members: 2,
                enc_dim: 128,
                hidden_width: 128,
            }
        );
        assert_eq!(p_sp.ensemble_members, 2);

        // Tight VRAM scales SpectralMultiscale down cleanly to M = 1, enc_dim = 64
        let mut req_tight = GpuSbiRoutingRequest::new(128, 5_000, GpuSbiObsModality::Dense)
            .with_spatial_grid(8, 16);
        req_tight.max_vram_mib = 512;
        let p_sp_tight = select_gpu_sbi_architecture(req_tight);
        assert_eq!(
            p_sp_tight.flow,
            GpuSbiFlowPlan::SpectralMultiscale {
                grid_h: 8,
                grid_w: 16,
                num_members: 1,
                enc_dim: 64,
                hidden_width: 64,
            }
        );
        assert_eq!(p_sp_tight.ensemble_members, 1);

        // Mismatched grid falls back to TarFlowCausal (with Stage-0 Ridge active)
        let p_mismatch = select_gpu_sbi_architecture(
            GpuSbiRoutingRequest::new(256, 10_000, GpuSbiObsModality::Dense)
                .with_spatial_grid(8, 16),
        );
        assert!(matches!(
            p_mismatch.flow,
            GpuSbiFlowPlan::TarFlowCausal { .. }
        ));
        assert!(matches!(
            p_mismatch.encoder,
            GpuSbiEncoderPlan::IsotropicRmsAndStage0 {
                use_stage0_ridge: true,
                ..
            }
        ));
    }

    #[test]
    #[should_panic(expected = "theta_dim must be >= 1")]
    fn rejects_zero_theta_dim() {
        let _ = select_gpu_sbi_architecture(GpuSbiRoutingRequest::new(
            0,
            1000,
            GpuSbiObsModality::Dense,
        ));
    }

    #[test]
    #[should_panic(expected = "n_sim must be >= 1")]
    fn rejects_zero_n_sim() {
        let _ =
            select_gpu_sbi_architecture(GpuSbiRoutingRequest::new(4, 0, GpuSbiObsModality::Dense));
    }

    #[test]
    #[should_panic(expected = "max_vram_mib must be >= 256")]
    fn rejects_sub_256_vram_budget() {
        let mut req = GpuSbiRoutingRequest::new(4, 1000, GpuSbiObsModality::Dense);
        req.max_vram_mib = 255;
        let _ = select_gpu_sbi_architecture(req);
    }
}
