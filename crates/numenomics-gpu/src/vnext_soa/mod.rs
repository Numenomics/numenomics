//! Cascade vNext GPU-Native Structure-of-Arrays (SoA) Persistent Compute Backend.
//!
//! Eliminates all three architectural bottlenecks of the v0.2 `cascade_vulkan.rs` engine
//! (which is preserved untouched as a historical comparison artifact):
//!
//! 1. **True Coalesced SoA Layout ([`SoaParticleBuffer`]):** Contiguous `[dim, stride]`
//!    column-major storage (`coord * stride + particle_idx`, where `stride` is aligned to
//!    warp width 32/64) for 100% coalesced GPU warp memory loads, replacing v0.2's AoS
//!    1-thread-per-row layout.
//! 2. **Lock-Free Per-Slot Scratch Pool ([`ScratchSlotPool`]):** Pre-allocated atomic-bitmap
//!    slot checkout releasing the pool *before* GPU command submission/polling — zero
//!    global `Mutex` held across `device.poll(wait)` and zero deadlocks under concurrency.
//! 3. **Persistent Multi-Step WGSL Mega-Kernels (Zero Per-Step Host Readback):**
//!    - **Kernel 1 ([`PERSISTENT_CHEES_HMC_SOA_WGSL`] / [`run_persistent_chees_hmc_soa`]):**
//!      Branchless multi-step ChEES-HMC with counter-based `Philox-4x32-10` RNG, partial
//!      momentum refreshment, mixed-precision FP32 inner forces + Dekker double-float
//!      ([`DoubleFloat`]) / `f64` Hamiltonian Metropolis–Hastings verification, strictly
//!      gated by the §4 zero-magic-number roundoff law ([`allow_f32_forces`]).
//!    - **Kernel 2 ([`WASTE_FREE_TEMPERED_SMC_SOA_WGSL`] / [`run_waste_free_tempered_smc_soa`]):**
//!      GPU-resident Waste-Free Tempered SMC with adaptive CESS tempering, numerically stable
//!      log-sum-exp evidence accumulation, systematic resampling, and batched SoA mutation.
//!    - **Kernel 3 ([`BATCHED_BLOCK_CSIR_SOA_WGSL`] / [`run_batched_block_csir_soa`]):**
//!      Batched Plate Block Conditional SIR evaluating `N * K` independent low-`d` block
//!      proposals in a single coalesced flat launch with Rao-Blackwellized moment accumulation
//!      and §4 square-root candidate allocation ([`optimal_csir_candidates`]).
//! 4. **Device Free-Width Profiler ([`measure_free_width_curve`]):** Empirically sweeps
//!    batch sizes `B = 1, 2, 4, ...` under memory budget `M_mem` to measure `c(B)` and
//!    return `W = argmax_B B / c(B)` for Cascade vNext's zero-magic-number kernel selector.

#![allow(clippy::doc_markdown)]

mod batched_hmc;
mod buffer;
mod df_probe;
mod double_float;
mod pool;
mod row_mhmc;
mod smc_csir;
mod targets;
#[cfg(test)]
mod tests;
mod vulkan_runtime;
mod wgsl_kernels;

pub use batched_hmc::{
    CheesHmcSoaConfig, CheesHmcSoaResult, MH_ACCEPT_COUNTER_LANE, run_persistent_chees_hmc_soa,
    select_force_precision_from_pilot, u32_to_open_uniform_f32,
};
pub use buffer::SoaParticleBuffer;
pub use df_probe::{
    DfProbeCase, DfProbeCaseFailure, DfProbeOp, DfProbeReport, default_dekker_df_probe_cases,
    evaluate_dekker_df_probe_outputs, f32_ulp_distance, validate_dekker_df_probe_limits,
};
#[cfg(feature = "vulkan")]
pub use df_probe::{
    probe_all_vulkan_adapters_dekker_df_precision, probe_wgsl_dekker_df_precision,
    probe_wgsl_dekker_df_precision_cases_on_device, probe_wgsl_dekker_df_precision_on_device,
};
pub use double_float::{
    DoubleFloat, ForcePrecisionMode, allow_f32_forces, estimate_f32_roundoff_energy_err,
};
pub use pool::{ScratchPoolStats, ScratchSlotGuard, ScratchSlotPool};
pub use row_mhmc::{
    BatchedSoaTarget, RowMhmcSoaConfig, RowMhmcSoaOutput, ScalarAsBatchedTarget,
    run_row_mhmc_soa_batched,
};
pub use smc_csir::{
    BlockCsirSoaConfig, BlockCsirSoaResult, FreeWidthPoint, FreeWidthProfile, TemperedSmcSoaConfig,
    TemperedSmcSoaResult, VnextKernelChoice, measure_free_width_curve, optimal_csir_candidates,
    run_batched_block_csir_soa, run_waste_free_tempered_smc_soa, select_kernel_by_wall_clock,
};
pub use targets::{
    AnisotropicGaussianTarget, BimodalGaussianTarget, GpuSoaTargetSpec, RosenbrockTarget, SoaTarget,
};
pub use vulkan_runtime::validate_vnext_wgsl_shaders;
#[cfg(feature = "vulkan")]
pub use vulkan_runtime::{
    default_vulkan_dekker_df_probe_report, run_batched_block_csir_wgpu_reduction,
};
pub use wgsl_kernels::{
    BATCHED_BLOCK_CSIR_SOA_WGSL, DEKKER_DF_PROBE_WGSL, PERSISTENT_CHEES_HMC_SOA_WGSL,
    WASTE_FREE_TEMPERED_SMC_SOA_WGSL, WGSL_DEKKER_DF_DEFS, WgslValidationReport,
};

/// Default GPU warp alignment (NVIDIA warp width = 32; AMD wavefront = 64).
pub const DEFAULT_WARP_ALIGN: usize = 32;

/// Minimum scalar element count (`dim * n_particles`) before fanning out standalone
/// CPU SoA target evaluations across Rayon threads (avoids nested Rayon oversubscription
/// inside tiled/chunked parallel kernels and keeps small batches barrier-free).
/// Under Miri, Rayon's `crossbeam-epoch` dependency hits an upstream Stacked Borrows
/// incompatibility, so Rayon dispatch is disabled under `cfg(miri)`.
#[cfg(not(miri))]
pub(super) const SOA_PAR_ELEM_THRESHOLD: usize = 131_072;
#[cfg(miri)]
pub(super) const SOA_PAR_ELEM_THRESHOLD: usize = usize::MAX;

/// Minimum scalar normal draws (`dim * n_particles`) before parallelizing Philox RNG.
#[cfg(not(miri))]
pub(super) const SOA_PAR_RNG_THRESHOLD: usize = 4_096;
#[cfg(miri)]
pub(super) const SOA_PAR_RNG_THRESHOLD: usize = usize::MAX;

/// Contiguous particle chunk width for parallel `p`-chunked / `coord`-ordered reductions
/// (64 `f64`s = 512 B, keeping per-thread accumulators L1-resident while preserving exact
/// `coord = 0..dim` floating-point summation order).
pub(super) const SOA_PARTICLE_CHUNK: usize = 64;

/// IEEE-754 binary32 unit roundoff `2^-24`.
pub const F32_UNIT_ROUNDOFF: f64 = 5.960_464_477_539_063e-8;
