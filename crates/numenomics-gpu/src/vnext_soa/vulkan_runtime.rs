//! Cached Vulkan SoA compute pipelines, scratch-slot buffers, shader validation, and CSIR GPU reduction.

use crate::device::GpuError;

#[cfg(feature = "vulkan")]
use super::buffer::SoaParticleBuffer;
#[cfg(feature = "vulkan")]
use super::df_probe::{DfProbeReport, probe_wgsl_dekker_df_precision};
#[cfg(feature = "vulkan")]
use super::pool::ScratchSlotPool;
use super::wgsl_kernels::{
    BATCHED_BLOCK_CSIR_SOA_WGSL, DEKKER_DF_PROBE_WGSL, PERSISTENT_CHEES_HMC_SOA_WGSL,
    WASTE_FREE_TEMPERED_SMC_SOA_WGSL, WgslValidationReport, check_wgsl_balanced_and_has,
};

/// Validate all three Cascade vNext WGSL mega-kernels.
///
/// Always performs static structural validation. When compiled with `--features vulkan`
/// and a Vulkan adapter is available on the host, also compiles every WGSL shader through
/// `wgpu::Device::create_shader_module` and `create_compute_pipeline` (exercising Naga).
///
/// # Errors
/// Returns [`GpuError::VulkanComputeError`] if any shader fails validation or compilation.
pub fn validate_vnext_wgsl_shaders() -> Result<WgslValidationReport, GpuError> {
    check_wgsl_balanced_and_has(
        PERSISTENT_CHEES_HMC_SOA_WGSL,
        &[
            "@compute @workgroup_size(64)",
            "fn persistent_chees_hmc_soa",
            "fn philox4x32_10",
            "fn df_add",
            "fn df_sub",
            "fn df_mul",
            "fn df_lt",
            "target_kind",
            "0xD2511F53u",
            "0xCD9E8D57u",
        ],
    )?;
    check_wgsl_balanced_and_has(
        WASTE_FREE_TEMPERED_SMC_SOA_WGSL,
        &[
            "@compute @workgroup_size(64)",
            "fn smc_log_weights_soa",
            "fn smc_systematic_resample_soa",
        ],
    )?;
    check_wgsl_balanced_and_has(
        BATCHED_BLOCK_CSIR_SOA_WGSL,
        &[
            "@compute @workgroup_size(64)",
            "fn batched_block_csir_soa",
            "is_conditional",
        ],
    )?;
    check_wgsl_balanced_and_has(
        DEKKER_DF_PROBE_WGSL,
        &[
            "@compute @workgroup_size(64)",
            "fn dekker_df_probe",
            "fn df_quick_two_sum",
            "fn df_two_sum",
            "fn df_two_prod",
            "fn df_add",
            "fn df_sub",
            "fn df_mul",
            "fn df_lt",
        ],
    )?;

    let entry_points = vec![
        "persistent_chees_hmc_soa".to_owned(),
        "smc_log_weights_soa".to_owned(),
        "smc_systematic_resample_soa".to_owned(),
        "batched_block_csir_soa".to_owned(),
    ];

    #[cfg(feature = "vulkan")]
    {
        if let Some(runtime) = get_or_init_vulkan_soa_runtime() {
            let _ = runtime.chees_hmc();
            let _ = runtime.smc();
            let _ = runtime.block_csir();
            return Ok(WgslValidationReport {
                static_checks_passed: true,
                wgpu_compiled: true,
                adapter_name: runtime.ctx.adapter_info().name.clone(),
                entry_points,
            });
        }
    }

    Ok(WgslValidationReport {
        static_checks_passed: true,
        wgpu_compiled: false,
        adapter_name: "CPU-static-only".to_owned(),
        entry_points,
    })
}

/// Return the cached [`DfProbeReport`] for the default Vulkan SoA runtime adapter, if any
/// Vulkan adapter is available on the host.
#[cfg(feature = "vulkan")]
#[must_use]
pub fn default_vulkan_dekker_df_probe_report() -> Option<DfProbeReport> {
    get_or_init_vulkan_soa_runtime().map(VulkanSoaRuntime::dekker_df_probe)
}

#[cfg(feature = "vulkan")]
const VULKAN_SOA_SCRATCH_SLOTS: usize = 8;

/// Extinction sentinel emitted in `out_selected_idx[bid]` by [`BATCHED_BLOCK_CSIR_SOA_WGSL`]
/// when a block's candidate log-weights have a non-finite log-sum-exp (all `-inf` or any
/// `NaN` / `+inf`).
#[cfg(feature = "vulkan")]
pub(super) const CSIR_WGSL_EXTINCTION_SENTINEL: u32 = u32::MAX;

/// Fail-closed check for CSIR Vulkan readback matching CPU `run_batched_block_csir_soa`:
/// returns `Err(GpuError::WeightExtinction)` deterministically for the lowest failing block
/// when the GPU emits [`CSIR_WGSL_EXTINCTION_SENTINEL`] or the block's `f32` log-weights have
/// a non-finite log-sum-exp across all `n_candidates` (all `-inf`, any `NaN`, or any `+inf`).
///
/// Conditional blocks with a finite incumbent (slot `0`) and all `-inf` fresh candidates
/// (`1..K`) have a finite total log-sum-exp and remain valid (`Ok`), matching CPU S24 parity.
#[cfg(feature = "vulkan")]
pub(super) fn validate_csir_wgpu_blocks_not_extinct(
    lw_f32: &[f32],
    sel_vec: &[u32],
    n_blocks: usize,
    n_candidates: usize,
) -> Result<(), GpuError> {
    for (block_i, &sel) in sel_vec.iter().enumerate().take(n_blocks) {
        let base = block_i * n_candidates;
        let block_lw = &lw_f32[base..base + n_candidates];
        let mut any_finite = false;
        let mut any_bad = false;
        for &lw in block_lw {
            if lw.is_nan() || (lw.is_infinite() && lw.is_sign_positive()) {
                any_bad = true;
                break;
            }
            if lw.is_finite() {
                any_finite = true;
            }
        }
        if sel == CSIR_WGSL_EXTINCTION_SENTINEL || any_bad || !any_finite {
            return Err(GpuError::WeightExtinction {
                detail: format!(
                    "batched block CSIR block {block_i}: non-finite log-sum-exp across {n_candidates} candidates"
                ),
            });
        }
    }
    Ok(())
}

#[cfg(feature = "vulkan")]
pub(super) struct SizedGpuBuffer {
    pub(super) buffer: wgpu::Buffer,
    pub(super) capacity: u64,
}

#[cfg(feature = "vulkan")]
pub(super) fn require_gpu_buffer<'a>(
    slot: Option<&'a SizedGpuBuffer>,
    label: &str,
) -> Result<&'a wgpu::Buffer, GpuError> {
    slot.map(|b| &b.buffer)
        .ok_or_else(|| GpuError::VulkanComputeError {
            message: format!("{label} buffer uninitialized"),
        })
}

#[cfg(feature = "vulkan")]
fn ensure_gpu_buffer(
    slot: &mut Option<SizedGpuBuffer>,
    device: &wgpu::Device,
    label: &str,
    min_bytes: u64,
    max_bytes: u64,
    usage: wgpu::BufferUsages,
) -> Result<bool, GpuError> {
    let required = min_bytes.max(4).next_multiple_of(4);
    if required > max_bytes {
        return Err(GpuError::InvalidLaunchShape(format!(
            "{label} buffer size {required} bytes exceeds device limit ({max_bytes} bytes)"
        )));
    }
    let needs_alloc = slot.as_ref().is_none_or(|b| b.capacity < required);
    if needs_alloc {
        let prev_cap = slot.as_ref().map_or(0, |b| b.capacity);
        let grown = required
            .max(prev_cap.saturating_mul(2))
            .min(max_bytes)
            .max(16)
            .next_multiple_of(4);
        let capacity = if grown > max_bytes { required } else { grown };
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: capacity,
            usage,
            mapped_at_creation: false,
        });
        *slot = Some(SizedGpuBuffer { buffer, capacity });
    }
    Ok(needs_alloc)
}

/// Ensure a bind-group-referenced GPU buffer has at least `min_bytes`, invalidating the
/// cached `bind_group` immediately on replacement so an early error on a later buffer can
/// never leave a stale `BindGroup` behind.
#[cfg(feature = "vulkan")]
#[allow(clippy::too_many_arguments)]
fn ensure_bound_gpu_buffer(
    slot: &mut Option<SizedGpuBuffer>,
    bind_group: &mut Option<wgpu::BindGroup>,
    alloc_count: &mut usize,
    device: &wgpu::Device,
    label: &str,
    min_bytes: u64,
    max_bytes: u64,
    usage: wgpu::BufferUsages,
) -> Result<(), GpuError> {
    if ensure_gpu_buffer(slot, device, label, min_bytes, max_bytes, usage)? {
        *bind_group = None;
        *alloc_count += 1;
    }
    Ok(())
}

#[cfg(feature = "vulkan")]
#[derive(Default)]
pub(super) struct CheesHmcGpuScratchSlot {
    pub(super) params_buf: Option<SizedGpuBuffer>,
    pub(super) q_buf: Option<SizedGpuBuffer>,
    pub(super) p_buf: Option<SizedGpuBuffer>,
    pub(super) mean_buf: Option<SizedGpuBuffer>,
    pub(super) inv_var_buf: Option<SizedGpuBuffer>,
    pub(super) inv_mass_buf: Option<SizedGpuBuffer>,
    pub(super) accept_buf: Option<SizedGpuBuffer>,
    pub(super) q_prop_buf: Option<SizedGpuBuffer>,
    pub(super) p_prop_buf: Option<SizedGpuBuffer>,
    pub(super) q_staging: Option<SizedGpuBuffer>,
    pub(super) p_staging: Option<SizedGpuBuffer>,
    pub(super) accept_staging: Option<SizedGpuBuffer>,
    pub(super) bind_group: Option<wgpu::BindGroup>,
    pub(super) q_host: Vec<f32>,
    pub(super) p_host: Vec<f32>,
    pub(super) mean_host: Vec<f32>,
    pub(super) inv_var_host: Vec<f32>,
    pub(super) inv_mass_host: Vec<f32>,
    pub(super) accept_host: Vec<u32>,
    pub(super) alloc_count: usize,
}

#[cfg(feature = "vulkan")]
impl CheesHmcGpuScratchSlot {
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(super) fn ensure_buffers(
        &mut self,
        device: &wgpu::Device,
        limits: crate::device::VulkanDeviceLimits,
        q_bytes: u64,
        p_bytes: u64,
        dim_bytes: u64,
        accept_bytes: u64,
    ) -> Result<(), GpuError> {
        let max_storage = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        let max_buf = limits.max_buffer_size;

        ensure_bound_gpu_buffer(
            &mut self.params_buf,
            &mut self.bind_group,
            &mut self.alloc_count,
            device,
            "hmc-params",
            64,
            max_buf,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        )?;
        ensure_bound_gpu_buffer(
            &mut self.q_buf,
            &mut self.bind_group,
            &mut self.alloc_count,
            device,
            "hmc-q-soa",
            q_bytes,
            max_storage,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        )?;
        ensure_bound_gpu_buffer(
            &mut self.p_buf,
            &mut self.bind_group,
            &mut self.alloc_count,
            device,
            "hmc-p-soa",
            p_bytes,
            max_storage,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        )?;
        ensure_bound_gpu_buffer(
            &mut self.mean_buf,
            &mut self.bind_group,
            &mut self.alloc_count,
            device,
            "hmc-target-mean",
            dim_bytes,
            max_storage,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        )?;
        ensure_bound_gpu_buffer(
            &mut self.inv_var_buf,
            &mut self.bind_group,
            &mut self.alloc_count,
            device,
            "hmc-target-inv-var",
            dim_bytes,
            max_storage,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        )?;
        ensure_bound_gpu_buffer(
            &mut self.inv_mass_buf,
            &mut self.bind_group,
            &mut self.alloc_count,
            device,
            "hmc-inv-mass",
            dim_bytes,
            max_storage,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        )?;
        ensure_bound_gpu_buffer(
            &mut self.accept_buf,
            &mut self.bind_group,
            &mut self.alloc_count,
            device,
            "hmc-accept-counts",
            accept_bytes,
            max_storage,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        )?;
        ensure_bound_gpu_buffer(
            &mut self.q_prop_buf,
            &mut self.bind_group,
            &mut self.alloc_count,
            device,
            "hmc-q-prop-soa",
            q_bytes,
            max_storage,
            wgpu::BufferUsages::STORAGE,
        )?;
        ensure_bound_gpu_buffer(
            &mut self.p_prop_buf,
            &mut self.bind_group,
            &mut self.alloc_count,
            device,
            "hmc-p-prop-soa",
            p_bytes,
            max_storage,
            wgpu::BufferUsages::STORAGE,
        )?;

        if ensure_gpu_buffer(
            &mut self.q_staging,
            device,
            "hmc-q-staging",
            q_bytes,
            max_buf,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        )? {
            self.alloc_count += 1;
        }
        if ensure_gpu_buffer(
            &mut self.p_staging,
            device,
            "hmc-p-staging",
            p_bytes,
            max_buf,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        )? {
            self.alloc_count += 1;
        }
        if ensure_gpu_buffer(
            &mut self.accept_staging,
            device,
            "hmc-accept-staging",
            accept_bytes,
            max_buf,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        )? {
            self.alloc_count += 1;
        }

        Ok(())
    }
}

#[cfg(feature = "vulkan")]
#[derive(Default)]
pub(super) struct BlockCsirGpuScratchSlot {
    pub(super) params_buf: Option<SizedGpuBuffer>,
    pub(super) prop_buf: Option<SizedGpuBuffer>,
    pub(super) lw_buf: Option<SizedGpuBuffer>,
    pub(super) u_buf: Option<SizedGpuBuffer>,
    pub(super) out_log_z: Option<SizedGpuBuffer>,
    pub(super) out_sel: Option<SizedGpuBuffer>,
    pub(super) out_rb: Option<SizedGpuBuffer>,
    pub(super) st_log_z: Option<SizedGpuBuffer>,
    pub(super) st_sel: Option<SizedGpuBuffer>,
    pub(super) st_rb: Option<SizedGpuBuffer>,
    pub(super) bind_group: Option<wgpu::BindGroup>,
    pub(super) prop_host: Vec<f32>,
    pub(super) lw_host: Vec<f32>,
    pub(super) u_host: Vec<f32>,
    pub(super) alloc_count: usize,
}

#[cfg(feature = "vulkan")]
impl BlockCsirGpuScratchSlot {
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(super) fn ensure_buffers(
        &mut self,
        device: &wgpu::Device,
        limits: crate::device::VulkanDeviceLimits,
        prop_bytes: u64,
        lw_bytes: u64,
        u_bytes: u64,
        log_z_bytes: u64,
        sel_bytes: u64,
        rb_bytes: u64,
    ) -> Result<(), GpuError> {
        let max_storage = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        let max_buf = limits.max_buffer_size;

        ensure_bound_gpu_buffer(
            &mut self.params_buf,
            &mut self.bind_group,
            &mut self.alloc_count,
            device,
            "csir-params",
            32,
            max_buf,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        )?;
        ensure_bound_gpu_buffer(
            &mut self.prop_buf,
            &mut self.bind_group,
            &mut self.alloc_count,
            device,
            "csir-proposals",
            prop_bytes,
            max_storage,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        )?;
        ensure_bound_gpu_buffer(
            &mut self.lw_buf,
            &mut self.bind_group,
            &mut self.alloc_count,
            device,
            "csir-log-weights",
            lw_bytes,
            max_storage,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        )?;
        ensure_bound_gpu_buffer(
            &mut self.u_buf,
            &mut self.bind_group,
            &mut self.alloc_count,
            device,
            "csir-uniforms",
            u_bytes,
            max_storage,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        )?;
        ensure_bound_gpu_buffer(
            &mut self.out_log_z,
            &mut self.bind_group,
            &mut self.alloc_count,
            device,
            "csir-out-log-z",
            log_z_bytes,
            max_storage,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        )?;
        ensure_bound_gpu_buffer(
            &mut self.out_sel,
            &mut self.bind_group,
            &mut self.alloc_count,
            device,
            "csir-out-sel",
            sel_bytes,
            max_storage,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        )?;
        ensure_bound_gpu_buffer(
            &mut self.out_rb,
            &mut self.bind_group,
            &mut self.alloc_count,
            device,
            "csir-out-rb",
            rb_bytes,
            max_storage,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        )?;

        if ensure_gpu_buffer(
            &mut self.st_log_z,
            device,
            "csir-st-log-z",
            log_z_bytes,
            max_buf,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        )? {
            self.alloc_count += 1;
        }
        if ensure_gpu_buffer(
            &mut self.st_sel,
            device,
            "csir-st-sel",
            sel_bytes,
            max_buf,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        )? {
            self.alloc_count += 1;
        }
        if ensure_gpu_buffer(
            &mut self.st_rb,
            device,
            "csir-st-rb",
            rb_bytes,
            max_buf,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        )? {
            self.alloc_count += 1;
        }

        Ok(())
    }
}

#[cfg(feature = "vulkan")]
pub(super) struct VulkanCheesHmcKernel {
    pub(super) pipeline: wgpu::ComputePipeline,
    pub(super) bind_group_layout: wgpu::BindGroupLayout,
    pub(super) scratch_pool: ScratchSlotPool<CheesHmcGpuScratchSlot>,
}

#[cfg(feature = "vulkan")]
pub(super) struct VulkanSmcKernel {
    pub(super) _log_weights_pipeline: wgpu::ComputePipeline,
    pub(super) _log_weights_layout: wgpu::BindGroupLayout,
    pub(super) _resample_pipeline: wgpu::ComputePipeline,
    pub(super) _resample_layout: wgpu::BindGroupLayout,
}

#[cfg(feature = "vulkan")]
pub(super) struct VulkanBlockCsirKernel {
    pub(super) pipeline: wgpu::ComputePipeline,
    pub(super) bind_group_layout: wgpu::BindGroupLayout,
    pub(super) scratch_pool: ScratchSlotPool<BlockCsirGpuScratchSlot>,
}

/// Process-wide SoA Vulkan compute runtime bound to the shared discrete-GPU-ranked
/// [`crate::device::vulkan::VulkanComputeContext`], caching each compiled WGSL
/// `ComputePipeline` + `BindGroupLayout` in its own `OnceLock` and pooling reusable
/// GPU storage/staging buffers via [`ScratchSlotPool`].
#[cfg(feature = "vulkan")]
pub(super) struct VulkanSoaRuntime {
    pub(super) ctx: std::sync::Arc<crate::device::vulkan::VulkanComputeContext>,
    pub(super) chees_hmc: std::sync::OnceLock<VulkanCheesHmcKernel>,
    pub(super) smc: std::sync::OnceLock<VulkanSmcKernel>,
    pub(super) block_csir: std::sync::OnceLock<VulkanBlockCsirKernel>,
    /// Caches only definitive `Ok(DfProbeReport)` outcomes (either pass or deterministic
    /// adapter precision failure). Transient execution/OOM/timeout errors fail closed for the
    /// current call without poisoning `df_probe` permanently.
    pub(super) df_probe: std::sync::OnceLock<DfProbeReport>,
    pub(super) df_probe_init_lock: std::sync::Mutex<()>,
}

#[cfg(feature = "vulkan")]
impl VulkanSoaRuntime {
    pub(super) fn dekker_df_probe(&self) -> DfProbeReport {
        if let Some(cached) = self.df_probe.get() {
            return cached.clone();
        }
        let _init_guard = self
            .df_probe_init_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(cached) = self.df_probe.get() {
            return cached.clone();
        }
        match probe_wgsl_dekker_df_precision(&self.ctx) {
            Ok(report) => {
                let _ = self.df_probe.set(report.clone());
                report
            }
            Err(err) => {
                let info = self.ctx.adapter_info();
                DfProbeReport::probe_execution_failed(
                    info.name.clone(),
                    format!("Vulkan ({}, {})", info.device_type, info.driver),
                    format!("WGSL Dekker DF probe execution failed: {err}"),
                )
            }
        }
    }

    pub(super) fn chees_hmc(&self) -> &VulkanCheesHmcKernel {
        self.chees_hmc.get_or_init(|| {
            let (pipeline, bind_group_layout) = crate::device::vulkan::compile_pipeline(
                self.ctx.device(),
                "vnext-chees-hmc-soa",
                "vnext-chees-hmc-soa-pipeline",
                PERSISTENT_CHEES_HMC_SOA_WGSL,
                "persistent_chees_hmc_soa",
            );
            VulkanCheesHmcKernel {
                pipeline,
                bind_group_layout,
                scratch_pool: ScratchSlotPool::new(VULKAN_SOA_SCRATCH_SLOTS, |_| {
                    CheesHmcGpuScratchSlot::default()
                }),
            }
        })
    }

    pub(super) fn smc(&self) -> &VulkanSmcKernel {
        self.smc.get_or_init(|| {
            let device = self.ctx.device();
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("vnext-smc-soa"),
                source: wgpu::ShaderSource::Wgsl(WASTE_FREE_TEMPERED_SMC_SOA_WGSL.into()),
            });
            let log_weights_pipeline =
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("vnext-smc-log-weights-soa-pipeline"),
                    layout: None,
                    module: &module,
                    entry_point: Some("smc_log_weights_soa"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                });
            let log_weights_layout = log_weights_pipeline.get_bind_group_layout(0);
            let resample_pipeline =
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("vnext-smc-resample-soa-pipeline"),
                    layout: None,
                    module: &module,
                    entry_point: Some("smc_systematic_resample_soa"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                });
            let resample_layout = resample_pipeline.get_bind_group_layout(0);
            VulkanSmcKernel {
                _log_weights_pipeline: log_weights_pipeline,
                _log_weights_layout: log_weights_layout,
                _resample_pipeline: resample_pipeline,
                _resample_layout: resample_layout,
            }
        })
    }

    pub(super) fn block_csir(&self) -> &VulkanBlockCsirKernel {
        self.block_csir.get_or_init(|| {
            let (pipeline, bind_group_layout) = crate::device::vulkan::compile_pipeline(
                self.ctx.device(),
                "vnext-block-csir-soa",
                "vnext-block-csir-soa-pipeline",
                BATCHED_BLOCK_CSIR_SOA_WGSL,
                "batched_block_csir_soa",
            );
            VulkanBlockCsirKernel {
                pipeline,
                bind_group_layout,
                scratch_pool: ScratchSlotPool::new(VULKAN_SOA_SCRATCH_SLOTS, |_| {
                    BlockCsirGpuScratchSlot::default()
                }),
            }
        })
    }
}

#[cfg(feature = "vulkan")]
pub(super) fn get_or_init_vulkan_soa_runtime() -> Option<&'static VulkanSoaRuntime> {
    static RUNTIME: std::sync::OnceLock<Option<VulkanSoaRuntime>> = std::sync::OnceLock::new();
    RUNTIME
        .get_or_init(|| {
            let ctx = crate::device::vulkan::get_or_init_default_vulkan_context().ok()?;
            Some(VulkanSoaRuntime {
                ctx,
                chees_hmc: std::sync::OnceLock::new(),
                smc: std::sync::OnceLock::new(),
                block_csir: std::sync::OnceLock::new(),
                df_probe: std::sync::OnceLock::new(),
                df_probe_init_lock: std::sync::Mutex::new(()),
            })
        })
        .as_ref()
}

#[cfg(feature = "vulkan")]
pub(super) fn bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&chunk| f32::from_ne_bytes(chunk))
        .collect()
}

#[cfg(feature = "vulkan")]
pub(super) fn bytes_to_u32_vec(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&chunk| u32::from_ne_bytes(chunk))
        .collect()
}

/// Execute [`BATCHED_BLOCK_CSIR_SOA_WGSL`] directly on a real Vulkan `wgpu` device for
/// per-block evidence reduction, categorical resampling, and Rao-Blackwellized means,
/// reusing the cached compute pipeline, bind-group layout, and lock-free [`ScratchSlotPool`].
///
/// # Errors
/// Returns [`GpuError::VulkanUnavailable`] if no Vulkan adapter is present,
/// [`GpuError::InvalidLaunchShape`] or [`GpuError::ShapeMismatch`] on invalid launch inputs,
/// [`GpuError::WeightExtinction`] if any block has a non-finite log-sum-exp across all
/// candidates (all `-inf`, any `NaN`, or any `+inf`), or [`GpuError::VulkanComputeError`]
/// on device readback failure.
#[cfg(feature = "vulkan")]
#[allow(
    clippy::cast_possible_truncation,
    clippy::too_many_lines,
    clippy::type_complexity
)]
pub fn run_batched_block_csir_wgpu_reduction(
    proposals_soa: &SoaParticleBuffer,
    log_weights: &[f64],
    uniform_draws: &[f64],
    n_blocks: usize,
    n_candidates: usize,
    is_conditional: bool,
) -> Result<(Vec<f32>, Vec<u32>, Vec<f32>), GpuError> {
    if n_blocks == 0 || n_candidates == 0 {
        return Err(GpuError::InvalidLaunchShape(format!(
            "Block CSIR Vulkan reduction requires n_blocks >= 1 and n_candidates >= 1 (got N={n_blocks}, K={n_candidates})"
        )));
    }
    let total_candidates =
        n_blocks
            .checked_mul(n_candidates)
            .ok_or_else(|| GpuError::LaunchDimensionOverflow {
                detail: format!("n_blocks * n_candidates ({n_blocks} * {n_candidates}) overflows"),
            })?;
    if proposals_soa.n_particles() != total_candidates {
        return Err(GpuError::ShapeMismatch {
            expected: total_candidates,
            actual: proposals_soa.n_particles(),
        });
    }
    if log_weights.len() != total_candidates {
        return Err(GpuError::ShapeMismatch {
            expected: total_candidates,
            actual: log_weights.len(),
        });
    }
    if uniform_draws.len() != n_blocks {
        return Err(GpuError::ShapeMismatch {
            expected: n_blocks,
            actual: uniform_draws.len(),
        });
    }

    let runtime = get_or_init_vulkan_soa_runtime().ok_or_else(|| GpuError::VulkanUnavailable {
        message: "no Vulkan adapter available".to_owned(),
    })?;
    let limits = runtime.ctx.limits();
    let d = proposals_soa.dim();
    let stride = proposals_soa.stride();
    let n_blocks_u32 = u32::try_from(n_blocks).map_err(|_| GpuError::LaunchDimensionOverflow {
        detail: format!("n_blocks={n_blocks} exceeds u32::MAX"),
    })?;
    let n_candidates_u32 =
        u32::try_from(n_candidates).map_err(|_| GpuError::LaunchDimensionOverflow {
            detail: format!("n_candidates={n_candidates} exceeds u32::MAX"),
        })?;
    if n_candidates_u32 == CSIR_WGSL_EXTINCTION_SENTINEL {
        return Err(GpuError::LaunchDimensionOverflow {
            detail: format!(
                "n_candidates={n_candidates} collides with extinction sentinel ({CSIR_WGSL_EXTINCTION_SENTINEL})"
            ),
        });
    }
    let d_u32 = u32::try_from(d).map_err(|_| GpuError::LaunchDimensionOverflow {
        detail: format!("block_dim={d} exceeds u32::MAX"),
    })?;
    let stride_u32 = u32::try_from(stride).map_err(|_| GpuError::LaunchDimensionOverflow {
        detail: format!("stride={stride} exceeds u32::MAX"),
    })?;
    let workgroups = n_blocks_u32.div_ceil(64);
    if workgroups > limits.max_compute_workgroups_per_dimension {
        return Err(GpuError::InvalidLaunchShape(format!(
            "CSIR workgroup count {workgroups} exceeds max_compute_workgroups_per_dimension ({})",
            limits.max_compute_workgroups_per_dimension
        )));
    }

    let prop_elems = proposals_soa.raw_slice().len();
    let prop_bytes = (prop_elems as u64).checked_mul(4).ok_or_else(|| {
        GpuError::InvalidLaunchShape("proposals buffer byte size overflows u64".to_owned())
    })?;
    let lw_bytes = (log_weights.len() as u64).checked_mul(4).ok_or_else(|| {
        GpuError::InvalidLaunchShape("log_weights buffer byte size overflows u64".to_owned())
    })?;
    let u_bytes = (uniform_draws.len() as u64).checked_mul(4).ok_or_else(|| {
        GpuError::InvalidLaunchShape("uniform_draws buffer byte size overflows u64".to_owned())
    })?;
    let log_z_bytes = (n_blocks as u64).checked_mul(4).ok_or_else(|| {
        GpuError::InvalidLaunchShape("out_log_z buffer byte size overflows u64".to_owned())
    })?;
    let sel_bytes = log_z_bytes;
    let rb_bytes = (d as u64)
        .checked_mul(n_blocks as u64)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| {
            GpuError::InvalidLaunchShape("out_rb buffer byte size overflows u64".to_owned())
        })?;

    let device = runtime.ctx.device();
    let queue = runtime.ctx.queue();
    let kernel = runtime.block_csir();

    let mut slot_guard = kernel
        .scratch_pool
        .acquire_or_overflow(BlockCsirGpuScratchSlot::default);
    slot_guard.ensure_buffers(
        device,
        limits,
        prop_bytes,
        lw_bytes,
        u_bytes,
        log_z_bytes,
        sel_bytes,
        rb_bytes,
    )?;

    let slot = &mut *slot_guard;
    slot.prop_host.resize(prop_elems, 0.0_f32);
    proposals_soa.write_f32_soa_into(&mut slot.prop_host);
    slot.lw_host.clear();
    slot.lw_host.extend(log_weights.iter().map(|&v| v as f32));
    slot.u_host.clear();
    slot.u_host.extend(uniform_draws.iter().map(|&v| v as f32));

    let uniform_words: [u32; 8] = [
        n_blocks_u32,
        n_candidates_u32,
        d_u32,
        stride_u32,
        u32::from(is_conditional),
        0,
        0,
        0,
    ];

    let params_buf = require_gpu_buffer(slot.params_buf.as_ref(), "csir-params")?;
    let prop_buf = require_gpu_buffer(slot.prop_buf.as_ref(), "csir-proposals")?;
    let lw_buf = require_gpu_buffer(slot.lw_buf.as_ref(), "csir-log-weights")?;
    let u_buf = require_gpu_buffer(slot.u_buf.as_ref(), "csir-uniforms")?;
    let out_log_z = require_gpu_buffer(slot.out_log_z.as_ref(), "csir-out-log-z")?;
    let out_sel = require_gpu_buffer(slot.out_sel.as_ref(), "csir-out-sel")?;
    let out_rb = require_gpu_buffer(slot.out_rb.as_ref(), "csir-out-rb")?;
    let st_log_z = require_gpu_buffer(slot.st_log_z.as_ref(), "csir-st-log-z")?;
    let st_sel = require_gpu_buffer(slot.st_sel.as_ref(), "csir-st-sel")?;
    let st_rb = require_gpu_buffer(slot.st_rb.as_ref(), "csir-st-rb")?;

    queue.write_buffer(
        params_buf,
        0,
        crate::device::vulkan::u32_slice_as_ne_bytes(&uniform_words),
    );
    queue.write_buffer(
        prop_buf,
        0,
        crate::device::vulkan::f32_slice_as_ne_bytes(&slot.prop_host),
    );
    queue.write_buffer(
        lw_buf,
        0,
        crate::device::vulkan::f32_slice_as_ne_bytes(&slot.lw_host),
    );
    queue.write_buffer(
        u_buf,
        0,
        crate::device::vulkan::f32_slice_as_ne_bytes(&slot.u_host),
    );

    let bind_group = slot.bind_group.get_or_insert_with(|| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("csir-bind-group"),
            layout: &kernel.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: prop_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: lw_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: out_log_z.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: out_sel.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: out_rb.as_entire_binding(),
                },
            ],
        })
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("csir-encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("csir-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&kernel.pipeline);
        pass.set_bind_group(0, &*bind_group, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
    }
    encoder.copy_buffer_to_buffer(out_log_z, 0, st_log_z, 0, log_z_bytes);
    encoder.copy_buffer_to_buffer(out_sel, 0, st_sel, 0, sel_bytes);
    encoder.copy_buffer_to_buffer(out_rb, 0, st_rb, 0, rb_bytes);
    queue.submit(Some(encoder.finish()));

    let log_z_vec = crate::device::vulkan::readback_staging_buffer(
        device,
        st_log_z,
        log_z_bytes,
        bytes_to_f32_vec,
    )?;
    let sel_vec = crate::device::vulkan::readback_staging_buffer(
        device,
        st_sel,
        sel_bytes,
        bytes_to_u32_vec,
    )?;
    let rb_vec =
        crate::device::vulkan::readback_staging_buffer(device, st_rb, rb_bytes, bytes_to_f32_vec)?;
    validate_csir_wgpu_blocks_not_extinct(&slot.lw_host, &sel_vec, n_blocks, n_candidates)?;
    Ok((log_z_vec, sel_vec, rb_vec))
}
