//! Vendor-neutral Vulkan (`wgpu`) GPU device probing, ADR-0002 precision guards,
//! IEEE-754 BF16 rounding, and host-orchestrated `[batch, dim]` working buffer pools.
//!
//! Explicitly separates:
//! - **Path A (Device-Compiled Models)**: [`DeviceKernelTarget`] (vendor-neutral Vulkan
//!   compute pipelines behind `#[cfg(feature = "vulkan")]` via `wgpu` + `Backends::VULKAN`
//!   + `Features::SHADER_F64`, CPU reference target by default).
//! - **Path B (Host-Orchestrated Batched Execution)**: [`BatchedDeviceBuffer`]
//!   managing contiguous row-major `[batch, dim]` `fp64` / `fp32` / emulated-`bf16`
//!   working storage completely independent of [`numenomics_core::result::ChainDrawsArchive`]'s
//!   column-major `[n_draws, n_chains, n_params]` layout.

use numenomics_core::plan::{DeviceProfile, ExecutionDevice, ExecutionPrecision, LowPrecision};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors raised by GPU device probing, precision-contract guards, or working buffers.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum GpuError {
    /// `ExecutionPrecision::Fp64` (or FP64 endpoint verification) is hard-rejected on `GpuWebGpu`.
    #[error("FP64 execution is unsupported on browser WebGPU/WGSL (GpuWebGpu)")]
    Fp64UnsupportedOnWebGpu,
    /// Vulkan adapter does not advertise `wgpu::Features::SHADER_F64`.
    #[error("Vulkan device lacks SHADER_F64 support required for FP64 execution/verification")]
    Fp64UnsupportedOnVulkan,
    /// Native hardware `bf16` requested on a device without native BF16 hardware support.
    #[error(
        "native hardware BF16 is unavailable on {device:?} (select Bf16Mode::SoftwareEmulation or LowPrecision::Fp32 instead)"
    )]
    NativeBf16Unavailable {
        /// Target device profile.
        device: DeviceProfile,
    },
    /// Buffer shape or index mismatch.
    #[error("buffer shape mismatch: expected {expected}, got {actual}")]
    ShapeMismatch {
        /// Expected element count or dimension.
        expected: usize,
        /// Actual element count or dimension.
        actual: usize,
    },
    /// Row index out of bounds for a batched working buffer.
    #[error("batch row index {row} out of bounds for batch_size {batch_size}")]
    RowOutOfBounds {
        /// Requested row index.
        row: usize,
        /// Configured batch size.
        batch_size: usize,
    },
    /// Invalid zero dimension or batch size.
    #[error("batch_size and dim must both be >= 1 (got batch_size={batch_size}, dim={dim})")]
    ZeroSizedBuffer {
        /// Requested batch size.
        batch_size: usize,
        /// Requested parameter dimension.
        dim: usize,
    },
    /// Vulkan dispatch dimension exceeds `u32::MAX` or overflows 64-bit element/byte indexing.
    #[error("Vulkan launch dimension overflow: {detail}")]
    LaunchDimensionOverflow {
        /// Human-readable description of the overflowing dimension or product.
        detail: String,
    },
    /// Vulkan launch exceeds device buffer, storage binding, or workgroup dispatch limits.
    #[error("invalid Vulkan launch shape: {0}")]
    InvalidLaunchShape(String),
    /// No Vulkan ICD or compatible Vulkan adapter is available on the host.
    #[error("Vulkan compute backend unavailable: {message}")]
    VulkanUnavailable {
        /// Diagnostic message describing why Vulkan could not be initialized.
        message: String,
    },
    /// Vulkan compute pipeline creation, dispatch, or readback failure.
    #[error("Vulkan compute error: {message}")]
    VulkanComputeError {
        /// Diagnostic message from `wgpu`.
        message: String,
    },
    /// All importance or incremental log-weights are non-finite (`-inf`, `+inf`, or `NaN`),
    /// leaving a non-finite log-sum-exp (particle or block weight extinction).
    #[error("weight extinction: {detail}")]
    WeightExtinction {
        /// Human-readable description of the stage or block where extinction occurred.
        detail: String,
    },
    /// WGSL Dekker double-float (`df_*`) runtime shader probe detected lost error terms
    /// (e.g., compiler reassociation of `b - (s - a)` or broken Veltkamp split under WGSL §15.7),
    /// degrading `df_*` toward plain `f32`.
    #[error("WGSL Dekker double-float precision probe failed on {adapter_name}: {detail}")]
    DekkerDfPrecisionLost {
        /// Name of the GPU/Vulkan adapter that failed the probe.
        adapter_name: String,
        /// Summary of the precision failure(s).
        detail: String,
    },
}

/// Controls whether `bf16` arithmetic requires native GPU hardware support
/// or may use deterministic IEEE-754 software emulation ([`round_f64_to_bf16_f64`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Bf16Mode {
    /// Requires probed native hardware `bf16` support on the target device.
    NativeHardware,
    /// Uses bit-exact deterministic IEEE-754 round-to-nearest-even software emulation.
    SoftwareEmulation,
}

/// Complete precision policy checked against a probed [`ExecutionDevice`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PrecisionPolicy {
    /// Core execution precision mode.
    pub execution_precision: ExecutionPrecision,
    /// Whether `LowPrecision::Bf16` requires native hardware or permits software emulation.
    pub bf16_mode: Bf16Mode,
}

impl PrecisionPolicy {
    /// Pure IEEE-754 `f64` execution policy.
    #[must_use]
    pub const fn fp64() -> Self {
        Self {
            execution_precision: ExecutionPrecision::Fp64,
            bf16_mode: Bf16Mode::SoftwareEmulation,
        }
    }

    /// Mixed-precision policy with native hardware `bf16` draft and `f64` state/verify.
    /// Hard-rejected on devices that do not advertise native hardware BF16 support.
    #[must_use]
    pub const fn mixed_bf16_native() -> Self {
        Self {
            execution_precision: ExecutionPrecision::MixedDraftFp64Verify {
                draft: LowPrecision::Bf16,
            },
            bf16_mode: Bf16Mode::NativeHardware,
        }
    }

    /// Mixed-precision policy with deterministic software-emulated `bf16` draft and `f64` state/verify.
    #[must_use]
    pub const fn mixed_bf16_emulated() -> Self {
        Self {
            execution_precision: ExecutionPrecision::MixedDraftFp64Verify {
                draft: LowPrecision::Bf16,
            },
            bf16_mode: Bf16Mode::SoftwareEmulation,
        }
    }

    /// Mixed-precision policy with `f32` draft and `f64` state/verify.
    #[must_use]
    pub const fn mixed_fp32() -> Self {
        Self {
            execution_precision: ExecutionPrecision::MixedDraftFp64Verify {
                draft: LowPrecision::Fp32,
            },
            bf16_mode: Bf16Mode::SoftwareEmulation,
        }
    }

    /// Approximate `f32` execution policy (valid on all devices including `GpuWebGpu`).
    #[must_use]
    pub const fn fp32_approx() -> Self {
        Self {
            execution_precision: ExecutionPrecision::Fp32Approx,
            bf16_mode: Bf16Mode::SoftwareEmulation,
        }
    }
}

/// Enforce all ADR-0002 hardware precision guards on `device`.
///
/// - `ExecutionPrecision::Fp64` is hard-rejected on `DeviceProfile::GpuWebGpu`
///   and on `DeviceProfile::GpuVulkan { supports_shader_f64: false, .. }` (unbypassable
///   even if `device.capabilities` flags are mutated).
/// - `MixedDraftFp64Verify` is hard-rejected on `DeviceProfile::GpuWebGpu` (lacks `f64` verify)
///   and on Vulkan devices lacking `SHADER_F64`.
/// - `MixedDraftFp64Verify { draft: Bf16 }` with `Bf16Mode::NativeHardware` is hard-rejected
///   on Vulkan devices with `supports_bf16 == false` and on CPU/WASM; callers must explicitly
///   opt into `Bf16Mode::SoftwareEmulation` or `LowPrecision::Fp32`.
///
/// # Errors
/// Returns [`GpuError`] if `device` violates any hardware precision requirement of `policy`.
pub const fn validate_precision_contract(
    device: &ExecutionDevice,
    policy: PrecisionPolicy,
) -> Result<(), GpuError> {
    match policy.execution_precision {
        ExecutionPrecision::Fp64 => match device.profile {
            DeviceProfile::GpuWebGpu => Err(GpuError::Fp64UnsupportedOnWebGpu),
            DeviceProfile::GpuVulkan {
                supports_shader_f64,
                ..
            } => {
                if supports_shader_f64 && device.capabilities.supports_fp64 {
                    Ok(())
                } else {
                    Err(GpuError::Fp64UnsupportedOnVulkan)
                }
            }
            DeviceProfile::Cpu | DeviceProfile::Wasm => Ok(()),
        },
        ExecutionPrecision::MixedDraftFp64Verify { draft } => match device.profile {
            DeviceProfile::GpuWebGpu => Err(GpuError::Fp64UnsupportedOnWebGpu),
            DeviceProfile::GpuVulkan {
                supports_shader_f64,
                supports_bf16,
            } => {
                if !supports_shader_f64 || !device.capabilities.supports_fp64 {
                    return Err(GpuError::Fp64UnsupportedOnVulkan);
                }
                if matches!(draft, LowPrecision::Bf16)
                    && matches!(policy.bf16_mode, Bf16Mode::NativeHardware)
                    && (!supports_bf16 || !device.capabilities.supports_native_bf16)
                {
                    return Err(GpuError::NativeBf16Unavailable {
                        device: device.profile,
                    });
                }
                Ok(())
            }
            DeviceProfile::Cpu | DeviceProfile::Wasm => {
                if matches!(draft, LowPrecision::Bf16)
                    && matches!(policy.bf16_mode, Bf16Mode::NativeHardware)
                {
                    return Err(GpuError::NativeBf16Unavailable {
                        device: device.profile,
                    });
                }
                Ok(())
            }
        },
        ExecutionPrecision::Fp32Approx => Ok(()),
    }
}

/// Path A target for device-compiled inference kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DeviceKernelTarget {
    /// Deterministic CPU reference execution of device-compiled kernel logic.
    CpuReference,
    /// Vendor-neutral Vulkan compute target (`wgpu` + `Backends::VULKAN`).
    VulkanCompute {
        /// Zero-based Vulkan adapter index from `enumerate_vulkan_adapters`.
        adapter_index: usize,
        /// Whether the Vulkan adapter advertises `wgpu::Features::SHADER_F64`.
        supports_shader_f64: bool,
        /// Whether the Vulkan adapter advertises native hardware BF16 support.
        supports_bf16: bool,
    },
    /// Browser WebGPU / WGSL target (strictly `fp32`-only draft; never `fp64`).
    WebGpuDraftOnly,
}

impl DeviceKernelTarget {
    /// Convert this kernel target into its corresponding probed [`ExecutionDevice`].
    #[must_use]
    pub const fn execution_device(self) -> ExecutionDevice {
        match self {
            Self::CpuReference => ExecutionDevice::cpu(),
            Self::VulkanCompute {
                supports_shader_f64,
                supports_bf16,
                ..
            } => ExecutionDevice::gpu_vulkan(supports_shader_f64, supports_bf16),
            Self::WebGpuDraftOnly => ExecutionDevice::gpu_webgpu(),
        }
    }
}

/// High-level GPU execution path distinction (Architecture §4.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExecutionPath {
    /// Path A: Device-compiled kernels running full rollouts on-device.
    DeviceCompiled(DeviceKernelTarget),
    /// Path B: Host-orchestrated batched execution over `[batch, dim]` working slabs.
    HostOrchestratedBatch,
}

/// Probe a specific [`DeviceProfile`] into an [`ExecutionDevice`].
#[must_use]
pub const fn probe_device(profile: DeviceProfile) -> ExecutionDevice {
    ExecutionDevice::from_profile(profile)
}

/// Probed report for vendor-neutral Vulkan compute availability on the host.
///
/// Always constructible without panicking regardless of whether the `vulkan` feature
/// is enabled or whether a Vulkan ICD is installed on the host.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VulkanProbeReport {
    /// `true` if at least one Vulkan adapter was enumerated via `wgpu::Backends::VULKAN`.
    pub vulkan_available: bool,
    /// Human-readable adapter name reported by the Vulkan ICD (empty when unavailable).
    pub adapter_name: String,
    /// Adapter device class (`DiscreteGpu`, `IntegratedGpu`, `VirtualGpu`, `Cpu`, `Other`, or `None`).
    pub device_type: String,
    /// Vulkan driver name reported by the ICD (empty when unavailable).
    pub driver: String,
    /// Whether the selected Vulkan adapter advertises `wgpu::Features::SHADER_F64`.
    pub shader_f64: bool,
    /// Maximum storage/general buffer size in bytes reported by the adapter (`0` when unavailable).
    pub max_buffer_size: u64,
    /// Compute backend identifier (always `"Vulkan"`).
    pub backend: String,
}

impl VulkanProbeReport {
    /// Clean report when no Vulkan ICD is available or the `vulkan` feature is disabled.
    #[must_use]
    pub fn unavailable() -> Self {
        Self {
            vulkan_available: false,
            adapter_name: String::new(),
            device_type: "None".to_owned(),
            driver: String::new(),
            shader_f64: false,
            max_buffer_size: 0,
            backend: "Vulkan".to_owned(),
        }
    }
}

/// Probe host Vulkan adapter availability and capabilities without panicking.
///
/// Prefers a `SHADER_F64`-capable hardware Vulkan adapter when available; if Vulkan
/// adapters exist without `SHADER_F64`, reports the first adapter with `shader_f64: false`.
/// Returns an unavailable report (`vulkan_available: false`, `backend: "Vulkan"`) if no
/// Vulkan ICD is installed or the `vulkan` crate feature is disabled.
#[must_use]
pub fn probe_vulkan_adapter() -> VulkanProbeReport {
    #[cfg(feature = "vulkan")]
    {
        vulkan::probe_vulkan_adapter_report()
    }
    #[cfg(not(feature = "vulkan"))]
    {
        VulkanProbeReport::unavailable()
    }
}

/// Probe the best available execution device on the current host.
///
/// When compiled with the `vulkan` feature and a `SHADER_F64`-capable Vulkan adapter is
/// present (preferring discrete/integrated GPU over software), returns that Vulkan device;
/// otherwise falls back cleanly to [`ExecutionDevice::cpu()`].
#[must_use]
pub fn probe_best_available_device() -> ExecutionDevice {
    #[cfg(feature = "vulkan")]
    {
        vulkan::probe_vulkan_device()
    }
    #[cfg(not(feature = "vulkan"))]
    {
        ExecutionDevice::cpu()
    }
}

// ============================================================================
// Exact IEEE-754 Single-Rounded BF16 Conversion Helpers
// ============================================================================

/// Convert an IEEE-754 `f64` directly to its exact `bfloat16` bit pattern (`u16`)
/// using single-step round-to-nearest-even (no intermediate `f32` double rounding).
///
/// `bfloat16` format: 1 sign bit, 8 exponent bits (bias 127), 7 explicit mantissa bits.
#[inline]
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub const fn f64_to_bf16_bits(x: f64) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 63) as u16) << 15;
    let exp64 = ((bits >> 52) & 0x7FF) as i32;
    let frac64 = bits & 0x000F_FFFF_FFFF_FFFF;

    // NaN or Infinity
    if exp64 == 0x7FF {
        if frac64 != 0 {
            // Canonical quiet NaN preserving sign.
            return sign | 0x7FC0;
        }
        return sign | 0x7F80;
    }

    // Zero or f64 subnormal (|x| < 2^-1022 << 2^-134) -> signed zero
    if exp64 == 0 {
        return sign;
    }

    let unbiased_exp = exp64 - 1023;

    // Overflow above bf16 max finite exponent (2^127 * (2 - 2^-7))
    if unbiased_exp > 127 {
        return sign | 0x7F80;
    }

    // Normal bf16 range: unbiased_exp in [-126, 127]
    if unbiased_exp >= -126 {
        let bf16_exp = (unbiased_exp + 127) as u16;
        let top7 = (frac64 >> 45) as u16;
        let rem = frac64 & ((1_u64 << 45) - 1);
        let half = 1_u64 << 44;
        let round_up = rem > half || (rem == half && (top7 & 1) == 1);
        let mag = ((bf16_exp << 7) | top7) + (round_up as u16);
        return sign | mag;
    }

    // Subnormal bf16 range: unbiased_exp in [-134, -127]
    // Below 2^-134, magnitude is strictly less than half the smallest subnormal (2^-133).
    if unbiased_exp < -134 {
        return sign;
    }

    let sig = (1_u64 << 52) | frac64;
    let shift = (-81 - unbiased_exp) as u32; // in 46..=53
    let mant = (sig >> shift) as u16;
    let half = 1_u64 << (shift - 1);
    let mask = (1_u64 << shift) - 1;
    let rem = sig & mask;
    let round_up = rem > half || (rem == half && (mant & 1) == 1);
    let mag = mant + (round_up as u16);
    sign | mag
}

/// Convert a `bfloat16` bit pattern (`u16`) losslessly back to IEEE-754 `f64`.
#[inline]
#[must_use]
pub const fn bf16_bits_to_f64(bits: u16) -> f64 {
    let f32_bits = (bits as u32) << 16;
    f32::from_bits(f32_bits) as f64
}

/// Deterministically round an `f64` to IEEE-754 `bfloat16` (7-bit mantissa, 8-bit exponent,
/// round-to-nearest-even, zero double rounding) and return the exact `f64` value.
#[inline]
#[must_use]
pub const fn round_f64_to_bf16_f64(x: f64) -> f64 {
    bf16_bits_to_f64(f64_to_bf16_bits(x))
}

/// Deterministically round an `f64` according to a [`LowPrecision`] draft format.
#[inline]
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub const fn round_f64_to_low_precision(x: f64, draft: LowPrecision) -> f64 {
    match draft {
        LowPrecision::Bf16 => round_f64_to_bf16_f64(x),
        LowPrecision::Fp32 => (x as f32) as f64,
    }
}

// ============================================================================
// Path B: Host-Orchestrated Batched Working Buffer Pool
// ============================================================================

/// Element storage format for a [`BatchedDeviceBuffer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BufferDtype {
    /// IEEE-754 64-bit floating-point storage (rejected on `GpuWebGpu` and Vulkan without `SHADER_F64`).
    Fp64,
    /// IEEE-754 32-bit floating-point storage.
    Fp32,
    /// Exact 16-bit `bfloat16` bit-pattern storage (`u16`).
    EmulatedBf16,
}

#[derive(Clone, Debug, PartialEq)]
enum BackingStorage {
    Fp64(Vec<f64>),
    Fp32(Vec<f32>),
    EmulatedBf16(Vec<u16>),
}

/// Contiguous row-major `[batch, dim]` working buffer for host-orchestrated batched execution.
///
/// Completely decoupled from [`numenomics_core::result::ChainDrawsArchive`]'s column-major
/// `[n_draws, n_chains, n_params]` archive layout. Enforces device precision guards at
/// construction time (e.g. rejecting [`BufferDtype::Fp64`] on [`DeviceProfile::GpuWebGpu`]
/// or Vulkan devices lacking `SHADER_F64`).
#[derive(Clone, Debug, PartialEq)]
pub struct BatchedDeviceBuffer {
    device: ExecutionDevice,
    batch_size: usize,
    dim: usize,
    dtype: BufferDtype,
    storage: BackingStorage,
}

impl BatchedDeviceBuffer {
    /// Allocate a zero-initialized `[batch_size, dim]` working buffer on `device`.
    ///
    /// # Errors
    /// Returns [`GpuError::ZeroSizedBuffer`] if `batch_size == 0` or `dim == 0`, or a
    /// precision-guard error if `dtype` is unsupported on `device`.
    pub fn new(
        device: ExecutionDevice,
        batch_size: usize,
        dim: usize,
        dtype: BufferDtype,
    ) -> Result<Self, GpuError> {
        if batch_size == 0 || dim == 0 {
            return Err(GpuError::ZeroSizedBuffer { batch_size, dim });
        }
        if matches!(dtype, BufferDtype::Fp64) {
            validate_precision_contract(&device, PrecisionPolicy::fp64())?;
        }
        let len = batch_size.checked_mul(dim).ok_or(GpuError::ShapeMismatch {
            expected: usize::MAX,
            actual: batch_size,
        })?;
        let storage = match dtype {
            BufferDtype::Fp64 => BackingStorage::Fp64(vec![0.0; len]),
            BufferDtype::Fp32 => BackingStorage::Fp32(vec![0.0; len]),
            BufferDtype::EmulatedBf16 => BackingStorage::EmulatedBf16(vec![0; len]),
        };
        Ok(Self {
            device,
            batch_size,
            dim,
            dtype,
            storage,
        })
    }

    /// Associated execution device.
    #[must_use]
    pub const fn device(&self) -> &ExecutionDevice {
        &self.device
    }

    /// Number of rows (`batch_size`).
    #[must_use]
    pub const fn batch_size(&self) -> usize {
        self.batch_size
    }

    /// Parameter dimension (`dim`).
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Element storage format.
    #[must_use]
    pub const fn dtype(&self) -> BufferDtype {
        self.dtype
    }

    /// Total element count `batch_size * dim`.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.batch_size * self.dim
    }

    /// Always `false` because zero-sized buffers are rejected at construction.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrow the contiguous `f64` backing slice if `dtype == BufferDtype::Fp64`.
    #[must_use]
    pub fn as_f64_slice(&self) -> Option<&[f64]> {
        match &self.storage {
            BackingStorage::Fp64(v) => Some(v),
            BackingStorage::Fp32(_) | BackingStorage::EmulatedBf16(_) => None,
        }
    }

    /// Mutably borrow the contiguous `f64` backing slice if `dtype == BufferDtype::Fp64`.
    #[must_use]
    pub fn as_f64_slice_mut(&mut self) -> Option<&mut [f64]> {
        match &mut self.storage {
            BackingStorage::Fp64(v) => Some(v),
            BackingStorage::Fp32(_) | BackingStorage::EmulatedBf16(_) => None,
        }
    }

    /// Write row `row` from an `f64` slice of length `dim`, rounding cleanly to `self.dtype()`.
    ///
    /// # Errors
    /// Returns [`GpuError::RowOutOfBounds`] or [`GpuError::ShapeMismatch`].
    #[allow(clippy::cast_possible_truncation)]
    pub fn write_row_f64(&mut self, row: usize, src: &[f64]) -> Result<(), GpuError> {
        if row >= self.batch_size {
            return Err(GpuError::RowOutOfBounds {
                row,
                batch_size: self.batch_size,
            });
        }
        if src.len() != self.dim {
            return Err(GpuError::ShapeMismatch {
                expected: self.dim,
                actual: src.len(),
            });
        }
        let start = row * self.dim;
        let end = start + self.dim;
        match &mut self.storage {
            BackingStorage::Fp64(v) => v[start..end].copy_from_slice(src),
            BackingStorage::Fp32(v) => {
                for (dst, &x) in v[start..end].iter_mut().zip(src.iter()) {
                    *dst = x as f32;
                }
            }
            BackingStorage::EmulatedBf16(v) => {
                for (dst, &x) in v[start..end].iter_mut().zip(src.iter()) {
                    *dst = f64_to_bf16_bits(x);
                }
            }
        }
        Ok(())
    }

    /// Read row `row` into an `f64` slice of length `dim`.
    ///
    /// # Errors
    /// Returns [`GpuError::RowOutOfBounds`] or [`GpuError::ShapeMismatch`].
    pub fn read_row_f64(&self, row: usize, dst: &mut [f64]) -> Result<(), GpuError> {
        if row >= self.batch_size {
            return Err(GpuError::RowOutOfBounds {
                row,
                batch_size: self.batch_size,
            });
        }
        if dst.len() != self.dim {
            return Err(GpuError::ShapeMismatch {
                expected: self.dim,
                actual: dst.len(),
            });
        }
        let start = row * self.dim;
        let end = start + self.dim;
        match &self.storage {
            BackingStorage::Fp64(v) => dst.copy_from_slice(&v[start..end]),
            BackingStorage::Fp32(v) => {
                for (d, &x) in dst.iter_mut().zip(v[start..end].iter()) {
                    *d = f64::from(x);
                }
            }
            BackingStorage::EmulatedBf16(v) => {
                for (d, &b) in dst.iter_mut().zip(v[start..end].iter()) {
                    *d = bf16_bits_to_f64(b);
                }
            }
        }
        Ok(())
    }
}

// ============================================================================
// Checked Vulkan Launch Shape Validation & Optional wgpu Compute Backend
// ============================================================================

/// Workgroup size (`@workgroup_size(64)`) used by `numenomics-gpu` Vulkan compute shaders.
pub const VULKAN_WORKGROUP_SIZE: u32 = 64;

/// High-occupancy workgroup size (`@workgroup_size(256)`) for coalesced row reductions on wide dims.
pub const VULKAN_REDUCTION_WORKGROUP_SIZE_256: u32 = 256;

/// Dimension threshold at or above which batched row reductions switch from 1-thread-per-row
/// to 1-workgroup-per-row coalesced tree reduction.
pub const VULKAN_COALESCED_DIM_THRESHOLD: u32 = 32;

/// Relevant Vulkan device limits for validating compute buffer allocations and dispatches.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VulkanDeviceLimits {
    /// Maximum buffer size in bytes (`wgpu::Limits::max_buffer_size`).
    pub max_buffer_size: u64,
    /// Maximum storage buffer binding size in bytes (`wgpu::Limits::max_storage_buffer_binding_size`).
    pub max_storage_buffer_binding_size: u64,
    /// Maximum compute workgroups per dimension (`wgpu::Limits::max_compute_workgroups_per_dimension`).
    pub max_compute_workgroups_per_dimension: u32,
}

impl VulkanDeviceLimits {
    /// Baseline `wgpu::Limits::default()` limits (256 MiB max buffer, 128 MiB max storage binding,
    /// 65,535 max workgroups per dimension).
    #[must_use]
    pub const fn wgpu_default() -> Self {
        Self {
            max_buffer_size: 256 * 1024 * 1024,
            max_storage_buffer_binding_size: 128 * 1024 * 1024,
            max_compute_workgroups_per_dimension: 65_535,
        }
    }
}

/// Validate batched Vulkan kernel launch dimensions `(batch_size, dim)` and flat buffer
/// length `states_len` using checked `usize`, `u64`, and `u32` conversions.
///
/// Guarantees:
/// - `batch_size >= 1` and `dim >= 1`
/// - `batch_size <= u32::MAX` and `dim <= u32::MAX`
/// - `batch_size * dim` does not overflow `usize`
/// - `states_len == batch_size * dim`
///
/// Returns `(batch_size_u32, dim_u32, total_elems_u64)`.
///
/// # Errors
/// Returns [`GpuError::ZeroSizedBuffer`], [`GpuError::LaunchDimensionOverflow`], or
/// [`GpuError::ShapeMismatch`].
pub fn validate_vulkan_launch_shape(
    batch_size: usize,
    dim: usize,
    states_len: usize,
) -> Result<(u32, u32, u64), GpuError> {
    if batch_size == 0 || dim == 0 {
        return Err(GpuError::ZeroSizedBuffer { batch_size, dim });
    }
    let batch_u32 = u32::try_from(batch_size).map_err(|_| GpuError::LaunchDimensionOverflow {
        detail: format!("batch_size={batch_size} exceeds u32::MAX ({})", u32::MAX),
    })?;
    let dim_u32 = u32::try_from(dim).map_err(|_| GpuError::LaunchDimensionOverflow {
        detail: format!("dim={dim} exceeds u32::MAX ({})", u32::MAX),
    })?;
    let expected_usize =
        batch_size
            .checked_mul(dim)
            .ok_or_else(|| GpuError::LaunchDimensionOverflow {
                detail: format!("batch_size * dim ({batch_size} * {dim}) overflows usize"),
            })?;
    // `u32::MAX * u32::MAX < u64::MAX`, so widening to `u64` cannot overflow.
    let expected_u64 = u64::from(batch_u32) * u64::from(dim_u32);
    if states_len != expected_usize {
        return Err(GpuError::ShapeMismatch {
            expected: expected_usize,
            actual: states_len,
        });
    }
    Ok((batch_u32, dim_u32, expected_u64))
}

/// Validate input/output storage buffer byte sizes and compute workgroup count against
/// Vulkan device limits before allocating buffers or dispatching.
///
/// Checks:
/// - `batch_size * dim * elem_bytes` against `limits.max_buffer_size` and
///   `limits.max_storage_buffer_binding_size`
/// - `batch_size * elem_bytes` against `limits.max_buffer_size` and
///   `limits.max_storage_buffer_binding_size`
/// - `batch_size.div_ceil(VULKAN_WORKGROUP_SIZE)` against
///   `limits.max_compute_workgroups_per_dimension`
///
/// Returns `(input_bytes, output_bytes, workgroup_count)`.
///
/// # Errors
/// Returns [`GpuError::InvalidLaunchShape`] if any byte size overflows `u64` or exceeds
/// device buffer, binding, or workgroup limits.
pub fn validate_vulkan_buffer_limits(
    batch_size: u32,
    dim: u32,
    elem_bytes: u64,
    limits: VulkanDeviceLimits,
) -> Result<(u64, u64, u32), GpuError> {
    let total_elems = u64::from(batch_size) * u64::from(dim);
    let input_bytes = total_elems.checked_mul(elem_bytes).ok_or_else(|| {
        GpuError::InvalidLaunchShape(format!(
            "input buffer byte size overflows u64 ({batch_size} * {dim} * {elem_bytes})"
        ))
    })?;
    let output_bytes = u64::from(batch_size)
        .checked_mul(elem_bytes)
        .ok_or_else(|| {
            GpuError::InvalidLaunchShape(format!(
                "output buffer byte size overflows u64 ({batch_size} * {elem_bytes})"
            ))
        })?;

    let max_binding = limits.max_storage_buffer_binding_size;
    if input_bytes > limits.max_buffer_size {
        return Err(GpuError::InvalidLaunchShape(format!(
            "input buffer size {input_bytes} bytes ({batch_size} x {dim} x {elem_bytes}B) exceeds max_buffer_size ({} bytes)",
            limits.max_buffer_size
        )));
    }
    if input_bytes > max_binding {
        return Err(GpuError::InvalidLaunchShape(format!(
            "input buffer size {input_bytes} bytes ({batch_size} x {dim} x {elem_bytes}B) exceeds max_storage_buffer_binding_size ({max_binding} bytes)"
        )));
    }
    if output_bytes > limits.max_buffer_size {
        return Err(GpuError::InvalidLaunchShape(format!(
            "output buffer size {output_bytes} bytes ({batch_size} x {elem_bytes}B) exceeds max_buffer_size ({} bytes)",
            limits.max_buffer_size
        )));
    }
    if output_bytes > max_binding {
        return Err(GpuError::InvalidLaunchShape(format!(
            "output buffer size {output_bytes} bytes ({batch_size} x {elem_bytes}B) exceeds max_storage_buffer_binding_size ({max_binding} bytes)"
        )));
    }

    let workgroups = batch_size.div_ceil(VULKAN_WORKGROUP_SIZE);
    if workgroups > limits.max_compute_workgroups_per_dimension {
        return Err(GpuError::InvalidLaunchShape(format!(
            "workgroup count {workgroups} (batch_size={batch_size}, workgroup_size={VULKAN_WORKGROUP_SIZE}) exceeds max_compute_workgroups_per_dimension ({})",
            limits.max_compute_workgroups_per_dimension
        )));
    }

    Ok((input_bytes, output_bytes, workgroups))
}

/// Validate a coalesced workgroup-per-row reduction launch (`1 workgroup per batch row`)
/// against Vulkan device buffer, binding, and per-axis workgroup limits (`<= 65535`).
///
/// Returns `(input_bytes, output_bytes, workgroups_x)` where `workgroups_x == batch_size`.
///
/// # Errors
/// Returns [`GpuError::ZeroSizedBuffer`], [`GpuError::LaunchDimensionOverflow`], or
/// [`GpuError::InvalidLaunchShape`].
pub fn validate_coalesced_reduction_launch(
    batch_size: usize,
    dim: usize,
    elem_bytes: u64,
    limits: VulkanDeviceLimits,
) -> Result<(u64, u64, u32), GpuError> {
    if batch_size == 0 || dim == 0 {
        return Err(GpuError::ZeroSizedBuffer { batch_size, dim });
    }
    let batch_u32 = u32::try_from(batch_size).map_err(|_| GpuError::LaunchDimensionOverflow {
        detail: format!("batch_size={batch_size} exceeds u32::MAX ({})", u32::MAX),
    })?;
    let dim_u32 = u32::try_from(dim).map_err(|_| GpuError::LaunchDimensionOverflow {
        detail: format!("dim={dim} exceeds u32::MAX ({})", u32::MAX),
    })?;
    let (input_bytes, output_bytes, _) =
        validate_vulkan_buffer_limits(batch_u32, dim_u32, elem_bytes, limits)?;
    if batch_u32 > limits.max_compute_workgroups_per_dimension {
        return Err(GpuError::InvalidLaunchShape(format!(
            "coalesced workgroup count {batch_u32} exceeds max_compute_workgroups_per_dimension ({})",
            limits.max_compute_workgroups_per_dimension
        )));
    }
    Ok((input_bytes, output_bytes, batch_u32))
}

#[cfg(feature = "vulkan")]
pub mod vulkan {
    //! Optional vendor-neutral Vulkan adapter probing and compute pipeline launcher via `wgpu`.
    //!
    //! Targets `wgpu::Backends::VULKAN` across AMD, Intel, NVIDIA, Lavapipe, and `MoltenVK`
    //! without any vendor-specific SDK or async runtime dependency.

    use std::collections::HashMap;
    use std::fmt;
    use std::future::Future;
    use std::ops::{Deref, DerefMut};
    use std::pin::pin;
    use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};
    use std::task::{Context, Poll, Wake, Waker};
    use std::time::{Duration, Instant};

    use numenomics_core::plan::ExecutionDevice;
    use serde::{Deserialize, Serialize};

    use super::{
        DeviceKernelTarget, GpuError, PrecisionPolicy, VULKAN_COALESCED_DIM_THRESHOLD,
        VULKAN_REDUCTION_WORKGROUP_SIZE_256, VulkanDeviceLimits, VulkanProbeReport,
        validate_precision_contract, validate_vulkan_buffer_limits, validate_vulkan_launch_shape,
    };

    impl From<&wgpu::Limits> for VulkanDeviceLimits {
        fn from(limits: &wgpu::Limits) -> Self {
            Self {
                max_buffer_size: limits.max_buffer_size,
                max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
                max_compute_workgroups_per_dimension: limits.max_compute_workgroups_per_dimension,
            }
        }
    }

    /// Zero-copy view of a native-endian `&[f64]` slice as `&[u8]` for `wgpu::Queue::write_buffer`.
    #[inline]
    pub(crate) fn f64_slice_as_ne_bytes(slice: &[f64]) -> &[u8] {
        // SAFETY: `f64` has no padding bytes and every byte pattern is valid for `u8`.
        // Alignment of `u8` (1) <= alignment of `f64` (8), and `slice.len() * 8` cannot
        // overflow `isize::MAX` because `slice` is already a valid Rust slice.
        unsafe {
            std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice))
        }
    }

    /// Zero-copy view of a native-endian `&[f32]` slice as `&[u8]` for `wgpu::Queue::write_buffer`.
    #[inline]
    pub(crate) fn f32_slice_as_ne_bytes(slice: &[f32]) -> &[u8] {
        // SAFETY: `f32` has no padding bytes and every byte pattern is valid for `u8`.
        // Alignment of `u8` (1) <= alignment of `f32` (4), and `slice.len() * 4` cannot
        // overflow `isize::MAX` because `slice` is already a valid Rust slice.
        unsafe {
            std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice))
        }
    }

    /// Zero-copy view of a native-endian `&[u32]` slice as `&[u8]` for `wgpu::Queue::write_buffer`.
    #[inline]
    pub(crate) fn u32_slice_as_ne_bytes(slice: &[u32]) -> &[u8] {
        // SAFETY: `u32` has no padding bytes and every byte pattern is valid for `u8`.
        // Alignment of `u8` (1) <= alignment of `u32` (4), and `slice.len() * 4` cannot
        // overflow `isize::MAX` because `slice` is already a valid Rust slice.
        unsafe {
            std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice))
        }
    }

    /// WGSL `f32` batched isotropic standard Gaussian log-density draft compute shader.
    pub(super) const BATCHED_GAUSSIAN_LOGP_F32_WGSL: &str = r"
struct Params {
    n_states: u32,
    dim: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> states: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_lp: array<f32>;

@compute @workgroup_size(64)
fn gaussian_logp_batch_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.n_states) {
        return;
    }
    let half_ln_2pi: f32 = 0.9189385332f;
    var sq: f32 = 0.0f;
    let base = idx * params.dim;
    for (var d: u32 = 0u; d < params.dim; d = d + 1u) {
        let x = states[base + d];
        sq = sq + x * x;
    }
    out_lp[idx] = -f32(params.dim) * half_ln_2pi - 0.5f * sq;
}
";

    /// WGSL `f64` batched isotropic standard Gaussian log-density compute shader
    /// (1 thread per row, optimal for small `dim < 32` or `n_states > 65535`).
    pub(super) const BATCHED_GAUSSIAN_LOGP_F64_WGSL: &str = r"
enable wgpu_f64;

struct Params {
    n_states: u32,
    dim: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> states: array<f64>;
@group(0) @binding(2) var<storage, read_write> out_lp: array<f64>;

@compute @workgroup_size(64)
fn gaussian_logp_batch_f64(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.n_states) {
        return;
    }
    let half_ln_2pi: f64 = 0.91893853320467274178lf;
    var sq: f64 = 0.0lf;
    let base = idx * params.dim;
    for (var d: u32 = 0u; d < params.dim; d = d + 1u) {
        let x = states[base + d];
        sq = sq + x * x;
    }
    out_lp[idx] = -f64(params.dim) * half_ln_2pi - 0.5lf * sq;
}
";

    /// Vectorized 4-way unrolled WGSL `f64` batched Gaussian log-density compute shader
    /// (`@workgroup_size(64)`, zero `var<workgroup>` arrays for Vulkan 1.3 `spirv-val`
    /// compatibility under Naga `gfx-rs/wgpu#7696`).
    pub(super) const BATCHED_GAUSSIAN_LOGP_F64_COALESCED_WGSL: &str = r"
enable wgpu_f64;

struct Params {
    n_states: u32,
    dim: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> states: array<f64>;
@group(0) @binding(2) var<storage, read_write> out_lp: array<f64>;

@compute @workgroup_size(64)
fn gaussian_logp_batch_f64_coalesced(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if (row >= params.n_states) {
        return;
    }
    let base = row * params.dim;
    var acc0: f64 = 0.0lf;
    var acc1: f64 = 0.0lf;
    var acc2: f64 = 0.0lf;
    var acc3: f64 = 0.0lf;
    var d: u32 = 0u;
    while (d + 4u <= params.dim) {
        let x0 = states[base + d];
        let x1 = states[base + d + 1u];
        let x2 = states[base + d + 2u];
        let x3 = states[base + d + 3u];
        acc0 = acc0 + x0 * x0;
        acc1 = acc1 + x1 * x1;
        acc2 = acc2 + x2 * x2;
        acc3 = acc3 + x3 * x3;
        d = d + 4u;
    }
    var sq: f64 = (acc0 + acc1) + (acc2 + acc3);
    while (d < params.dim) {
        let x = states[base + d];
        sq = sq + x * x;
        d = d + 1u;
    }
    let half_ln_2pi: f64 = 0.91893853320467274178lf;
    out_lp[row] = -f64(params.dim) * half_ln_2pi - 0.5lf * sq;
}
";

    /// Batched row-reduction WGSL `f64` helper (`@workgroup_size(64)`, zero `var<workgroup>`
    /// arrays for Vulkan 1.3 `spirv-val` compatibility) supporting `mode == 0` (sum),
    /// `mode == 1` (squared norm), and `mode == 2` (dot product).
    pub const COALESCED_ROW_REDUCE_F64_WG64_WGSL: &str = r"
enable wgpu_f64;

struct ReduceParams {
    batch_size: u32,
    dim: u32,
    mode: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> params: ReduceParams;
@group(0) @binding(1) var<storage, read> lhs: array<f64>;
@group(0) @binding(2) var<storage, read> rhs: array<f64>;
@group(0) @binding(3) var<storage, read_write> out_vals: array<f64>;

@compute @workgroup_size(64)
fn coalesced_row_reduce_f64_wg64(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if (row >= params.batch_size) {
        return;
    }
    let base = row * params.dim;
    var acc: f64 = 0.0lf;
    for (var d: u32 = 0u; d < params.dim; d = d + 1u) {
        let a = lhs[base + d];
        if (params.mode == 0u) {
            acc = acc + a;
        } else if (params.mode == 1u) {
            acc = acc + a * a;
        } else {
            acc = acc + a * rhs[base + d];
        }
    }
    out_vals[row] = acc;
}
";

    /// High-occupancy batched row-reduction WGSL `f64` helper (`@workgroup_size(256)`, zero
    /// `var<workgroup>` arrays for Vulkan 1.3 `spirv-val` compatibility) for wide `[batch, dim]`
    /// reductions and dot products (`dim >= 256`).
    pub const COALESCED_ROW_REDUCE_F64_WG256_WGSL: &str = r"
enable wgpu_f64;

struct ReduceParams {
    batch_size: u32,
    dim: u32,
    mode: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> params: ReduceParams;
@group(0) @binding(1) var<storage, read> lhs: array<f64>;
@group(0) @binding(2) var<storage, read> rhs: array<f64>;
@group(0) @binding(3) var<storage, read_write> out_vals: array<f64>;

@compute @workgroup_size(256)
fn coalesced_row_reduce_f64_wg256(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if (row >= params.batch_size) {
        return;
    }
    let base = row * params.dim;
    var acc: f64 = 0.0lf;
    for (var d: u32 = 0u; d < params.dim; d = d + 1u) {
        let a = lhs[base + d];
        if (params.mode == 0u) {
            acc = acc + a;
        } else if (params.mode == 1u) {
            acc = acc + a * a;
        } else {
            acc = acc + a * rhs[base + d];
        }
    }
    out_vals[row] = acc;
}
";

    /// Metadata and probed capabilities for a vendor-neutral Vulkan adapter.
    #[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
    pub struct VulkanAdapterInfo {
        /// Zero-based index among enumerated Vulkan adapters.
        pub adapter_index: usize,
        /// Human-readable adapter name reported by the Vulkan ICD.
        pub name: String,
        /// PCI vendor ID (e.g. AMD `0x1002`, Intel `0x8086`, NVIDIA `0x10DE`, Lavapipe `0x10005`).
        pub vendor: u32,
        /// PCI device ID.
        pub device_id: u32,
        /// Adapter device class (`DiscreteGpu`, `IntegratedGpu`, `Cpu`, `VirtualGpu`, `Other`).
        pub device_type: String,
        /// Vulkan driver name.
        pub driver: String,
        /// Vulkan driver version/info string.
        pub driver_info: String,
        /// Whether `wgpu::Features::SHADER_F64` is advertised by the adapter.
        pub supports_shader_f64: bool,
        /// Whether native hardware BF16 compute is advertised by the adapter.
        pub supports_bf16: bool,
    }

    impl VulkanAdapterInfo {
        /// Convert this adapter metadata into its corresponding [`ExecutionDevice`].
        #[must_use]
        pub const fn execution_device(&self) -> ExecutionDevice {
            ExecutionDevice::gpu_vulkan(self.supports_shader_f64, self.supports_bf16)
        }
    }

    /// Minimal `std`-only future blocker (zero tokio / pollster bloat).
    struct CondvarWaker {
        ready: Mutex<bool>,
        condvar: Condvar,
    }

    impl Wake for CondvarWaker {
        fn wake(self: Arc<Self>) {
            self.wake_by_ref();
        }

        fn wake_by_ref(self: &Arc<Self>) {
            if let Ok(mut guard) = self.ready.lock() {
                *guard = true;
                self.condvar.notify_one();
            }
        }
    }

    pub(crate) fn block_on_std<F: Future>(fut: F) -> F::Output {
        let signal = Arc::new(CondvarWaker {
            ready: Mutex::new(false),
            condvar: Condvar::new(),
        });
        let waker = Waker::from(Arc::clone(&signal));
        let mut cx = Context::from_waker(&waker);
        let mut pinned = pin!(fut);
        loop {
            match pinned.as_mut().poll(&mut cx) {
                Poll::Ready(out) => return out,
                Poll::Pending => {
                    if let Ok(mut guard) = signal.ready.lock() {
                        while !*guard {
                            match signal.condvar.wait(guard) {
                                Ok(g) => guard = g,
                                Err(poisoned) => guard = poisoned.into_inner(),
                            }
                        }
                        *guard = false;
                    }
                }
            }
        }
    }

    /// Panic-safe wrapper around `wgpu::Instance::new` targeting `Backends::VULKAN`.
    fn create_vulkan_instance_safe() -> Result<wgpu::Instance, GpuError> {
        let res = std::panic::catch_unwind(|| {
            wgpu::Instance::new(wgpu::InstanceDescriptor {
                backends: wgpu::Backends::VULKAN,
                ..wgpu::InstanceDescriptor::new_without_display_handle()
            })
        });
        match res {
            Ok(instance) => Ok(instance),
            Err(payload) => {
                let message = payload
                    .downcast_ref::<&str>()
                    .map(|s| (*s).to_owned())
                    .or_else(|| payload.downcast_ref::<String>().cloned())
                    .unwrap_or_else(|| {
                        "Vulkan instance initialization panicked (ICD unavailable)".to_owned()
                    });
                Err(GpuError::VulkanUnavailable { message })
            }
        }
    }

    fn enumerate_raw_vulkan_adapters() -> Result<Vec<wgpu::Adapter>, GpuError> {
        let instance = create_vulkan_instance_safe()?;
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            block_on_std(instance.enumerate_adapters(wgpu::Backends::VULKAN))
        }));
        match res {
            Ok(adapters) => Ok(adapters
                .into_iter()
                .filter(|a| a.get_info().backend == wgpu::Backend::Vulkan)
                .collect()),
            Err(payload) => {
                let message = payload
                    .downcast_ref::<&str>()
                    .map(|s| (*s).to_owned())
                    .or_else(|| payload.downcast_ref::<String>().cloned())
                    .unwrap_or_else(|| {
                        "Vulkan adapter enumeration panicked (ICD unavailable)".to_owned()
                    });
                Err(GpuError::VulkanUnavailable { message })
            }
        }
    }

    fn adapter_to_info(adapter_index: usize, adapter: &wgpu::Adapter) -> VulkanAdapterInfo {
        let info = adapter.get_info();
        let features = adapter.features();
        let supports_shader_f64 = features.contains(wgpu::Features::SHADER_F64);
        // `wgpu` 31 does not yet expose a portable hardware BF16 compute feature flag;
        // report `false` honestly so callers use `Bf16Mode::SoftwareEmulation` or `Fp32`.
        let supports_bf16 = false;
        VulkanAdapterInfo {
            adapter_index,
            name: info.name,
            vendor: info.vendor,
            device_id: info.device,
            device_type: format!("{:?}", info.device_type),
            driver: info.driver,
            driver_info: info.driver_info,
            supports_shader_f64,
            supports_bf16,
        }
    }

    /// Build a [`VulkanProbeReport`] safely without panicking even if no Vulkan ICD is installed.
    #[must_use]
    pub(crate) fn probe_vulkan_adapter_report() -> VulkanProbeReport {
        let Ok(raw_adapters) = enumerate_raw_vulkan_adapters() else {
            return VulkanProbeReport::unavailable();
        };
        if raw_adapters.is_empty() {
            return VulkanProbeReport::unavailable();
        }
        let infos: Vec<VulkanAdapterInfo> = raw_adapters
            .iter()
            .enumerate()
            .map(|(idx, a)| adapter_to_info(idx, a))
            .collect();
        let chosen_idx = select_default_vulkan_adapter(&infos).map_or(0, |best| best.adapter_index);
        let chosen_info = &infos[chosen_idx];
        let max_buffer_size = raw_adapters[chosen_idx].limits().max_buffer_size;
        VulkanProbeReport {
            vulkan_available: true,
            adapter_name: chosen_info.name.clone(),
            device_type: chosen_info.device_type.clone(),
            driver: chosen_info.driver.clone(),
            shader_f64: chosen_info.supports_shader_f64,
            max_buffer_size,
            backend: "Vulkan".to_owned(),
        }
    }

    fn acquire_vulkan_adapter(adapter_index: usize) -> Result<wgpu::Adapter, GpuError> {
        let mut adapters = enumerate_raw_vulkan_adapters()?;
        if adapter_index >= adapters.len() {
            return Err(GpuError::VulkanUnavailable {
                message: format!(
                    "no Vulkan adapter at index {adapter_index} (found {} Vulkan adapters)",
                    adapters.len()
                ),
            });
        }
        Ok(adapters.swap_remove(adapter_index))
    }

    fn adapter_device_type_rank(device_type: &str) -> u8 {
        match device_type {
            "DiscreteGpu" => 0,
            "IntegratedGpu" => 1,
            "VirtualGpu" | "Other" => 2,
            "Cpu" => 3,
            _ => 4,
        }
    }

    /// Select the preferred default Vulkan adapter from `adapters`.
    ///
    /// Prefers the first adapter supporting `SHADER_F64`, ranking discrete GPUs before
    /// integrated GPUs and hardware devices before software (`Cpu`) adapters. Returns `None`
    /// if no adapter advertises `SHADER_F64`.
    #[must_use]
    pub fn select_default_vulkan_adapter(
        adapters: &[VulkanAdapterInfo],
    ) -> Option<&VulkanAdapterInfo> {
        adapters
            .iter()
            .filter(|a| a.supports_shader_f64)
            .min_by_key(|a| (adapter_device_type_rank(&a.device_type), a.adapter_index))
    }

    /// Select the preferred Vulkan adapter for `f32`-capable compute workloads (such as `SoA`
    /// mega-kernels), preferring the default `SHADER_F64` discrete-GPU-ranked adapter first
    /// so all modules share one `VulkanComputeContext`, and falling back to discrete-GPU-ranked
    /// `f32`-only adapters when no adapter advertises `SHADER_F64`.
    #[must_use]
    pub(crate) fn select_preferred_vulkan_adapter_any_precision(
        adapters: &[VulkanAdapterInfo],
    ) -> Option<&VulkanAdapterInfo> {
        select_default_vulkan_adapter(adapters).or_else(|| {
            adapters
                .iter()
                .min_by_key(|a| (adapter_device_type_rank(&a.device_type), a.adapter_index))
        })
    }

    /// Enumerate all available vendor-neutral Vulkan adapters on the host.
    ///
    /// Returns an empty `Vec` if no Vulkan ICD is installed (or [`GpuError::VulkanUnavailable`]
    /// if the Vulkan loader panics).
    ///
    /// # Errors
    /// Returns [`GpuError::VulkanUnavailable`] if Vulkan loader initialization panics.
    pub fn enumerate_vulkan_adapters() -> Result<Vec<VulkanAdapterInfo>, GpuError> {
        let adapters = enumerate_raw_vulkan_adapters()?;
        Ok(adapters
            .iter()
            .enumerate()
            .map(|(idx, adapter)| adapter_to_info(idx, adapter))
            .collect())
    }

    /// Probe the default Vulkan adapter, preferring discrete/integrated GPUs over software
    /// among adapters that advertise `wgpu::Features::SHADER_F64`.
    ///
    /// For explicit FP32-only adapter selection by index, use
    /// [`enumerate_vulkan_adapters`] and [`probe_vulkan_adapter_by_index`].
    ///
    /// # Errors
    /// Returns [`GpuError::VulkanUnavailable`] if no Vulkan adapters are available,
    /// or [`GpuError::Fp64UnsupportedOnVulkan`] if Vulkan adapters exist but none
    /// advertise `wgpu::Features::SHADER_F64`.
    pub fn probe_vulkan_adapter() -> Result<VulkanAdapterInfo, GpuError> {
        let adapters = enumerate_vulkan_adapters()?;
        if adapters.is_empty() {
            return Err(GpuError::VulkanUnavailable {
                message: "no Vulkan adapters available on host".to_owned(),
            });
        }
        select_default_vulkan_adapter(&adapters)
            .cloned()
            .ok_or(GpuError::Fp64UnsupportedOnVulkan)
    }

    /// Probe Vulkan adapter `adapter_index` explicitly (including FP32-only adapters) and
    /// return its [`VulkanAdapterInfo`].
    ///
    /// # Errors
    /// Returns [`GpuError::VulkanUnavailable`] if no Vulkan adapter exists at `adapter_index`.
    pub fn probe_vulkan_adapter_by_index(
        adapter_index: usize,
    ) -> Result<VulkanAdapterInfo, GpuError> {
        let adapter = acquire_vulkan_adapter(adapter_index)?;
        Ok(adapter_to_info(adapter_index, &adapter))
    }

    /// Probe the default `SHADER_F64`-capable Vulkan [`ExecutionDevice`], falling back
    /// cleanly to [`ExecutionDevice::cpu()`] if no Vulkan ICD is present or no Vulkan
    /// adapter supports `wgpu::Features::SHADER_F64`.
    #[must_use]
    pub fn probe_vulkan_device() -> ExecutionDevice {
        probe_vulkan_adapter()
            .map_or_else(|_| ExecutionDevice::cpu(), |info| info.execution_device())
    }

    /// Probe Vulkan adapter `adapter_index` as a Path A [`DeviceKernelTarget::VulkanCompute`].
    ///
    /// # Errors
    /// Returns [`GpuError::VulkanUnavailable`] if no Vulkan adapter exists at `adapter_index`.
    pub fn probe_vulkan_kernel_target(
        adapter_index: usize,
    ) -> Result<DeviceKernelTarget, GpuError> {
        let info = probe_vulkan_adapter_by_index(adapter_index)?;
        Ok(DeviceKernelTarget::VulkanCompute {
            adapter_index,
            supports_shader_f64: info.supports_shader_f64,
            supports_bf16: info.supports_bf16,
        })
    }

    /// Default wall-clock cap for staging buffer GPU readback polling.
    const STAGING_READBACK_TIMEOUT: Duration = Duration::from_secs(30);

    /// RAII guard guaranteeing `buf.unmap()` runs on every exit path (normal return, poll/map
    /// error, timeout, `get_mapped_range` error, or decoder unwind) once any `BufferView` has
    /// been dropped, so pooled staging buffers are never left mapped on error.
    struct StagingUnmapGuard<'a> {
        buf: &'a wgpu::Buffer,
    }

    impl Drop for StagingUnmapGuard<'_> {
        fn drop(&mut self) {
            self.buf.unmap();
        }
    }

    /// Execute `f` inside nested `Internal`, `OutOfMemory`, and `Validation` `wgpu` error scopes,
    /// popping all three in LIFO order via [`block_on_std`] and converting any captured device
    /// error into [`GpuError::VulkanComputeError`] rather than panicking via `wgpu`'s default
    /// uncaptured error handler.
    pub(crate) fn with_wgpu_error_scopes<T>(
        device: &wgpu::Device,
        stage: &str,
        f: impl FnOnce() -> T,
    ) -> Result<T, GpuError> {
        let internal_scope = device.push_error_scope(wgpu::ErrorFilter::Internal);
        let oom_scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let validation_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let value = f();
        let val_err = block_on_std(validation_scope.pop());
        let oom_err = block_on_std(oom_scope.pop());
        let int_err = block_on_std(internal_scope.pop());
        if let Some(err) = val_err.or(oom_err).or(int_err) {
            return Err(GpuError::VulkanComputeError {
                message: format!("{stage}: {err}"),
            });
        }
        Ok(value)
    }

    pub(crate) fn readback_staging_buffer<T>(
        device: &wgpu::Device,
        staging_buf: &wgpu::Buffer,
        byte_len: u64,
        decode: impl FnOnce(&[u8]) -> T,
    ) -> Result<T, GpuError> {
        readback_staging_buffer_with_timeout(
            device,
            staging_buf,
            byte_len,
            STAGING_READBACK_TIMEOUT,
            decode,
        )
    }

    pub(crate) fn readback_staging_buffer_with_timeout<T>(
        device: &wgpu::Device,
        staging_buf: &wgpu::Buffer,
        byte_len: u64,
        timeout: Duration,
        decode: impl FnOnce(&[u8]) -> T,
    ) -> Result<T, GpuError> {
        let slice = staging_buf.slice(..byte_len);
        let state = Arc::new((
            Mutex::new(None::<Result<(), wgpu::BufferAsyncError>>),
            Condvar::new(),
        ));
        let state_cb = Arc::clone(&state);
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let (lock, cvar) = &*state_cb;
            if let Ok(mut slot) = lock.lock() {
                *slot = Some(res);
                cvar.notify_one();
            }
        });
        // Constructed immediately after `map_async` and strictly before any `BufferView`,
        // so Rust's LIFO drop order always drops `view` before calling `staging_buf.unmap()`.
        let unmap_guard = StagingUnmapGuard { buf: staging_buf };

        let (lock, cvar) = &*state;
        let deadline = Instant::now() + timeout;
        let status = {
            let completed = loop {
                {
                    let mut guard = lock.lock().map_err(|_| GpuError::VulkanComputeError {
                        message: "staging buffer callback lock poisoned".to_owned(),
                    })?;
                    if let Some(res) = guard.take() {
                        break Some(res);
                    }
                }
                let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                    let _ = device.poll(wgpu::PollType::Poll);
                    let mut guard = lock.lock().map_err(|_| GpuError::VulkanComputeError {
                        message: "staging buffer callback lock poisoned".to_owned(),
                    })?;
                    break guard.take();
                };
                let poll_slice = remaining.min(Duration::from_millis(50));
                match device.poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: Some(poll_slice),
                }) {
                    Ok(_) | Err(wgpu::PollError::Timeout) => {}
                    Err(e) => {
                        return Err(GpuError::VulkanComputeError {
                            message: format!("device poll failed: {e}"),
                        });
                    }
                }
                let mut guard = lock.lock().map_err(|_| GpuError::VulkanComputeError {
                    message: "staging buffer callback lock poisoned".to_owned(),
                })?;
                if let Some(res) = guard.take() {
                    break Some(res);
                }
                // Under concurrent submissions on a shared `wgpu::Device`, another thread's
                // `device.poll` may have dequeued our callback and still be invoking it; wait
                // briefly on the condvar within the remaining wall-clock budget.
                let wait_slice = deadline
                    .saturating_duration_since(Instant::now())
                    .min(Duration::from_millis(5));
                if !wait_slice.is_zero() {
                    let (mut waited, _) = cvar.wait_timeout(guard, wait_slice).map_err(|_| {
                        GpuError::VulkanComputeError {
                            message: "staging buffer callback lock poisoned".to_owned(),
                        }
                    })?;
                    if let Some(res) = waited.take() {
                        break Some(res);
                    }
                }
            };
            completed.ok_or_else(|| GpuError::VulkanComputeError {
                message: format!(
                    "staging buffer map callback did not complete within {} ms",
                    timeout.as_millis()
                ),
            })?
        };
        status.map_err(|e| GpuError::VulkanComputeError {
            message: format!("staging buffer map failed: {e}"),
        })?;

        let decoded = {
            let view = slice
                .get_mapped_range()
                .map_err(|e| GpuError::VulkanComputeError {
                    message: format!("staging buffer get_mapped_range failed: {e}"),
                })?;
            decode(&view)
        };
        drop(unmap_guard);
        Ok(decoded)
    }

    pub(crate) fn try_compile_pipeline(
        device: &wgpu::Device,
        shader_label: &str,
        pipeline_label: &str,
        shader_src: &str,
        entry_point: &str,
    ) -> Result<(wgpu::ComputePipeline, wgpu::BindGroupLayout), GpuError> {
        let shader = with_wgpu_error_scopes(device, shader_label, || {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(shader_label),
                source: wgpu::ShaderSource::Wgsl(shader_src.into()),
            })
        })?;
        let pipeline = with_wgpu_error_scopes(device, pipeline_label, || {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(pipeline_label),
                layout: None,
                module: &shader,
                entry_point: Some(entry_point),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        })?;
        let layout =
            with_wgpu_error_scopes(device, pipeline_label, || pipeline.get_bind_group_layout(0))?;
        Ok((pipeline, layout))
    }

    pub(crate) fn compile_pipeline(
        device: &wgpu::Device,
        shader_label: &str,
        pipeline_label: &str,
        shader_src: &str,
        entry_point: &str,
    ) -> (wgpu::ComputePipeline, wgpu::BindGroupLayout) {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(shader_label),
            source: wgpu::ShaderSource::Wgsl(shader_src.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(pipeline_label),
            layout: None,
            module: &shader,
            entry_point: Some(entry_point),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let layout = pipeline.get_bind_group_layout(0);
        (pipeline, layout)
    }

    /// Per-dispatch reusable GPU buffer slot managed by [`VulkanScratchPool`].
    ///
    /// Buffers grow geometrically on demand and stay resident on the Vulkan device across
    /// repeated batched dispatches, avoiding per-call allocation and deallocation overhead.
    pub struct VulkanScratchSlot {
        params_buf: wgpu::Buffer,
        states_buf: Option<wgpu::Buffer>,
        states_capacity: u64,
        aux_buf: Option<wgpu::Buffer>,
        aux_capacity: u64,
        out_buf: Option<wgpu::Buffer>,
        out_capacity: u64,
        staging_buf: Option<wgpu::Buffer>,
        staging_capacity: u64,
        bind_group_f32: Option<wgpu::BindGroup>,
        bind_group_f64: Option<wgpu::BindGroup>,
        bind_group_f64_coalesced: Option<wgpu::BindGroup>,
        bind_group_reduce64: Option<wgpu::BindGroup>,
        bind_group_reduce256: Option<wgpu::BindGroup>,
    }

    impl fmt::Debug for VulkanScratchSlot {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("VulkanScratchSlot")
                .field("states_capacity", &self.states_capacity)
                .field("aux_capacity", &self.aux_capacity)
                .field("out_capacity", &self.out_capacity)
                .field("staging_capacity", &self.staging_capacity)
                .finish_non_exhaustive()
        }
    }

    impl VulkanScratchSlot {
        fn new(device: &wgpu::Device) -> Self {
            let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("numenomics-scratch-params-uniform"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            Self {
                params_buf,
                states_buf: None,
                states_capacity: 0,
                aux_buf: None,
                aux_capacity: 0,
                out_buf: None,
                out_capacity: 0,
                staging_buf: None,
                staging_capacity: 0,
                bind_group_f32: None,
                bind_group_f64: None,
                bind_group_f64_coalesced: None,
                bind_group_reduce64: None,
                bind_group_reduce256: None,
            }
        }

        fn ensure_buffers(
            &mut self,
            device: &wgpu::Device,
            limits: VulkanDeviceLimits,
            input_byte_len: u64,
            aux_byte_len: u64,
            out_byte_len: u64,
        ) {
            let max_storage = limits
                .max_buffer_size
                .min(limits.max_storage_buffer_binding_size);
            let mut storage_reallocated = false;

            if self.states_buf.is_none() || self.states_capacity < input_byte_len {
                let new_cap = input_byte_len
                    .max(self.states_capacity.saturating_mul(2))
                    .min(max_storage)
                    .max(16);
                self.states_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("numenomics-scratch-states-storage"),
                    size: new_cap,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
                self.states_capacity = new_cap;
                storage_reallocated = true;
            }

            if aux_byte_len > 0 && (self.aux_buf.is_none() || self.aux_capacity < aux_byte_len) {
                let new_cap = aux_byte_len
                    .max(self.aux_capacity.saturating_mul(2))
                    .min(max_storage)
                    .max(16);
                self.aux_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("numenomics-scratch-aux-storage"),
                    size: new_cap,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
                self.aux_capacity = new_cap;
                storage_reallocated = true;
            }

            if self.out_buf.is_none() || self.out_capacity < out_byte_len {
                let new_cap = out_byte_len
                    .max(self.out_capacity.saturating_mul(2))
                    .min(max_storage)
                    .max(16);
                self.out_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("numenomics-scratch-out-storage"),
                    size: new_cap,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }));
                self.out_capacity = new_cap;
                storage_reallocated = true;
            }

            if self.staging_buf.is_none() || self.staging_capacity < out_byte_len {
                let new_cap = out_byte_len
                    .max(self.staging_capacity.saturating_mul(2))
                    .min(limits.max_buffer_size)
                    .max(16);
                self.staging_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("numenomics-scratch-out-staging"),
                    size: new_cap,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
                self.staging_capacity = new_cap;
            }

            if storage_reallocated {
                self.bind_group_f32 = None;
                self.bind_group_f64 = None;
                self.bind_group_f64_coalesced = None;
                self.bind_group_reduce64 = None;
                self.bind_group_reduce256 = None;
            }
        }
    }

    /// Reusable pool of [`VulkanScratchSlot`] storage & staging buffers.
    ///
    /// Acquires and returns buffer slots under a brief lock (never held across GPU command
    /// submission or `device.poll`), enabling concurrent host threads to overlap staging,
    /// queue submission, and readback over shared `Arc<wgpu::Device>` / `Arc<wgpu::Queue>`.
    pub struct VulkanScratchPool {
        device: Arc<wgpu::Device>,
        slots: Mutex<Vec<VulkanScratchSlot>>,
        max_cached_slots: usize,
    }

    impl fmt::Debug for VulkanScratchPool {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            let idle = self.slots.lock().map_or_default(|g| g.len());
            f.debug_struct("VulkanScratchPool")
                .field("idle_slots", &idle)
                .field("max_cached_slots", &self.max_cached_slots)
                .finish_non_exhaustive()
        }
    }

    impl VulkanScratchPool {
        /// Create a reusable scratch buffer pool backed by `device`.
        #[must_use]
        pub fn new(device: Arc<wgpu::Device>, max_cached_slots: usize) -> Self {
            Self {
                device,
                slots: Mutex::new(Vec::new()),
                max_cached_slots: max_cached_slots.max(1),
            }
        }

        /// Acquire a reusable [`VulkanScratchSlot`] (allocating a new one only if all pooled
        /// slots are currently checked out by concurrent dispatches).
        #[must_use]
        pub fn acquire(&self) -> VulkanScratchGuard<'_> {
            let slot = self
                .slots
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .pop()
                .unwrap_or_else(|| VulkanScratchSlot::new(&self.device));
            VulkanScratchGuard {
                pool: self,
                slot: Some(slot),
            }
        }

        /// Number of currently idle pooled slots ready for immediate reuse.
        #[must_use]
        pub fn idle_slot_count(&self) -> usize {
            self.slots
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .len()
        }

        fn release(&self, slot: VulkanScratchSlot) {
            let mut guard = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
            if guard.len() < self.max_cached_slots {
                guard.push(slot);
            }
        }
    }

    /// RAII checkout guard returning a [`VulkanScratchSlot`] to its [`VulkanScratchPool`] on drop.
    pub struct VulkanScratchGuard<'a> {
        pool: &'a VulkanScratchPool,
        slot: Option<VulkanScratchSlot>,
    }

    impl fmt::Debug for VulkanScratchGuard<'_> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("VulkanScratchGuard")
                .field("slot", &self.slot)
                .finish()
        }
    }

    impl Deref for VulkanScratchGuard<'_> {
        type Target = VulkanScratchSlot;

        fn deref(&self) -> &Self::Target {
            self.slot.as_ref().expect("VulkanScratchGuard slot present")
        }
    }

    impl DerefMut for VulkanScratchGuard<'_> {
        fn deref_mut(&mut self) -> &mut Self::Target {
            self.slot.as_mut().expect("VulkanScratchGuard slot present")
        }
    }

    impl Drop for VulkanScratchGuard<'_> {
        fn drop(&mut self) {
            if let Some(slot) = self.slot.take() {
                self.pool.release(slot);
            }
        }
    }

    struct ShaderF64Pipelines {
        gaussian_flat: (wgpu::ComputePipeline, wgpu::BindGroupLayout),
        gaussian_coalesced: (wgpu::ComputePipeline, wgpu::BindGroupLayout),
        row_reduce_wg64: (wgpu::ComputePipeline, wgpu::BindGroupLayout),
        row_reduce_wg256: (wgpu::ComputePipeline, wgpu::BindGroupLayout),
    }

    /// Persistent, lock-free-submission Vulkan compute context sharing `Arc<wgpu::Device>` and
    /// `Arc<wgpu::Queue>` directly, compiled `f32`/`f64` compute pipelines (including coalesced
    /// workgroup reductions), and a reusable [`VulkanScratchPool`] of storage/staging buffers.
    pub struct VulkanComputeContext {
        adapter_info: VulkanAdapterInfo,
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        limits: VulkanDeviceLimits,
        pipeline_f32: wgpu::ComputePipeline,
        bind_group_layout_f32: wgpu::BindGroupLayout,
        pipelines_f64: Option<ShaderF64Pipelines>,
        scratch_pool: VulkanScratchPool,
    }

    impl fmt::Debug for VulkanComputeContext {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("VulkanComputeContext")
                .field("adapter_info", &self.adapter_info)
                .field("limits", &self.limits)
                .field("has_f64_pipelines", &self.pipelines_f64.is_some())
                .field("scratch_pool", &self.scratch_pool)
                .finish_non_exhaustive()
        }
    }

    impl VulkanComputeContext {
        /// Create a persistent Vulkan compute context for `adapter_index`, compiling the `f32`
        /// pipeline and (when `SHADER_F64` is supported) the `f64` flat + coalesced reduction
        /// pipelines once.
        ///
        /// # Errors
        /// Returns [`GpuError::VulkanUnavailable`] if no Vulkan adapter exists at `adapter_index`,
        /// or [`GpuError::VulkanComputeError`] if device initialization fails.
        pub fn new(adapter_index: usize) -> Result<Self, GpuError> {
            let adapter = acquire_vulkan_adapter(adapter_index)?;
            let adapter_info = adapter_to_info(adapter_index, &adapter);
            let required_features = if adapter_info.supports_shader_f64 {
                wgpu::Features::SHADER_F64
            } else {
                wgpu::Features::empty()
            };
            let adapter_limits = adapter.limits();

            let (device_raw, queue_raw) =
                block_on_std(adapter.request_device(&wgpu::DeviceDescriptor {
                    label: Some("numenomics-vulkan-device"),
                    required_features,
                    required_limits: adapter_limits,
                    experimental_features: wgpu::ExperimentalFeatures::disabled(),
                    memory_hints: wgpu::MemoryHints::Performance,
                    trace: wgpu::Trace::Off,
                    ..wgpu::DeviceDescriptor::default()
                }))
                .map_err(|e| GpuError::VulkanComputeError {
                    message: format!("request_device failed: {e}"),
                })?;

            let device = Arc::new(device_raw);
            let queue = Arc::new(queue_raw);
            let limits = VulkanDeviceLimits::from(&device.limits());
            let (pipeline_f32, bind_group_layout_f32) = compile_pipeline(
                &device,
                "numenomics-batched-logp-f32-shader",
                "numenomics-batched-logp-f32-pipeline",
                BATCHED_GAUSSIAN_LOGP_F32_WGSL,
                "gaussian_logp_batch_f32",
            );
            let pipelines_f64 = if adapter_info.supports_shader_f64 {
                Some(ShaderF64Pipelines {
                    gaussian_flat: compile_pipeline(
                        &device,
                        "numenomics-batched-logp-f64-shader",
                        "numenomics-batched-logp-f64-pipeline",
                        BATCHED_GAUSSIAN_LOGP_F64_WGSL,
                        "gaussian_logp_batch_f64",
                    ),
                    gaussian_coalesced: compile_pipeline(
                        &device,
                        "numenomics-batched-logp-f64-coalesced-shader",
                        "numenomics-batched-logp-f64-coalesced-pipeline",
                        BATCHED_GAUSSIAN_LOGP_F64_COALESCED_WGSL,
                        "gaussian_logp_batch_f64_coalesced",
                    ),
                    row_reduce_wg64: compile_pipeline(
                        &device,
                        "numenomics-row-reduce-f64-wg64-shader",
                        "numenomics-row-reduce-f64-wg64-pipeline",
                        COALESCED_ROW_REDUCE_F64_WG64_WGSL,
                        "coalesced_row_reduce_f64_wg64",
                    ),
                    row_reduce_wg256: compile_pipeline(
                        &device,
                        "numenomics-row-reduce-f64-wg256-shader",
                        "numenomics-row-reduce-f64-wg256-pipeline",
                        COALESCED_ROW_REDUCE_F64_WG256_WGSL,
                        "coalesced_row_reduce_f64_wg256",
                    ),
                })
            } else {
                None
            };

            let scratch_pool = VulkanScratchPool::new(Arc::clone(&device), 8);

            Ok(Self {
                adapter_info,
                device,
                queue,
                limits,
                pipeline_f32,
                bind_group_layout_f32,
                pipelines_f64,
                scratch_pool,
            })
        }

        /// Probed metadata for the Vulkan adapter backing this context.
        #[must_use]
        pub const fn adapter_info(&self) -> &VulkanAdapterInfo {
            &self.adapter_info
        }

        /// Shared `Arc<wgpu::Device>` (thread-safe, no outer `Mutex`).
        #[must_use]
        pub const fn device(&self) -> &Arc<wgpu::Device> {
            &self.device
        }

        /// Shared `Arc<wgpu::Queue>` (thread-safe, no outer `Mutex`).
        #[must_use]
        pub const fn queue(&self) -> &Arc<wgpu::Queue> {
            &self.queue
        }

        /// Reusable storage/staging buffer pool backing this context.
        #[must_use]
        pub const fn scratch_pool(&self) -> &VulkanScratchPool {
            &self.scratch_pool
        }

        /// Active Vulkan device buffer and dispatch limits.
        #[must_use]
        pub const fn limits(&self) -> VulkanDeviceLimits {
            self.limits
        }

        /// Whether `SHADER_F64` pipelines are compiled and active on this context.
        #[must_use]
        pub const fn supports_shader_f64(&self) -> bool {
            self.pipelines_f64.is_some()
        }

        #[allow(clippy::too_many_lines)]
        fn dispatch_gaussian<T>(
            &self,
            use_f64: bool,
            input_bytes: &[u8],
            n_states_u32: u32,
            dim_u32: u32,
            elem_bytes: u64,
            decode: impl FnOnce(&[u8]) -> T,
        ) -> Result<T, GpuError> {
            let (input_byte_len, out_byte_len, flat_workgroups) =
                validate_vulkan_buffer_limits(n_states_u32, dim_u32, elem_bytes, self.limits)?;
            debug_assert_eq!(u64::try_from(input_bytes.len()).ok(), Some(input_byte_len));

            let use_coalesced = use_f64
                && dim_u32 >= VULKAN_COALESCED_DIM_THRESHOLD
                && n_states_u32 <= self.limits.max_compute_workgroups_per_dimension;

            let mut slot = self.scratch_pool.acquire();
            slot.ensure_buffers(&self.device, self.limits, input_byte_len, 0, out_byte_len);

            let mut params_bytes = [0_u8; 16];
            params_bytes[0..4].copy_from_slice(&n_states_u32.to_ne_bytes());
            params_bytes[4..8].copy_from_slice(&dim_u32.to_ne_bytes());

            let slot_mut = &mut *slot;
            let states_buf =
                slot_mut
                    .states_buf
                    .as_ref()
                    .ok_or_else(|| GpuError::VulkanComputeError {
                        message: "states storage buffer uninitialized".to_owned(),
                    })?;
            let out_buf =
                slot_mut
                    .out_buf
                    .as_ref()
                    .ok_or_else(|| GpuError::VulkanComputeError {
                        message: "output storage buffer uninitialized".to_owned(),
                    })?;
            let staging_buf =
                slot_mut
                    .staging_buf
                    .as_ref()
                    .ok_or_else(|| GpuError::VulkanComputeError {
                        message: "staging buffer uninitialized".to_owned(),
                    })?;

            self.queue
                .write_buffer(&slot_mut.params_buf, 0, &params_bytes);
            self.queue.write_buffer(states_buf, 0, input_bytes);

            let (pipeline, bind_group, workgroups) = if use_f64 {
                let f64_pipes = self
                    .pipelines_f64
                    .as_ref()
                    .ok_or(GpuError::Fp64UnsupportedOnVulkan)?;
                if use_coalesced {
                    let (pipeline_c, layout_c) = &f64_pipes.gaussian_coalesced;
                    let bg = slot_mut.bind_group_f64_coalesced.get_or_insert_with(|| {
                        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("numenomics-batched-logp-f64-coalesced-bg"),
                            layout: layout_c,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: slot_mut.params_buf.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: states_buf.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 2,
                                    resource: out_buf.as_entire_binding(),
                                },
                            ],
                        })
                    });
                    (pipeline_c, &*bg, flat_workgroups)
                } else {
                    let (pipeline_f64, layout_f64) = &f64_pipes.gaussian_flat;
                    let bg = slot_mut.bind_group_f64.get_or_insert_with(|| {
                        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("numenomics-batched-logp-f64-bind-group"),
                            layout: layout_f64,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: slot_mut.params_buf.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: states_buf.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 2,
                                    resource: out_buf.as_entire_binding(),
                                },
                            ],
                        })
                    });
                    (pipeline_f64, &*bg, flat_workgroups)
                }
            } else {
                let layout_f32 = &self.bind_group_layout_f32;
                let bg = slot_mut.bind_group_f32.get_or_insert_with(|| {
                    self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("numenomics-batched-logp-f32-bind-group"),
                        layout: layout_f32,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: slot_mut.params_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: states_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: out_buf.as_entire_binding(),
                            },
                        ],
                    })
                });
                (&self.pipeline_f32, &*bg, flat_workgroups)
            };

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("numenomics-batched-logp-encoder"),
                });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("numenomics-batched-logp-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, bind_group, &[]);
                pass.dispatch_workgroups(workgroups, 1, 1);
            }
            encoder.copy_buffer_to_buffer(out_buf, 0, staging_buf, 0, out_byte_len);
            self.queue.submit(Some(encoder.finish()));

            readback_staging_buffer(&self.device, staging_buf, out_byte_len, decode)
        }

        #[allow(clippy::too_many_lines)]
        fn dispatch_coalesced_row_reduce_f64(
            &self,
            lhs_flat: &[f64],
            rhs_flat: &[f64],
            batch_size: usize,
            dim: usize,
            mode: u32,
            out: &mut [f64],
        ) -> Result<(), GpuError> {
            validate_precision_contract(
                &self.adapter_info.execution_device(),
                PrecisionPolicy::fp64(),
            )?;
            let (batch_u32, dim_u32, _) =
                validate_vulkan_launch_shape(batch_size, dim, lhs_flat.len())?;
            if rhs_flat.len() != lhs_flat.len() {
                return Err(GpuError::ShapeMismatch {
                    expected: lhs_flat.len(),
                    actual: rhs_flat.len(),
                });
            }
            if out.len() != batch_size {
                return Err(GpuError::ShapeMismatch {
                    expected: batch_size,
                    actual: out.len(),
                });
            }
            let (input_byte_len, out_byte_len, _) =
                validate_vulkan_buffer_limits(batch_u32, dim_u32, 8, self.limits)?;
            let wg_size = if dim_u32 >= super::VULKAN_REDUCTION_WORKGROUP_SIZE_256 {
                super::VULKAN_REDUCTION_WORKGROUP_SIZE_256
            } else {
                super::VULKAN_WORKGROUP_SIZE
            };
            let workgroups_x = batch_u32.div_ceil(wg_size);
            if workgroups_x > self.limits.max_compute_workgroups_per_dimension {
                return Err(GpuError::InvalidLaunchShape(format!(
                    "row reduction workgroup count {workgroups_x} (batch_size={batch_u32}, workgroup_size={wg_size}) exceeds max_compute_workgroups_per_dimension ({})",
                    self.limits.max_compute_workgroups_per_dimension
                )));
            }
            let f64_pipes = self
                .pipelines_f64
                .as_ref()
                .ok_or(GpuError::Fp64UnsupportedOnVulkan)?;

            let mut slot = self.scratch_pool.acquire();
            slot.ensure_buffers(
                &self.device,
                self.limits,
                input_byte_len,
                input_byte_len,
                out_byte_len,
            );
            let slot_mut = &mut *slot;

            let mut params_bytes = [0_u8; 16];
            params_bytes[0..4].copy_from_slice(&batch_u32.to_ne_bytes());
            params_bytes[4..8].copy_from_slice(&dim_u32.to_ne_bytes());
            params_bytes[8..12].copy_from_slice(&mode.to_ne_bytes());

            let lhs_buf =
                slot_mut
                    .states_buf
                    .as_ref()
                    .ok_or_else(|| GpuError::VulkanComputeError {
                        message: "lhs storage buffer uninitialized".to_owned(),
                    })?;
            let rhs_buf =
                slot_mut
                    .aux_buf
                    .as_ref()
                    .ok_or_else(|| GpuError::VulkanComputeError {
                        message: "rhs storage buffer uninitialized".to_owned(),
                    })?;
            let out_buf =
                slot_mut
                    .out_buf
                    .as_ref()
                    .ok_or_else(|| GpuError::VulkanComputeError {
                        message: "output storage buffer uninitialized".to_owned(),
                    })?;
            let staging_buf =
                slot_mut
                    .staging_buf
                    .as_ref()
                    .ok_or_else(|| GpuError::VulkanComputeError {
                        message: "staging buffer uninitialized".to_owned(),
                    })?;

            self.queue
                .write_buffer(&slot_mut.params_buf, 0, &params_bytes);
            self.queue
                .write_buffer(lhs_buf, 0, f64_slice_as_ne_bytes(lhs_flat));
            self.queue
                .write_buffer(rhs_buf, 0, f64_slice_as_ne_bytes(rhs_flat));

            let use_wg256 = dim_u32 >= VULKAN_REDUCTION_WORKGROUP_SIZE_256;
            let (pipeline, bind_group) = if use_wg256 {
                let (pipe, layout) = &f64_pipes.row_reduce_wg256;
                let bg = slot_mut.bind_group_reduce256.get_or_insert_with(|| {
                    self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("numenomics-row-reduce-f64-wg256-bg"),
                        layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: slot_mut.params_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: lhs_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: rhs_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: out_buf.as_entire_binding(),
                            },
                        ],
                    })
                });
                (pipe, &*bg)
            } else {
                let (pipe, layout) = &f64_pipes.row_reduce_wg64;
                let bg = slot_mut.bind_group_reduce64.get_or_insert_with(|| {
                    self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("numenomics-row-reduce-f64-wg64-bg"),
                        layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: slot_mut.params_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: lhs_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: rhs_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: out_buf.as_entire_binding(),
                            },
                        ],
                    })
                });
                (pipe, &*bg)
            };

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("numenomics-row-reduce-f64-encoder"),
                });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("numenomics-row-reduce-f64-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, bind_group, &[]);
                pass.dispatch_workgroups(workgroups_x, 1, 1);
            }
            encoder.copy_buffer_to_buffer(out_buf, 0, staging_buf, 0, out_byte_len);
            self.queue.submit(Some(encoder.finish()));

            readback_staging_buffer(&self.device, staging_buf, out_byte_len, |raw| {
                for (dst, &chunk) in out.iter_mut().zip(raw.as_chunks::<8>().0.iter()) {
                    *dst = f64::from_ne_bytes(chunk);
                }
            })
        }

        /// Launch the coalesced `SHADER_F64` batched row sum (`out[i] = sum_j a[i, j]`).
        ///
        /// # Errors
        /// Returns [`GpuError`] if `SHADER_F64` is unsupported or launch limits are exceeded.
        pub fn launch_batched_row_sum_f64(
            &self,
            a_flat: &[f64],
            batch_size: usize,
            dim: usize,
            out: &mut [f64],
        ) -> Result<(), GpuError> {
            self.dispatch_coalesced_row_reduce_f64(a_flat, a_flat, batch_size, dim, 0, out)
        }

        /// Launch the coalesced `SHADER_F64` batched row dot product
        /// (`out[i] = sum_j a[i, j] * b[i, j]`).
        ///
        /// # Errors
        /// Returns [`GpuError`] if `SHADER_F64` is unsupported or launch limits are exceeded.
        pub fn launch_batched_row_dot_f64(
            &self,
            a_flat: &[f64],
            b_flat: &[f64],
            batch_size: usize,
            dim: usize,
            out: &mut [f64],
        ) -> Result<(), GpuError> {
            self.dispatch_coalesced_row_reduce_f64(a_flat, b_flat, batch_size, dim, 2, out)
        }

        /// Launch the cached WGSL `f32` batched standard Gaussian log-density kernel on Vulkan,
        /// writing results directly into `out`.
        ///
        /// # Errors
        /// Returns [`GpuError::ZeroSizedBuffer`], [`GpuError::LaunchDimensionOverflow`],
        /// [`GpuError::InvalidLaunchShape`], [`GpuError::ShapeMismatch`], or
        /// [`GpuError::VulkanComputeError`].
        pub fn launch_batched_gaussian_logp_f32_into(
            &self,
            states_flat: &[f32],
            n_states: usize,
            dim: usize,
            out: &mut [f32],
        ) -> Result<(), GpuError> {
            let (n_u32, dim_u32, _total_u64) =
                validate_vulkan_launch_shape(n_states, dim, states_flat.len())?;
            if out.len() != n_states {
                return Err(GpuError::ShapeMismatch {
                    expected: n_states,
                    actual: out.len(),
                });
            }
            let _ = validate_vulkan_buffer_limits(n_u32, dim_u32, 4, self.limits)?;

            self.dispatch_gaussian(
                false,
                f32_slice_as_ne_bytes(states_flat),
                n_u32,
                dim_u32,
                4,
                |raw| {
                    for (dst, &chunk) in out.iter_mut().zip(raw.as_chunks::<4>().0.iter()) {
                        *dst = f32::from_ne_bytes(chunk);
                    }
                },
            )
        }

        /// Launch the cached WGSL `f32` batched standard Gaussian log-density kernel on Vulkan.
        ///
        /// # Errors
        /// Returns [`GpuError::ZeroSizedBuffer`], [`GpuError::LaunchDimensionOverflow`],
        /// [`GpuError::InvalidLaunchShape`], [`GpuError::ShapeMismatch`], or
        /// [`GpuError::VulkanComputeError`].
        pub fn launch_batched_gaussian_logp_f32(
            &self,
            states_flat: &[f32],
            n_states: usize,
            dim: usize,
        ) -> Result<Vec<f32>, GpuError> {
            let mut out = vec![0.0_f32; n_states];
            self.launch_batched_gaussian_logp_f32_into(states_flat, n_states, dim, &mut out)?;
            Ok(out)
        }

        /// Launch the cached `SHADER_F64` (`f64`) batched standard Gaussian log-density kernel
        /// on Vulkan, writing results directly into `out`.
        ///
        /// # Errors
        /// Returns [`GpuError::Fp64UnsupportedOnVulkan`] if the adapter lacks `SHADER_F64`,
        /// [`GpuError::InvalidLaunchShape`] if buffer or workgroup limits are exceeded, or
        /// shape/compute errors.
        pub fn launch_batched_gaussian_logp_f64_into(
            &self,
            states_flat: &[f64],
            n_states: usize,
            dim: usize,
            out: &mut [f64],
        ) -> Result<(), GpuError> {
            let (n_u32, dim_u32, _total_u64) =
                validate_vulkan_launch_shape(n_states, dim, states_flat.len())?;
            if out.len() != n_states {
                return Err(GpuError::ShapeMismatch {
                    expected: n_states,
                    actual: out.len(),
                });
            }
            let _ = validate_vulkan_buffer_limits(n_u32, dim_u32, 8, self.limits)?;
            validate_precision_contract(
                &self.adapter_info.execution_device(),
                PrecisionPolicy::fp64(),
            )?;

            self.dispatch_gaussian(
                true,
                f64_slice_as_ne_bytes(states_flat),
                n_u32,
                dim_u32,
                8,
                |raw| {
                    for (dst, &chunk) in out.iter_mut().zip(raw.as_chunks::<8>().0.iter()) {
                        *dst = f64::from_ne_bytes(chunk);
                    }
                },
            )
        }

        /// Launch the cached `SHADER_F64` (`f64`) batched standard Gaussian log-density kernel
        /// on Vulkan.
        ///
        /// # Errors
        /// Returns [`GpuError::Fp64UnsupportedOnVulkan`] if the adapter lacks `SHADER_F64`,
        /// [`GpuError::InvalidLaunchShape`] if buffer or workgroup limits are exceeded, or
        /// shape/compute errors.
        pub fn launch_batched_gaussian_logp_f64(
            &self,
            states_flat: &[f64],
            n_states: usize,
            dim: usize,
        ) -> Result<Vec<f64>, GpuError> {
            let mut out = vec![0.0_f64; n_states];
            self.launch_batched_gaussian_logp_f64_into(states_flat, n_states, dim, &mut out)?;
            Ok(out)
        }
    }

    static VULKAN_CONTEXT_CACHE: OnceLock<Mutex<HashMap<usize, Arc<VulkanComputeContext>>>> =
        OnceLock::new();

    /// Acquire a shared `Arc<VulkanComputeContext>` for `adapter_index` without holding any
    /// global mutex across subsequent GPU submissions or readbacks.
    ///
    /// # Errors
    /// Returns [`GpuError::VulkanUnavailable`] or [`GpuError::VulkanComputeError`].
    pub fn get_or_init_vulkan_context(
        adapter_index: usize,
    ) -> Result<Arc<VulkanComputeContext>, GpuError> {
        let cache = VULKAN_CONTEXT_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        {
            let guard = cache.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(existing) = guard.get(&adapter_index) {
                return Ok(Arc::clone(existing));
            }
        }
        let fresh = Arc::new(VulkanComputeContext::new(adapter_index)?);
        let mut guard = cache.lock().unwrap_or_else(PoisonError::into_inner);
        Ok(Arc::clone(
            guard.entry(adapter_index).or_insert_with(|| fresh),
        ))
    }

    /// Acquire the shared process-wide `Arc<VulkanComputeContext>` for the preferred
    /// discrete-GPU-ranked Vulkan adapter (created with full `adapter.limits()`).
    ///
    /// # Errors
    /// Returns [`GpuError::VulkanUnavailable`] if no Vulkan adapter is present or
    /// [`GpuError::VulkanComputeError`] if device initialization fails.
    pub(crate) fn get_or_init_default_vulkan_context() -> Result<Arc<VulkanComputeContext>, GpuError>
    {
        let adapters = enumerate_vulkan_adapters()?;
        let best = select_preferred_vulkan_adapter_any_precision(&adapters).ok_or_else(|| {
            GpuError::VulkanUnavailable {
                message: "no Vulkan adapter available".to_owned(),
            }
        })?;
        get_or_init_vulkan_context(best.adapter_index)
    }

    /// Launch a WGSL `f32` batched standard Gaussian log-density draft compute kernel on Vulkan.
    ///
    /// Reuses a process-wide cached `Arc<VulkanComputeContext>` per `adapter_index` without
    /// serializing concurrent dispatches behind a global mutex.
    ///
    /// # Errors
    /// Returns [`GpuError::ZeroSizedBuffer`], [`GpuError::LaunchDimensionOverflow`],
    /// [`GpuError::InvalidLaunchShape`], [`GpuError::ShapeMismatch`],
    /// [`GpuError::VulkanUnavailable`], or [`GpuError::VulkanComputeError`].
    pub fn launch_batched_gaussian_logp_f32(
        adapter_index: usize,
        states_flat: &[f32],
        n_states: usize,
        dim: usize,
    ) -> Result<Vec<f32>, GpuError> {
        let _ = validate_vulkan_launch_shape(n_states, dim, states_flat.len())?;
        let ctx = get_or_init_vulkan_context(adapter_index)?;
        ctx.launch_batched_gaussian_logp_f32(states_flat, n_states, dim)
    }

    /// Launch a validated `SHADER_F64` (`f64`) batched standard Gaussian log-density kernel on Vulkan.
    ///
    /// Enforces [`validate_precision_contract`] with [`PrecisionPolicy::fp64()`] against the
    /// probed Vulkan adapter, hard-rejecting adapters without `wgpu::Features::SHADER_F64`,
    /// and reuses a process-wide cached `Arc<VulkanComputeContext>` per `adapter_index`.
    ///
    /// # Errors
    /// Returns [`GpuError::Fp64UnsupportedOnVulkan`] if the adapter lacks `SHADER_F64`,
    /// [`GpuError::InvalidLaunchShape`] if buffer or workgroup limits are exceeded,
    /// [`GpuError::VulkanUnavailable`] if no Vulkan adapter is available, or shape/compute errors.
    pub fn launch_batched_gaussian_logp_f64(
        adapter_index: usize,
        states_flat: &[f64],
        n_states: usize,
        dim: usize,
    ) -> Result<Vec<f64>, GpuError> {
        let _ = validate_vulkan_launch_shape(n_states, dim, states_flat.len())?;
        let ctx = get_or_init_vulkan_context(adapter_index)?;
        ctx.launch_batched_gaussian_logp_f64(states_flat, n_states, dim)
    }

    /// Returns `(name, wgsl_source, requires_f64)` for every WGSL compute shader in `device::vulkan`.
    /// Used by host-side Naga + SPIR-V validation tests.
    #[doc(hidden)]
    #[must_use]
    pub const fn wgsl_shader_sources() -> &'static [(&'static str, &'static str, bool)] {
        &[
            (
                "BATCHED_GAUSSIAN_LOGP_F32_WGSL",
                BATCHED_GAUSSIAN_LOGP_F32_WGSL,
                false,
            ),
            (
                "BATCHED_GAUSSIAN_LOGP_F64_WGSL",
                BATCHED_GAUSSIAN_LOGP_F64_WGSL,
                true,
            ),
            (
                "BATCHED_GAUSSIAN_LOGP_F64_COALESCED_WGSL",
                BATCHED_GAUSSIAN_LOGP_F64_COALESCED_WGSL,
                true,
            ),
            (
                "COALESCED_ROW_REDUCE_F64_WG64_WGSL",
                COALESCED_ROW_REDUCE_F64_WG64_WGSL,
                true,
            ),
            (
                "COALESCED_ROW_REDUCE_F64_WG256_WGSL",
                COALESCED_ROW_REDUCE_F64_WG256_WGSL,
                true,
            ),
        ]
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn mock_adapter(
            idx: usize,
            device_type: &str,
            supports_shader_f64: bool,
        ) -> VulkanAdapterInfo {
            VulkanAdapterInfo {
                adapter_index: idx,
                name: format!("mock-{device_type}-{idx}"),
                vendor: 0,
                device_id: 0,
                device_type: device_type.to_owned(),
                driver: "mock".to_owned(),
                driver_info: String::new(),
                supports_shader_f64,
                supports_bf16: false,
            }
        }

        #[test]
        fn u32_slice_as_ne_bytes_matches_explicit_conversion() {
            let words = [0_u32, 1, 0xDEAD_BEEF, u32::MAX];
            let expected: Vec<u8> = words.iter().flat_map(|w| w.to_ne_bytes()).collect();
            assert_eq!(u32_slice_as_ne_bytes(&words), expected.as_slice());
            assert_eq!(u32_slice_as_ne_bytes(&[]), []);
        }

        #[test]
        fn select_preferred_vulkan_adapter_any_precision_ranks_discrete_gpu_first() {
            let fp32_only = [
                mock_adapter(0, "Cpu", false),
                mock_adapter(1, "IntegratedGpu", false),
                mock_adapter(2, "DiscreteGpu", false),
            ];
            let best_fp32 = select_preferred_vulkan_adapter_any_precision(&fp32_only)
                .expect("should pick discrete GPU among f32-only adapters");
            assert_eq!(best_fp32.adapter_index, 2);

            let mixed_f64 = [
                mock_adapter(0, "Cpu", true),
                mock_adapter(1, "DiscreteGpu", true),
            ];
            let best_f64 = select_preferred_vulkan_adapter_any_precision(&mixed_f64)
                .expect("should pick discrete SHADER_F64 GPU");
            assert_eq!(best_f64.adapter_index, 1);
            assert!(select_preferred_vulkan_adapter_any_precision(&[]).is_none());
        }

        #[test]
        fn try_compile_pipeline_captures_invalid_wgsl_without_panicking() {
            let Ok(ctx) = get_or_init_default_vulkan_context() else {
                return;
            };
            let err = try_compile_pipeline(
                ctx.device(),
                "invalid-wgsl-test",
                "invalid-wgsl-pipeline",
                "fn broken_shader( { not valid wgsl",
                "broken_shader",
            )
            .expect_err("invalid WGSL must return VulkanComputeError inside error scopes");
            assert!(
                matches!(err, GpuError::VulkanComputeError { ref message } if message.contains("invalid-wgsl-test")),
                "expected scoped VulkanComputeError for invalid WGSL, got: {err:?}"
            );

            // Missing entry point in otherwise valid WGSL must also be captured cleanly before
            // `get_bind_group_layout` is ever called.
            let missing_ep_err = try_compile_pipeline(
                ctx.device(),
                "missing-ep-shader",
                "missing-ep-pipeline",
                "@compute @workgroup_size(1) fn real_entry() {}",
                "nonexistent_entry",
            )
            .expect_err("missing entry point must return VulkanComputeError inside error scopes");
            assert!(
                matches!(missing_ep_err, GpuError::VulkanComputeError { ref message } if message.contains("missing-ep-pipeline")),
                "expected scoped VulkanComputeError for missing entry point, got: {missing_ep_err:?}"
            );
        }

        #[test]
        fn readback_staging_buffer_unmaps_on_decoder_panic_and_remains_reusable() {
            let Ok(ctx) = get_or_init_default_vulkan_context() else {
                return;
            };
            let device = ctx.device();
            let queue = ctx.queue();
            let payload_a: [u32; 4] = [0x1122_3344, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF00];
            let payload_b: [u32; 4] = [1, 2, 3, 4];
            let byte_len = 16_u64;

            let src_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("unmap-guard-test-src"),
                size: byte_len,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("unmap-guard-test-staging"),
                size: byte_len,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            // 1. Copy payload_a and deliberately panic inside `decode`: StagingUnmapGuard must
            //    drop `view` first and then call `staging_buf.unmap()`.
            queue.write_buffer(&src_buf, 0, u32_slice_as_ne_bytes(&payload_a));
            let mut enc1 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("unmap-guard-enc-1"),
            });
            enc1.copy_buffer_to_buffer(&src_buf, 0, &staging_buf, 0, byte_len);
            queue.submit(Some(enc1.finish()));

            let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = readback_staging_buffer(device, &staging_buf, byte_len, |_bytes| {
                    panic!("simulated decoder panic");
                });
            }));
            assert!(panicked.is_err(), "decoder panic must propagate");

            // 2. Immediately reuse the SAME staging buffer without manual unmap: must succeed
            //    and read back payload_b cleanly (proving the buffer was unmapped on unwind).
            queue.write_buffer(&src_buf, 0, u32_slice_as_ne_bytes(&payload_b));
            let mut enc2 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("unmap-guard-enc-2"),
            });
            enc2.copy_buffer_to_buffer(&src_buf, 0, &staging_buf, 0, byte_len);
            queue.submit(Some(enc2.finish()));

            let read_back = readback_staging_buffer(device, &staging_buf, byte_len, |raw| {
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&chunk| u32::from_ne_bytes(chunk))
                    .collect::<Vec<_>>()
            })
            .expect("reused staging buffer must read back cleanly after prior decoder panic");
            assert_eq!(read_back, payload_b);
        }
    }
}
