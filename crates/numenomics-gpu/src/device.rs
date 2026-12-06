//! GPU device probing, ADR-0002 precision guards, IEEE-754 BF16 rounding,
//! and host-orchestrated `[batch, dim]` working buffer pools.
//!
//! Explicitly separates:
//! - **Path A (Device-Compiled Models)**: [`DeviceKernelTarget`] (CUDA NVRTC / PTX
//!   kernels behind `#[cfg(feature = "cuda")]`, CPU reference target by default).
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
    /// `ExecutionPrecision::Fp64` (or FP64 endpoint verification) is hard-rejected on `GpuWgpu`.
    #[error("FP64 execution is unsupported on WebGPU/WGSL (GpuWgpu)")]
    Fp64UnsupportedOnWgpu,
    /// CUDA device below Compute Capability 6.0 lacks FP64 support.
    #[error("CUDA FP64 requires Compute Capability >= 6.0, got CC {cc_major}.{cc_minor}")]
    Fp64UnsupportedOnCuda {
        /// Probed CUDA major compute capability.
        cc_major: u32,
        /// Probed CUDA minor compute capability.
        cc_minor: u32,
    },
    /// Native hardware `bf16` execution is hard-rejected on CUDA CC < 8.0 (e.g. CC 7.5 T4).
    #[error(
        "native hardware BF16 requires CUDA Compute Capability >= 8.0, got CC {cc_major}.{cc_minor} (select Bf16Mode::SoftwareEmulation or LowPrecision::Fp32 instead)"
    )]
    NativeBf16RequiresCc80 {
        /// Probed CUDA major compute capability.
        cc_major: u32,
        /// Probed CUDA minor compute capability.
        cc_minor: u32,
    },
    /// Native hardware `bf16` requested on a non-CUDA device without native BF16 hardware.
    #[error(
        "native hardware BF16 is unavailable on {device:?} (select Bf16Mode::SoftwareEmulation)"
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
    /// CUDA kernel launch dimension exceeds `u32::MAX` or overflows 64-bit element indexing.
    #[error("CUDA launch dimension overflow: {detail}")]
    LaunchDimensionOverflow {
        /// Human-readable description of the overflowing dimension or product.
        detail: String,
    },
    /// CUDA driver or NVRTC compilation/launch error (behind `cuda` feature).
    #[error("CUDA driver/NVRTC error: {message}")]
    CudaDriverError {
        /// Diagnostic message from `cudarc`.
        message: String,
    },
}

/// Controls whether `bf16` arithmetic requires native GPU hardware (CUDA CC >= 8.0)
/// or may use deterministic IEEE-754 software emulation ([`round_f64_to_bf16_f64`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Bf16Mode {
    /// Requires probed hardware `bf16` support (CUDA Compute Capability >= 8.0).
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
    /// Hard-rejected on CUDA CC < 8.0 (e.g. CC 7.5 T4) and non-BF16 devices.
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

    /// Approximate `f32` execution policy (valid on all devices including `GpuWgpu`).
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
/// - `ExecutionPrecision::Fp64` is hard-rejected on `DeviceProfile::GpuWgpu`.
/// - `MixedDraftFp64Verify` is hard-rejected on `DeviceProfile::GpuWgpu` (lacks `f64` verify).
/// - `MixedDraftFp64Verify { draft: Bf16 }` with `Bf16Mode::NativeHardware` is hard-rejected
///   on CUDA CC < 8.0 (e.g. CC 7.5 T4) and on CPU/WASM; callers must explicitly opt into
///   `Bf16Mode::SoftwareEmulation` or `LowPrecision::Fp32`.
///
/// # Errors
/// Returns [`GpuError`] if `device` violates any hardware precision requirement of `policy`.
pub const fn validate_precision_contract(
    device: &ExecutionDevice,
    policy: PrecisionPolicy,
) -> Result<(), GpuError> {
    match policy.execution_precision {
        ExecutionPrecision::Fp64 => match device.profile {
            DeviceProfile::GpuWgpu => Err(GpuError::Fp64UnsupportedOnWgpu),
            DeviceProfile::GpuCuda { cc_major, cc_minor } => {
                if cc_major >= 6 && device.capabilities.supports_fp64 {
                    Ok(())
                } else {
                    Err(GpuError::Fp64UnsupportedOnCuda { cc_major, cc_minor })
                }
            }
            DeviceProfile::Cpu | DeviceProfile::Wasm => Ok(()),
        },
        ExecutionPrecision::MixedDraftFp64Verify { draft } => match device.profile {
            DeviceProfile::GpuWgpu => Err(GpuError::Fp64UnsupportedOnWgpu),
            DeviceProfile::GpuCuda { cc_major, cc_minor } => {
                if cc_major < 6 || !device.capabilities.supports_fp64 {
                    return Err(GpuError::Fp64UnsupportedOnCuda { cc_major, cc_minor });
                }
                if matches!(draft, LowPrecision::Bf16)
                    && matches!(policy.bf16_mode, Bf16Mode::NativeHardware)
                    && (cc_major < 8 || !device.capabilities.supports_native_bf16)
                {
                    return Err(GpuError::NativeBf16RequiresCc80 { cc_major, cc_minor });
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
    /// NVIDIA CUDA NVRTC / PTX kernel target.
    CudaNvrtc {
        /// Zero-based CUDA device ordinal.
        device_ordinal: usize,
        /// Probed CUDA major compute capability.
        cc_major: u32,
        /// Probed CUDA minor compute capability.
        cc_minor: u32,
    },
    /// WebGPU / WGSL target (strictly `fp32`-only draft; never `fp64`).
    WgpuDraftOnly,
}

impl DeviceKernelTarget {
    /// Convert this kernel target into its corresponding probed [`ExecutionDevice`].
    #[must_use]
    pub const fn execution_device(self) -> ExecutionDevice {
        match self {
            Self::CpuReference => ExecutionDevice::cpu(),
            Self::CudaNvrtc {
                cc_major, cc_minor, ..
            } => ExecutionDevice::gpu_cuda(cc_major, cc_minor),
            Self::WgpuDraftOnly => ExecutionDevice::gpu_wgpu(),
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

/// Probe the best available execution device on the current host.
///
/// When compiled with the `cuda` feature and a CUDA driver/device is present, returns
/// the probed CUDA device; otherwise falls back cleanly to [`ExecutionDevice::cpu()`].
#[must_use]
pub fn probe_best_available_device() -> ExecutionDevice {
    #[cfg(feature = "cuda")]
    {
        if let Ok(dev) = cuda::probe_cuda_device(0) {
            return dev;
        }
    }
    ExecutionDevice::cpu()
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
    /// IEEE-754 64-bit floating-point storage (rejected on `GpuWgpu`).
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
/// construction time (e.g. rejecting [`BufferDtype::Fp64`] on [`DeviceProfile::GpuWgpu`]).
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
        let len = batch_size
            .checked_mul(dim)
            .ok_or(GpuError::ShapeMismatch {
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
// Checked CUDA Launch Shape Validation & Optional NVRTC Kernel Launcher
// ============================================================================

/// Validate batched CUDA kernel launch dimensions `(batch_size, dim)` and flat buffer
/// length `states_len` using checked `usize`, `u64`, and `u32` conversions.
///
/// Guarantees:
/// - `batch_size >= 1` and `dim >= 1`
/// - `batch_size <= u32::MAX` and `dim <= u32::MAX`
/// - `batch_size * dim` does not overflow `usize` or `u64`
/// - `states_len == batch_size * dim`
///
/// Returns `(batch_size_u32, dim_u32, total_elems_u64)`.
///
/// # Errors
/// Returns [`GpuError::ZeroSizedBuffer`], [`GpuError::LaunchDimensionOverflow`], or
/// [`GpuError::ShapeMismatch`].
pub fn validate_cuda_launch_shape(
    batch_size: usize,
    dim: usize,
    states_len: usize,
) -> Result<(u32, u32, u64), GpuError> {
    if batch_size == 0 || dim == 0 {
        return Err(GpuError::ZeroSizedBuffer { batch_size, dim });
    }
    let batch_u32 =
        u32::try_from(batch_size).map_err(|_| GpuError::LaunchDimensionOverflow {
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
    let expected_u64 = u64::from(batch_u32)
        .checked_mul(u64::from(dim_u32))
        .ok_or_else(|| GpuError::LaunchDimensionOverflow {
            detail: format!("batch_size * dim ({batch_size} * {dim}) overflows u64"),
        })?;
    if states_len != expected_usize {
        return Err(GpuError::ShapeMismatch {
            expected: expected_usize,
            actual: states_len,
        });
    }
    Ok((batch_u32, dim_u32, expected_u64))
}

#[cfg(feature = "cuda")]
pub mod cuda {
    //! Optional CUDA driver probing and NVRTC batched log-density kernel launcher via `cudarc`.

    use std::sync::Arc;

    use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
    use cudarc::nvrtc::compile_ptx;
    use numenomics_core::plan::ExecutionDevice;

    use super::{DeviceKernelTarget, GpuError, validate_cuda_launch_shape};

    /// CUDA C source for batched isotropic Gaussian and 2D Rosenbrock FP64 log-density evaluation.
    ///
    /// Uses unsigned 64-bit (`unsigned long long` / `size_t`) thread indices and row offsets
    /// `(size_t)idx * (size_t)dim` so signed 32-bit `idx * dim` overflow is impossible.
    const BATCHED_LOGP_KERNEL_SRC: &str = r#"
extern "C" __global__ void gaussian_logp_batch(
    const double* states,
    double* out_lp,
    unsigned long long n_states,
    unsigned long long dim
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x
        + (unsigned long long)threadIdx.x;
    if (idx >= n_states) return;
    const double half_ln_2pi = 0.91893853320467274178;
    double sq = 0.0;
    size_t base = (size_t)idx * (size_t)dim;
    for (size_t d = 0; d < (size_t)dim; ++d) {
        double x = states[base + d];
        sq += x * x;
    }
    out_lp[idx] = -((double)dim) * half_ln_2pi - 0.5 * sq;
}

extern "C" __global__ void rosenbrock2d_logp_batch(
    const double* states,
    double* out_lp,
    unsigned long long n_states,
    double a,
    double b
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x
        + (unsigned long long)threadIdx.x;
    if (idx >= n_states) return;
    size_t base = (size_t)idx * (size_t)2;
    double x = states[base];
    double y = states[base + 1];
    double t1 = a - x;
    double t2 = y - x * x;
    out_lp[idx] = -(t1 * t1 + b * t2 * t2);
}
"#;

    /// Panic-safe wrapper around `CudaContext::new(ordinal)` because `cudarc`'s dynamic loader
    /// can panic when `libcuda.so` / `nvcuda.dll` is absent on the host.
    fn new_cuda_context_safe(ordinal: usize) -> Result<Arc<CudaContext>, GpuError> {
        match std::panic::catch_unwind(|| CudaContext::new(ordinal)) {
            Ok(Ok(ctx)) => Ok(ctx),
            Ok(Err(e)) => Err(GpuError::CudaDriverError {
                message: e.to_string(),
            }),
            Err(payload) => {
                let message = payload
                    .downcast_ref::<&str>()
                    .map(|s| (*s).to_owned())
                    .or_else(|| payload.downcast_ref::<String>().cloned())
                    .unwrap_or_else(|| {
                        "CUDA driver library unavailable (panic during dynamic load)".to_owned()
                    });
                Err(GpuError::CudaDriverError { message })
            }
        }
    }

    fn checked_compute_capability(ctx: &CudaContext) -> Result<(u32, u32), GpuError> {
        let (cc_major, cc_minor) = ctx.compute_capability().map_err(|e| {
            GpuError::CudaDriverError {
                message: e.to_string(),
            }
        })?;
        let major = u32::try_from(cc_major).map_err(|_| GpuError::CudaDriverError {
            message: format!("negative CUDA compute capability major version: {cc_major}"),
        })?;
        let minor = u32::try_from(cc_minor).map_err(|_| GpuError::CudaDriverError {
            message: format!("negative CUDA compute capability minor version: {cc_minor}"),
        })?;
        Ok((major, minor))
    }

    /// Probe CUDA device `ordinal` via `cudarc` and return its [`ExecutionDevice`].
    ///
    /// # Errors
    /// Returns [`GpuError::CudaDriverError`] if the CUDA driver or device is unavailable.
    pub fn probe_cuda_device(ordinal: usize) -> Result<ExecutionDevice, GpuError> {
        let ctx = new_cuda_context_safe(ordinal)?;
        let (cc_major, cc_minor) = checked_compute_capability(&ctx)?;
        Ok(ExecutionDevice::gpu_cuda(cc_major, cc_minor))
    }

    /// Probe CUDA device `ordinal` as a Path A [`DeviceKernelTarget::CudaNvrtc`].
    ///
    /// # Errors
    /// Returns [`GpuError::CudaDriverError`] if the CUDA driver or device is unavailable.
    pub fn probe_cuda_kernel_target(ordinal: usize) -> Result<DeviceKernelTarget, GpuError> {
        let ctx = new_cuda_context_safe(ordinal)?;
        let (cc_major, cc_minor) = checked_compute_capability(&ctx)?;
        Ok(DeviceKernelTarget::CudaNvrtc {
            device_ordinal: ordinal,
            cc_major,
            cc_minor,
        })
    }

    /// Launch an NVRTC-compiled FP64 batched standard Gaussian log-density kernel on CUDA.
    ///
    /// # Errors
    /// Returns [`GpuError`] on shape mismatch, dimension overflow, or CUDA driver/NVRTC failure.
    pub fn launch_batched_gaussian_logp(
        ordinal: usize,
        states_flat: &[f64],
        n_states: usize,
        dim: usize,
    ) -> Result<Vec<f64>, GpuError> {
        let (n_u32, dim_u32, _total_u64) =
            validate_cuda_launch_shape(n_states, dim, states_flat.len())?;

        let ctx = new_cuda_context_safe(ordinal)?;
        let stream = ctx.default_stream();
        let ptx = compile_ptx(BATCHED_LOGP_KERNEL_SRC).map_err(|e| GpuError::CudaDriverError {
            message: e.to_string(),
        })?;
        let module = ctx.load_module(ptx).map_err(|e| GpuError::CudaDriverError {
            message: e.to_string(),
        })?;
        let func = module
            .load_function("gaussian_logp_batch")
            .map_err(|e| GpuError::CudaDriverError {
                message: e.to_string(),
            })?;

        let d_states = stream
            .clone_htod(states_flat)
            .map_err(|e| GpuError::CudaDriverError {
                message: e.to_string(),
            })?;
        let mut d_out = stream
            .alloc_zeros::<f64>(n_states)
            .map_err(|e| GpuError::CudaDriverError {
                message: e.to_string(),
            })?;

        let n_u64 = u64::from(n_u32);
        let d_u64 = u64::from(dim_u32);
        let cfg = LaunchConfig::for_num_elems(n_u32);
        let mut builder = stream.launch_builder(&func);
        builder.arg(&d_states);
        builder.arg(&mut d_out);
        builder.arg(&n_u64);
        builder.arg(&d_u64);
        // SAFETY: `validate_cuda_launch_shape` verified `n_states` and `dim` fit in `u32`,
        // `n_states * dim` fits in `usize` and `u64`, `d_states` has length `n_states * dim`,
        // and `d_out` has length `n_states`; the kernel computes 64-bit unsigned offsets
        // `(size_t)idx * (size_t)dim` and guards `idx < n_states`.
        unsafe {
            builder.launch(cfg).map_err(|e| GpuError::CudaDriverError {
                message: e.to_string(),
            })?;
        }

        stream
            .clone_dtoh(&d_out)
            .map_err(|e| GpuError::CudaDriverError {
                message: e.to_string(),
            })
    }
}
