//! True coalesced Structure-of-Arrays (`[dim, stride]`) particle buffer.

use numenomics_core::plan::ExecutionDevice;

use crate::device::{BatchedDeviceBuffer, BufferDtype, GpuError};

use super::DEFAULT_WARP_ALIGN;

// ============================================================================
// 1. True Coalesced SoA Particle Buffer (`[dim, stride]`)
// ============================================================================

/// Contiguous Structure-of-Arrays (SoA) particle buffer with warp-aligned stride.
///
/// Layout is `[dim, stride]` where `stride = ceil(n_particles / warp_align) * warp_align`,
/// so element `(coord, particle)` lives at flat index `coord * stride + particle`.
/// Adjacent GPU threads (particles `p, p+1, ..., p+31`) read contiguous memory addresses
/// for every coordinate `coord`, achieving 100% coalesced warp transactions.
#[derive(Clone, Debug, PartialEq)]
pub struct SoaParticleBuffer {
    dim: usize,
    n_particles: usize,
    warp_align: usize,
    stride: usize,
    data: Vec<f64>,
}

impl SoaParticleBuffer {
    /// Allocate a zero-initialized `[dim, stride]` SoA buffer aligned to `warp_align`.
    ///
    /// # Errors
    /// Returns [`GpuError::ZeroSizedBuffer`] if `dim == 0` or `n_particles == 0`,
    /// [`GpuError::InvalidLaunchShape`] if `warp_align == 0`, or
    /// [`GpuError::LaunchDimensionOverflow`] if `dim * stride` overflows `usize`.
    pub fn new(dim: usize, n_particles: usize, warp_align: usize) -> Result<Self, GpuError> {
        if dim == 0 || n_particles == 0 {
            return Err(GpuError::ZeroSizedBuffer {
                batch_size: n_particles,
                dim,
            });
        }
        if warp_align == 0 {
            return Err(GpuError::InvalidLaunchShape(
                "warp_align must be >= 1".to_owned(),
            ));
        }
        let stride = numenomics_kernels::soa_index::padded_stride(n_particles, warp_align)
            .ok_or_else(|| GpuError::LaunchDimensionOverflow {
                detail: format!(
                    "stride alignment overflows usize (n={n_particles}, align={warp_align})"
                ),
            })?;
        let total_len = numenomics_kernels::soa_index::total_len(dim, stride).ok_or_else(|| {
            GpuError::LaunchDimensionOverflow {
                detail: format!("dim * stride overflows usize ({dim} * {stride})"),
            }
        })?;
        let byte_len = total_len
            .checked_mul(core::mem::size_of::<f64>())
            .filter(|&b| b <= isize::MAX.cast_unsigned())
            .ok_or_else(|| GpuError::LaunchDimensionOverflow {
                detail: format!("SoA buffer byte size overflows isize::MAX (elements={total_len})"),
            })?;
        let mut data = Vec::new();
        data.try_reserve_exact(total_len)
            .map_err(|_| GpuError::LaunchDimensionOverflow {
                detail: format!("SoA buffer allocation failed ({byte_len} bytes)"),
            })?;
        data.resize(total_len, 0.0);
        Ok(Self {
            dim,
            n_particles,
            warp_align,
            stride,
            data,
        })
    }

    /// Allocate a zero-initialized SoA buffer with [`DEFAULT_WARP_ALIGN`] (32).
    ///
    /// # Errors
    /// Propagates validation errors from [`Self::new`].
    pub fn with_default_align(dim: usize, n_particles: usize) -> Result<Self, GpuError> {
        Self::new(dim, n_particles, DEFAULT_WARP_ALIGN)
    }

    /// Construct a coalesced SoA buffer by transposing a row-major `[n_particles, dim]` AoS slice.
    ///
    /// # Errors
    /// Returns [`GpuError::ShapeMismatch`] if `aos.len() != n_particles * dim`.
    pub fn from_aos(
        aos: &[f64],
        n_particles: usize,
        dim: usize,
        warp_align: usize,
    ) -> Result<Self, GpuError> {
        let mut buf = Self::new(dim, n_particles, warp_align)?;
        let expected =
            n_particles
                .checked_mul(dim)
                .ok_or_else(|| GpuError::LaunchDimensionOverflow {
                    detail: format!("n_particles * dim overflows usize ({n_particles} * {dim})"),
                })?;
        if aos.len() != expected {
            return Err(GpuError::ShapeMismatch {
                expected,
                actual: aos.len(),
            });
        }
        for p in 0..n_particles {
            let row_base = p * dim;
            for d in 0..dim {
                buf.data[d * buf.stride + p] = aos[row_base + d];
            }
        }
        Ok(buf)
    }

    /// Transpose this SoA buffer back to a contiguous row-major `[n_particles, dim]` AoS vector.
    #[must_use]
    pub fn to_aos(&self) -> Vec<f64> {
        let mut aos = vec![0.0; self.n_particles * self.dim];
        for p in 0..self.n_particles {
            let row_base = p * self.dim;
            for d in 0..self.dim {
                aos[row_base + d] = self.data[d * self.stride + p];
            }
        }
        aos
    }

    /// Convert from an existing v0.2 row-major [`BatchedDeviceBuffer`] into SoA layout.
    ///
    /// # Errors
    /// Propagates shape or allocation errors.
    pub fn from_batched_device_buffer(
        buf: &BatchedDeviceBuffer,
        warp_align: usize,
    ) -> Result<Self, GpuError> {
        let n = buf.batch_size();
        let d = buf.dim();
        let mut soa = Self::new(d, n, warp_align)?;
        let mut row = vec![0.0; d];
        for p in 0..n {
            buf.read_row_f64(p, &mut row)?;
            for (coord, &val) in row.iter().enumerate() {
                soa.data[coord * soa.stride + p] = val;
            }
        }
        Ok(soa)
    }

    /// Convert back to a row-major `Fp64` [`BatchedDeviceBuffer`] on `device`.
    ///
    /// # Errors
    /// Returns precision-guard or shape errors if `device` rejects `Fp64`.
    pub fn to_batched_device_buffer(
        &self,
        device: ExecutionDevice,
    ) -> Result<BatchedDeviceBuffer, GpuError> {
        let mut out =
            BatchedDeviceBuffer::new(device, self.n_particles, self.dim, BufferDtype::Fp64)?;
        let mut row = vec![0.0; self.dim];
        for p in 0..self.n_particles {
            for (coord, slot) in row.iter_mut().enumerate() {
                *slot = self.data[coord * self.stride + p];
            }
            out.write_row_f64(p, &row)?;
        }
        Ok(out)
    }

    /// Parameter dimension (`dim`).
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Active particle count (`n_particles`).
    #[must_use]
    pub const fn n_particles(&self) -> usize {
        self.n_particles
    }

    /// Configured warp alignment (`warp_align`).
    #[must_use]
    pub const fn warp_align(&self) -> usize {
        self.warp_align
    }

    /// Warp-aligned stride per coordinate (`stride >= n_particles`, `stride % warp_align == 0`).
    #[must_use]
    pub const fn stride(&self) -> usize {
        self.stride
    }

    /// Total backing element count `dim * stride`.
    #[must_use]
    pub const fn backing_len(&self) -> usize {
        self.dim * self.stride
    }

    /// Total backing memory footprint in bytes (`dim * stride * 8`).
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.backing_len() * core::mem::size_of::<f64>()
    }

    /// Coalesced flat index `coord * stride + particle`.
    #[inline]
    #[must_use]
    pub const fn index(&self, coord: usize, particle: usize) -> usize {
        numenomics_kernels::soa_index::flat_index(coord, self.stride, particle)
    }

    /// Read element `(coord, particle)`.
    #[inline]
    #[must_use]
    pub fn get(&self, coord: usize, particle: usize) -> f64 {
        debug_assert!(coord < self.dim && particle < self.n_particles);
        self.data[coord * self.stride + particle]
    }

    /// Write element `(coord, particle)`.
    #[inline]
    pub fn set(&mut self, coord: usize, particle: usize, value: f64) {
        debug_assert!(coord < self.dim && particle < self.n_particles);
        self.data[coord * self.stride + particle] = value;
    }

    /// Contiguous slice of all active particles for coordinate `coord` (`len == n_particles`).
    #[inline]
    #[must_use]
    pub fn coord_slice(&self, coord: usize) -> &[f64] {
        let start = coord * self.stride;
        &self.data[start..start + self.n_particles]
    }

    /// Mutable contiguous slice of all active particles for coordinate `coord`.
    #[inline]
    #[must_use]
    pub fn coord_slice_mut(&mut self, coord: usize) -> &mut [f64] {
        let start = coord * self.stride;
        &mut self.data[start..start + self.n_particles]
    }

    /// Full warp-aligned slice for coordinate `coord` (`len == stride`).
    #[inline]
    #[must_use]
    pub fn coord_padded_slice(&self, coord: usize) -> &[f64] {
        let start = coord * self.stride;
        &self.data[start..start + self.stride]
    }

    /// Full raw backing slice (`len == dim * stride`).
    #[inline]
    #[must_use]
    pub fn raw_slice(&self) -> &[f64] {
        &self.data
    }

    /// Mutable raw backing slice (`len == dim * stride`).
    #[inline]
    #[must_use]
    pub fn raw_slice_mut(&mut self) -> &mut [f64] {
        &mut self.data
    }

    /// Gather all coordinates of `particle` into `dst` (`dst.len() == dim`).
    ///
    /// # Errors
    /// Returns [`GpuError::RowOutOfBounds`] or [`GpuError::ShapeMismatch`].
    pub fn read_particle(&self, particle: usize, dst: &mut [f64]) -> Result<(), GpuError> {
        if particle >= self.n_particles {
            return Err(GpuError::RowOutOfBounds {
                row: particle,
                batch_size: self.n_particles,
            });
        }
        if dst.len() != self.dim {
            return Err(GpuError::ShapeMismatch {
                expected: self.dim,
                actual: dst.len(),
            });
        }
        for (coord, out) in dst.iter_mut().enumerate() {
            *out = self.data[coord * self.stride + particle];
        }
        Ok(())
    }

    /// Scatter `src` (`src.len() == dim`) into `particle`.
    ///
    /// # Errors
    /// Returns [`GpuError::RowOutOfBounds`] or [`GpuError::ShapeMismatch`].
    pub fn write_particle(&mut self, particle: usize, src: &[f64]) -> Result<(), GpuError> {
        if particle >= self.n_particles {
            return Err(GpuError::RowOutOfBounds {
                row: particle,
                batch_size: self.n_particles,
            });
        }
        if src.len() != self.dim {
            return Err(GpuError::ShapeMismatch {
                expected: self.dim,
                actual: src.len(),
            });
        }
        for (coord, &val) in src.iter().enumerate() {
            self.data[coord * self.stride + particle] = val;
        }
        Ok(())
    }

    /// Project the `[dim, stride]` SoA buffer to `f32` preserving exact warp alignment
    /// (for mixed-precision GPU inner force evaluation).
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn to_f32_soa(&self) -> Vec<f32> {
        self.data.iter().map(|&x| x as f32).collect()
    }

    /// Copy the `[dim, stride]` buffer into an existing `f32` SoA slice without allocating.
    #[allow(clippy::cast_possible_truncation)]
    pub fn write_f32_soa_into(&self, dst: &mut [f32]) {
        debug_assert_eq!(dst.len(), self.data.len());
        for (o, &x) in dst.iter_mut().zip(self.data.iter()) {
            *o = x as f32;
        }
    }

    /// Compute per-coordinate ensemble mean across all `n_particles`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn coord_means(&self) -> Vec<f64> {
        let inv_n = 1.0 / (self.n_particles as f64);
        (0..self.dim)
            .map(|d| self.coord_slice(d).iter().sum::<f64>() * inv_n)
            .collect()
    }

    /// Compute per-coordinate population variance across all `n_particles`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn coord_vars(&self) -> Vec<f64> {
        let means = self.coord_means();
        let inv_n = 1.0 / (self.n_particles as f64);
        (0..self.dim)
            .map(|d| {
                let mu = means[d];
                self.coord_slice(d)
                    .iter()
                    .map(|&x| {
                        let diff = x - mu;
                        diff * diff
                    })
                    .sum::<f64>()
                    * inv_n
            })
            .collect()
    }
}
