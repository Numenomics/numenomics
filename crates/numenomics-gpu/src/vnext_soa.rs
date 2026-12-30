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

use core::cell::UnsafeCell;
use core::f64::consts::PI;
use core::fmt;
use core::ops::{Add, Deref, DerefMut, Div, Mul, Neg, Sub};
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use numenomics_core::plan::ExecutionDevice;
use numenomics_core::rng::{PhaseDomain, Philox4x32, Substream};
use numenomics_core::special::{HALF_LN_2PI, log_sum_exp};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::device::{BatchedDeviceBuffer, BufferDtype, GpuError};

/// Default GPU warp alignment (NVIDIA warp width = 32; AMD wavefront = 64).
pub const DEFAULT_WARP_ALIGN: usize = 32;

/// Minimum scalar element count (`dim * n_particles`) before fanning out standalone
/// CPU SoA target evaluations across Rayon threads (avoids nested Rayon oversubscription
/// inside tiled/chunked parallel kernels and keeps small batches barrier-free).
/// Under Miri, Rayon's `crossbeam-epoch` dependency hits an upstream Stacked Borrows
/// incompatibility, so Rayon dispatch is disabled under `cfg(miri)`.
#[cfg(not(miri))]
const SOA_PAR_ELEM_THRESHOLD: usize = 131_072;
#[cfg(miri)]
const SOA_PAR_ELEM_THRESHOLD: usize = usize::MAX;

/// Minimum scalar normal draws (`dim * n_particles`) before parallelizing Philox RNG.
#[cfg(not(miri))]
const SOA_PAR_RNG_THRESHOLD: usize = 4_096;
#[cfg(miri)]
const SOA_PAR_RNG_THRESHOLD: usize = usize::MAX;

/// Contiguous particle chunk width for parallel `p`-chunked / `coord`-ordered reductions
/// (64 `f64`s = 512 B, keeping per-thread accumulators L1-resident while preserving exact
/// `coord = 0..dim` floating-point summation order).
const SOA_PARTICLE_CHUNK: usize = 64;

/// IEEE-754 binary32 unit roundoff `2^-24`.
pub const F32_UNIT_ROUNDOFF: f64 = 5.960_464_477_539_063e-8;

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

// ============================================================================
// 2. Lock-Free Atomic-Bitmap Per-Slot Scratch Pool
// ============================================================================

/// Telemetry snapshot from [`ScratchSlotPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScratchPoolStats {
    /// Total number of pre-allocated slots in the pool.
    pub capacity: usize,
    /// Number of pre-allocated slots currently checked out.
    pub in_flight: usize,
    /// Peak concurrent pre-allocated slots checked out simultaneously.
    pub peak_in_flight: usize,
    /// Cumulative successful lock-free checkouts from the pre-allocated pool.
    pub total_checkouts: usize,
    /// Number of times all pre-allocated slots were busy (overflow or `try_acquire` miss).
    pub exhaustions: usize,
}

/// Lock-free pre-allocated scratch slot pool using an atomic availability bitmap.
///
/// Unlike v0.2's `Mutex<VulkanCascadeScratch>` (which blocked all concurrent threads across
/// `device.poll(wait)`), [`ScratchSlotPool`] performs a wait-free/lock-free atomic bit-claim
/// (`fetch_or` with `Acquire` ordering) and immediately hands out an exclusive
/// [`ScratchSlotGuard`] — holding **zero locks** during GPU staging, command submission,
/// polling, or readback. Dropping the guard atomically clears the bit (`Release` ordering).
pub struct ScratchSlotPool<T> {
    capacity: usize,
    slots: Box<[UnsafeCell<T>]>,
    bitmap: Box<[AtomicU64]>,
    cursor: AtomicUsize,
    in_flight: AtomicUsize,
    peak_in_flight: AtomicUsize,
    total_checkouts: AtomicUsize,
    exhaustions: AtomicUsize,
}

// SAFETY: `ScratchSlotPool<T>` only grants `&mut T` access to a slot after atomically
// transitioning its bitmap bit from `0 -> 1` with `Acquire` ordering, and restores the bit
// `1 -> 0` with `Release` ordering when the guard drops. Therefore, at most one thread can
// ever access a given `T` at any instant, so sharing `&ScratchSlotPool<T>` across threads
// is sound whenever `T: Send`.
unsafe impl<T: Send> Sync for ScratchSlotPool<T> {}
// SAFETY: Owning a `ScratchSlotPool<T>` can be moved across threads whenever `T: Send`.
unsafe impl<T: Send> Send for ScratchSlotPool<T> {}

impl<T> fmt::Debug for ScratchSlotPool<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = self.stats();
        f.debug_struct("ScratchSlotPool")
            .field("capacity", &s.capacity)
            .field("in_flight", &s.in_flight)
            .field("peak_in_flight", &s.peak_in_flight)
            .field("total_checkouts", &s.total_checkouts)
            .field("exhaustions", &s.exhaustions)
            .finish()
    }
}

impl<T> ScratchSlotPool<T> {
    /// Pre-allocate `capacity` scratch slots using `init(slot_index)`.
    ///
    /// # Panics
    /// Panics if `capacity == 0`.
    #[must_use]
    pub fn new(capacity: usize, mut init: impl FnMut(usize) -> T) -> Self {
        assert!(capacity > 0, "ScratchSlotPool capacity must be >= 1");
        let slots: Vec<UnsafeCell<T>> = (0..capacity).map(|i| UnsafeCell::new(init(i))).collect();
        let n_words = numenomics_kernels::slot_pool::n_words(capacity);
        let bitmap: Vec<AtomicU64> = (0..n_words).map(|_| AtomicU64::new(0)).collect();
        Self {
            capacity,
            slots: slots.into_boxed_slice(),
            bitmap: bitmap.into_boxed_slice(),
            cursor: AtomicUsize::new(0),
            in_flight: AtomicUsize::new(0),
            peak_in_flight: AtomicUsize::new(0),
            total_checkouts: AtomicUsize::new(0),
            exhaustions: AtomicUsize::new(0),
        }
    }

    /// Pre-allocated slot capacity.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Snapshot current lock-free telemetry counters.
    #[must_use]
    pub fn stats(&self) -> ScratchPoolStats {
        ScratchPoolStats {
            capacity: self.capacity,
            in_flight: self.in_flight.load(Ordering::Relaxed),
            peak_in_flight: self.peak_in_flight.load(Ordering::Relaxed),
            total_checkouts: self.total_checkouts.load(Ordering::Relaxed),
            exhaustions: self.exhaustions.load(Ordering::Relaxed),
        }
    }

    /// Lock-free non-blocking checkout of an idle pre-allocated slot.
    ///
    /// Returns `None` if every pre-allocated slot is currently in flight.
    #[must_use]
    pub fn try_acquire(&self) -> Option<ScratchSlotGuard<'_, T>> {
        let n_words = self.bitmap.len();
        let start_word = self.cursor.fetch_add(1, Ordering::Relaxed) % n_words;

        for offset in 0..n_words {
            let word_idx = (start_word + offset) % n_words;
            let valid_bits = (self.capacity - word_idx * 64).min(64);
            let valid_mask = if valid_bits == 64 {
                u64::MAX
            } else {
                (1_u64 << valid_bits) - 1
            };

            let word = &self.bitmap[word_idx];
            loop {
                let current = word.load(Ordering::Relaxed);
                let free = (!current) & valid_mask;
                if free == 0 {
                    break;
                }
                let slot_idx = numenomics_kernels::slot_pool::acquire_slot_index(
                    self.capacity,
                    word_idx,
                    current,
                );
                let bit = slot_idx - word_idx * 64;
                let mask = numenomics_kernels::slot_pool::claim_mask(bit);
                let prev = word.fetch_or(mask, Ordering::Acquire);
                if (prev & mask) == 0 {
                    let now = self.in_flight.fetch_add(1, Ordering::Relaxed) + 1;
                    self.peak_in_flight.fetch_max(now, Ordering::Relaxed);
                    self.total_checkouts.fetch_add(1, Ordering::Relaxed);
                    return Some(ScratchSlotGuard {
                        pool: self,
                        inner: SlotOwnership::Pooled(slot_idx),
                    });
                }
            }
        }

        self.exhaustions.fetch_add(1, Ordering::Relaxed);
        None
    }

    /// Acquire a pre-allocated slot lock-free, or construct an ephemeral overflow slot via
    /// `fallback` if all pre-allocated slots are busy (guaranteeing zero blocking/deadlocks).
    #[must_use]
    pub fn acquire_or_overflow(&self, fallback: impl FnOnce() -> T) -> ScratchSlotGuard<'_, T> {
        if let Some(guard) = self.try_acquire() {
            guard
        } else {
            ScratchSlotGuard {
                pool: self,
                inner: SlotOwnership::Overflow(Box::new(fallback())),
            }
        }
    }

    fn release_slot(&self, slot_idx: usize) {
        let word_idx = numenomics_kernels::slot_pool::release_word(slot_idx);
        let bit = numenomics_kernels::slot_pool::release_bit(slot_idx);
        let mask = numenomics_kernels::slot_pool::release_mask(bit);
        self.in_flight.fetch_sub(1, Ordering::Relaxed);
        self.bitmap[word_idx].fetch_and(mask, Ordering::Release);
    }
}

enum SlotOwnership<T> {
    Pooled(usize),
    Overflow(Box<T>),
}

/// Exclusive RAII guard for a slot checked out from [`ScratchSlotPool`].
///
/// Holds no lock; dropping releases the slot's atomic bitmap bit with `Release` ordering.
pub struct ScratchSlotGuard<'a, T> {
    pool: &'a ScratchSlotPool<T>,
    inner: SlotOwnership<T>,
}

impl<T: fmt::Debug> fmt::Debug for ScratchSlotGuard<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScratchSlotGuard")
            .field("is_pooled", &self.is_pooled())
            .field("slot_index", &self.slot_index())
            .field("value", &**self)
            .finish()
    }
}

impl<T> ScratchSlotGuard<'_, T> {
    /// Returns `true` if this guard owns a pre-allocated pooled slot (vs. an overflow slot).
    #[must_use]
    pub const fn is_pooled(&self) -> bool {
        matches!(self.inner, SlotOwnership::Pooled(_))
    }

    /// Returns the pre-allocated slot index, or `None` for an overflow slot.
    #[must_use]
    pub const fn slot_index(&self) -> Option<usize> {
        match self.inner {
            SlotOwnership::Pooled(idx) => Some(idx),
            SlotOwnership::Overflow(_) => None,
        }
    }
}

impl<T> Deref for ScratchSlotGuard<'_, T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        match &self.inner {
            SlotOwnership::Pooled(idx) => {
                // SAFETY: `ScratchSlotPool::try_acquire` atomically claimed bit `idx` with
                // `Acquire` ordering, ensuring exclusive access until `Drop` releases it.
                unsafe { &*self.pool.slots[*idx].get() }
            }
            SlotOwnership::Overflow(b) => b,
        }
    }
}

impl<T> DerefMut for ScratchSlotGuard<'_, T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        match &mut self.inner {
            SlotOwnership::Pooled(idx) => {
                // SAFETY: `ScratchSlotPool::try_acquire` atomically claimed bit `idx` with
                // `Acquire` ordering, and `&mut self` guarantees no other reference exists.
                unsafe { &mut *self.pool.slots[*idx].get() }
            }
            SlotOwnership::Overflow(b) => b,
        }
    }
}

impl<T> Drop for ScratchSlotGuard<'_, T> {
    fn drop(&mut self) {
        if let SlotOwnership::Pooled(idx) = self.inner {
            self.pool.release_slot(idx);
        }
    }
}

// ============================================================================
// 3. Dekker Double-Float (`vec2<f32>`) & Zero-Magic-Number Precision Gate
// ============================================================================

/// Portable Dekker double-float (`hi + lo` of two IEEE-754 `f32` values, ~48-bit significand,
/// `<= 1e-14` relative error vs `f64`).
///
/// Mirrors the WGSL `vec2<f32>` double-float arithmetic in [`PERSISTENT_CHEES_HMC_SOA_WGSL`],
/// enabling exact Hamiltonian Metropolis–Hastings energy verification even on GPUs and
/// WebGPU adapters without `SHADER_F64`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DoubleFloat {
    /// Leading `f32` component.
    pub hi: f32,
    /// Trailing error-compensation `f32` component (`|lo| <= 0.5 * ulp(hi)`).
    pub lo: f32,
}

impl DoubleFloat {
    /// Zero in double-float representation.
    pub const ZERO: Self = Self { hi: 0.0, lo: 0.0 };

    /// Construct a [`DoubleFloat`] from an `f64` by splitting into `hi + lo`.
    ///
    /// Note: [`DoubleFloat`] (`f32` + `f32`) carries 48 bits of significand precision (`24 + 24`),
    /// so `from_f64` truncates the trailing 5 bits of a 53-bit `f64` input. Host CPU code with
    /// native `f64` values should compute directly in `f64`; [`DoubleFloat`] is intended for
    /// `f32`-only WGSL shaders and double-float unit tests.
    #[inline]
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn from_f64(x: f64) -> Self {
        let hi = x as f32;
        let lo = (x - f64::from(hi)) as f32;
        Self { hi, lo }
    }

    /// Construct a [`DoubleFloat`] from an exact `f32`.
    #[inline]
    #[must_use]
    pub const fn from_f32(x: f32) -> Self {
        Self { hi: x, lo: 0.0 }
    }

    /// Convert back to `f64` (`f64::from(hi) + f64::from(lo)`).
    #[inline]
    #[must_use]
    pub fn to_f64(self) -> f64 {
        f64::from(self.hi) + f64::from(self.lo)
    }

    /// Dekker fast two-sum (assumes `|a| >= |b|`).
    #[inline]
    #[must_use]
    pub fn quick_two_sum(a: f32, b: f32) -> Self {
        let s = a + b;
        let e = b - (s - a);
        Self { hi: s, lo: e }
    }

    /// Knuth error-free two-sum (no magnitude assumption).
    #[inline]
    #[must_use]
    pub fn two_sum(lhs: f32, rhs: f32) -> Self {
        let sum = lhs + rhs;
        let virt = sum - lhs;
        let err = (lhs - (sum - virt)) + (rhs - virt);
        Self { hi: sum, lo: err }
    }

    /// Veltkamp 12-bit split of an `f32` (`4097 = 2^12 + 1`) for FMA-free exact `two_prod`,
    /// bit-compatible with portable WGSL shaders.
    #[inline]
    #[must_use]
    fn split_f32(a: f32) -> (f32, f32) {
        const SPLIT: f32 = 4097.0;
        let c = SPLIT * a;
        let a_hi = c - (c - a);
        let a_lo = a - a_hi;
        (a_hi, a_lo)
    }

    /// Exact error-free product of two `f32` values using Veltkamp-Dekker splitting.
    #[inline]
    #[must_use]
    pub fn two_prod(lhs: f32, rhs: f32) -> Self {
        let prod = lhs * rhs;
        // A split can overflow even for a finite product. Scale the
        // larger operand *and the rounded product* by an exact power of
        // two. Undo the scaling only on the residual: the rounded high
        // half of MAX itself would overflow when scaled back.
        let (mut a, mut b) = (lhs, rhs);
        let mut scale = 1.0;
        if lhs.abs().max(rhs.abs()) >= f32::MAX / 4097.0 || prod.abs() > f32::MAX / 2.0 {
            scale = 8192.0;
            if lhs.abs() >= rhs.abs() {
                a /= scale;
            } else {
                b /= scale;
            }
        }
        let (a_hi, a_lo) = Self::split_f32(a);
        let (b_hi, b_lo) = Self::split_f32(b);
        let err = ((a_hi * b_hi - prod / scale) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
        Self {
            hi: prod,
            lo: err * scale,
        }
    }

    /// Dekker double-float strict comparison `self < rhs` mirroring WGSL `df_lt`.
    #[inline]
    #[must_use]
    pub fn lt(self, rhs: Self) -> bool {
        let d = self - rhs;
        d.hi < 0.0 || (d.hi == 0.0 && d.lo < 0.0)
    }
}

impl Neg for DoubleFloat {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        Self {
            hi: -self.hi,
            lo: -self.lo,
        }
    }
}

impl Add for DoubleFloat {
    type Output = Self;

    /// Dekker double-float addition (`|a| >= |b|` precondition on internal `quick_two_sum`).
    ///
    /// `two_sum(self.hi, rhs.hi)` guarantees `|sum.hi| >= |sum.lo|`, and the trailing
    /// `quick_two_sum` steps carry an `O(2^-48)` error bound when `sum.lo + tail.hi` approaches
    /// cancellation or violates `|a| >= |b|` before renormalization.
    #[inline]
    fn add(self, rhs: Self) -> Self {
        let sum = Self::two_sum(self.hi, rhs.hi);
        let tail = Self::two_sum(self.lo, rhs.lo);
        let mid = Self::quick_two_sum(sum.hi, sum.lo + tail.hi);
        Self::quick_two_sum(mid.hi, mid.lo + tail.lo)
    }
}

impl Sub for DoubleFloat {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self + (-rhs)
    }
}

impl Mul for DoubleFloat {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let prod = Self::two_prod(self.hi, rhs.hi);
        let err = prod.lo + (self.hi * rhs.lo + self.lo * rhs.hi);
        Self::quick_two_sum(prod.hi, err)
    }
}

impl Div for DoubleFloat {
    type Output = Self;

    #[inline]
    fn div(self, rhs: Self) -> Self {
        let q1 = self.hi / rhs.hi;
        let r1 = self - rhs * Self::from_f32(q1);
        let q2 = r1.hi / rhs.hi;
        let r2 = r1 - rhs * Self::from_f32(q2);
        let q3 = r2.hi / rhs.hi;
        let lead = Self::quick_two_sum(q1, q2);
        lead + Self::from_f32(q3)
    }
}

/// Zero-magic-number §4 law gating mixed-precision `f32` inner leapfrog forces.
///
/// Allows `f32` forces **if and only if** the predicted roundoff energy error is strictly
/// smaller than the tuned integrator energy error (`pred_roundoff_err < integrator_err`).
/// Hamiltonian Metropolis–Hastings verification always stays in `f64` or [`DoubleFloat`].
#[inline]
#[must_use]
pub fn allow_f32_forces(pred_roundoff_err: f64, integrator_err: f64) -> bool {
    pred_roundoff_err.is_finite()
        && integrator_err.is_finite()
        && pred_roundoff_err >= 0.0
        && integrator_err > 0.0
        && pred_roundoff_err < integrator_err
}

/// Predict Hamiltonian energy roundoff error from using `f32` forces over `n_leapfrog`
/// steps of size `step_size` in `dim` dimensions with RMS gradient norm `grad_rms`.
///
/// Formula: `u_f32 * sqrt(dim) * sqrt(n_leapfrog) * step_size * grad_rms`.
#[inline]
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn estimate_f32_roundoff_energy_err(
    dim: usize,
    n_leapfrog: usize,
    step_size: f64,
    grad_rms: f64,
) -> f64 {
    F32_UNIT_ROUNDOFF
        * (dim as f64).sqrt()
        * (n_leapfrog as f64).sqrt()
        * step_size.abs()
        * grad_rms.abs()
}

/// Precision policy for inner leapfrog force evaluation in [`run_persistent_chees_hmc_soa`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum ForcePrecisionMode {
    /// Full `f64` forces and `f64` Hamiltonian Metropolis–Hastings verification.
    Fp64,
    /// `f32` inner leapfrog forces + Dekker [`DoubleFloat`] Hamiltonian MH verification.
    MixedFp32ForcesDoubleFloatMh,
    /// Automatic §4 zero-magic-number gate: uses `f32` forces iff
    /// [`allow_f32_forces`]`(pred_roundoff_err, integrator_err_budget)` is true.
    Auto {
        /// Tuned symplectic integrator energy error budget `E[|Delta H_integrator|]`.
        integrator_err_budget: f64,
    },
}

// ============================================================================
// 4. Validated Portable WGSL Mega-Kernels (SoA + Philox-4x32-10 + Dekker DF)
// ============================================================================

/// Single source of truth for the production WGSL Dekker double-float (`vec2<f32>`)
/// definitions shared verbatim between [`PERSISTENT_CHEES_HMC_SOA_WGSL`] and
/// [`DEKKER_DF_PROBE_WGSL`] (zero copy-paste drift).
macro_rules! wgsl_dekker_df_defs {
    () => {
        r"
// Dekker double-float (vec2<f32>: x = hi, y = lo) for exact MH energy verification.
fn df_quick_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = a + b;
    let e = b - (s - a);
    return vec2<f32>(s, e);
}

fn df_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = a + b;
    let v = s - a;
    let e = (a - (s - v)) + (b - v);
    return vec2<f32>(s, e);
}

fn df_two_prod(lhs: f32, rhs: f32) -> vec2<f32> {
    let p = lhs * rhs;
    var a = lhs;
    var b = rhs;
    var scale = 1.0f;
    if (max(abs(lhs), abs(rhs)) >= 8.3056465e34f || abs(p) > 1.7014117e38f) {
        scale = 8192.0f;
        if (abs(lhs) >= abs(rhs)) {
            a = a / scale;
        } else {
            b = b / scale;
        }
    }
    let c_a = 4097.0f * a;
    let a_hi = c_a - (c_a - a);
    let a_lo = a - a_hi;
    let c_b = 4097.0f * b;
    let b_hi = c_b - (c_b - b);
    let b_lo = b - b_hi;
    let err = ((a_hi * b_hi - p / scale) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
    return vec2<f32>(p, err * scale);
}

// Dekker double-float addition: internal `df_quick_two_sum(a, b)` requires `|a| >= |b|`;
// carries an `O(2^-48)` error bound under near-cancellation.
fn df_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let s = df_two_sum(a.x, b.x);
    let t = df_two_sum(a.y, b.y);
    let c = df_quick_two_sum(s.x, s.y + t.x);
    return df_quick_two_sum(c.x, c.y + t.y);
}

fn df_sub(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return df_add(a, vec2<f32>(-b.x, -b.y));
}

fn df_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let p = df_two_prod(a.x, b.x);
    let err = p.y + (a.x * b.y + a.y * b.x);
    return df_quick_two_sum(p.x, err);
}

// Dekker double-float strict comparison `a < b` with `O(2^-48)` error bound (never collapses to f32).
// Exact comparison holds when `|a - b|` exceeds the `df_sub` rounding error, or on single-`f32` inputs.
fn df_lt(a: vec2<f32>, b: vec2<f32>) -> bool {
    let d = df_sub(a, b);
    return (d.x < 0.0f) || (d.x == 0.0f && d.y < 0.0f);
}
"
    };
}

/// Shared WGSL Dekker double-float (`vec2<f32>`) helper definitions used verbatim by both
/// [`PERSISTENT_CHEES_HMC_SOA_WGSL`] and [`DEKKER_DF_PROBE_WGSL`].
pub const WGSL_DEKKER_DF_DEFS: &str = wgsl_dekker_df_defs!();

/// Minimal WGSL compute shader probing the exact production [`WGSL_DEKKER_DF_DEFS`]
/// (`df_quick_two_sum`, `df_two_sum`, `df_two_prod`, `df_add`, `df_sub`, `df_mul`, `df_lt`)
/// on runtime storage-buffer inputs so shader compilers (WGSL/SPIR-V/Metal/DXC) cannot
/// constant-fold operands (WGSL §15.7 / Jeannerod & Zimmermann ARITH 2025, hal-04875749).
pub const DEKKER_DF_PROBE_WGSL: &str = concat!(
    wgsl_dekker_df_defs!(),
    r"
struct DfProbeCase {
    op: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    a_hi: f32,
    a_lo: f32,
    b_hi: f32,
    b_lo: f32,
}

struct DfProbeOut {
    hi: f32,
    lo: f32,
}

@group(0) @binding(0) var<storage, read> cases: array<DfProbeCase>;
@group(0) @binding(1) var<storage, read_write> outputs: array<DfProbeOut>;

@compute @workgroup_size(64)
fn dekker_df_probe(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= arrayLength(&cases)) {
        return;
    }
    let c = cases[idx];
    let a = vec2<f32>(c.a_hi, c.a_lo);
    let b = vec2<f32>(c.b_hi, c.b_lo);
    var res = vec2<f32>(0.0f, 0.0f);
    if (c.op == 0u) {
        res = df_two_sum(c.a_hi, c.b_hi);
    } else if (c.op == 1u) {
        res = df_two_prod(c.a_hi, c.b_hi);
    } else if (c.op == 2u) {
        res = df_add(a, b);
    } else if (c.op == 3u) {
        res = df_sub(a, b);
    } else if (c.op == 4u) {
        res = df_mul(a, b);
    } else if (c.op == 5u) {
        res = df_quick_two_sum(c.a_hi, c.b_hi);
    } else if (c.op == 6u) {
        let lt = df_lt(a, b);
        res = vec2<f32>(select(0.0f, 1.0f, lt), 0.0f);
    }
    outputs[idx] = DfProbeOut(res.x, res.y);
}
"
);

/// **WGSL Mega-Kernel 1:** Persistent multi-step branchless ChEES-HMC in coalesced SoA
/// layout (`[dim, stride]`), with counter-based `Philox-4x32-10` RNG, partial momentum
/// refreshment, `f32` inner leapfrog forces, target-kind dispatch (diagonal anisotropic
/// Gaussian & coupled-pair hybrid Rosenbrock), and exact Dekker double-float (`vec2<f32>`)
/// Hamiltonian energy difference + Metropolis–Hastings comparison (no `f32` accept/reject).
/// Zero per-step host readback, zero `var<workgroup>` arrays (Vulkan 1.3 `spirv-val` compatible).
pub const PERSISTENT_CHEES_HMC_SOA_WGSL: &str = concat!(
    r"
struct HmcParams {
    n_particles: u32,
    dim: u32,
    stride: u32,
    n_steps: u32,
    n_leapfrog: u32,
    key0: u32,
    key1: u32,
    step_offset_lo: u32,
    step_size: f32,
    rho: f32,
    sqrt_one_minus_rho2: f32,
    halton_jitter: u32,
    target_kind: u32,
    param_a: f32,
    param_b: f32,
    step_offset_hi: u32,
}

@group(0) @binding(0) var<uniform> params: HmcParams;
@group(0) @binding(1) var<storage, read_write> q_soa: array<f32>;
@group(0) @binding(2) var<storage, read_write> p_soa: array<f32>;
@group(0) @binding(3) var<storage, read> target_mean: array<f32>;
@group(0) @binding(4) var<storage, read> target_inv_var: array<f32>;
@group(0) @binding(5) var<storage, read> inv_mass: array<f32>;
@group(0) @binding(6) var<storage, read_write> accept_counts: array<u32>; // [0..n]: accepts, [n..2*n]: divergences
@group(0) @binding(7) var<storage, read_write> q_prop_soa: array<f32>;
@group(0) @binding(8) var<storage, read_write> p_prop_soa: array<f32>;

// Exact 32x32 -> 64-bit unsigned multiply returning (lo, hi) in pure WGSL.
fn mul_u32_wide(a: u32, b: u32) -> vec2<u32> {
    let a_lo = a & 0xFFFFu;
    let a_hi = a >> 16u;
    let b_lo = b & 0xFFFFu;
    let b_hi = b >> 16u;
    let p0 = a_lo * b_lo;
    let p1 = a_lo * b_hi;
    let p2 = a_hi * b_lo;
    let p3 = a_hi * b_hi;
    let mid = (p0 >> 16u) + (p1 & 0xFFFFu) + (p2 & 0xFFFFu);
    let lo = (p0 & 0xFFFFu) | ((mid & 0xFFFFu) << 16u);
    let hi = p3 + (p1 >> 16u) + (p2 >> 16u) + (mid >> 16u);
    return vec2<u32>(lo, hi);
}

fn philox4x32_10(ctr_in: vec4<u32>, key_in: vec2<u32>) -> vec4<u32> {
    var c = ctr_in;
    var k = key_in;
    for (var r: u32 = 0u; r < 10u; r = r + 1u) {
        let p0 = mul_u32_wide(0xD2511F53u, c.x);
        let p1 = mul_u32_wide(0xCD9E8D57u, c.z);
        c = vec4<u32>(p1.y ^ c.y ^ k.x, p1.x, p0.y ^ c.w ^ k.y, p0.x);
        if (r < 9u) {
            k = vec2<u32>(k.x + 0x9E3779B9u, k.y + 0xBB67AE85u);
        }
    }
    return c;
}

fn u32_to_open_uniform(w: u32) -> f32 {
    return f32(((w >> 9u) << 1u) | 1u) * 5.960464477539063e-8f;
}

fn halton_base2_u64(lo_in: u32, hi_in: u32) -> f32 {
    var lo = lo_in;
    var hi = hi_in;
    var f: f32 = 0.5f;
    var r: f32 = 0.0f;
    for (var bit: u32 = 0u; bit < 32u; bit = bit + 1u) {
        if ((lo & 1u) == 1u) {
            r = r + f;
        }
        lo = lo >> 1u;
        f = f * 0.5f;
        if (lo == 0u && hi == 0u) {
            return r;
        }
    }
    while (hi > 0u) {
        if ((hi & 1u) == 1u) {
            r = r + f;
        }
        hi = hi >> 1u;
        f = f * 0.5f;
    }
    return r;
}
",
    wgsl_dekker_df_defs!(),
    r"
fn load_q(use_prop: bool, idx: u32) -> f32 {
    if (use_prop) {
        return q_prop_soa[idx];
    }
    return q_soa[idx];
}

// Potential energy U(q) = -log p(q) (up to additive constant) in Dekker double-float.
fn eval_potential_df(pid: u32, use_prop: bool) -> vec2<f32> {
    var pot = vec2<f32>(0.0f, 0.0f);
    if (params.target_kind == 0u) {
        for (var j: u32 = 0u; j < params.dim; j = j + 1u) {
            let qj = load_q(use_prop, j * params.stride + pid);
            let diff = df_sub(vec2<f32>(qj, 0.0f), vec2<f32>(target_mean[j], 0.0f));
            let term = df_mul(df_mul(diff, diff), vec2<f32>(0.5f * target_inv_var[j], 0.0f));
            pot = df_add(pot, term);
        }
    } else {
        var pair: u32 = 0u;
        while (pair + 1u < params.dim) {
            let x0 = load_q(use_prop, pair * params.stride + pid);
            let x1 = load_q(use_prop, (pair + 1u) * params.stride + pid);
            let r1 = df_sub(vec2<f32>(params.param_a, 0.0f), vec2<f32>(x0, 0.0f));
            let x0_sq = df_two_prod(x0, x0);
            let r2 = df_sub(vec2<f32>(x1, 0.0f), x0_sq);
            let t1 = df_mul(r1, r1);
            let t2 = df_mul(df_mul(r2, r2), vec2<f32>(params.param_b, 0.0f));
            pot = df_add(pot, df_add(t1, t2));
            pair = pair + 2u;
        }
    }
    return pot;
}

// Kick momentum `p_prop_soa` by `step_mult * grad log p(q_prop_soa)` in f32 forces.
fn kick_prop_momentum(pid: u32, step_mult: f32) {
    if (params.target_kind == 0u) {
        for (var j: u32 = 0u; j < params.dim; j = j + 1u) {
            let idx = j * params.stride + pid;
            let g = -target_inv_var[j] * (q_prop_soa[idx] - target_mean[j]);
            p_prop_soa[idx] = p_prop_soa[idx] + step_mult * g;
        }
    } else {
        var pair: u32 = 0u;
        while (pair + 1u < params.dim) {
            let idx0 = pair * params.stride + pid;
            let idx1 = (pair + 1u) * params.stride + pid;
            let x0 = q_prop_soa[idx0];
            let x1 = q_prop_soa[idx1];
            let r1 = params.param_a - x0;
            let r2 = x1 - x0 * x0;
            let g0 = 2.0f * r1 + 4.0f * params.param_b * x0 * r2;
            let g1 = -2.0f * params.param_b * r2;
            p_prop_soa[idx0] = p_prop_soa[idx0] + step_mult * g0;
            p_prop_soa[idx1] = p_prop_soa[idx1] + step_mult * g1;
            pair = pair + 2u;
        }
    }
}

@compute @workgroup_size(64)
fn persistent_chees_hmc_soa(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    if (pid >= params.n_particles) {
        return;
    }

    var accepted: u32 = 0u;
    var divergent: u32 = 0u;
    let eps = params.step_size;
    let half_eps = 0.5f * eps;
    let two_pi: f32 = 6.283185307179586f;

    for (var s: u32 = 0u; s < params.n_steps; s = s + 1u) {
        let step_lo = params.step_offset_lo + s;
        let step_carry = select(0u, 1u, step_lo < params.step_offset_lo);
        let step_hi = params.step_offset_hi + step_carry;
        var l_steps: u32 = params.n_leapfrog;
        if (params.halton_jitter != 0u && params.n_leapfrog > 1u) {
            let h_lo = step_lo + 1u;
            let h_carry = select(0u, 1u, h_lo < step_lo);
            let h_hi = step_hi + h_carry;
            let h = halton_base2_u64(h_lo, h_hi);
            l_steps = clamp(u32(ceil(h * f32(params.n_leapfrog))), 1u, params.n_leapfrog);
        }

        // 1. Partial momentum refreshment + copy current state into proposal SoA buffers
        //    + initial kinetic energy K0 in Dekker double-float.
        var lane: u32 = 0u;
        var kin0 = vec2<f32>(0.0f, 0.0f);
        var d: u32 = 0u;
        while (d < params.dim) {
            let rnd = philox4x32_10(vec4<u32>(lane, step_lo, step_hi, pid), vec2<u32>(params.key0, params.key1));
            lane = lane + 1u;
            let u1 = u32_to_open_uniform(rnd.x);
            let u2 = u32_to_open_uniform(rnd.y);
            let rad = sqrt(-2.0f * log(u1));
            let z0 = rad * cos(two_pi * u2);
            let z1 = rad * sin(two_pi * u2);

            let idx0 = d * params.stride + pid;
            let im0 = inv_mass[d];
            let p0 = params.rho * p_soa[idx0] + params.sqrt_one_minus_rho2 * z0 / sqrt(im0);
            p_soa[idx0] = p0;
            q_prop_soa[idx0] = q_soa[idx0];
            p_prop_soa[idx0] = p0;
            kin0 = df_add(kin0, df_mul(df_two_prod(p0, p0), vec2<f32>(0.5f * im0, 0.0f)));

            if (d + 1u < params.dim) {
                let d1 = d + 1u;
                let idx1 = d1 * params.stride + pid;
                let im1 = inv_mass[d1];
                let p1 = params.rho * p_soa[idx1] + params.sqrt_one_minus_rho2 * z1 / sqrt(im1);
                p_soa[idx1] = p1;
                q_prop_soa[idx1] = q_soa[idx1];
                p_prop_soa[idx1] = p1;
                kin0 = df_add(kin0, df_mul(df_two_prod(p1, p1), vec2<f32>(0.5f * im1, 0.0f)));
            }
            d = d + 2u;
        }
        let h0 = df_add(eval_potential_df(pid, false), kin0);

        // 2. Branchless symplectic velocity-Verlet leapfrog in f32 forces on proposal buffers.
        kick_prop_momentum(pid, half_eps);
        for (var lf: u32 = 0u; lf < l_steps; lf = lf + 1u) {
            for (var j: u32 = 0u; j < params.dim; j = j + 1u) {
                let idx = j * params.stride + pid;
                q_prop_soa[idx] = q_prop_soa[idx] + eps * inv_mass[j] * p_prop_soa[idx];
            }
            let mult = select(eps, half_eps, lf + 1u == l_steps);
            kick_prop_momentum(pid, mult);
        }

        // Compute proposed Hamiltonian H1 in Dekker double-float.
        var kin1 = vec2<f32>(0.0f, 0.0f);
        for (var j: u32 = 0u; j < params.dim; j = j + 1u) {
            let idx = j * params.stride + pid;
            let pj = p_prop_soa[idx];
            kin1 = df_add(kin1, df_mul(df_two_prod(pj, pj), vec2<f32>(0.5f * inv_mass[j], 0.0f)));
        }
        let h1 = df_add(eval_potential_df(pid, true), kin1);

        // 3. Exact Dekker double-float Metropolis-Hastings accept/reject + symmetric divergence guard
        //    (`|delta_h| > 1000.0` for detailed balance; matches CPU `CHEES_DIVERGENCE_ENERGY_THRESHOLD = 1000.0`).
        let dh_df = df_sub(h0, h1);
        let h1_finite = (h1.x == h1.x) && (h1.y == h1.y) && (abs(h1.x) < 3.4e38f);
        let dh_finite = (dh_df.x == dh_df.x) && (dh_df.y == dh_df.y) && (abs(dh_df.x) < 3.4e38f);
        let delta_h = -(dh_df.x + dh_df.y);
        let is_div = !h1_finite || !dh_finite || !(abs(delta_h) <= 1000.0f);
        if (is_div) {
            divergent = divergent + 1u;
        }
        let mh_rnd = philox4x32_10(vec4<u32>(0xFFFFFFFFu, step_lo, step_hi, pid), vec2<u32>(params.key0, params.key1));
        let u_mh = u32_to_open_uniform(mh_rnd.x);
        let log_u_df = vec2<f32>(log(u_mh), 0.0f);
        let do_accept = !is_div && df_lt(log_u_df, dh_df);
        if (do_accept) {
            accepted = accepted + 1u;
            for (var j: u32 = 0u; j < params.dim; j = j + 1u) {
                let idx = j * params.stride + pid;
                q_soa[idx] = q_prop_soa[idx];
                p_soa[idx] = p_prop_soa[idx];
            }
        } else {
            // Flip momentum on reject for exact detailed balance under partial refreshment.
            for (var j: u32 = 0u; j < params.dim; j = j + 1u) {
                let idx = j * params.stride + pid;
                p_soa[idx] = -p_soa[idx];
            }
        }
    }

    accept_counts[pid] = accepted;
    accept_counts[params.n_particles + pid] = divergent;
}
"
);

/// **WGSL Mega-Kernel 2:** GPU-resident Waste-Free Tempered SMC step in coalesced SoA layout
/// (batched incremental log-weight computation + systematic resampling gather).
pub const WASTE_FREE_TEMPERED_SMC_SOA_WGSL: &str = r"
struct SmcParams {
    n_particles: u32,
    n_ancestors: u32,
    dim: u32,
    stride: u32,
    delta_beta: f32,
    u0: f32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: SmcParams;
@group(0) @binding(1) var<storage, read> log_target: array<f32>;
@group(0) @binding(2) var<storage, read> log_prior: array<f32>;
@group(0) @binding(3) var<storage, read_write> log_weights: array<f32>;
@group(0) @binding(4) var<storage, read> cdf: array<f32>;
@group(0) @binding(5) var<storage, read_write> ancestor_indices: array<u32>;
@group(0) @binding(6) var<storage, read> q_in_soa: array<f32>;
@group(0) @binding(7) var<storage, read_write> q_out_soa: array<f32>;

@compute @workgroup_size(64)
fn smc_log_weights_soa(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    if (pid >= params.n_particles) {
        return;
    }
    log_weights[pid] = params.delta_beta * (log_target[pid] - log_prior[pid]);
}

@compute @workgroup_size(64)
fn smc_systematic_resample_soa(@builtin(global_invocation_id) gid: vec3<u32>) {
    let aid = gid.x;
    if (aid >= params.n_ancestors) {
        return;
    }
    // Find `last_positive_idx`: the first index where `cdf[idx] >= total_mass` (i.e. the
    // last particle with strictly positive CDF increment) in O(log N), then bound both
    // the search and fallback by `last_positive_idx` so CDF undershoot (< 1.0) or trailing
    // zero-weight/-inf slots can never be selected (#333).
    let total_mass = cdf[params.n_particles - 1u];
    var lp_lo: u32 = 0u;
    var lp_hi: u32 = params.n_particles - 1u;
    while (lp_lo < lp_hi) {
        let mid = lp_lo + ((lp_hi - lp_lo) >> 1u);
        if (cdf[mid] < total_mass) {
            lp_lo = mid + 1u;
        } else {
            lp_hi = mid;
        }
    }
    let last_positive_idx = lp_lo;

    // Require strict `u < cdf[idx]` (advance while `cdf[mid] <= u`) bounded by
    // `last_positive_idx` so `u == 0.0` skips leading zero-weight slots and CDF undershoot
    // falls back to `last_positive_idx`.
    let u = ((params.u0 + f32(aid)) / f32(params.n_ancestors)) * total_mass;
    var lo: u32 = 0u;
    var hi: u32 = last_positive_idx;
    while (lo < hi) {
        let mid = lo + ((hi - lo) >> 1u);
        if (cdf[mid] <= u) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    ancestor_indices[aid] = lo;
    for (var d: u32 = 0u; d < params.dim; d = d + 1u) {
        q_out_soa[d * params.stride + aid] = q_in_soa[d * params.stride + lo];
    }
}
";

/// **WGSL Mega-Kernel 3:** Batched Plate Block Conditional SIR evaluating `N * K` independent
/// low-`d` block proposals in one coalesced flat SoA launch `[block_dim, stride]` with
/// per-block log-evidence, categorical resampling, and Rao-Blackwellized mean accumulation.
pub const BATCHED_BLOCK_CSIR_SOA_WGSL: &str = r"
struct BlockCsirParams {
    n_blocks: u32,
    n_candidates: u32,
    block_dim: u32,
    stride: u32,
    is_conditional: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: BlockCsirParams;
@group(0) @binding(1) var<storage, read> proposals_soa: array<f32>;
@group(0) @binding(2) var<storage, read> log_weights: array<f32>;
@group(0) @binding(3) var<storage, read> uniform_draws: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_log_z: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_selected_idx: array<u32>;
@group(0) @binding(6) var<storage, read_write> out_rb_mean_soa: array<f32>;

@compute @workgroup_size(64)
fn batched_block_csir_soa(@builtin(global_invocation_id) gid: vec3<u32>) {
    let bid = gid.x;
    if (bid >= params.n_blocks) {
        return;
    }
    let k_count = params.n_candidates;
    let base = bid * k_count;

    // 1. Numerically stable max log-weight and partition sum across all K candidates
    //    for exact CSIR categorical resampling and Rao-Blackwellized moments.
    let neg_max_f32: f32 = -3.4028234e38f;
    let pos_max_f32: f32 = 3.4028234e38f;
    var max_lw = log_weights[base];
    var has_bad_lw: bool = !(max_lw == max_lw) || (max_lw > pos_max_f32);
    for (var k: u32 = 1u; k < k_count; k = k + 1u) {
        let lw = log_weights[base + k];
        if (!(lw == lw) || (lw > pos_max_f32)) {
            has_bad_lw = true;
        }
        max_lw = max(max_lw, lw);
    }
    var sum_w: f32 = 0.0f;
    if (!has_bad_lw && max_lw >= neg_max_f32) {
        for (var k: u32 = 0u; k < k_count; k = k + 1u) {
            let lw = log_weights[base + k];
            if (lw >= neg_max_f32) {
                sum_w = sum_w + exp(lw - max_lw);
            }
        }
    }
    let block_extinct: bool = has_bad_lw || !(sum_w > 0.0f) || !(sum_w == sum_w) || (sum_w > pos_max_f32);

    // 2. Unbiased block evidence log Z_hat_i: in conditional mode (incumbent at slot 0),
    //    average strictly over the K - 1 fresh candidates (slots 1..K); in unconditional
    //    mode, average over all K fresh candidates (slots 0..K).
    //    When all fresh candidates have -inf log-weight, return -inf directly without NaN.
    let ev_start: u32 = select(0u, 1u, params.is_conditional != 0u);
    let ev_count: u32 = k_count - ev_start;
    var max_ev = log_weights[base + ev_start];
    for (var k: u32 = ev_start + 1u; k < k_count; k = k + 1u) {
        max_ev = max(max_ev, log_weights[base + k]);
    }
    if (max_ev < neg_max_f32) {
        out_log_z[bid] = max_ev;
    } else {
        var sum_ev: f32 = 0.0f;
        for (var k: u32 = ev_start; k < k_count; k = k + 1u) {
            let lw = log_weights[base + k];
            if (lw >= neg_max_f32) {
                sum_ev = sum_ev + exp(lw - max_ev);
            }
        }
        out_log_z[bid] = max_ev + log(sum_ev) - log(f32(ev_count));
    }

    // 3. Categorical transition resampling over all K candidates.
    //    On block weight extinction (all -inf or any NaN/+inf), emit explicit sentinel
    //    `0xFFFFFFFFu` so the host fails closed with `GpuError::WeightExtinction` (#333).
    //    Otherwise track `last_finite` and require strict `threshold < acc` only on finite
    //    positive-weight slots so `u == 0.0` or CDF rounding can never select a `-inf` slot.
    var chosen: u32 = 0xFFFFFFFFu;
    if (!block_extinct) {
        let threshold = uniform_draws[bid] * sum_w;
        var acc: f32 = 0.0f;
        var last_finite: u32 = 0u;
        var picked: bool = false;
        for (var k: u32 = 0u; k < k_count; k = k + 1u) {
            let lw = log_weights[base + k];
            if (lw >= neg_max_f32) {
                let w = exp(lw - max_lw);
                if (w > 0.0f) {
                    last_finite = k;
                    acc = acc + w;
                    if (!picked && threshold < acc) {
                        chosen = k;
                        picked = true;
                    }
                }
            }
        }
        if (!picked) {
            chosen = last_finite;
        }
    }
    out_selected_idx[bid] = chosen;

    // 4. Rao-Blackwellized posterior mean accumulation across all K candidates.
    for (var d: u32 = 0u; d < params.block_dim; d = d + 1u) {
        var mu: f32 = 0.0f;
        let row = d * params.stride;
        if (!block_extinct) {
            let inv_sum_w = 1.0f / sum_w;
            for (var k: u32 = 0u; k < k_count; k = k + 1u) {
                let lw = log_weights[base + k];
                if (lw >= neg_max_f32) {
                    let w = exp(lw - max_lw) * inv_sum_w;
                    mu = mu + w * proposals_soa[row + base + k];
                }
            }
        } else {
            mu = proposals_soa[row + base];
        }
        out_rb_mean_soa[d * params.n_blocks + bid] = mu;
    }
}
";

/// Validation report for the three Cascade vNext WGSL compute mega-kernels.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WgslValidationReport {
    /// Static structural validation passed for all 3 shaders.
    pub static_checks_passed: bool,
    /// Real `wgpu` / Naga shader compilation & pipeline creation passed on a Vulkan device.
    pub wgpu_compiled: bool,
    /// Name of the Vulkan adapter that compiled the shaders, or `"CPU-static-only"`.
    pub adapter_name: String,
    /// Validated entry points.
    pub entry_points: Vec<String>,
}

fn check_wgsl_balanced_and_has(src: &str, required: &[&str]) -> Result<(), GpuError> {
    let mut depth: i32 = 0;
    for ch in src.chars() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth < 0 {
                    return Err(GpuError::VulkanComputeError {
                        message: "WGSL shader has unmatched closing brace".to_owned(),
                    });
                }
            }
            _ => {}
        }
    }
    if depth != 0 {
        return Err(GpuError::VulkanComputeError {
            message: format!("WGSL shader has {depth} unclosed braces"),
        });
    }
    for token in required {
        if !src.contains(token) {
            return Err(GpuError::VulkanComputeError {
                message: format!("WGSL shader missing required construct: {token}"),
            });
        }
    }
    Ok(())
}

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

// ============================================================================
// 4b. Runtime WGSL Dekker Double-Float Precision Probe (WGSL §15.7 / #320)
// ============================================================================

/// Operation code dispatched by [`DEKKER_DF_PROBE_WGSL`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum DfProbeOp {
    /// Knuth error-free `df_two_sum(a.hi, b.hi)`.
    TwoSum = 0,
    /// Veltkamp-Dekker error-free `df_two_prod(a.hi, b.hi)`.
    TwoProd = 1,
    /// Dekker double-float addition `df_add(a, b)`.
    Add = 2,
    /// Dekker double-float subtraction `df_sub(a, b)`.
    Sub = 3,
    /// Dekker double-float multiplication `df_mul(a, b)`.
    Mul = 4,
    /// Dekker fast two-sum `df_quick_two_sum(a.hi, b.hi)` (requires `|a.hi| >= |b.hi|`).
    QuickTwoSum = 5,
    /// Dekker double-float strict comparison `df_lt(a, b)` (`1.0` if true, `0.0` if false).
    Lt = 6,
}

/// Single runtime storage-buffer probe case for [`DEKKER_DF_PROBE_WGSL`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DfProbeCase {
    /// Human-readable description of the adversarial operand pair.
    pub label: String,
    /// WGSL `df_*` operation under test.
    pub op: DfProbeOp,
    /// Left operand (`a.hi` used for scalar `df_two_sum`/`df_two_prod`/`df_quick_two_sum`).
    pub a: DoubleFloat,
    /// Right operand (`b.hi` used for scalar `df_two_sum`/`df_two_prod`/`df_quick_two_sum`).
    pub b: DoubleFloat,
}

impl DfProbeCase {
    /// Construct a scalar-pair probe case (`a.lo = b.lo = 0.0`).
    #[must_use]
    pub fn scalar(label: impl Into<String>, op: DfProbeOp, a: f32, b: f32) -> Self {
        Self {
            label: label.into(),
            op,
            a: DoubleFloat::from_f32(a),
            b: DoubleFloat::from_f32(b),
        }
    }

    /// Construct a double-float probe case.
    #[must_use]
    pub fn df(label: impl Into<String>, op: DfProbeOp, a: DoubleFloat, b: DoubleFloat) -> Self {
        Self {
            label: label.into(),
            op,
            a,
            b,
        }
    }

    /// Evaluate the exact Rust CPU reference for this probe case.
    #[must_use]
    pub fn eval_cpu_reference(&self) -> DoubleFloat {
        match self.op {
            DfProbeOp::TwoSum => DoubleFloat::two_sum(self.a.hi, self.b.hi),
            DfProbeOp::TwoProd => DoubleFloat::two_prod(self.a.hi, self.b.hi),
            DfProbeOp::Add => self.a + self.b,
            DfProbeOp::Sub => self.a - self.b,
            DfProbeOp::Mul => self.a * self.b,
            DfProbeOp::QuickTwoSum => DoubleFloat::quick_two_sum(self.a.hi, self.b.hi),
            DfProbeOp::Lt => DoubleFloat::from_f32(if self.a.lt(self.b) { 1.0 } else { 0.0 }),
        }
    }
}

/// Detailed diagnostic for a single failed [`DfProbeCase`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DfProbeCaseFailure {
    /// Zero-based index into the probe corpus.
    pub case_index: usize,
    /// Human-readable label of the failing case.
    pub label: String,
    /// Operation under test.
    pub op: DfProbeOp,
    /// Expected `hi` from Rust CPU reference.
    pub expected_hi: f32,
    /// Expected `lo` error term from Rust CPU reference.
    pub expected_lo: f32,
    /// Actual `hi` returned by the GPU shader.
    pub actual_hi: f32,
    /// Actual `lo` error term returned by the GPU shader.
    pub actual_lo: f32,
    /// ULP distance on `hi` (`None` if non-finite mismatch).
    pub ulps_hi: Option<u32>,
    /// ULP distance on `lo` (`None` if non-finite mismatch).
    pub ulps_lo: Option<u32>,
    /// Failure explanation.
    pub reason: String,
}

/// Structured report from probing the production WGSL Dekker `df_*` operations
/// on a GPU adapter (WGSL §15.7 / Jeannerod & Zimmermann ARITH 2025, hal-04875749).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DfProbeReport {
    /// Human-readable GPU/Vulkan adapter name.
    pub adapter_name: String,
    /// Compute backend identifier (e.g. `"Vulkan (Cpu, SwiftShader driver)"`).
    pub backend: String,
    /// `true` iff every adversarial probe case preserved its `hi` and `lo` Dekker error terms.
    pub all_passed: bool,
    /// `true` iff every probe case matched the Rust CPU reference bit-for-bit on both `hi` and `lo`.
    pub all_bit_exact: bool,
    /// Total number of adversarial cases executed.
    pub cases_tested: usize,
    /// Worst finite ULP discrepancy observed on `hi` across all cases.
    pub max_ulps_hi: u32,
    /// Worst finite ULP discrepancy observed on `lo` across all cases.
    pub max_ulps_lo: u32,
    /// Detailed list of any failing probe cases (empty when `all_passed == true`).
    pub failures: Vec<DfProbeCaseFailure>,
}

impl DfProbeReport {
    /// Returns `true` iff this adapter is certified safe for WGSL Dekker `df_*` MH acceptance.
    ///
    /// Fails closed whenever `all_passed == false`, `cases_tested == 0`, or any failure was
    /// recorded.
    #[must_use]
    pub const fn is_safe_for_df_mh(&self) -> bool {
        self.all_passed && self.cases_tested > 0 && self.failures.is_empty()
    }

    /// Enforce the fail-closed Dekker `df_*` precision guard, returning
    /// [`GpuError::DekkerDfPrecisionLost`] if this adapter failed the probe.
    ///
    /// # Errors
    /// Returns [`GpuError::DekkerDfPrecisionLost`] if `!self.is_safe_for_df_mh()`.
    pub fn require_safe_for_df_mh(&self) -> Result<(), GpuError> {
        if self.is_safe_for_df_mh() {
            return Ok(());
        }
        let detail = if let Some(first) = self.failures.first() {
            format!(
                "{} of {} cases failed (max_ulps_hi={}, max_ulps_lo={}); first failure [{}]: {}",
                self.failures.len(),
                self.cases_tested,
                self.max_ulps_hi,
                self.max_ulps_lo,
                first.label,
                first.reason
            )
        } else {
            format!(
                "probe did not certify adapter (all_passed={}, cases_tested={})",
                self.all_passed, self.cases_tested
            )
        };
        Err(GpuError::DekkerDfPrecisionLost {
            adapter_name: self.adapter_name.clone(),
            detail,
        })
    }

    /// Build a fail-closed [`DfProbeReport`] when the probe shader could not compile, execute,
    /// or read back on an adapter.
    #[must_use]
    pub fn probe_execution_failed(
        adapter_name: impl Into<String>,
        backend: impl Into<String>,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            adapter_name: adapter_name.into(),
            backend: backend.into(),
            all_passed: false,
            all_bit_exact: false,
            cases_tested: 0,
            max_ulps_hi: u32::MAX,
            max_ulps_lo: u32::MAX,
            failures: vec![DfProbeCaseFailure {
                case_index: 0,
                label: "probe_execution".to_owned(),
                op: DfProbeOp::TwoSum,
                expected_hi: 0.0,
                expected_lo: 0.0,
                actual_hi: f32::NAN,
                actual_lo: f32::NAN,
                ulps_hi: None,
                ulps_lo: None,
                reason: reason.into(),
            }],
        }
    }
}

/// Ordered IEEE-754 `f32` key mapping finite values monotonically into `u32`
/// (`+0.0` and `-0.0` map to the same key `0x8000_0000`).
#[inline]
fn ordered_f32_key(x: f32) -> u32 {
    let bits = if x == 0.0 { 0_u32 } else { x.to_bits() };
    if (bits & 0x8000_0000) != 0 {
        (!bits).wrapping_add(1)
    } else {
        bits.wrapping_add(0x8000_0000)
    }
}

/// Compute exact IEEE-754 `f32` ULP distance between `actual` and `expected`.
///
/// Treats `+0.0` and `-0.0` as `Some(0)` ULPs apart, identical infinities as `Some(0)`,
/// and returns `None` if either operand is `NaN` or only one is infinite (or opposite infinities).
#[must_use]
#[allow(clippy::float_cmp)]
pub fn f32_ulp_distance(actual: f32, expected: f32) -> Option<u32> {
    if actual.is_nan() || expected.is_nan() {
        return None;
    }
    if actual == expected {
        return Some(0);
    }
    if !actual.is_finite() || !expected.is_finite() {
        return None;
    }
    Some(ordered_f32_key(actual).abs_diff(ordered_f32_key(expected)))
}

/// Standard adversarial operand corpus probing WGSL `df_quick_two_sum`, `df_two_sum`,
/// `df_two_prod`, `df_add`, `df_sub`, `df_mul`, and `df_lt` for compiler reassociation
/// (`b - (s - a)` collapse), Veltkamp split collapse, tie-to-even rounding drift,
/// cancellation residuals, signed zeros, and subnormal-boundary normal residuals.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn default_dekker_df_probe_cases() -> Vec<DfProbeCase> {
    let pow2_m12 = f32::from_bits((127 - 12) << 23); // 2^-12
    let pow2_m13 = f32::from_bits((127 - 13) << 23); // 2^-13
    let pow2_m23 = f32::from_bits((127 - 23) << 23); // 2^-23
    let pow2_m24 = f32::from_bits((127 - 24) << 23); // 2^-24
    let pow2_m25 = f32::from_bits((127 - 25) << 23); // 2^-25
    let pow2_m26 = f32::from_bits((127 - 26) << 23); // 2^-26
    let pow2_m48 = f32::from_bits((127 - 48) << 23); // 2^-48
    let pow2_m50 = f32::from_bits((127 - 50) << 23); // 2^-50
    let pow2_m101 = f32::from_bits((127 - 101) << 23); // 2^-101
    let min_normal = f32::MIN_POSITIVE; // 2^-126 (subnormal boundary, strictly normal)
    let split_edge = f32::from_bits((f32::MAX / 4097.0).to_bits() + 1);

    vec![
        // --- df_quick_two_sum (|a| >= |b|): directly targets `b - (s - a)` ---
        DfProbeCase::scalar(
            "quick_two_sum: 1.0 + 2^-25",
            DfProbeOp::QuickTwoSum,
            1.0,
            pow2_m25,
        ),
        DfProbeCase::scalar(
            "quick_two_sum: 1.0 + 2^-24 (tie-to-even down)",
            DfProbeOp::QuickTwoSum,
            1.0,
            pow2_m24,
        ),
        DfProbeCase::scalar(
            "quick_two_sum: (1 + 2^-23) + 2^-24 (tie-to-even up)",
            DfProbeOp::QuickTwoSum,
            1.0 + pow2_m23,
            pow2_m24,
        ),
        DfProbeCase::scalar(
            "quick_two_sum: 1e7 + 1e-3",
            DfProbeOp::QuickTwoSum,
            1e7_f32,
            1e-3_f32,
        ),
        DfProbeCase::scalar(
            "quick_two_sum: subnormal-boundary residual 2^-101 + 2^-126",
            DfProbeOp::QuickTwoSum,
            pow2_m101,
            min_normal,
        ),
        DfProbeCase::scalar(
            "quick_two_sum: near-equal cancellation (1 + 2^-23) - 1",
            DfProbeOp::QuickTwoSum,
            1.0 + pow2_m23,
            -1.0,
        ),
        DfProbeCase::scalar(
            "quick_two_sum: signed zeros +0.0 + -0.0",
            DfProbeOp::QuickTwoSum,
            0.0,
            -0.0,
        ),
        // --- df_two_sum (both operand orders, cancellation, non-overlapping, signed zeros) ---
        DfProbeCase::scalar("two_sum: 1.0 + 2^-25", DfProbeOp::TwoSum, 1.0, pow2_m25),
        DfProbeCase::scalar(
            "two_sum: 2^-25 + 1.0 (reversed)",
            DfProbeOp::TwoSum,
            pow2_m25,
            1.0,
        ),
        DfProbeCase::scalar(
            "two_sum: (1 + 2^-23) + 2^-24",
            DfProbeOp::TwoSum,
            1.0 + pow2_m23,
            pow2_m24,
        ),
        DfProbeCase::scalar("two_sum: 1e7 + 1e-3", DfProbeOp::TwoSum, 1e7_f32, 1e-3_f32),
        DfProbeCase::scalar(
            "two_sum: 1e-3 + 1e7 (reversed)",
            DfProbeOp::TwoSum,
            1e-3_f32,
            1e7_f32,
        ),
        DfProbeCase::scalar(
            "two_sum: non-overlapping exponents 1e12 + 1e-5",
            DfProbeOp::TwoSum,
            1e12_f32,
            1e-5_f32,
        ),
        DfProbeCase::scalar(
            "two_sum: near-equal cancellation 1.0000001 - 1.0",
            DfProbeOp::TwoSum,
            1.000_000_1_f32,
            -1.0_f32,
        ),
        DfProbeCase::scalar(
            "two_sum: near-equal cancellation 12345.678 - 12345.677",
            DfProbeOp::TwoSum,
            12_345.678_f32,
            -12_345.677_f32,
        ),
        DfProbeCase::scalar(
            "two_sum: subnormal-boundary residual 2^-101 + 2^-126",
            DfProbeOp::TwoSum,
            pow2_m101,
            min_normal,
        ),
        DfProbeCase::scalar(
            "two_sum: subnormal-boundary residual 2^-126 + 2^-101",
            DfProbeOp::TwoSum,
            min_normal,
            pow2_m101,
        ),
        DfProbeCase::scalar(
            "two_sum: signed zeros +0.0 + -0.0",
            DfProbeOp::TwoSum,
            0.0,
            -0.0,
        ),
        DfProbeCase::scalar(
            "two_sum: signed zeros -0.0 + -0.0",
            DfProbeOp::TwoSum,
            -0.0,
            -0.0,
        ),
        // --- df_two_prod (Veltkamp split, dense mantissa, extreme scales, overflow guard) ---
        DfProbeCase::scalar(
            "two_prod: (1 + 2^-12) * (1 + 2^-13)",
            DfProbeOp::TwoProd,
            1.0 + pow2_m12,
            1.0 + pow2_m13,
        ),
        DfProbeCase::scalar(
            "two_prod: 1.3333333 * 1.6666667",
            DfProbeOp::TwoProd,
            1.333_333_3_f32,
            1.666_666_7_f32,
        ),
        DfProbeCase::scalar(
            "two_prod: pi * e",
            DfProbeOp::TwoProd,
            core::f32::consts::PI,
            core::f32::consts::E,
        ),
        DfProbeCase::scalar(
            "two_prod: large * small 1e18 * 1.3333333e-18",
            DfProbeOp::TwoProd,
            1e18_f32,
            1.333_333_3e-18_f32,
        ),
        DfProbeCase::scalar(
            "two_prod: small * large 1e-20 * 1.6666667e20",
            DfProbeOp::TwoProd,
            1e-20_f32,
            1.666_666_7e20_f32,
        ),
        DfProbeCase::scalar(
            "two_prod: subnormal-boundary residual 2^-50*(1+2^-12) * 2^-50*(1+2^-13)",
            DfProbeOp::TwoProd,
            pow2_m50 * (1.0 + pow2_m12),
            pow2_m50 * (1.0 + pow2_m13),
        ),
        DfProbeCase::scalar(
            "two_prod: overflow-guard scaling branch (MAX/4097)+1ulp * -0.812345",
            DfProbeOp::TwoProd,
            split_edge,
            -0.812_345_f32,
        ),
        DfProbeCase::scalar(
            "two_prod: signed zero 0.0 * -1.0",
            DfProbeOp::TwoProd,
            0.0,
            -1.0,
        ),
        // --- df_add (full double-float cancellation & carry) ---
        DfProbeCase::df(
            "df_add: (1, 2^-25) + (2^-25, 2^-48)",
            DfProbeOp::Add,
            DoubleFloat {
                hi: 1.0,
                lo: pow2_m25,
            },
            DoubleFloat {
                hi: pow2_m25,
                lo: pow2_m48,
            },
        ),
        DfProbeCase::df(
            "df_add: catastrophic hi cancel (1e7, 1e-3) + (-1e7, 2e-3)",
            DfProbeOp::Add,
            DoubleFloat {
                hi: 1e7_f32,
                lo: 1e-3_f32,
            },
            DoubleFloat {
                hi: -1e7_f32,
                lo: 2e-3_f32,
            },
        ),
        DfProbeCase::df(
            "df_add: (1e6 + 0.123456789) + (-1e6 + 0.987654321)",
            DfProbeOp::Add,
            DoubleFloat::from_f64(1e6 + 0.123_456_789),
            DoubleFloat::from_f64(-1e6 + 0.987_654_321),
        ),
        DfProbeCase::df(
            "df_add: subnormal-boundary cancel (2^-101, 2^-126) + (-2^-101, 2^-126)",
            DfProbeOp::Add,
            DoubleFloat {
                hi: pow2_m101,
                lo: min_normal,
            },
            DoubleFloat {
                hi: -pow2_m101,
                lo: min_normal,
            },
        ),
        DfProbeCase::df(
            "df_add: signed zeros",
            DfProbeOp::Add,
            DoubleFloat { hi: 0.0, lo: 0.0 },
            DoubleFloat { hi: -0.0, lo: -0.0 },
        ),
        // --- df_sub (MH energy difference H0 - H1 cancellation) ---
        DfProbeCase::df(
            "df_sub: (1, 2^-25) - (1, 0)",
            DfProbeOp::Sub,
            DoubleFloat {
                hi: 1.0,
                lo: pow2_m25,
            },
            DoubleFloat::from_f32(1.0),
        ),
        DfProbeCase::df(
            "df_sub: (1e7, 1e-3) - (1e7, -2e-3)",
            DfProbeOp::Sub,
            DoubleFloat {
                hi: 1e7_f32,
                lo: 1e-3_f32,
            },
            DoubleFloat {
                hi: 1e7_f32,
                lo: -2e-3_f32,
            },
        ),
        DfProbeCase::df(
            "df_sub: (1, 2^-25) - (1, 2^-26)",
            DfProbeOp::Sub,
            DoubleFloat {
                hi: 1.0,
                lo: pow2_m25,
            },
            DoubleFloat {
                hi: 1.0,
                lo: pow2_m26,
            },
        ),
        DfProbeCase::df(
            "df_sub: (1e6 + 0.123456789) - (1e6 - 0.987654321)",
            DfProbeOp::Sub,
            DoubleFloat::from_f64(1e6 + 0.123_456_789),
            DoubleFloat::from_f64(1e6 - 0.987_654_321),
        ),
        // --- df_mul (Dekker double-float products) ---
        DfProbeCase::df(
            "df_mul: (1 + 2^-12, 0) * (1 + 2^-13, 0)",
            DfProbeOp::Mul,
            DoubleFloat::from_f32(1.0 + pow2_m12),
            DoubleFloat::from_f32(1.0 + pow2_m13),
        ),
        DfProbeCase::df(
            "df_mul: 1.333333333333333 * 1.666666666666667",
            DfProbeOp::Mul,
            DoubleFloat::from_f64(1.333_333_333_333_333),
            DoubleFloat::from_f64(1.666_666_666_666_667),
        ),
        DfProbeCase::df(
            "df_mul: pi * e",
            DfProbeOp::Mul,
            DoubleFloat::from_f64(PI),
            DoubleFloat::from_f64(core::f64::consts::E),
        ),
        DfProbeCase::df(
            "df_mul: large * small (1e12 + 0.125) * (1e-12 + 1e-20)",
            DfProbeOp::Mul,
            DoubleFloat::from_f64(1e12 + 0.125),
            DoubleFloat::from_f64(1e-12 + 1e-20),
        ),
        DfProbeCase::df(
            "df_mul: (1, 2^-25) * (1, -2^-25)",
            DfProbeOp::Mul,
            DoubleFloat {
                hi: 1.0,
                lo: pow2_m25,
            },
            DoubleFloat {
                hi: 1.0,
                lo: -pow2_m25,
            },
        ),
        // --- df_lt (MH accept predicate when hi terms are equal) ---
        DfProbeCase::df(
            "df_lt: (1, 0) < (1, 2^-25) == true",
            DfProbeOp::Lt,
            DoubleFloat::from_f32(1.0),
            DoubleFloat {
                hi: 1.0,
                lo: pow2_m25,
            },
        ),
        DfProbeCase::df(
            "df_lt: (1, 2^-25) < (1, 0) == false",
            DfProbeOp::Lt,
            DoubleFloat {
                hi: 1.0,
                lo: pow2_m25,
            },
            DoubleFloat::from_f32(1.0),
        ),
        DfProbeCase::df(
            "df_lt: (1, 2^-25) < (1, 2^-25) == false",
            DfProbeOp::Lt,
            DoubleFloat {
                hi: 1.0,
                lo: pow2_m25,
            },
            DoubleFloat {
                hi: 1.0,
                lo: pow2_m25,
            },
        ),
        DfProbeCase::df(
            "df_lt: (1e7, -1e-3) < (1e7, 1e-3) == true",
            DfProbeOp::Lt,
            DoubleFloat {
                hi: 1e7_f32,
                lo: -1e-3_f32,
            },
            DoubleFloat {
                hi: 1e7_f32,
                lo: 1e-3_f32,
            },
        ),
    ]
}

/// Compare GPU-returned [`DEKKER_DF_PROBE_WGSL`] outputs against the Rust CPU [`DoubleFloat`]
/// reference and build a fail-closed [`DfProbeReport`].
///
/// Tolerance policy:
/// - `hi` must match within `0` ULPs for every operation.
/// - `lo` must match within `0` ULPs for all error-free transforms (`df_quick_two_sum`,
///   `df_two_sum`, `df_two_prod`), `df_add`, `df_sub`, `df_lt`, and `df_mul` with zero `lo` inputs.
/// - For `df_mul` with non-zero input `lo` terms, allows `<= 1` ULP on `lo` (benign hardware FMA
///   contraction of `a.x * b.y + a.y * b.x`) while still forbidding dropped non-zero error terms
///   (`actual.lo == 0.0` when `expected.lo != 0.0`).
#[must_use]
pub fn evaluate_dekker_df_probe_outputs(
    adapter_name: impl Into<String>,
    backend: impl Into<String>,
    cases: &[DfProbeCase],
    outputs: &[DoubleFloat],
) -> DfProbeReport {
    let adapter_name = adapter_name.into();
    let backend = backend.into();
    if cases.is_empty() || outputs.len() != cases.len() {
        return DfProbeReport::probe_execution_failed(
            adapter_name,
            backend,
            format!(
                "invalid probe output length: expected {} non-empty cases, got {}",
                cases.len(),
                outputs.len()
            ),
        );
    }

    let mut max_ulps_hi = 0_u32;
    let mut max_ulps_lo = 0_u32;
    let mut all_bit_exact = true;
    let mut failures = Vec::new();

    for (idx, (case, &actual)) in cases.iter().zip(outputs.iter()).enumerate() {
        let expected = case.eval_cpu_reference();
        if actual.hi.to_bits() != expected.hi.to_bits()
            || actual.lo.to_bits() != expected.lo.to_bits()
        {
            all_bit_exact = false;
        }
        let ulps_hi = f32_ulp_distance(actual.hi, expected.hi);
        let ulps_lo = f32_ulp_distance(actual.lo, expected.lo);
        if let Some(u) = ulps_hi {
            max_ulps_hi = max_ulps_hi.max(u);
        }
        if let Some(u) = ulps_lo {
            max_ulps_lo = max_ulps_lo.max(u);
        }

        let max_allowed_lo_ulps =
            u32::from(matches!(case.op, DfProbeOp::Mul) && (case.a.lo != 0.0 || case.b.lo != 0.0));

        let hi_ok = ulps_hi == Some(0);
        let lo_dropped = expected.lo != 0.0 && actual.lo == 0.0;
        let lo_ok = !lo_dropped && ulps_lo.is_some_and(|u| u <= max_allowed_lo_ulps);

        if !hi_ok || !lo_ok {
            let reason = if lo_dropped {
                format!(
                    "Dekker error term `lo` dropped to 0.0 (expected lo={:e}, bits={:#010x})",
                    expected.lo,
                    expected.lo.to_bits()
                )
            } else {
                format!(
                    "hi/lo mismatch: expected ({:e}, {:e}) [{:#010x}, {:#010x}], got ({:e}, {:e}) [{:#010x}, {:#010x}], ulps=({ulps_hi:?}, {ulps_lo:?})",
                    expected.hi,
                    expected.lo,
                    expected.hi.to_bits(),
                    expected.lo.to_bits(),
                    actual.hi,
                    actual.lo,
                    actual.hi.to_bits(),
                    actual.lo.to_bits(),
                )
            };
            failures.push(DfProbeCaseFailure {
                case_index: idx,
                label: case.label.clone(),
                op: case.op,
                expected_hi: expected.hi,
                expected_lo: expected.lo,
                actual_hi: actual.hi,
                actual_lo: actual.lo,
                ulps_hi,
                ulps_lo,
                reason,
            });
        }
    }

    DfProbeReport {
        adapter_name,
        backend,
        all_passed: failures.is_empty(),
        all_bit_exact,
        cases_tested: cases.len(),
        max_ulps_hi,
        max_ulps_lo,
        failures,
    }
}

/// Validate Dekker DF probe case count, workgroup count, and input/output buffer byte sizes
/// against [`crate::device::VulkanDeviceLimits`].
///
/// Returns `(in_bytes, out_bytes, workgroups)` where each [`DfProbeCase`] occupies 32 bytes
/// and each output `vec2<f32>` occupies 8 bytes.
///
/// # Errors
/// Returns [`GpuError::InvalidLaunchShape`] or [`GpuError::LaunchDimensionOverflow`] if
/// `n_cases == 0`, overflows `u32`/`u64`, or exceeds `max_buffer_size`,
/// `max_storage_buffer_binding_size`, or `max_compute_workgroups_per_dimension`.
pub fn validate_dekker_df_probe_limits(
    n_cases: usize,
    limits: crate::device::VulkanDeviceLimits,
) -> Result<(u64, u64, u32), GpuError> {
    if n_cases == 0 {
        return Err(GpuError::InvalidLaunchShape(
            "Dekker DF probe requires at least one test case".to_owned(),
        ));
    }
    let n_u32 = u32::try_from(n_cases).map_err(|_| GpuError::LaunchDimensionOverflow {
        detail: format!("probe case count {n_cases} exceeds u32::MAX"),
    })?;
    let workgroups = n_u32.div_ceil(64);
    if workgroups > limits.max_compute_workgroups_per_dimension {
        return Err(GpuError::InvalidLaunchShape(format!(
            "probe workgroup count {workgroups} exceeds max_compute_workgroups_per_dimension ({})",
            limits.max_compute_workgroups_per_dimension
        )));
    }
    let in_bytes = u64::from(n_u32).checked_mul(32).ok_or_else(|| {
        GpuError::InvalidLaunchShape("probe input buffer byte size overflows u64".to_owned())
    })?;
    let out_bytes = u64::from(n_u32).checked_mul(8).ok_or_else(|| {
        GpuError::InvalidLaunchShape("probe output buffer byte size overflows u64".to_owned())
    })?;
    let max_binding = limits.max_storage_buffer_binding_size;
    if in_bytes > limits.max_buffer_size {
        return Err(GpuError::InvalidLaunchShape(format!(
            "probe input buffer size {in_bytes} bytes ({n_u32} cases x 32B) exceeds max_buffer_size ({} bytes)",
            limits.max_buffer_size
        )));
    }
    if in_bytes > max_binding {
        return Err(GpuError::InvalidLaunchShape(format!(
            "probe input buffer size {in_bytes} bytes ({n_u32} cases x 32B) exceeds max_storage_buffer_binding_size ({max_binding} bytes)"
        )));
    }
    if out_bytes > limits.max_buffer_size {
        return Err(GpuError::InvalidLaunchShape(format!(
            "probe output buffer size {out_bytes} bytes ({n_u32} cases x 8B) exceeds max_buffer_size ({} bytes)",
            limits.max_buffer_size
        )));
    }
    if out_bytes > max_binding {
        return Err(GpuError::InvalidLaunchShape(format!(
            "probe output buffer size {out_bytes} bytes ({n_u32} cases x 8B) exceeds max_storage_buffer_binding_size ({max_binding} bytes)"
        )));
    }
    Ok((in_bytes, out_bytes, workgroups))
}

#[cfg(feature = "vulkan")]
fn pack_dekker_df_probe_cases(cases: &[DfProbeCase]) -> Vec<u32> {
    let mut packed = Vec::with_capacity(cases.len() * 8);
    for case in cases {
        packed.extend_from_slice(&[
            case.op as u32,
            0,
            0,
            0,
            case.a.hi.to_bits(),
            case.a.lo.to_bits(),
            case.b.hi.to_bits(),
            case.b.lo.to_bits(),
        ]);
    }
    packed
}

/// Run [`DEKKER_DF_PROBE_WGSL`] with custom runtime storage-buffer `cases` on an arbitrary
/// `wgpu::Device` + `wgpu::Queue` and evaluate the readback against the Rust CPU reference.
///
/// Wraps shader compilation, compute pipeline creation, bind-group layout/creation, buffer
/// allocation, command encoding, and queue submission in `wgpu` `Validation`, `OutOfMemory`,
/// and `Internal` error scopes so device errors are returned cleanly as [`GpuError`] rather
/// than panicking via `wgpu`'s default uncaptured error handler.
///
/// # Errors
/// Returns [`GpuError::InvalidLaunchShape`] or [`GpuError::LaunchDimensionOverflow`] if `cases`
/// is empty or exceeds device buffer, binding, or workgroup limits, or
/// [`GpuError::VulkanComputeError`] on shader/pipeline/encode/readback failure.
#[cfg(feature = "vulkan")]
pub fn probe_wgsl_dekker_df_precision_cases_on_device(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    adapter_name: impl Into<String>,
    backend: impl Into<String>,
    cases: &[DfProbeCase],
) -> Result<DfProbeReport, GpuError> {
    let device_limits = crate::device::VulkanDeviceLimits::from(&device.limits());
    let (in_bytes, out_bytes, workgroups) =
        validate_dekker_df_probe_limits(cases.len(), device_limits)?;
    let packed_cases = pack_dekker_df_probe_cases(cases);

    let (pipeline, bind_group_layout) = crate::device::vulkan::try_compile_pipeline(
        device,
        "vnext-dekker-df-probe-shader",
        "vnext-dekker-df-probe-pipeline",
        DEKKER_DF_PROBE_WGSL,
        "dekker_df_probe",
    )?;

    let (cases_buf, out_buf, staging_buf, bind_group) =
        crate::device::vulkan::with_wgpu_error_scopes(
            device,
            "vnext-dekker-df-probe-setup",
            || {
                let cases_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("vnext-dekker-df-probe-cases"),
                    size: in_bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("vnext-dekker-df-probe-out"),
                    size: out_bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("vnext-dekker-df-probe-staging"),
                    size: out_bytes,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("vnext-dekker-df-probe-bg"),
                    layout: &bind_group_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: cases_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: out_buf.as_entire_binding(),
                        },
                    ],
                });
                (cases_buf, out_buf, staging_buf, bind_group)
            },
        )?;

    crate::device::vulkan::with_wgpu_error_scopes(
        device,
        "vnext-dekker-df-probe-dispatch",
        || {
            queue.write_buffer(
                &cases_buf,
                0,
                crate::device::vulkan::u32_slice_as_ne_bytes(&packed_cases),
            );
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("vnext-dekker-df-probe-encoder"),
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("vnext-dekker-df-probe-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(workgroups, 1, 1);
            }
            encoder.copy_buffer_to_buffer(&out_buf, 0, &staging_buf, 0, out_bytes);
            queue.submit(Some(encoder.finish()));
        },
    )?;

    let gpu_outputs =
        crate::device::vulkan::readback_staging_buffer(device, &staging_buf, out_bytes, |raw| {
            raw.as_chunks::<8>()
                .0
                .iter()
                .map(|chunk| DoubleFloat {
                    hi: f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
                    lo: f32::from_ne_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
                })
                .collect::<Vec<_>>()
        })?;

    Ok(evaluate_dekker_df_probe_outputs(
        adapter_name,
        backend,
        cases,
        &gpu_outputs,
    ))
}

/// Probe the production WGSL Dekker `df_*` definitions on an arbitrary `wgpu::Device` + `wgpu::Queue`
/// using [`default_dekker_df_probe_cases`] via runtime storage buffers.
///
/// # Errors
/// Propagates device limit or readback errors from
/// [`probe_wgsl_dekker_df_precision_cases_on_device`].
#[cfg(feature = "vulkan")]
pub fn probe_wgsl_dekker_df_precision_on_device(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    adapter_name: impl Into<String>,
    backend: impl Into<String>,
) -> Result<DfProbeReport, GpuError> {
    let cases = default_dekker_df_probe_cases();
    probe_wgsl_dekker_df_precision_cases_on_device(device, queue, adapter_name, backend, &cases)
}

/// Probe the production WGSL Dekker `df_*` definitions on a [`crate::device::vulkan::VulkanComputeContext`].
///
/// # Errors
/// Propagates device limit or readback errors from
/// [`probe_wgsl_dekker_df_precision_on_device`].
#[cfg(feature = "vulkan")]
pub fn probe_wgsl_dekker_df_precision(
    ctx: &crate::device::vulkan::VulkanComputeContext,
) -> Result<DfProbeReport, GpuError> {
    let info = ctx.adapter_info();
    let backend = format!("Vulkan ({}, {})", info.device_type, info.driver);
    probe_wgsl_dekker_df_precision_on_device(ctx.device(), ctx.queue(), &info.name, backend)
}

/// Enumerate every available Vulkan adapter on the host and run the live WGSL Dekker `df_*`
/// storage-buffer precision probe on each one.
///
/// Returns an empty `Vec` when no Vulkan adapters are present on the host.
///
/// # Errors
/// Returns [`GpuError::VulkanUnavailable`] if Vulkan loader initialization panics, or
/// [`GpuError::VulkanComputeError`] if a probed adapter fails device initialization/readback.
#[cfg(feature = "vulkan")]
pub fn probe_all_vulkan_adapters_dekker_df_precision() -> Result<Vec<DfProbeReport>, GpuError> {
    let adapters = crate::device::vulkan::enumerate_vulkan_adapters()?;
    let mut reports = Vec::with_capacity(adapters.len());
    for info in adapters {
        let ctx = crate::device::vulkan::get_or_init_vulkan_context(info.adapter_index)?;
        reports.push(probe_wgsl_dekker_df_precision(&ctx)?);
    }
    Ok(reports)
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
const CSIR_WGSL_EXTINCTION_SENTINEL: u32 = u32::MAX;

/// Fail-closed check for CSIR Vulkan readback matching CPU `run_batched_block_csir_soa`:
/// returns `Err(GpuError::WeightExtinction)` deterministically for the lowest failing block
/// when the GPU emits [`CSIR_WGSL_EXTINCTION_SENTINEL`] or the block's `f32` log-weights have
/// a non-finite log-sum-exp across all `n_candidates` (all `-inf`, any `NaN`, or any `+inf`).
///
/// Conditional blocks with a finite incumbent (slot `0`) and all `-inf` fresh candidates
/// (`1..K`) have a finite total log-sum-exp and remain valid (`Ok`), matching CPU S24 parity.
#[cfg(feature = "vulkan")]
fn validate_csir_wgpu_blocks_not_extinct(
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
struct SizedGpuBuffer {
    buffer: wgpu::Buffer,
    capacity: u64,
}

#[cfg(feature = "vulkan")]
fn require_gpu_buffer<'a>(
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
struct CheesHmcGpuScratchSlot {
    params_buf: Option<SizedGpuBuffer>,
    q_buf: Option<SizedGpuBuffer>,
    p_buf: Option<SizedGpuBuffer>,
    mean_buf: Option<SizedGpuBuffer>,
    inv_var_buf: Option<SizedGpuBuffer>,
    inv_mass_buf: Option<SizedGpuBuffer>,
    accept_buf: Option<SizedGpuBuffer>,
    q_prop_buf: Option<SizedGpuBuffer>,
    p_prop_buf: Option<SizedGpuBuffer>,
    q_staging: Option<SizedGpuBuffer>,
    p_staging: Option<SizedGpuBuffer>,
    accept_staging: Option<SizedGpuBuffer>,
    bind_group: Option<wgpu::BindGroup>,
    q_host: Vec<f32>,
    p_host: Vec<f32>,
    mean_host: Vec<f32>,
    inv_var_host: Vec<f32>,
    inv_mass_host: Vec<f32>,
    accept_host: Vec<u32>,
    alloc_count: usize,
}

#[cfg(feature = "vulkan")]
impl CheesHmcGpuScratchSlot {
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn ensure_buffers(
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
struct BlockCsirGpuScratchSlot {
    params_buf: Option<SizedGpuBuffer>,
    prop_buf: Option<SizedGpuBuffer>,
    lw_buf: Option<SizedGpuBuffer>,
    u_buf: Option<SizedGpuBuffer>,
    out_log_z: Option<SizedGpuBuffer>,
    out_sel: Option<SizedGpuBuffer>,
    out_rb: Option<SizedGpuBuffer>,
    st_log_z: Option<SizedGpuBuffer>,
    st_sel: Option<SizedGpuBuffer>,
    st_rb: Option<SizedGpuBuffer>,
    bind_group: Option<wgpu::BindGroup>,
    prop_host: Vec<f32>,
    lw_host: Vec<f32>,
    u_host: Vec<f32>,
    alloc_count: usize,
}

#[cfg(feature = "vulkan")]
impl BlockCsirGpuScratchSlot {
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn ensure_buffers(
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
struct VulkanCheesHmcKernel {
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    scratch_pool: ScratchSlotPool<CheesHmcGpuScratchSlot>,
}

#[cfg(feature = "vulkan")]
struct VulkanSmcKernel {
    _log_weights_pipeline: wgpu::ComputePipeline,
    _log_weights_layout: wgpu::BindGroupLayout,
    _resample_pipeline: wgpu::ComputePipeline,
    _resample_layout: wgpu::BindGroupLayout,
}

#[cfg(feature = "vulkan")]
struct VulkanBlockCsirKernel {
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    scratch_pool: ScratchSlotPool<BlockCsirGpuScratchSlot>,
}

/// Process-wide SoA Vulkan compute runtime bound to the shared discrete-GPU-ranked
/// [`crate::device::vulkan::VulkanComputeContext`], caching each compiled WGSL
/// `ComputePipeline` + `BindGroupLayout` in its own `OnceLock` and pooling reusable
/// GPU storage/staging buffers via [`ScratchSlotPool`].
#[cfg(feature = "vulkan")]
struct VulkanSoaRuntime {
    ctx: std::sync::Arc<crate::device::vulkan::VulkanComputeContext>,
    chees_hmc: std::sync::OnceLock<VulkanCheesHmcKernel>,
    smc: std::sync::OnceLock<VulkanSmcKernel>,
    block_csir: std::sync::OnceLock<VulkanBlockCsirKernel>,
    /// Caches only definitive `Ok(DfProbeReport)` outcomes (either pass or deterministic
    /// adapter precision failure). Transient execution/OOM/timeout errors fail closed for the
    /// current call without poisoning `df_probe` permanently.
    df_probe: std::sync::OnceLock<DfProbeReport>,
    df_probe_init_lock: std::sync::Mutex<()>,
}

#[cfg(feature = "vulkan")]
impl VulkanSoaRuntime {
    fn dekker_df_probe(&self) -> DfProbeReport {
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

    fn chees_hmc(&self) -> &VulkanCheesHmcKernel {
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

    fn smc(&self) -> &VulkanSmcKernel {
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

    fn block_csir(&self) -> &VulkanBlockCsirKernel {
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
fn get_or_init_vulkan_soa_runtime() -> Option<&'static VulkanSoaRuntime> {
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
fn bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&chunk| f32::from_ne_bytes(chunk))
        .collect()
}

#[cfg(feature = "vulkan")]
fn bytes_to_u32_vec(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&chunk| u32::from_ne_bytes(chunk))
        .collect()
}

/// Precision check for `f32` device state & target quantization (`S18`):
/// returns `true` iff `f32` representation of states, target parameters, and step
/// scales retains at least `sqrt(f32::EPSILON)` sub-step and target-scale resolution
/// so leapfrog drifts never quantize away (e.g. `N(10^8, 1)` falls back cleanly to `f64`).
#[allow(clippy::cast_possible_truncation)]
fn f32_ulp_at(x: f64) -> f64 {
    let ax = x.abs();
    if !ax.is_finite() {
        return f64::INFINITY;
    }
    if ax == 0.0 {
        return f64::from(f32::MIN_POSITIVE);
    }
    let f = ax as f32;
    if !f.is_finite() {
        return f64::INFINITY;
    }
    (f64::from(f.next_up()) - f64::from(f)).abs()
}

/// Static (state-independent) check for whether the `f32`-state Vulkan WGSL kernel preserves
/// leapfrog step resolution for `(spec, inv_mass, config)`.
///
/// Crucially, this predicate depends **exclusively** on static target and sampler parameters
/// (never on current particle positions `q`), so `MixedFp32ForcesDoubleFloatMh` never switches
/// transition kernels based on a particle's or ensemble's state.
#[allow(clippy::cast_possible_truncation)]
fn f32_device_quantization_safe(
    spec: &GpuSoaTargetSpec,
    inv_mass: &[f64],
    config: &CheesHmcSoaConfig,
) -> bool {
    let sqrt_eps = f64::from(f32::EPSILON).sqrt();
    let eps = config.step_size;
    let eps32 = eps as f32;
    if !eps.is_finite()
        || eps <= 0.0
        || !eps32.is_finite()
        || eps32 <= 0.0
        || (eps - f64::from(eps32)).abs() > sqrt_eps * eps
    {
        return false;
    }
    let d = inv_mass.len();
    for (j, &inv_mass_j) in inv_mass.iter().enumerate().take(d) {
        let inv_mass_f32 = inv_mass_j as f32;
        if !inv_mass_j.is_finite()
            || inv_mass_j <= 0.0
            || !inv_mass_f32.is_finite()
            || inv_mass_f32 <= 0.0
            || (inv_mass_j - f64::from(inv_mass_f32)).abs() > sqrt_eps * inv_mass_j
        {
            return false;
        }
        let drift_scale = eps * inv_mass_j.sqrt();
        match spec {
            GpuSoaTargetSpec::AnisotropicGaussian { mean, inv_var } => {
                let mean_j = mean[j];
                let inv_var_j = inv_var[j];
                let mean_f32 = mean_j as f32;
                let inv_var_f32 = inv_var_j as f32;
                if !mean_j.is_finite()
                    || !inv_var_j.is_finite()
                    || inv_var_j <= 0.0
                    || !mean_f32.is_finite()
                    || !inv_var_f32.is_finite()
                    || inv_var_f32 <= 0.0
                    || (inv_var_j - f64::from(inv_var_f32)).abs() > sqrt_eps * inv_var_j
                {
                    return false;
                }
                let sigma = (1.0 / inv_var_j).sqrt();
                let tol = sqrt_eps * drift_scale.min(sigma);
                let ref_scale = mean_j.abs() + 4.0 * sigma;
                if !ref_scale.is_finite()
                    || f32_ulp_at(ref_scale) > tol
                    || (mean_j - f64::from(mean_f32)).abs() > tol
                {
                    return false;
                }
            }
            GpuSoaTargetSpec::Rosenbrock { a, b } => {
                let shift_f32 = *a as f32;
                let curv_f32 = *b as f32;
                if !a.is_finite()
                    || !b.is_finite()
                    || *b <= 0.0
                    || !shift_f32.is_finite()
                    || !curv_f32.is_finite()
                    || curv_f32 <= 0.0
                    || (*a - f64::from(shift_f32)).abs() > sqrt_eps * drift_scale
                    || (*b - f64::from(curv_f32)).abs() > sqrt_eps * b.abs().max(1.0)
                {
                    return false;
                }
                let ref_scale = a.abs().max(a * a) + 4.0;
                if !ref_scale.is_finite() || f32_ulp_at(ref_scale) > sqrt_eps * drift_scale {
                    return false;
                }
            }
        }
    }
    true
}

/// Execute [`PERSISTENT_CHEES_HMC_SOA_WGSL`] directly on a real Vulkan `wgpu` device,
/// reusing the cached compute pipeline, bind-group layout, and lock-free [`ScratchSlotPool`]
/// buffers, and reading back `q`, `momentum`, and `accept_counts`.
#[cfg(feature = "vulkan")]
#[allow(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::many_single_char_names
)]
fn try_run_persistent_chees_hmc_wgpu(
    spec: &GpuSoaTargetSpec,
    q: &mut SoaParticleBuffer,
    momentum: &mut SoaParticleBuffer,
    inv_mass: &[f64],
    config: &CheesHmcSoaConfig,
) -> Option<Result<CheesHmcSoaResult, GpuError>> {
    if !f32_device_quantization_safe(spec, inv_mass, config) {
        return None;
    }
    let d = q.dim();
    let n = q.n_particles();
    if d == 0 || n == 0 || d.div_ceil(2) >= MH_ACCEPT_COUNTER_LANE as usize {
        return None;
    }
    let stride = q.stride();
    let n_u32 = u32::try_from(n).ok()?;
    let d_u32 = u32::try_from(d).ok()?;
    let stride_u32 = u32::try_from(stride).ok()?;
    let n_steps_u32 = u32::try_from(config.n_steps).ok()?;
    let n_leapfrog_u32 = u32::try_from(config.n_leapfrog).ok()?;

    let runtime = get_or_init_vulkan_soa_runtime()?;
    // Fail-closed WGSL §15.7 / Jeannerod-Zimmermann (ARITH 2025) guard (#320):
    // refuse the GPU Dekker DF MH acceptance path and fall back to exact host `f64`
    // MH acceptance if this adapter drops `df_*` error terms or fails the live probe.
    if !runtime.dekker_df_probe().is_safe_for_df_mh() {
        return None;
    }
    let limits = runtime.ctx.limits();
    let workgroups = n_u32.div_ceil(64);
    if workgroups > limits.max_compute_workgroups_per_dimension {
        return None;
    }

    let q_elems = q.raw_slice().len();
    let p_elems = momentum.raw_slice().len();
    let q_bytes = u64::try_from(q_elems.checked_mul(4)?).ok()?;
    let p_bytes = u64::try_from(p_elems.checked_mul(4)?).ok()?;
    let dim_bytes = u64::try_from(d.checked_mul(4)?).ok()?;
    let accept_elems = n.checked_mul(2)?;
    let accept_bytes = u64::try_from(accept_elems.checked_mul(4)?).ok()?;

    let device = runtime.ctx.device();
    let queue = runtime.ctx.queue();
    let kernel = runtime.chees_hmc();

    let mut slot_guard = kernel
        .scratch_pool
        .acquire_or_overflow(CheesHmcGpuScratchSlot::default);
    if slot_guard
        .ensure_buffers(device, limits, q_bytes, p_bytes, dim_bytes, accept_bytes)
        .is_err()
    {
        return None;
    }

    let phase_key = Philox4x32::derive_phase_key(config.seed, PhaseDomain::Production);
    let rho = config.momentum_persistence as f32;
    let sqrt_one_minus_rho2 =
        (1.0 - config.momentum_persistence * config.momentum_persistence).sqrt() as f32;

    let slot = &mut *slot_guard;
    let (target_kind, param_a, param_b) = match spec {
        GpuSoaTargetSpec::AnisotropicGaussian { mean, inv_var } => {
            slot.mean_host.clear();
            slot.mean_host.extend(mean.iter().map(|&v| v as f32));
            slot.inv_var_host.clear();
            slot.inv_var_host.extend(inv_var.iter().map(|&v| v as f32));
            (0_u32, 0.0_f32, 0.0_f32)
        }
        GpuSoaTargetSpec::Rosenbrock { a, b } => {
            slot.mean_host.resize(d, 0.0_f32);
            slot.mean_host.fill(0.0_f32);
            slot.inv_var_host.resize(d, 1.0_f32);
            slot.inv_var_host.fill(1.0_f32);
            (1_u32, *a as f32, *b as f32)
        }
    };
    slot.inv_mass_host.clear();
    slot.inv_mass_host
        .extend(inv_mass.iter().map(|&v| v as f32));
    slot.q_host.resize(q_elems, 0.0_f32);
    q.write_f32_soa_into(&mut slot.q_host);
    slot.p_host.resize(p_elems, 0.0_f32);
    momentum.write_f32_soa_into(&mut slot.p_host);
    slot.accept_host.resize(accept_elems, 0_u32);

    // Pack HmcParams (16 x 4 = 64 bytes) matching WGSL struct layout exactly,
    // including both 32-bit words of the 64-bit `step_offset` (`S26`).
    let step_offset_lo = config.step_offset as u32;
    let step_offset_hi = (config.step_offset >> 32) as u32;
    let uniform_words: [u32; 16] = [
        n_u32,
        d_u32,
        stride_u32,
        n_steps_u32,
        n_leapfrog_u32,
        phase_key[0],
        phase_key[1],
        step_offset_lo,
        (config.step_size as f32).to_bits(),
        rho.to_bits(),
        sqrt_one_minus_rho2.to_bits(),
        u32::from(config.halton_jitter),
        target_kind,
        param_a.to_bits(),
        param_b.to_bits(),
        step_offset_hi,
    ];

    let params_buf = match require_gpu_buffer(slot.params_buf.as_ref(), "hmc-params") {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let q_buf = match require_gpu_buffer(slot.q_buf.as_ref(), "hmc-q-soa") {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let p_buf = match require_gpu_buffer(slot.p_buf.as_ref(), "hmc-p-soa") {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let mean_buf = match require_gpu_buffer(slot.mean_buf.as_ref(), "hmc-target-mean") {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let inv_var_buf = match require_gpu_buffer(slot.inv_var_buf.as_ref(), "hmc-target-inv-var") {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let inv_mass_buf = match require_gpu_buffer(slot.inv_mass_buf.as_ref(), "hmc-inv-mass") {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let accept_buf = match require_gpu_buffer(slot.accept_buf.as_ref(), "hmc-accept-counts") {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let q_prop_buf = match require_gpu_buffer(slot.q_prop_buf.as_ref(), "hmc-q-prop-soa") {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let p_prop_buf = match require_gpu_buffer(slot.p_prop_buf.as_ref(), "hmc-p-prop-soa") {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let q_staging = match require_gpu_buffer(slot.q_staging.as_ref(), "hmc-q-staging") {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let p_staging = match require_gpu_buffer(slot.p_staging.as_ref(), "hmc-p-staging") {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let accept_staging =
        match require_gpu_buffer(slot.accept_staging.as_ref(), "hmc-accept-staging") {
            Ok(b) => b,
            Err(e) => return Some(Err(e)),
        };

    queue.write_buffer(
        params_buf,
        0,
        crate::device::vulkan::u32_slice_as_ne_bytes(&uniform_words),
    );
    queue.write_buffer(
        q_buf,
        0,
        crate::device::vulkan::f32_slice_as_ne_bytes(&slot.q_host),
    );
    queue.write_buffer(
        p_buf,
        0,
        crate::device::vulkan::f32_slice_as_ne_bytes(&slot.p_host),
    );
    queue.write_buffer(
        mean_buf,
        0,
        crate::device::vulkan::f32_slice_as_ne_bytes(&slot.mean_host),
    );
    queue.write_buffer(
        inv_var_buf,
        0,
        crate::device::vulkan::f32_slice_as_ne_bytes(&slot.inv_var_host),
    );
    queue.write_buffer(
        inv_mass_buf,
        0,
        crate::device::vulkan::f32_slice_as_ne_bytes(&slot.inv_mass_host),
    );

    let bind_group = slot.bind_group.get_or_insert_with(|| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hmc-bind-group"),
            layout: &kernel.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: q_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: p_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: mean_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: inv_var_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: inv_mass_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: accept_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: q_prop_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: p_prop_buf.as_entire_binding(),
                },
            ],
        })
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("hmc-compute-encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("hmc-compute-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&kernel.pipeline);
        pass.set_bind_group(0, &*bind_group, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
    }
    encoder.copy_buffer_to_buffer(q_buf, 0, q_staging, 0, q_bytes);
    encoder.copy_buffer_to_buffer(p_buf, 0, p_staging, 0, p_bytes);
    encoder.copy_buffer_to_buffer(accept_buf, 0, accept_staging, 0, accept_bytes);
    queue.submit(Some(encoder.finish()));

    if let Err(e) =
        crate::device::vulkan::readback_staging_buffer(device, q_staging, q_bytes, |raw| {
            for (dst, &chunk) in slot.q_host.iter_mut().zip(raw.as_chunks::<4>().0) {
                *dst = f32::from_ne_bytes(chunk);
            }
        })
    {
        return Some(Err(e));
    }
    if let Err(e) =
        crate::device::vulkan::readback_staging_buffer(device, p_staging, p_bytes, |raw| {
            for (dst, &chunk) in slot.p_host.iter_mut().zip(raw.as_chunks::<4>().0) {
                *dst = f32::from_ne_bytes(chunk);
            }
        })
    {
        return Some(Err(e));
    }
    if let Err(e) = crate::device::vulkan::readback_staging_buffer(
        device,
        accept_staging,
        accept_bytes,
        |raw| {
            for (dst, &chunk) in slot.accept_host.iter_mut().zip(raw.as_chunks::<4>().0) {
                *dst = u32::from_ne_bytes(chunk);
            }
        },
    ) {
        return Some(Err(e));
    }

    for (dst, &src) in q.raw_slice_mut().iter_mut().zip(&slot.q_host) {
        *dst = f64::from(src);
    }
    for (dst, &src) in momentum.raw_slice_mut().iter_mut().zip(&slot.p_host) {
        *dst = f64::from(src);
    }

    let accept_counts: Vec<usize> = slot.accept_host[..n].iter().map(|&c| c as usize).collect();
    let n_divergent: usize = slot.accept_host[n..2 * n].iter().map(|&c| c as usize).sum();
    let total_accepts: usize = accept_counts.iter().sum();
    let denom = (n * config.n_steps).max(1) as f64;
    let mut total_grad_evals = 0_usize;
    for step in 0..config.n_steps {
        let step_id = config.step_offset + (step as u64);
        let l_steps = if config.halton_jitter && config.n_leapfrog > 1 {
            let h = halton_base2(step_id + 1);
            #[allow(clippy::cast_sign_loss)]
            let l = ((h * (config.n_leapfrog as f64)).ceil() as usize).clamp(1, config.n_leapfrog);
            l
        } else {
            config.n_leapfrog
        };
        total_grad_evals += n * (l_steps + 1);
    }

    Some(Ok(CheesHmcSoaResult {
        accept_rate: (total_accepts as f64) / denom,
        accept_counts,
        n_divergent,
        used_f32_forces: true,
        executed_on_device: true,
        predicted_f32_roundoff_err: f64::NAN,
        final_means: q.coord_means(),
        final_vars: q.coord_vars(),
        total_grad_evals,
    }))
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

// ============================================================================
// 5. SoA Target Abstraction & Analytical Test/Benchmark Targets
// ============================================================================

/// Native WGSL target parameterization for direct GPU SoA device execution.
#[derive(Clone, Debug, PartialEq)]
pub enum GpuSoaTargetSpec {
    /// Diagonal anisotropic Gaussian (`target_kind = 0`).
    AnisotropicGaussian {
        /// Target mean vector (`len == dim`) in full `f64` for quantization gating.
        mean: Vec<f64>,
        /// Diagonal precision vector (`len == dim`) in full `f64` for quantization gating.
        inv_var: Vec<f64>,
    },
    /// Coupled-pair hybrid Rosenbrock (`target_kind = 1`).
    Rosenbrock {
        /// Location parameter `a`.
        a: f64,
        /// Banana curvature parameter `b`.
        b: f64,
    },
}

/// Batched SoA target log-density & gradient evaluator.
pub trait SoaTarget: Sync {
    /// Parameter dimension `d`.
    fn dim(&self) -> usize;

    /// Optional GPU-native target parameterization for direct WGSL device execution.
    fn gpu_target_spec(&self) -> Option<GpuSoaTargetSpec> {
        None
    }

    /// Evaluate log-density `logp_out[p]` and gradient `grad_out[d, p]` for all particles
    /// in coalesced SoA layout.
    fn eval_soa(
        &self,
        q: &SoaParticleBuffer,
        logp_out: &mut [f64],
        grad_out: &mut SoaParticleBuffer,
    );

    /// Evaluate `f32` forces (gradients) in coalesced `[dim, stride]` SoA layout for
    /// mixed-precision leapfrog inner loops.
    #[allow(clippy::cast_possible_truncation)]
    fn eval_grad_f32_soa(&self, q: &SoaParticleBuffer, grad_f32_out: &mut [f32]) {
        let mut lp = vec![0.0; q.n_particles()];
        let mut grad64 = SoaParticleBuffer::new(q.dim(), q.n_particles(), q.warp_align())
            .expect("valid SoA shape");
        self.eval_soa(q, &mut lp, &mut grad64);
        grad64.write_f32_soa_into(grad_f32_out);
    }
}

/// Diagonal anisotropic multivariate Gaussian target:
/// `log p(x) = -0.5 * sum_j inv_var[j] * (x[j] - mean[j])^2 + log_norm`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AnisotropicGaussianTarget {
    /// Target mean vector `mu` of length `dim`.
    pub mean: Vec<f64>,
    /// Diagonal precision vector `1 / sigma_j^2 > 0` of length `dim`.
    pub inv_var: Vec<f64>,
}

impl AnisotropicGaussianTarget {
    /// Exact normalizing log-constant `0.5 * sum_j ln(inv_var[j]) - d * HALF_LN_2PI`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn log_norm(&self) -> f64 {
        let sum_log_iv: f64 = self.inv_var.iter().map(|&iv| iv.ln()).sum();
        0.5 * sum_log_iv - (self.mean.len() as f64) * HALF_LN_2PI
    }
}

impl SoaTarget for AnisotropicGaussianTarget {
    fn dim(&self) -> usize {
        self.mean.len()
    }

    fn gpu_target_spec(&self) -> Option<GpuSoaTargetSpec> {
        Some(GpuSoaTargetSpec::AnisotropicGaussian {
            mean: self.mean.clone(),
            inv_var: self.inv_var.clone(),
        })
    }

    fn eval_soa(
        &self,
        q: &SoaParticleBuffer,
        logp_out: &mut [f64],
        grad_out: &mut SoaParticleBuffer,
    ) {
        let n = q.n_particles();
        let d = self.dim();
        let log_norm = self.log_norm();

        if d * n < SOA_PAR_ELEM_THRESHOLD {
            let lp = &mut logp_out[..n];
            lp.fill(log_norm);
            for coord in 0..d {
                let mu = self.mean[coord];
                let iv = self.inv_var[coord];
                let half_iv = 0.5 * iv;
                let qs = q.coord_slice(coord);
                let gs = grad_out.coord_slice_mut(coord);
                for ((&qv, gv), lpv) in qs.iter().zip(gs.iter_mut()).zip(lp.iter_mut()) {
                    let diff = qv - mu;
                    *lpv -= half_iv * diff * diff;
                    *gv = -iv * diff;
                }
            }
            return;
        }

        let stride = grad_out.stride();
        let q_stride = q.stride();
        let q_raw = q.raw_slice();
        let mean = &self.mean;
        let inv_var = &self.inv_var;
        let coord_min = d.div_ceil(6).max(4);
        let p_chunks = n.div_ceil(SOA_PARTICLE_CHUNK);
        let p_min = p_chunks.div_ceil(6).max(1);

        rayon::join(
            || {
                grad_out
                    .raw_slice_mut()
                    .par_chunks_mut(stride)
                    .with_min_len(coord_min)
                    .enumerate()
                    .for_each(|(coord, g_row)| {
                        let mu = mean[coord];
                        let iv = inv_var[coord];
                        let qs = &q_raw[coord * q_stride..coord * q_stride + n];
                        let gs = &mut g_row[..n];
                        for p in 0..n {
                            gs[p] = -iv * (qs[p] - mu);
                        }
                    });
            },
            || {
                logp_out[..n]
                    .par_chunks_mut(SOA_PARTICLE_CHUNK)
                    .with_min_len(p_min)
                    .enumerate()
                    .for_each(|(chunk_idx, lp_chunk)| {
                        let p0 = chunk_idx * SOA_PARTICLE_CHUNK;
                        let len = lp_chunk.len();
                        lp_chunk.fill(log_norm);
                        for coord in 0..d {
                            let mu = mean[coord];
                            let half_iv = 0.5 * inv_var[coord];
                            let qs = &q_raw[coord * q_stride + p0..coord * q_stride + p0 + len];
                            for i in 0..len {
                                let diff = qs[i] - mu;
                                lp_chunk[i] -= half_iv * diff * diff;
                            }
                        }
                    });
            },
        );
    }

    #[allow(clippy::cast_possible_truncation)]
    fn eval_grad_f32_soa(&self, q: &SoaParticleBuffer, grad_f32_out: &mut [f32]) {
        let n = q.n_particles();
        let d = self.dim();
        let stride = q.stride();
        if d * n < SOA_PAR_ELEM_THRESHOLD {
            for coord in 0..d {
                let mu = self.mean[coord];
                let iv = self.inv_var[coord];
                let qs = q.coord_slice(coord);
                let row = &mut grad_f32_out[coord * stride..coord * stride + n];
                for p in 0..n {
                    row[p] = (-iv * (qs[p] - mu)) as f32;
                }
            }
            return;
        }
        let q_raw = q.raw_slice();
        let mean = &self.mean;
        let inv_var = &self.inv_var;
        grad_f32_out
            .par_chunks_mut(stride)
            .enumerate()
            .for_each(|(coord, g_row)| {
                let mu = mean[coord];
                let iv = inv_var[coord];
                let qs = &q_raw[coord * stride..coord * stride + n];
                let row = &mut g_row[..n];
                for p in 0..n {
                    row[p] = (-iv * (qs[p] - mu)) as f32;
                }
            });
    }
}

/// Coupled-pair hybrid Rosenbrock target in even dimension `dim = 2m`:
/// `log p(x) = -sum_{i=0}^{m-1} [ (a - x_{2i})^2 + b * (x_{2i+1} - x_{2i}^2)^2 ]`.
///
/// Exact analytic marginal moments:
/// - `E[x_{2i}] = a`, `Var[x_{2i}] = 0.5`
/// - `E[x_{2i+1}] = a^2 + 0.5`, `Var[x_{2i+1}] = 1/(2b) + 2 a^2 + 0.5`
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RosenbrockTarget {
    /// Total dimension (must be even and `>= 2`).
    pub dim: usize,
    /// Location parameter `a` (typically `1.0`).
    pub a: f64,
    /// Banana curvature parameter `b > 0` (e.g. `10.0` or `20.0`).
    pub b: f64,
}

impl RosenbrockTarget {
    /// Exact analytic marginal posterior mean for every coordinate.
    #[must_use]
    pub fn exact_means(&self) -> Vec<f64> {
        let mut out = vec![0.0; self.dim];
        for i in (0..self.dim).step_by(2) {
            out[i] = self.a;
            out[i + 1] = self.a * self.a + 0.5;
        }
        out
    }

    /// Exact analytic marginal posterior variance for every coordinate.
    #[must_use]
    pub fn exact_vars(&self) -> Vec<f64> {
        let mut out = vec![0.0; self.dim];
        for i in (0..self.dim).step_by(2) {
            out[i] = 0.5;
            out[i + 1] = 0.5 / self.b + 2.0 * self.a * self.a + 0.5;
        }
        out
    }
}

impl SoaTarget for RosenbrockTarget {
    fn dim(&self) -> usize {
        self.dim
    }

    fn gpu_target_spec(&self) -> Option<GpuSoaTargetSpec> {
        if self.dim >= 2 && self.dim.is_multiple_of(2) {
            Some(GpuSoaTargetSpec::Rosenbrock {
                a: self.a,
                b: self.b,
            })
        } else {
            None
        }
    }

    fn eval_soa(
        &self,
        q: &SoaParticleBuffer,
        logp_out: &mut [f64],
        grad_out: &mut SoaParticleBuffer,
    ) {
        let n_particles = q.n_particles();
        let shift_a = self.a;
        let curv_b = self.b;

        if self.dim * n_particles < SOA_PAR_ELEM_THRESHOLD {
            logp_out[..n_particles].fill(0.0);
            for pair in (0..self.dim).step_by(2) {
                let x0 = q.coord_slice(pair);
                let x1 = q.coord_slice(pair + 1);
                let stride = grad_out.stride();
                let raw = grad_out.raw_slice_mut();
                let (left, right) = raw.split_at_mut((pair + 1) * stride);
                let g0 = &mut left[pair * stride..pair * stride + n_particles];
                let g1 = &mut right[..n_particles];
                for pid in 0..n_particles {
                    let first = x0[pid];
                    let second = x1[pid];
                    let r1 = shift_a - first;
                    let r2 = second - first * first;
                    logp_out[pid] -= r1 * r1 + curv_b * r2 * r2;
                    g0[pid] = 2.0 * r1 + 4.0 * curv_b * first * r2;
                    g1[pid] = -2.0 * curv_b * r2;
                }
            }
            return;
        }

        let g_stride = grad_out.stride();
        let q_stride = q.stride();
        let q_raw = q.raw_slice();
        let n_pairs = self.dim / 2;

        rayon::join(
            || {
                grad_out
                    .raw_slice_mut()
                    .par_chunks_mut(2 * g_stride)
                    .take(n_pairs)
                    .enumerate()
                    .for_each(|(pair_idx, pair_rows)| {
                        let pair = 2 * pair_idx;
                        let x0 = &q_raw[pair * q_stride..pair * q_stride + n_particles];
                        let x1 = &q_raw[(pair + 1) * q_stride..(pair + 1) * q_stride + n_particles];
                        let (r0, r1_slice) = pair_rows.split_at_mut(g_stride);
                        let g0 = &mut r0[..n_particles];
                        let g1 = &mut r1_slice[..n_particles];
                        for pid in 0..n_particles {
                            let first = x0[pid];
                            let second = x1[pid];
                            let r1 = shift_a - first;
                            let r2 = second - first * first;
                            g0[pid] = 2.0 * r1 + 4.0 * curv_b * first * r2;
                            g1[pid] = -2.0 * curv_b * r2;
                        }
                    });
            },
            || {
                logp_out[..n_particles]
                    .par_chunks_mut(SOA_PARTICLE_CHUNK)
                    .enumerate()
                    .for_each(|(chunk_idx, lp_chunk)| {
                        let p0 = chunk_idx * SOA_PARTICLE_CHUNK;
                        let len = lp_chunk.len();
                        lp_chunk.fill(0.0);
                        for pair_idx in 0..n_pairs {
                            let pair = 2 * pair_idx;
                            let x0 = &q_raw[pair * q_stride + p0..pair * q_stride + p0 + len];
                            let x1 = &q_raw
                                [(pair + 1) * q_stride + p0..(pair + 1) * q_stride + p0 + len];
                            for i in 0..len {
                                let first = x0[i];
                                let second = x1[i];
                                let r1 = shift_a - first;
                                let r2 = second - first * first;
                                lp_chunk[i] -= r1 * r1 + curv_b * r2 * r2;
                            }
                        }
                    });
            },
        );
    }

    #[allow(clippy::cast_possible_truncation)]
    fn eval_grad_f32_soa(&self, q: &SoaParticleBuffer, grad_f32_out: &mut [f32]) {
        let n_particles = q.n_particles();
        let stride = q.stride();
        let shift_a = self.a;
        let curv_b = self.b;
        if self.dim * n_particles < SOA_PAR_ELEM_THRESHOLD {
            for pair in (0..self.dim).step_by(2) {
                let x0 = q.coord_slice(pair);
                let x1 = q.coord_slice(pair + 1);
                let (left, right) = grad_f32_out.split_at_mut((pair + 1) * stride);
                let g0 = &mut left[pair * stride..pair * stride + n_particles];
                let g1 = &mut right[..n_particles];
                for pid in 0..n_particles {
                    let first = x0[pid];
                    let second = x1[pid];
                    let r1 = shift_a - first;
                    let r2 = second - first * first;
                    g0[pid] = (2.0 * r1 + 4.0 * curv_b * first * r2) as f32;
                    g1[pid] = (-2.0 * curv_b * r2) as f32;
                }
            }
            return;
        }
        let q_raw = q.raw_slice();
        let n_pairs = self.dim / 2;
        grad_f32_out
            .par_chunks_mut(2 * stride)
            .take(n_pairs)
            .enumerate()
            .for_each(|(pair_idx, pair_rows)| {
                let pair = 2 * pair_idx;
                let x0 = &q_raw[pair * stride..pair * stride + n_particles];
                let x1 = &q_raw[(pair + 1) * stride..(pair + 1) * stride + n_particles];
                let (r0, r1_slice) = pair_rows.split_at_mut(stride);
                let g0 = &mut r0[..n_particles];
                let g1 = &mut r1_slice[..n_particles];
                for pid in 0..n_particles {
                    let first = x0[pid];
                    let second = x1[pid];
                    let r1 = shift_a - first;
                    let r2 = second - first * first;
                    g0[pid] = (2.0 * r1 + 4.0 * curv_b * first * r2) as f32;
                    g1[pid] = (-2.0 * curv_b * r2) as f32;
                }
            });
    }
}

/// Normalized two-component spherical Gaussian mixture target (`log Z = 0.0` exactly):
/// `p(x) = weight_a * N(x | mode_a, sigma_a^2 I) + (1 - weight_a) * N(x | mode_b, sigma_b^2 I)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BimodalGaussianTarget {
    /// Center of mode A.
    pub mode_a: Vec<f64>,
    /// Center of mode B.
    pub mode_b: Vec<f64>,
    /// Standard deviation of mode A (`> 0`).
    pub sigma_a: f64,
    /// Standard deviation of mode B (`> 0`).
    pub sigma_b: f64,
    /// Mixture weight of mode A in `(0, 1)`.
    pub weight_a: f64,
}

impl SoaTarget for BimodalGaussianTarget {
    fn dim(&self) -> usize {
        self.mode_a.len()
    }

    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn eval_soa(
        &self,
        q: &SoaParticleBuffer,
        logp_out: &mut [f64],
        grad_out: &mut SoaParticleBuffer,
    ) {
        let n = q.n_particles();
        let d = self.dim();
        let inv_var_first = 1.0 / (self.sigma_a * self.sigma_a);
        let inv_var_second = 1.0 / (self.sigma_b * self.sigma_b);
        let log_const_first = self.weight_a.ln() - (d as f64) * (self.sigma_a.ln() + HALF_LN_2PI);
        let log_const_second =
            (1.0 - self.weight_a).ln() - (d as f64) * (self.sigma_b.ln() + HALF_LN_2PI);

        let q_stride = q.stride();
        let q_raw = q.raw_slice();
        let mode_a = &self.mode_a;
        let mode_b = &self.mode_b;

        // Zero-allocation fast path for small/chunked particle counts (e.g. L1-resident HMC chunks).
        if n <= SOA_PARTICLE_CHUNK {
            let mut sq_a = [0.0_f64; SOA_PARTICLE_CHUNK];
            let mut sq_b = [0.0_f64; SOA_PARTICLE_CHUNK];
            for coord in 0..d {
                let ma = mode_a[coord];
                let mb = mode_b[coord];
                let qs = q.coord_slice(coord);
                for i in 0..n {
                    let da = qs[i] - ma;
                    let db = qs[i] - mb;
                    sq_a[i] += da * da;
                    sq_b[i] += db * db;
                }
            }
            let mut resp_a = [0.0_f64; SOA_PARTICLE_CHUNK];
            for i in 0..n {
                let la = log_const_first - 0.5 * inv_var_first * sq_a[i];
                let lb = log_const_second - 0.5 * inv_var_second * sq_b[i];
                let m = la.max(lb);
                let ea = (la - m).exp();
                let eb = (lb - m).exp();
                let sum = ea + eb;
                logp_out[i] = m + sum.ln();
                resp_a[i] = ea / sum;
            }
            for coord in 0..d {
                let ma = mode_a[coord];
                let mb = mode_b[coord];
                let qs = q.coord_slice(coord);
                let gs = grad_out.coord_slice_mut(coord);
                for i in 0..n {
                    let ra = resp_a[i];
                    let rb = 1.0 - ra;
                    gs[i] = -ra * inv_var_first * (qs[i] - ma) - rb * inv_var_second * (qs[i] - mb);
                }
            }
            return;
        }

        let mut resp_a = vec![0.0; n];

        let eval_lp_chunk =
            |(chunk_idx, (lp_chunk, ra_chunk)): (usize, (&mut [f64], &mut [f64]))| {
                let p0 = chunk_idx * SOA_PARTICLE_CHUNK;
                let len = lp_chunk.len();
                let mut sq_a = [0.0_f64; SOA_PARTICLE_CHUNK];
                let mut sq_b = [0.0_f64; SOA_PARTICLE_CHUNK];
                for coord in 0..d {
                    let ma = mode_a[coord];
                    let mb = mode_b[coord];
                    let qs = &q_raw[coord * q_stride + p0..coord * q_stride + p0 + len];
                    for i in 0..len {
                        let da = qs[i] - ma;
                        let db = qs[i] - mb;
                        sq_a[i] += da * da;
                        sq_b[i] += db * db;
                    }
                }
                for i in 0..len {
                    let la = log_const_first - 0.5 * inv_var_first * sq_a[i];
                    let lb = log_const_second - 0.5 * inv_var_second * sq_b[i];
                    let m = la.max(lb);
                    let ea = (la - m).exp();
                    let eb = (lb - m).exp();
                    let sum = ea + eb;
                    lp_chunk[i] = m + sum.ln();
                    ra_chunk[i] = ea / sum;
                }
            };

        if d * n < SOA_PAR_ELEM_THRESHOLD {
            logp_out[..n]
                .chunks_mut(SOA_PARTICLE_CHUNK)
                .zip(resp_a.chunks_mut(SOA_PARTICLE_CHUNK))
                .enumerate()
                .for_each(eval_lp_chunk);
            for coord in 0..d {
                let ma = mode_a[coord];
                let mb = mode_b[coord];
                let qs = q.coord_slice(coord);
                let gs = grad_out.coord_slice_mut(coord);
                for p in 0..n {
                    let ra = resp_a[p];
                    let rb = 1.0 - ra;
                    gs[p] = -ra * inv_var_first * (qs[p] - ma) - rb * inv_var_second * (qs[p] - mb);
                }
            }
            return;
        }

        let p_chunks = n.div_ceil(SOA_PARTICLE_CHUNK);
        let p_min = p_chunks.div_ceil(8).max(1);
        logp_out[..n]
            .par_chunks_mut(SOA_PARTICLE_CHUNK)
            .with_min_len(p_min)
            .zip(resp_a.par_chunks_mut(SOA_PARTICLE_CHUNK))
            .enumerate()
            .for_each(eval_lp_chunk);

        let g_stride = grad_out.stride();
        let coord_min = d.div_ceil(8).max(4);
        let resp_ref = &resp_a;
        grad_out
            .raw_slice_mut()
            .par_chunks_mut(g_stride)
            .with_min_len(coord_min)
            .enumerate()
            .for_each(|(coord, g_row)| {
                let ma = mode_a[coord];
                let mb = mode_b[coord];
                let qs = &q_raw[coord * q_stride..coord * q_stride + n];
                let gs = &mut g_row[..n];
                for p in 0..n {
                    let ra = resp_ref[p];
                    let rb = 1.0 - ra;
                    gs[p] = -ra * inv_var_first * (qs[p] - ma) - rb * inv_var_second * (qs[p] - mb);
                }
            });
    }
}

// ============================================================================
// 6. Kernel 1: Persistent Multi-Step Branchless ChEES-HMC (SoA)
// ============================================================================

/// Configuration for [`run_persistent_chees_hmc_soa`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CheesHmcSoaConfig {
    /// Number of persistent outer HMC transitions (zero per-step host readback).
    pub n_steps: usize,
    /// Maximum leapfrog substeps `L` per transition.
    pub n_leapfrog: usize,
    /// Leapfrog step size `epsilon > 0`.
    pub step_size: f64,
    /// Partial momentum refreshment persistence `rho in [0, 1)`.
    pub momentum_persistence: f64,
    /// Enable ChEES Halton-sequence trajectory jittering (`L_t in [1, n_leapfrog]`).
    pub halton_jitter: bool,
    /// Optional diagonal inverse mass matrix (`len == dim`; empty defaults to all `1.0`).
    pub inv_mass_diag: Vec<f64>,
    /// Inner force precision policy (strictly gated by [`allow_f32_forces`]).
    pub force_precision: ForcePrecisionMode,
    /// Root `Philox-4x32-10` seed.
    pub seed: u64,
    /// Starting step offset for deterministic counter-based RNG substreams.
    pub step_offset: u64,
}

impl Default for CheesHmcSoaConfig {
    fn default() -> Self {
        Self {
            n_steps: 64,
            n_leapfrog: 8,
            step_size: 0.12,
            momentum_persistence: 0.0,
            halton_jitter: true,
            inv_mass_diag: Vec::new(),
            force_precision: ForcePrecisionMode::Fp64,
            seed: 42,
            step_offset: 0,
        }
    }
}

/// Symmetric Hamiltonian energy error threshold (`|Delta H| > threshold`) above which a
/// ChEES-HMC transition is classified as a divergence and rejected (preserving detailed
/// balance; matching Stan / Numenomics `MAX_ENERGY_ERROR`).
const CHEES_DIVERGENCE_ENERGY_THRESHOLD: f64 = 1000.0;

/// Returns `true` when a ChEES-HMC transition must be rejected as divergent: either the
/// energy change, proposed log-density, or proposed kinetic energy is non-finite, or
/// `|Delta H| > CHEES_DIVERGENCE_ENERGY_THRESHOLD`.
///
/// The symmetric `|Delta H|` guard (rather than one-sided `Delta H > 1000.0`) is required
/// for exact detailed balance: accepting `Delta H < -1000.0` while rejecting its
/// time-reversed transition (`Delta H_rev = -Delta H > 1000.0`) violates reversibility.
#[inline]
fn is_chees_transition_divergent(log_alpha: f64, lp_prop: f64, kin_prop: f64) -> bool {
    let delta_h = -log_alpha;
    !delta_h.is_finite()
        || !lp_prop.is_finite()
        || !kin_prop.is_finite()
        || delta_h.abs() > CHEES_DIVERGENCE_ENERGY_THRESHOLD
}

/// Exact 23-bit midpoint open-interval uniform map matching WGSL `u32_to_open_uniform`:
/// `u = ((w >> 9) + 0.5) * 2^-23 = (2 * (w / 512) + 1) * 2^-24`, strictly inside `(0, 1)`.
///
/// Backed by the Anneal-verified kernel `numenomics_kernels::soa_index::midpoint_uniform23_numerator`
/// and Lean 4 proof `NumenomicsPPL.midpointUniform23_eq_dyadic24` / `midpointUniform23_lt_one`.
#[inline]
#[must_use]
pub fn u32_to_open_uniform_f32(w: u32) -> f32 {
    #[allow(clippy::cast_precision_loss)]
    let num = numenomics_kernels::soa_index::midpoint_uniform23_numerator(w) as f32;
    num * 5.960_464_5e-8_f32
}

/// Output summary from [`run_persistent_chees_hmc_soa`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CheesHmcSoaResult {
    /// Overall Metropolis–Hastings acceptance rate across all particles and steps.
    pub accept_rate: f64,
    /// Per-particle acceptance counts (`len == n_particles`).
    pub accept_counts: Vec<usize>,
    /// Number of divergent transitions (non-finite proposed energy/kinetic energy or
    /// `|Delta H| > 1000.0`) across all particles and steps.
    pub n_divergent: usize,
    /// Whether mixed `f32` inner forces + Dekker [`DoubleFloat`] MH verification was active.
    pub used_f32_forces: bool,
    /// Whether the kernel executed on a real Vulkan `wgpu` device (vs. CPU SoA host fallback).
    pub executed_on_device: bool,
    /// Predicted `f32` roundoff energy error evaluated by the §4 gate (`f64::NAN` when the
    /// pre-GPU CPU gradient pass is skipped on the direct Vulkan device fast path so callers
    /// never mistake an unevaluated diagnostic for zero error and [`allow_f32_forces`] fails closed).
    pub predicted_f32_roundoff_err: f64,
    /// Final per-coordinate ensemble means across all particles.
    pub final_means: Vec<f64>,
    /// Final per-coordinate ensemble variances across all particles.
    pub final_vars: Vec<f64>,
    /// Total leapfrog force evaluations executed (`n_particles * sum_t L_t`).
    pub total_grad_evals: usize,
}

/// Van der Corput base-2 Halton sequence in `(0, 1]` for ChEES trajectory jittering.
#[inline]
#[must_use]
fn halton_base2(mut index: u64) -> f64 {
    let mut f = 0.5;
    let mut r = 0.0;
    while index > 0 {
        if (index & 1) == 1 {
            r += f;
        }
        index >>= 1;
        f *= 0.5;
    }
    r
}

/// Reserved Philox counter lane (`0xFFFF_FFFF`) for Metropolis–Hastings accept/reject draws
/// under the same `phase_key` as momentum refreshment (which uses lanes `0..dim.div_ceil(2)`).
///
/// Because `Philox-4x32-10` is a 128-bit bijection for any fixed key, keeping momentum lanes
/// strictly below `MH_ACCEPT_COUNTER_LANE` gives a literal, collision-free guarantee matching
/// [`PERSISTENT_CHEES_HMC_SOA_WGSL`] with zero key-hash truncation assumptions.
pub const MH_ACCEPT_COUNTER_LANE: u32 = u32::MAX;

/// Draw an exact 52-bit open uniform `f64` in `[2^-53, 1.0 - 2^-53]` from the reserved
/// [`MH_ACCEPT_COUNTER_LANE`] under the fixed `phase_key` via [`Substream::from_phase_key_at_lane`].
#[inline]
fn draw_mh_accept_uniform_f64(phase_key: [u32; 2], pid: u32, step_id: u64) -> f64 {
    let mut rng =
        Substream::from_phase_key_at_lane(phase_key, pid, step_id, MH_ACCEPT_COUNTER_LANE);
    rng.uniform_f64()
}

/// Draw a standard normal pair `(z0, z1)` via Box–Muller from a [`Substream`].
#[inline]
fn next_normal_pair(rng: &mut Substream) -> (f64, f64) {
    let u1 = rng.uniform_f64();
    let u2 = rng.uniform_f64();
    let rad = (-2.0 * u1.ln()).sqrt();
    let theta = 2.0 * PI * u2;
    (rad * theta.cos(), rad * theta.sin())
}

/// Compute per-particle kinetic energy `K(p) = sum_{coord=0..d} 0.5 * inv_mass[coord] * p[coord, idx]^2`
/// in exact `coord = 0..d` left-fold order (parallelized across contiguous particle chunks).
fn compute_kinetic_chees_soa(buf: &SoaParticleBuffer, inv_mass: &[f64], out: &mut [f64]) {
    let n = buf.n_particles();
    let d = buf.dim();
    if d * n < SOA_PAR_ELEM_THRESHOLD {
        out[..n].fill(0.0);
        for (coord, &im) in inv_mass.iter().enumerate() {
            let ps = buf.coord_slice(coord);
            for p in 0..n {
                out[p] += 0.5 * im * ps[p] * ps[p];
            }
        }
        return;
    }
    let stride = buf.stride();
    let raw = buf.raw_slice();
    out[..n]
        .par_chunks_mut(SOA_PARTICLE_CHUNK)
        .enumerate()
        .for_each(|(chunk_idx, k_chunk)| {
            let p0 = chunk_idx * SOA_PARTICLE_CHUNK;
            let len = k_chunk.len();
            k_chunk.fill(0.0);
            for (coord, &im) in inv_mass.iter().enumerate() {
                let half_im = 0.5 * im;
                let ps = &raw[coord * stride + p0..coord * stride + p0 + len];
                for i in 0..len {
                    k_chunk[i] += half_im * ps[i] * ps[i];
                }
            }
        });
}

/// Evaluates the §4 roundoff and quantization gate once on a warmup/pilot ensemble and returns
/// a **frozen** production [`ForcePrecisionMode`] (`Fp64` or `MixedFp32ForcesDoubleFloatMh`).
///
/// Freezing the precision choice before production preserves exact detailed balance across
/// multi-step batches and allows safe dispatch to the WGSL device path when representable.
///
/// # Errors
/// Returns [`GpuError`] on invalid shapes, step size, or inverse mass vector.
#[allow(clippy::cast_precision_loss)]
pub fn select_force_precision_from_pilot<T: SoaTarget>(
    target: &T,
    pilot_q: &SoaParticleBuffer,
    config: &CheesHmcSoaConfig,
    integrator_err_budget: f64,
) -> Result<ForcePrecisionMode, GpuError> {
    let d = target.dim();
    let n = pilot_q.n_particles();
    if pilot_q.dim() != d {
        return Err(GpuError::ShapeMismatch {
            expected: d,
            actual: pilot_q.dim(),
        });
    }
    if !(config.step_size.is_finite() && config.step_size > 0.0) {
        return Err(GpuError::InvalidLaunchShape(
            "step_size must be finite and > 0".to_owned(),
        ));
    }
    if config.n_leapfrog == 0 {
        return Err(GpuError::InvalidLaunchShape(
            "n_leapfrog must be >= 1".to_owned(),
        ));
    }
    if d.div_ceil(2) >= MH_ACCEPT_COUNTER_LANE as usize {
        return Err(GpuError::InvalidLaunchShape(
            "dimension exceeds disjoint Philox counter-lane budget".to_owned(),
        ));
    }
    let inv_mass = validate_inv_mass_diag(&config.inv_mass_diag, d)?;
    if n == 0 || d == 0 {
        return Ok(ForcePrecisionMode::Fp64);
    }
    let mut lp_cur = vec![0.0; n];
    let mut grad_cur = SoaParticleBuffer::new(d, n, pilot_q.warp_align())?;
    target.eval_soa(pilot_q, &mut lp_cur, &mut grad_cur);
    let grad_sq_sum: f64 = (0..d)
        .map(|c| grad_cur.coord_slice(c).iter().map(|&g| g * g).sum::<f64>())
        .sum();
    let grad_rms = (grad_sq_sum / ((d * n) as f64)).sqrt().max(1e-12);
    let pred_roundoff_err =
        estimate_f32_roundoff_energy_err(d, config.n_leapfrog, config.step_size, grad_rms);
    let gpu_spec = target.gpu_target_spec();
    let quant_safe = gpu_spec
        .as_ref()
        .is_none_or(|s| f32_device_quantization_safe(s, &inv_mass, config));
    let forces_fit_f32 = (0..d).all(|c| {
        grad_cur.coord_slice(c).iter().all(|&g| {
            if g.is_finite() {
                #[allow(clippy::cast_possible_truncation)]
                let g32 = g as f32;
                g32.is_finite() && (g == 0.0 || g32 != 0.0)
            } else {
                true
            }
        })
    });
    if quant_safe && forces_fit_f32 && allow_f32_forces(pred_roundoff_err, integrator_err_budget) {
        Ok(ForcePrecisionMode::MixedFp32ForcesDoubleFloatMh)
    } else {
        Ok(ForcePrecisionMode::Fp64)
    }
}

/// Validate `inv_mass_diag` (empty defaults to `vec![1.0; d]`): every entry must be finite,
/// strictly positive, and have a finite reciprocal and square-root mass.
fn validate_inv_mass_diag(inv_mass_diag: &[f64], d: usize) -> Result<Vec<f64>, GpuError> {
    if inv_mass_diag.is_empty() {
        return Ok(vec![1.0; d]);
    }
    if inv_mass_diag.len() != d {
        return Err(GpuError::ShapeMismatch {
            expected: d,
            actual: inv_mass_diag.len(),
        });
    }
    for (coord, &im) in inv_mass_diag.iter().enumerate() {
        if !im.is_finite() || im <= 0.0 || !(1.0 / im).is_finite() || !(1.0 / im).sqrt().is_finite()
        {
            return Err(GpuError::InvalidLaunchShape(format!(
                "inv_mass_diag[{coord}] must be finite, strictly positive, and have finite sqrt(1/im); got {im}"
            )));
        }
    }
    Ok(inv_mass_diag.to_vec())
}

/// Strictly particle-local, position-only deterministic force kick for [`ForcePrecisionMode::Auto`].
///
/// For each particle `p` independently, inspects only `grad_buf[*, p]` at the current knot `q_p`
/// and rounds particle `p`'s kick to `f32 as f64` iff particle `p`'s own gradient fits finite
/// non-subnormal `f32` and passes [`allow_f32_forces`]. Because the resulting force map
/// `F_auto(q_p)` depends exclusively on `q_p` (independent of initial state, momentum, step count,
/// or other particles), velocity-Verlet remains exactly volume-preserving and time-reversible
/// (`NumenomicsPPL.leapfrogRollout_reversible` / `leapfrogRollout_measurePreserving`).
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn kick_auto_local_forces(
    step_mult: f64,
    n_leapfrog: usize,
    eps: f64,
    integrator_err_budget: f64,
    grad_buf: &SoaParticleBuffer,
    p_buf: &mut SoaParticleBuffer,
    any_f32_used: &mut bool,
) {
    let d = grad_buf.dim();
    let n = grad_buf.n_particles();
    let inv_d = 1.0 / (d.max(1) as f64);
    for p in 0..n {
        let mut sq_sum = 0.0_f64;
        let mut fits_f32 = true;
        for coord in 0..d {
            let g = grad_buf.coord_slice(coord)[p];
            if g.is_finite() {
                sq_sum += g * g;
                let g32 = g as f32;
                if !g32.is_finite() || (g != 0.0 && g32 == 0.0) {
                    fits_f32 = false;
                }
            } else {
                fits_f32 = false;
            }
        }
        let g_rms = (sq_sum * inv_d).sqrt().max(1e-12);
        let pred_err = estimate_f32_roundoff_energy_err(d, n_leapfrog, eps, g_rms);
        let use_f32_p = fits_f32 && allow_f32_forces(pred_err, integrator_err_budget);
        if use_f32_p {
            *any_f32_used = true;
            for coord in 0..d {
                let g32 = grad_buf.coord_slice(coord)[p] as f32;
                p_buf.coord_slice_mut(coord)[p] += step_mult * f64::from(g32);
            }
        } else {
            for coord in 0..d {
                let g64 = grad_buf.coord_slice(coord)[p];
                p_buf.coord_slice_mut(coord)[p] += step_mult * g64;
            }
        }
    }
}

/// Execute persistent multi-step branchless ChEES-HMC in coalesced SoA layout.
///
/// Updates `q` and `momentum` in place across all `config.n_steps` transitions without
/// per-step host readbacks, using deterministic counter-based `Philox-4x32-10` substreams
/// per `(particle, step)` (1-thread vs N-thread bit-identical).
///
/// When `MixedFp32ForcesDoubleFloatMh` is selected (or admitted by [`allow_f32_forces`]
/// under [`ForcePrecisionMode::Auto`]), inner leapfrog forces are evaluated in `f32` SoA
/// while position/momentum integration stays symplectic & time-reversible and Hamiltonian
/// Metropolis–Hastings acceptance uses Dekker [`DoubleFloat`] energy differences — preserving
/// the exact target stationary distribution with zero bias.
///
/// # Errors
/// Returns [`GpuError`] on invalid shapes, step size, or momentum persistence.
pub fn run_persistent_chees_hmc_soa<T: SoaTarget>(
    target: &T,
    q: &mut SoaParticleBuffer,
    momentum: &mut SoaParticleBuffer,
    config: &CheesHmcSoaConfig,
) -> Result<CheesHmcSoaResult, GpuError> {
    run_persistent_chees_hmc_soa_with_snapshots(target, q, momentum, config, true, None)
}

/// Run persistent pure-`f64` ChEES-HMC on a single contiguous particle chunk `p_start..p_start+chunk_n`
/// completely inside L1/L2 cache with zero synchronization barriers across all `config.n_steps`.
///
/// When `record_steps` is `true`, captures each step's post-MH particle coordinates in
/// `snapshots` (flat `[n_steps][dim][chunk_n]`) and per-step acceptance counts in `step_accepts`
/// for Waste-Free Tempered SMC without per-step allocations or barriers.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::needless_range_loop
)]
fn run_chees_hmc_fp64_chunk_serial<T: SoaTarget>(
    target: &T,
    q_parent: &SoaParticleBuffer,
    mom_parent: &SoaParticleBuffer,
    lp_init: &[f64],
    grad_init: &SoaParticleBuffer,
    p_start: usize,
    chunk_n: usize,
    inv_mass: &[f64],
    sqrt_mass: &[f64],
    config: &CheesHmcSoaConfig,
    phase_key: [u32; 2],
    record_steps: bool,
) -> (
    SoaParticleBuffer,
    SoaParticleBuffer,
    Vec<usize>,
    usize,
    usize,
    Vec<f64>,
    Vec<usize>,
) {
    let d = target.dim();
    let align = q_parent.warp_align();
    let mut q = SoaParticleBuffer::new(d, chunk_n, align).expect("valid chunk SoA");
    let mut momentum = SoaParticleBuffer::new(d, chunk_n, align).expect("valid chunk SoA");
    let mut grad_cur = SoaParticleBuffer::new(d, chunk_n, align).expect("valid chunk SoA");
    let mut grad_prop = SoaParticleBuffer::new(d, chunk_n, align).expect("valid chunk SoA");
    let mut q_prop = SoaParticleBuffer::new(d, chunk_n, align).expect("valid chunk SoA");
    let mut p_prop = SoaParticleBuffer::new(d, chunk_n, align).expect("valid chunk SoA");

    for coord in 0..d {
        q.coord_slice_mut(coord)
            .copy_from_slice(&q_parent.coord_slice(coord)[p_start..p_start + chunk_n]);
        momentum
            .coord_slice_mut(coord)
            .copy_from_slice(&mom_parent.coord_slice(coord)[p_start..p_start + chunk_n]);
        grad_cur
            .coord_slice_mut(coord)
            .copy_from_slice(&grad_init.coord_slice(coord)[p_start..p_start + chunk_n]);
    }
    let mut lp_cur = lp_init[p_start..p_start + chunk_n].to_vec();
    let mut lp_prop = vec![0.0_f64; chunk_n];
    let mut kin_cur = vec![0.0_f64; chunk_n];
    let mut kin_prop = vec![0.0_f64; chunk_n];
    let mut accept_counts = vec![0_usize; chunk_n];
    let mut accepted_mask = vec![false; chunk_n];
    // Odd padded stride prevents power-of-2 L1 cache-set aliasing during transpose.
    let noise_d_stride = d | 1;
    let mut noise_buf = vec![0.0_f64; chunk_n * noise_d_stride];

    let mut snapshots = if record_steps {
        vec![0.0_f64; config.n_steps * d * chunk_n]
    } else {
        Vec::new()
    };
    let mut step_accepts_vec = if record_steps {
        vec![0_usize; config.n_steps]
    } else {
        Vec::new()
    };

    let rho = config.momentum_persistence;
    let noise_scale = (1.0 - rho * rho).sqrt();
    let eps = config.step_size;
    let half_eps = 0.5 * eps;
    let mut total_grad_evals = 0_usize;
    let mut n_divergent = 0_usize;

    for step in 0..config.n_steps {
        let step_id = config.step_offset + (step as u64);
        let l_steps = if config.halton_jitter && config.n_leapfrog > 1 {
            let h = halton_base2(step_id + 1);
            ((h * (config.n_leapfrog as f64)).ceil() as usize).clamp(1, config.n_leapfrog)
        } else {
            config.n_leapfrog
        };

        // 1. Per-particle deterministic Philox noise (using GLOBAL particle index `p_start + p`).
        for p in 0..chunk_n {
            let mut rng = Substream::from_phase_key(phase_key, (p_start + p) as u32, step_id);
            let row = &mut noise_buf[p * noise_d_stride..p * noise_d_stride + d];
            let mut j = 0;
            while j < d {
                let (z0, z1) = next_normal_pair(&mut rng);
                row[j] = z0;
                if j + 1 < d {
                    row[j + 1] = z1;
                }
                j += 2;
            }
        }

        // Refresh momentum + compute K(p_0) + copy q/p into proposal + initial half-kick.
        kin_cur.fill(0.0);
        for coord in 0..d {
            let sm = sqrt_mass[coord];
            let im = inv_mass[coord];
            let qs = q.coord_slice(coord);
            let qp = q_prop.coord_slice_mut(coord);
            let ps = momentum.coord_slice_mut(coord);
            let pp = p_prop.coord_slice_mut(coord);
            let gs = grad_cur.coord_slice(coord);
            for p in 0..chunk_n {
                let p_new = rho * ps[p] + noise_scale * sm * noise_buf[p * noise_d_stride + coord];
                ps[p] = p_new;
                kin_cur[p] += 0.5 * im * p_new * p_new;
                qp[p] = qs[p];
                pp[p] = p_new + half_eps * gs[p];
            }
        }

        // 2. Branchless symplectic leapfrog rollout (`l_steps` substeps).
        for lf in 0..l_steps {
            for (coord, &im) in inv_mass.iter().enumerate() {
                let qs = q_prop.coord_slice_mut(coord);
                let ps = p_prop.coord_slice(coord);
                for p in 0..chunk_n {
                    qs[p] += eps * im * ps[p];
                }
            }
            target.eval_soa(&q_prop, &mut lp_prop, &mut grad_prop);
            let step_mult = if lf + 1 == l_steps { half_eps } else { eps };
            for coord in 0..d {
                let gs = grad_prop.coord_slice(coord);
                let ps = p_prop.coord_slice_mut(coord);
                for p in 0..chunk_n {
                    ps[p] += step_mult * gs[p];
                }
            }
        }
        total_grad_evals += chunk_n * l_steps;

        // Compute proposed kinetic energy K(p_1).
        kin_prop.fill(0.0);
        for (coord, &im) in inv_mass.iter().enumerate() {
            let ps = p_prop.coord_slice(coord);
            for p in 0..chunk_n {
                kin_prop[p] += 0.5 * im * ps[p] * ps[p];
            }
        }

        // 3. Exact f64 Metropolis–Hastings accept/reject using reserved disjoint counter lane
        //    `MH_ACCEPT_COUNTER_LANE` under `phase_key` (literal bijection separation).
        let mut step_acc = 0_usize;
        for p in 0..chunk_n {
            let u = draw_mh_accept_uniform_f64(phase_key, (p_start + p) as u32, step_id);
            let log_alpha = (-lp_cur[p] + kin_cur[p]) - (-lp_prop[p] + kin_prop[p]);
            let is_div = is_chees_transition_divergent(log_alpha, lp_prop[p], kin_prop[p]);
            if is_div {
                n_divergent += 1;
            }
            let accept = !is_div && u.ln() < log_alpha;
            accepted_mask[p] = accept;
            if accept {
                accept_counts[p] += 1;
                lp_cur[p] = lp_prop[p];
                step_acc += 1;
            }
        }

        for coord in 0..d {
            let qs = q.coord_slice_mut(coord);
            let qp = q_prop.coord_slice(coord);
            let ps = momentum.coord_slice_mut(coord);
            let pp = p_prop.coord_slice(coord);
            let gc = grad_cur.coord_slice_mut(coord);
            let gp = grad_prop.coord_slice(coord);
            for p in 0..chunk_n {
                if accepted_mask[p] {
                    qs[p] = qp[p];
                    ps[p] = pp[p];
                    gc[p] = gp[p];
                } else {
                    ps[p] = -ps[p];
                }
            }
        }

        if record_steps {
            step_accepts_vec[step] = step_acc;
            let step_base = step * d * chunk_n;
            for coord in 0..d {
                snapshots[step_base + coord * chunk_n..step_base + (coord + 1) * chunk_n]
                    .copy_from_slice(q.coord_slice(coord));
            }
        }
    }

    (
        q,
        momentum,
        accept_counts,
        n_divergent,
        total_grad_evals,
        snapshots,
        step_accepts_vec,
    )
}

/// Internal ChEES-HMC driver supporting single-fork particle-chunk parallelism across all
/// `config.n_steps` and an optional Waste-Free SMC multi-step snapshot capture.
#[allow(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::needless_range_loop
)]
fn run_persistent_chees_hmc_soa_with_snapshots<T: SoaTarget>(
    target: &T,
    q: &mut SoaParticleBuffer,
    momentum: &mut SoaParticleBuffer,
    config: &CheesHmcSoaConfig,
    allow_device_path: bool,
    mut step_sink: Option<(&mut SoaParticleBuffer, usize, &mut f64, &mut usize)>,
) -> Result<CheesHmcSoaResult, GpuError> {
    #[cfg(not(feature = "vulkan"))]
    let _ = allow_device_path;

    let d = target.dim();
    let n = q.n_particles();
    if q.dim() != d || momentum.dim() != d || momentum.n_particles() != n {
        return Err(GpuError::ShapeMismatch {
            expected: d * n,
            actual: momentum.dim() * momentum.n_particles(),
        });
    }
    if config.step_size <= 0.0 || !config.step_size.is_finite() {
        return Err(GpuError::InvalidLaunchShape(
            "step_size must be finite and > 0".to_owned(),
        ));
    }
    if !(0.0..1.0).contains(&config.momentum_persistence) {
        return Err(GpuError::InvalidLaunchShape(
            "momentum_persistence must be in [0, 1)".to_owned(),
        ));
    }
    if config.n_leapfrog == 0 {
        return Err(GpuError::InvalidLaunchShape(
            "n_leapfrog must be >= 1".to_owned(),
        ));
    }
    if d.div_ceil(2) >= MH_ACCEPT_COUNTER_LANE as usize {
        return Err(GpuError::InvalidLaunchShape(
            "dimension exceeds disjoint Philox counter-lane budget".to_owned(),
        ));
    }

    let inv_mass = validate_inv_mass_diag(&config.inv_mass_diag, d)?;

    #[cfg(feature = "vulkan")]
    if allow_device_path
        && matches!(
            config.force_precision,
            ForcePrecisionMode::MixedFp32ForcesDoubleFloatMh
        )
        && let Some(spec) = target.gpu_target_spec()
        && f32_device_quantization_safe(&spec, &inv_mass, config)
        && let Some(device_res) =
            try_run_persistent_chees_hmc_wgpu(&spec, q, momentum, &inv_mass, config)
    {
        return device_res;
    }

    let sqrt_mass: Vec<f64> = inv_mass.iter().map(|&im| (1.0 / im).sqrt()).collect();

    let align = q.warp_align();
    let stride = q.stride();
    let mut lp_cur = vec![0.0; n];
    let mut grad_cur = SoaParticleBuffer::new(d, n, align)?;
    target.eval_soa(q, &mut lp_cur, &mut grad_cur);

    // Diagnostic-only initial RMS gradient summary (never used to switch Auto dynamics).
    let grad_sq_sum: f64 = (0..d)
        .map(|c| grad_cur.coord_slice(c).iter().map(|&g| g * g).sum::<f64>())
        .sum();
    let grad_rms = (grad_sq_sum / ((d * n) as f64)).sqrt().max(1e-12);
    let pred_roundoff_err =
        estimate_f32_roundoff_energy_err(d, config.n_leapfrog, config.step_size, grad_rms);

    let phase_key = Philox4x32::derive_phase_key(config.seed, PhaseDomain::Production);

    // Fast path for pure-`f64` persistent ChEES-HMC: partition `n` particles into L1/L2-sized
    // chunks and execute ALL `config.n_steps` inside ONE single Rayon fork-join (zero per-step
    // and zero per-leapfrog thread barriers, 100% bit-exact via global particle indices).
    let total_work = n
        .saturating_mul(d)
        .saturating_mul(config.n_steps)
        .saturating_mul(config.n_leapfrog);
    if !cfg!(miri)
        && matches!(config.force_precision, ForcePrecisionMode::Fp64)
        && config.n_steps > 0
        && n >= 64
        && total_work >= 131_072
    {
        let max_chunks = rayon::current_num_threads().max(1);
        let chunk_n = n.div_ceil(max_chunks).clamp(16, 128);
        let chunk_ranges: Vec<(usize, usize)> = (0..n)
            .step_by(chunk_n)
            .map(|p0| (p0, (n - p0).min(chunk_n)))
            .collect();
        let record_steps = step_sink.is_some();
        let q_ref: &SoaParticleBuffer = q;
        let mom_ref: &SoaParticleBuffer = momentum;
        let lp_ref: &[f64] = &lp_cur;
        let grad_ref: &SoaParticleBuffer = &grad_cur;

        let chunk_results: Vec<_> = chunk_ranges
            .par_iter()
            .map(|&(p0, len)| {
                run_chees_hmc_fp64_chunk_serial(
                    target,
                    q_ref,
                    mom_ref,
                    lp_ref,
                    grad_ref,
                    p0,
                    len,
                    &inv_mass,
                    &sqrt_mass,
                    config,
                    phase_key,
                    record_steps,
                )
            })
            .collect();

        let mut accept_counts = vec![0_usize; n];
        let mut n_divergent = 0_usize;
        let mut total_grad_evals = 0_usize;
        let mut per_step_accepts = if record_steps {
            vec![0_usize; config.n_steps]
        } else {
            Vec::new()
        };

        for ((p0, len), (q_ch, p_ch, acc_ch, div_ch, evals_ch, snaps_ch, step_acc_ch)) in
            chunk_ranges.into_iter().zip(chunk_results)
        {
            for coord in 0..d {
                q.coord_slice_mut(coord)[p0..p0 + len].copy_from_slice(q_ch.coord_slice(coord));
                momentum.coord_slice_mut(coord)[p0..p0 + len]
                    .copy_from_slice(p_ch.coord_slice(coord));
            }
            accept_counts[p0..p0 + len].copy_from_slice(&acc_ch);
            n_divergent += div_ch;
            total_grad_evals += evals_ch;
            if let Some((ref mut dst_buf, base_stride, _, _)) = step_sink {
                for step in 0..config.n_steps {
                    per_step_accepts[step] += step_acc_ch[step];
                    let step_offset = (step + 1) * base_stride + p0;
                    let src_step_base = step * d * len;
                    for coord in 0..d {
                        dst_buf.coord_slice_mut(coord)[step_offset..step_offset + len]
                            .copy_from_slice(
                                &snaps_ch[src_step_base + coord * len
                                    ..src_step_base + (coord + 1) * len],
                            );
                    }
                }
            }
        }

        if let Some((_, _, accept_sum, accept_stages)) = step_sink {
            let n_f = n as f64;
            for acc in per_step_accepts {
                *accept_sum += (acc as f64) / n_f;
                *accept_stages += 1;
            }
        }

        let total_accepts: usize = accept_counts.iter().sum();
        let denom = (n * config.n_steps).max(1) as f64;
        return Ok(CheesHmcSoaResult {
            accept_rate: (total_accepts as f64) / denom,
            accept_counts,
            n_divergent,
            used_f32_forces: false,
            executed_on_device: false,
            predicted_f32_roundoff_err: pred_roundoff_err,
            final_means: q.coord_means(),
            final_vars: q.coord_vars(),
            total_grad_evals,
        });
    }

    // Serial/small, mixed-f32-force, or particle-local Auto path (zero per-step heap allocations).
    let mut lp_prop = vec![0.0; n];
    let mut grad_prop = SoaParticleBuffer::new(d, n, align)?;
    let mut q_prop = SoaParticleBuffer::new(d, n, align)?;
    let mut p_prop = SoaParticleBuffer::new(d, n, align)?;
    let is_mixed_f32 = matches!(
        config.force_precision,
        ForcePrecisionMode::MixedFp32ForcesDoubleFloatMh
    );
    let mut grad_f32_buf = if is_mixed_f32 {
        vec![0.0_f32; q.backing_len()]
    } else {
        Vec::new()
    };
    let mut used_f32_forces = is_mixed_f32;

    let rho = config.momentum_persistence;
    let noise_scale = (1.0 - rho * rho).sqrt();
    let eps = config.step_size;
    let half_eps = 0.5 * eps;

    let noise_d_stride = d | 1;
    let mut noise_buf = if config.n_steps > 0 {
        vec![0.0_f64; n * noise_d_stride]
    } else {
        Vec::new()
    };
    let mut accepted_mask = vec![false; n];
    let mut accept_counts = vec![0_usize; n];
    let mut n_divergent = 0_usize;
    let mut total_grad_evals = 0_usize;
    let mut kin_cur = vec![0.0; n];
    let mut kin_prop = vec![0.0; n];

    for step in 0..config.n_steps {
        let step_id = config.step_offset + (step as u64);
        let l_steps = if config.halton_jitter && config.n_leapfrog > 1 {
            let h = halton_base2(step_id + 1);
            ((h * (config.n_leapfrog as f64)).ceil() as usize).clamp(1, config.n_leapfrog)
        } else {
            config.n_leapfrog
        };

        // 1. Partial momentum refreshment (hoisted flat buffer, deterministic Philox).
        for p in 0..n {
            let mut rng = Substream::from_phase_key(phase_key, p as u32, step_id);
            let z_slice = &mut noise_buf[p * noise_d_stride..p * noise_d_stride + d];
            let mut j = 0;
            while j < d {
                let (z0, z1) = next_normal_pair(&mut rng);
                z_slice[j] = z0;
                if j + 1 < d {
                    z_slice[j + 1] = z1;
                }
                j += 2;
            }
        }

        kin_cur.fill(0.0);
        for coord in 0..d {
            let sm = sqrt_mass[coord];
            let im = inv_mass[coord];
            let ps = momentum.coord_slice_mut(coord);
            for p in 0..n {
                let p_new = rho * ps[p] + noise_scale * sm * noise_buf[p * noise_d_stride + coord];
                ps[p] = p_new;
                kin_cur[p] += 0.5 * im * p_new * p_new;
            }
        }

        q_prop.raw_slice_mut().copy_from_slice(q.raw_slice());
        p_prop.raw_slice_mut().copy_from_slice(momentum.raw_slice());

        // 2. Branchless symplectic leapfrog rollout (`l_steps` substeps).
        match config.force_precision {
            ForcePrecisionMode::MixedFp32ForcesDoubleFloatMh => {
                let kick_symmetric_f32 =
                    |step_mult: f64,
                     q_buf: &SoaParticleBuffer,
                     p_buf: &mut SoaParticleBuffer,
                     g32_buf: &mut [f32],
                     lp_tmp: &mut [f64],
                     g64_tmp: &mut SoaParticleBuffer,
                     evals: &mut usize| {
                        target.eval_grad_f32_soa(q_buf, g32_buf);
                        *evals += n;
                        let has_overflow = (0..d).any(|c| {
                            g32_buf[c * stride..c * stride + n]
                                .iter()
                                .any(|g| !g.is_finite())
                        });
                        if has_overflow {
                            target.eval_soa(q_buf, lp_tmp, g64_tmp);
                            *evals += n;
                            for coord in 0..d {
                                let g32 = &g32_buf[coord * stride..coord * stride + n];
                                let g64 = g64_tmp.coord_slice(coord);
                                let ps = p_buf.coord_slice_mut(coord);
                                for p in 0..n {
                                    let force = if g32[p].is_finite() {
                                        f64::from(g32[p])
                                    } else {
                                        g64[p]
                                    };
                                    ps[p] += step_mult * force;
                                }
                            }
                        } else {
                            for coord in 0..d {
                                let g32 = &g32_buf[coord * stride..coord * stride + n];
                                let ps = p_buf.coord_slice_mut(coord);
                                for p in 0..n {
                                    ps[p] += step_mult * f64::from(g32[p]);
                                }
                            }
                        }
                    };
                kick_symmetric_f32(
                    half_eps,
                    &q_prop,
                    &mut p_prop,
                    &mut grad_f32_buf,
                    &mut lp_prop,
                    &mut grad_prop,
                    &mut total_grad_evals,
                );
                for lf in 0..l_steps {
                    for (coord, &im) in inv_mass.iter().enumerate() {
                        let qs = q_prop.coord_slice_mut(coord);
                        let ps = p_prop.coord_slice(coord);
                        for p in 0..n {
                            qs[p] += eps * im * ps[p];
                        }
                    }
                    let step_mult = if lf + 1 == l_steps { half_eps } else { eps };
                    kick_symmetric_f32(
                        step_mult,
                        &q_prop,
                        &mut p_prop,
                        &mut grad_f32_buf,
                        &mut lp_prop,
                        &mut grad_prop,
                        &mut total_grad_evals,
                    );
                }
                target.eval_soa(&q_prop, &mut lp_prop, &mut grad_prop);
                total_grad_evals += n;
            }
            ForcePrecisionMode::Auto {
                integrator_err_budget,
            } => {
                kick_auto_local_forces(
                    half_eps,
                    config.n_leapfrog,
                    eps,
                    integrator_err_budget,
                    &grad_cur,
                    &mut p_prop,
                    &mut used_f32_forces,
                );
                for lf in 0..l_steps {
                    for (coord, &im) in inv_mass.iter().enumerate() {
                        let qs = q_prop.coord_slice_mut(coord);
                        let ps = p_prop.coord_slice(coord);
                        for p in 0..n {
                            qs[p] += eps * im * ps[p];
                        }
                    }
                    target.eval_soa(&q_prop, &mut lp_prop, &mut grad_prop);
                    let step_mult = if lf + 1 == l_steps { half_eps } else { eps };
                    kick_auto_local_forces(
                        step_mult,
                        config.n_leapfrog,
                        eps,
                        integrator_err_budget,
                        &grad_prop,
                        &mut p_prop,
                        &mut used_f32_forces,
                    );
                }
                total_grad_evals += n * l_steps;
            }
            ForcePrecisionMode::Fp64 => {
                for coord in 0..d {
                    let gs = grad_cur.coord_slice(coord);
                    let ps = p_prop.coord_slice_mut(coord);
                    for p in 0..n {
                        ps[p] += half_eps * gs[p];
                    }
                }
                for lf in 0..l_steps {
                    for (coord, &im) in inv_mass.iter().enumerate() {
                        let qs = q_prop.coord_slice_mut(coord);
                        let ps = p_prop.coord_slice(coord);
                        for p in 0..n {
                            qs[p] += eps * im * ps[p];
                        }
                    }
                    target.eval_soa(&q_prop, &mut lp_prop, &mut grad_prop);
                    let step_mult = if lf + 1 == l_steps { half_eps } else { eps };
                    for coord in 0..d {
                        let gs = grad_prop.coord_slice(coord);
                        let ps = p_prop.coord_slice_mut(coord);
                        for p in 0..n {
                            ps[p] += step_mult * gs[p];
                        }
                    }
                }
                total_grad_evals += n * l_steps;
            }
        }

        compute_kinetic_chees_soa(&p_prop, &inv_mass, &mut kin_prop);

        // 3. Exact Metropolis–Hastings accept/reject in native `f64` using reserved disjoint
        //    counter lane `MH_ACCEPT_COUNTER_LANE` under `phase_key`.
        let mut step_accepts = 0_usize;
        for p in 0..n {
            let u = draw_mh_accept_uniform_f64(phase_key, p as u32, step_id);
            let log_alpha = (-lp_cur[p] + kin_cur[p]) - (-lp_prop[p] + kin_prop[p]);
            let is_div = is_chees_transition_divergent(log_alpha, lp_prop[p], kin_prop[p]);
            if is_div {
                n_divergent += 1;
            }
            let accept = !is_div && u.ln() < log_alpha;
            accepted_mask[p] = accept;
            if accept {
                accept_counts[p] += 1;
                lp_cur[p] = lp_prop[p];
                step_accepts += 1;
            }
        }

        for coord in 0..d {
            let qs = q.coord_slice_mut(coord);
            let qp = q_prop.coord_slice(coord);
            let ps = momentum.coord_slice_mut(coord);
            let pp = p_prop.coord_slice(coord);
            let gc = grad_cur.coord_slice_mut(coord);
            let gp = grad_prop.coord_slice(coord);
            for p in 0..n {
                if accepted_mask[p] {
                    qs[p] = qp[p];
                    ps[p] = pp[p];
                    gc[p] = gp[p];
                } else {
                    ps[p] = -ps[p];
                }
            }
        }

        if let Some((ref mut dst_buf, base_stride, ref mut accept_sum, ref mut accept_stages)) =
            step_sink
        {
            **accept_sum += (step_accepts as f64) / (n as f64);
            **accept_stages += 1;
            let offset = (step + 1) * base_stride;
            for coord in 0..d {
                let dst = dst_buf.coord_slice_mut(coord);
                let src = q.coord_slice(coord);
                dst[offset..offset + n].copy_from_slice(src);
            }
        }
    }

    let total_accepts: usize = accept_counts.iter().sum();
    let denom = (n * config.n_steps).max(1) as f64;
    Ok(CheesHmcSoaResult {
        accept_rate: (total_accepts as f64) / denom,
        accept_counts,
        n_divergent,
        used_f32_forces,
        executed_on_device: false,
        predicted_f32_roundoff_err: pred_roundoff_err,
        final_means: q.coord_means(),
        final_vars: q.coord_vars(),
        total_grad_evals,
    })
}

// ============================================================================
// 7. Kernel 2: Waste-Free Tempered SMC (SoA)
// ============================================================================

/// Configuration for [`run_waste_free_tempered_smc_soa`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TemperedSmcSoaConfig {
    /// Total ensemble size `N = n_ancestors * chain_length`.
    pub n_particles: usize,
    /// Number of resampled ancestors `M` per tempering stage (must divide `n_particles`).
    /// Setting `n_ancestors < n_particles` activates Dau & Chopin (2022) waste-free SMC
    /// where each ancestor runs `P - 1 = (N / M) - 1` HMC steps and all `N` states are kept.
    pub n_ancestors: usize,
    /// Leapfrog steps per mutation transition.
    pub n_leapfrog: usize,
    /// Leapfrog step size `epsilon > 0`.
    pub step_size: f64,
    /// Target CESS fraction in `(0, 1)` for adaptive tempering schedule bisection.
    pub cess_target_fraction: f64,
    /// Maximum tempering stages (safety bound).
    pub max_stages: usize,
    /// Reference Gaussian prior mean (`len == dim`).
    pub prior_mean: Vec<f64>,
    /// Reference Gaussian prior std (`len == dim`, all `> 0`).
    pub prior_std: Vec<f64>,
    /// Root `Philox-4x32-10` seed.
    pub seed: u64,
}

/// Output from [`run_waste_free_tempered_smc_soa`].
#[derive(Clone, Debug, PartialEq)]
pub struct TemperedSmcSoaResult {
    /// Final particle ensemble at `beta = 1.0` in coalesced SoA layout.
    pub particles: SoaParticleBuffer,
    /// Unbiased-in-Z log normalizing constant estimate `log Z_hat`.
    pub log_z_hat: f64,
    /// Adaptive inverse-temperature ladder `0.0 = beta_0 < beta_1 < ... <= beta_T = 1.0`.
    pub betas: Vec<f64>,
    /// Per-stage relative CESS (`CESS / N`) achieved at each tempering step.
    pub cess_fractions: Vec<f64>,
    /// Final per-coordinate posterior mean.
    pub posterior_mean: Vec<f64>,
    /// Final per-coordinate posterior variance.
    pub posterior_var: Vec<f64>,
    /// Mean HMC mutation acceptance rate across all stages.
    pub mean_accept_rate: f64,
}

/// Tempered target `log pi_beta(x) = (1 - beta) * log pi_0(x) + beta * log pi_1(x)`.
///
/// Fuses the analytical diagonal Gaussian prior directly into `logp_out` and `grad_out`
/// after evaluating `self.target.eval_soa`, avoiding any per-substep `SoaParticleBuffer`
/// or `Vec` heap allocation while staying bit-identical to explicit prior evaluation.
struct TemperedTarget<'a, T: SoaTarget> {
    target: &'a T,
    prior: &'a AnisotropicGaussianTarget,
    prior_log_norm: f64,
    beta: f64,
}

impl<T: SoaTarget> SoaTarget for TemperedTarget<'_, T> {
    fn dim(&self) -> usize {
        self.target.dim()
    }

    fn eval_soa(
        &self,
        q: &SoaParticleBuffer,
        logp_out: &mut [f64],
        grad_out: &mut SoaParticleBuffer,
    ) {
        let n = q.n_particles();
        let d = self.dim();
        self.target.eval_soa(q, logp_out, grad_out);

        let b = self.beta;
        let one_minus_b = 1.0 - b;
        let log_norm = self.prior_log_norm;
        let q_stride = q.stride();
        let g_stride = grad_out.stride();
        let q_raw = q.raw_slice();
        let mean = &self.prior.mean;
        let inv_var = &self.prior.inv_var;

        let combine_lp_chunk = |(chunk_idx, lp_chunk): (usize, &mut [f64])| {
            let p0 = chunk_idx * SOA_PARTICLE_CHUNK;
            let len = lp_chunk.len();
            let mut lp_prior = [log_norm; SOA_PARTICLE_CHUNK];
            for coord in 0..d {
                let mu = mean[coord];
                let iv = inv_var[coord];
                let qs = &q_raw[coord * q_stride + p0..coord * q_stride + p0 + len];
                for i in 0..len {
                    let diff = qs[i] - mu;
                    lp_prior[i] -= 0.5 * iv * diff * diff;
                }
            }
            for i in 0..len {
                lp_chunk[i] = one_minus_b * lp_prior[i] + b * lp_chunk[i];
            }
        };

        if d * n < SOA_PAR_ELEM_THRESHOLD {
            logp_out[..n]
                .chunks_mut(SOA_PARTICLE_CHUNK)
                .enumerate()
                .for_each(combine_lp_chunk);
            for coord in 0..d {
                let mu = mean[coord];
                let iv = inv_var[coord];
                let qs = q.coord_slice(coord);
                let gt = grad_out.coord_slice_mut(coord);
                for p in 0..n {
                    let gp = -iv * (qs[p] - mu);
                    gt[p] = one_minus_b * gp + b * gt[p];
                }
            }
            return;
        }

        rayon::join(
            || {
                logp_out[..n]
                    .par_chunks_mut(SOA_PARTICLE_CHUNK)
                    .enumerate()
                    .for_each(combine_lp_chunk);
            },
            || {
                grad_out
                    .raw_slice_mut()
                    .par_chunks_mut(g_stride)
                    .enumerate()
                    .for_each(|(coord, g_row)| {
                        let mu = mean[coord];
                        let iv = inv_var[coord];
                        let qs = &q_raw[coord * q_stride..coord * q_stride + n];
                        let gt = &mut g_row[..n];
                        for p in 0..n {
                            let gp = -iv * (qs[p] - mu);
                            gt[p] = one_minus_b * gp + b * gt[p];
                        }
                    });
            },
        );
    }
}

/// Compute relative Conditional ESS `CESS(delta_beta) / N` for uniform-weight particles
/// without temporary heap allocations.
#[allow(clippy::cast_precision_loss)]
fn relative_cess(log_potential: &[f64], delta_beta: f64) -> f64 {
    let n = log_potential.len();
    let n_f = n as f64;
    let mut max1 = f64::NEG_INFINITY;
    let mut max2 = f64::NEG_INFINITY;
    for &lp in log_potential {
        let v = delta_beta * lp;
        max1 = max1.max(v);
        max2 = max2.max(2.0 * v);
    }
    let lse1 = if max1.is_finite() {
        let sum1: f64 = log_potential
            .iter()
            .map(|&lp| (delta_beta * lp - max1).exp())
            .sum();
        max1 + sum1.ln()
    } else {
        max1
    };
    let lse2 = if max2.is_finite() {
        let sum2: f64 = log_potential
            .iter()
            .map(|&lp| (2.0 * (delta_beta * lp) - max2).exp())
            .sum();
        max2 + sum2.ln()
    } else {
        max2
    };
    if !lse1.is_finite() || !lse2.is_finite() {
        return 0.0;
    }
    // CESS / N = (sum w_i)^2 / (N * sum w_i^2) = exp(2*lse1 - lse2 - ln(N))
    (2.0 * lse1 - lse2 - n_f.ln()).exp().clamp(0.0, 1.0)
}

/// Bisect `delta_beta in (0, 1 - beta]` so `CESS(delta_beta) / N >= target_frac`.
fn choose_delta_beta(log_potential: &[f64], beta: f64, target_frac: f64) -> f64 {
    let remaining = 1.0 - beta;
    if relative_cess(log_potential, remaining) >= target_frac {
        return remaining;
    }
    let mut lo = 0.0;
    let mut hi = remaining;
    for _ in 0..48 {
        let mid = f64::midpoint(lo, hi);
        if relative_cess(log_potential, mid) >= target_frac {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo.max(1e-6_f64.min(remaining))
}

/// Systematic resampling over `log_w` with finite `lse = log_sum_exp(log_w)`.
///
/// Tracks `last_finite_idx` over finite positive-weight slots, clamps `cdf[last_finite_idx] = 1.0`,
/// and advances `cursor` while `cursor < last_finite_idx && (!log_w[cursor].is_finite() || cdf[cursor] <= u)`
/// (strict `u < cdf`), ensuring neither `u == 0.0` nor CDF rounding below `1.0` can ever select a
/// `-inf` (zero-weight) particle (`#333`).
#[allow(clippy::cast_precision_loss)]
fn systematic_resample_from_log_weights(
    log_w: &[f64],
    lse: f64,
    u0: f64,
    cdf: &mut [f64],
    ancestor_idx: &mut [usize],
) {
    let n = log_w.len();
    let m = ancestor_idx.len();
    let mut acc = 0.0_f64;
    let mut last_finite_idx = 0_usize;
    let mut found_positive = false;
    for p in 0..n {
        if log_w[p].is_finite() {
            let w = (log_w[p] - lse).exp();
            if w > 0.0 {
                acc += w;
                last_finite_idx = p;
                found_positive = true;
            }
        }
        cdf[p] = acc;
    }
    debug_assert!(
        found_positive,
        "finite LSE guarantees at least one positive weight"
    );
    cdf[last_finite_idx] = 1.0;

    let mut cursor = 0_usize;
    for (a, slot) in ancestor_idx.iter_mut().enumerate() {
        let u = (u0 + (a as f64)) / (m as f64);
        while cursor < last_finite_idx && (!log_w[cursor].is_finite() || cdf[cursor] <= u) {
            cursor += 1;
        }
        *slot = cursor;
    }
}

/// Categorical draw from normalized weights `norm_w` paired with raw `log_w` for `u in [0, 1)`.
///
/// Tracks `last_finite_idx`, skips `-inf` / zero-weight slots, and tests strict `u < cdf`
/// so neither `u == 0.0` with candidate `0` at `-inf` nor CDF rounding `< 1.0` with
/// candidate `K - 1` at `-inf` can ever select a `-inf` slot (`#333`).
fn select_categorical_from_weights(log_w: &[f64], norm_w: &[f64], u: f64) -> usize {
    let mut last_finite_idx = 0_usize;
    let mut found_positive = false;
    let mut cdf = 0.0_f64;
    for (j, (&lw, &w)) in log_w.iter().zip(norm_w.iter()).enumerate() {
        if !lw.is_finite() || w <= 0.0 {
            continue;
        }
        last_finite_idx = j;
        found_positive = true;
        cdf += w;
        if u < cdf {
            return j;
        }
    }
    debug_assert!(
        found_positive,
        "finite LSE guarantees at least one positive weight"
    );
    last_finite_idx
}

/// Execute GPU-style Waste-Free Tempered SMC in coalesced SoA layout.
///
/// # Errors
/// Returns [`GpuError`] if configuration shapes or parameters are invalid, or
/// [`GpuError::WeightExtinction`] if a tempering stage produces a non-finite log-sum-exp
/// across particle incremental weights (e.g. all `-inf` or any `NaN` / `+inf`).
#[allow(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::many_single_char_names
)]
pub fn run_waste_free_tempered_smc_soa<T: SoaTarget>(
    target: &T,
    config: &TemperedSmcSoaConfig,
) -> Result<TemperedSmcSoaResult, GpuError> {
    let d = target.dim();
    let n = config.n_particles;
    let m = config.n_ancestors;
    if n == 0 || m == 0 || !n.is_multiple_of(m) {
        return Err(GpuError::InvalidLaunchShape(format!(
            "n_ancestors ({m}) must be >= 1 and divide n_particles ({n})"
        )));
    }
    if config.prior_mean.len() != d || config.prior_std.len() != d {
        return Err(GpuError::ShapeMismatch {
            expected: d,
            actual: config.prior_mean.len(),
        });
    }
    if !(0.0..1.0).contains(&config.cess_target_fraction) {
        return Err(GpuError::InvalidLaunchShape(
            "cess_target_fraction must be in (0, 1)".to_owned(),
        ));
    }

    let chain_len = n / m;
    let prior = AnisotropicGaussianTarget {
        mean: config.prior_mean.clone(),
        inv_var: config.prior_std.iter().map(|&s| 1.0 / (s * s)).collect(),
    };
    let prior_log_norm = prior.log_norm();

    // 1. Initialize N particles from reference prior pi_0 in SoA layout (hoisted flat buffer).
    let mut particles = SoaParticleBuffer::with_default_align(d, n)?;
    let init_key = Philox4x32::derive_phase_key(config.seed, PhaseDomain::Pilot);
    let mut draws_flat = vec![0.0_f64; n * d];
    let gen_init_particle = |(p, x): (usize, &mut [f64])| {
        let mut rng = Substream::from_phase_key(init_key, p as u32, 0);
        let mut j = 0;
        while j < d {
            let (z0, z1) = next_normal_pair(&mut rng);
            x[j] = config.prior_mean[j] + config.prior_std[j] * z0;
            if j + 1 < d {
                x[j + 1] = config.prior_mean[j + 1] + config.prior_std[j + 1] * z1;
            }
            j += 2;
        }
    };
    if n >= 32 && d * n >= SOA_PAR_RNG_THRESHOLD {
        draws_flat
            .par_chunks_mut(d)
            .enumerate()
            .for_each(gen_init_particle);
    } else {
        draws_flat
            .chunks_mut(d)
            .enumerate()
            .for_each(gen_init_particle);
    }
    for coord in 0..d {
        let qs = particles.coord_slice_mut(coord);
        for (p, dst) in qs.iter_mut().enumerate() {
            *dst = draws_flat[p * d + coord];
        }
    }

    let mut beta = 0.0_f64;
    let mut log_z_hat = 0.0_f64;
    let mut betas = vec![0.0_f64];
    let mut cess_fractions = Vec::new();
    let mut lp_target = vec![0.0; n];
    let mut lp_prior = vec![0.0; n];
    let mut log_pot = vec![0.0; n];
    let mut log_w = vec![0.0; n];
    let mut cdf = vec![0.0; n];
    let mut ancestor_idx = vec![0_usize; m];
    let mut grad_scratch = SoaParticleBuffer::with_default_align(d, n)?;
    let mut ancestors = SoaParticleBuffer::with_default_align(d, m)?;
    let mut mom = SoaParticleBuffer::with_default_align(d, m)?;
    let mut next_particles = SoaParticleBuffer::with_default_align(d, n)?;

    let resamp_key = Philox4x32::derive_phase_key(config.seed, PhaseDomain::Resampling);
    let mut accept_sum = 0.0_f64;
    let mut accept_stages = 0_usize;

    for stage in 0..config.max_stages {
        if beta >= 1.0 - 1e-12 {
            break;
        }
        target.eval_soa(&particles, &mut lp_target, &mut grad_scratch);
        // Compute reference Gaussian prior log-density directly (no unused gradient writes).
        lp_prior.fill(prior_log_norm);
        for coord in 0..d {
            let mu = prior.mean[coord];
            let iv = prior.inv_var[coord];
            let qs = particles.coord_slice(coord);
            for p in 0..n {
                let diff = qs[p] - mu;
                lp_prior[p] -= 0.5 * iv * diff * diff;
            }
        }
        for p in 0..n {
            log_pot[p] = lp_target[p] - lp_prior[p];
        }

        let delta_beta = choose_delta_beta(&log_pot, beta, config.cess_target_fraction);
        let next_beta = (beta + delta_beta).min(1.0);
        let actual_db = next_beta - beta;
        cess_fractions.push(relative_cess(&log_pot, actual_db));

        for p in 0..n {
            log_w[p] = actual_db * log_pot[p];
        }
        let lse = log_sum_exp(&log_w);
        if !lse.is_finite() {
            return Err(GpuError::WeightExtinction {
                detail: format!(
                    "waste-free tempered SMC stage {stage} (beta={next_beta:.6}): non-finite log-sum-exp ({lse}) across {n} particles"
                ),
            });
        }
        log_z_hat += lse - (n as f64).ln();

        // Normalized CDF + systematic resampling of M ancestors: skip `-inf`/zero-weight
        // slots with strict `u < cdf` and bound `cursor <= last_finite_idx` so `u == 0.0`
        // or CDF rounding can never select a `-inf` particle (#333).
        let mut rng = Substream::from_phase_key(resamp_key, 0, stage as u64);
        let u0 = rng.uniform_f64_half_open();
        systematic_resample_from_log_weights(&log_w, lse, u0, &mut cdf, &mut ancestor_idx);
        // Coalesced `coord`-outer gather of resampled ancestors.
        for coord in 0..d {
            let src = particles.coord_slice(coord);
            let dst = ancestors.coord_slice_mut(coord);
            for (a, &src_idx) in ancestor_idx.iter().enumerate() {
                dst[a] = src[src_idx];
            }
        }

        // Waste-Free Mutation: retain ancestors (slot 0) + (chain_len - 1) HMC steps,
        // or when chain_len == 1 run 2 HMC steps on all M = N particles.
        let tempered = TemperedTarget {
            target,
            prior: &prior,
            prior_log_norm,
            beta: next_beta,
        };
        mom.raw_slice_mut().fill(0.0);

        if chain_len == 1 {
            let hmc_cfg = CheesHmcSoaConfig {
                n_steps: 2,
                n_leapfrog: config.n_leapfrog,
                step_size: config.step_size,
                momentum_persistence: 0.0,
                halton_jitter: true,
                inv_mass_diag: Vec::new(),
                force_precision: ForcePrecisionMode::Fp64,
                seed: config.seed.wrapping_add(10_000 + stage as u64),
                step_offset: 0,
            };
            let res = run_persistent_chees_hmc_soa(&tempered, &mut ancestors, &mut mom, &hmc_cfg)?;
            accept_sum += res.accept_rate;
            accept_stages += 1;
            core::mem::swap(&mut particles, &mut ancestors);
        } else {
            // Slot 0 = resampled ancestors themselves.
            for coord in 0..d {
                let dst = next_particles.coord_slice_mut(coord);
                let src = ancestors.coord_slice(coord);
                dst[0..m].copy_from_slice(src);
            }
            // Slots 1..chain_len = sequential HMC transitions of the M ancestors in a single
            // persistent carry-over rollout (carries `(lp, grad)` and scratch buffers across
            // all `chain_len - 1` steps, eliminating `chain_len - 2` redundant initial
            // `eval_soa` calls and `4 * (chain_len - 1)` `SoaParticleBuffer` allocations).
            let hmc_cfg = CheesHmcSoaConfig {
                n_steps: chain_len - 1,
                n_leapfrog: config.n_leapfrog,
                step_size: config.step_size,
                momentum_persistence: 0.0,
                halton_jitter: true,
                inv_mass_diag: Vec::new(),
                force_precision: ForcePrecisionMode::Fp64,
                seed: config.seed.wrapping_add(10_000 + stage as u64),
                step_offset: 1,
            };
            let _res = run_persistent_chees_hmc_soa_with_snapshots(
                &tempered,
                &mut ancestors,
                &mut mom,
                &hmc_cfg,
                false,
                Some((&mut next_particles, m, &mut accept_sum, &mut accept_stages)),
            )?;
            core::mem::swap(&mut particles, &mut next_particles);
        }

        beta = next_beta;
        betas.push(beta);
    }

    let posterior_mean = particles.coord_means();
    let posterior_var = particles.coord_vars();
    let mean_accept_rate = if accept_stages > 0 {
        accept_sum / (accept_stages as f64)
    } else {
        0.0
    };

    Ok(TemperedSmcSoaResult {
        particles,
        log_z_hat,
        betas,
        cess_fractions,
        posterior_mean,
        posterior_var,
        mean_accept_rate,
    })
}

// ============================================================================
// 8. Kernel 3: Batched Plate Block Conditional SIR (SoA)
// ============================================================================

/// Zero-magic-number §4 Square-Root Allocation Law for Block Conditional SIR:
/// `K_i^* = 1 + ceil(sqrt(2 * (1 + chi2_hat) * C_i))`, where `C_i = c_phi / (N * c_block)`.
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub fn optimal_csir_candidates(chi2_hat: f64, c_phi: f64, n_blocks: usize, c_block: f64) -> usize {
    if n_blocks == 0
        || !c_block.is_finite()
        || c_block <= 0.0
        || !c_phi.is_finite()
        || c_phi <= 0.0
        || !chi2_hat.is_finite()
    {
        return 2;
    }
    let c_i = c_phi / ((n_blocks as f64) * c_block);
    let radicand = (2.0 * (1.0 + chi2_hat.max(0.0)) * c_i).max(0.0);
    if !radicand.is_finite() {
        return usize::MAX;
    }
    1_usize
        .saturating_add(radicand.sqrt().ceil() as usize)
        .max(2)
}

/// Configuration for [`run_batched_block_csir_soa`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BlockCsirSoaConfig {
    /// Number of independent plate blocks `N`.
    pub n_blocks: usize,
    /// Number of candidates `K` per block (`>= 2`).
    pub n_candidates: usize,
    /// Parameter dimension per block `d_b >= 1`.
    pub block_dim: usize,
    /// Per-block diagonal Gaussian proposal means (`len == n_blocks * block_dim`, row-major).
    pub proposal_means: Vec<f64>,
    /// Per-block diagonal Gaussian proposal stds (`len == n_blocks * block_dim`, all `> 0`).
    pub proposal_stds: Vec<f64>,
    /// Root `Philox-4x32-10` seed.
    pub seed: u64,
    /// Step index for counter-based RNG substreams.
    pub step_idx: u64,
}

/// Output from [`run_batched_block_csir_soa`].
#[derive(Clone, Debug, PartialEq)]
pub struct BlockCsirSoaResult {
    /// One categorically resampled draw per block (`[block_dim, align(n_blocks)]` SoA).
    pub resampled_draws: SoaParticleBuffer,
    /// Selected candidate index `k in 0..K` for each block (`len == n_blocks`).
    pub selected_indices: Vec<usize>,
    /// Unbiased-in-Z per-block log normalizing constant estimate `log Z_hat_i` (`len == n_blocks`).
    pub block_log_z: Vec<f64>,
    /// Rao-Blackwellized per-block posterior mean (`[block_dim, align(n_blocks)]` SoA).
    pub rb_means: SoaParticleBuffer,
    /// Rao-Blackwellized per-block posterior variance (`[block_dim, align(n_blocks)]` SoA).
    pub rb_vars: SoaParticleBuffer,
    /// Per-block importance-weight ESS (`len == n_blocks`).
    pub block_ess: Vec<f64>,
}

struct BlockSummary {
    log_z: f64,
    chosen: usize,
    ess: f64,
    rb_mu: Vec<f64>,
    rb_var: Vec<f64>,
}

/// Evaluate `N * K` independent low-`d` block proposals in a single coalesced flat SoA
/// launch `[block_dim, align(N * K)]`, performing per-block categorical resampling,
/// unbiased `log Z_hat_i` estimation, and Rao-Blackwellized posterior moment accumulation.
///
/// When `conditional_states` is `Some(states)` (`[block_dim, align(N)]`), candidate `k = 0`
/// of each block is fixed to the conditioning state (exact Conditional SIR invariance);
/// when `None`, all `K` candidates are fresh i.i.d. draws (exact SIR / unbiased `Z_hat_i`).
///
/// `eval_block_logp(block_idx, candidate_flat_idx, proposals_soa)` returns `log p_i(x_{i,k})`.
///
/// # Errors
/// Returns [`GpuError`] on invalid shapes or parameters, or [`GpuError::WeightExtinction`]
/// if any block's candidate log-weights have a non-finite log-sum-exp (e.g. all `-inf` or
/// any `NaN` / `+inf`).
#[allow(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::many_single_char_names
)]
pub fn run_batched_block_csir_soa<F>(
    config: &BlockCsirSoaConfig,
    conditional_states: Option<&SoaParticleBuffer>,
    eval_block_logp: F,
) -> Result<BlockCsirSoaResult, GpuError>
where
    F: Fn(usize, usize, &SoaParticleBuffer) -> f64 + Sync,
{
    let n = config.n_blocks;
    let k = config.n_candidates;
    let d = config.block_dim;
    if n == 0 || k < 2 || d == 0 {
        return Err(GpuError::InvalidLaunchShape(format!(
            "Block CSIR requires n_blocks >= 1, n_candidates >= 2, block_dim >= 1 (got N={n}, K={k}, d={d})"
        )));
    }
    let expected_prop = n * d;
    if config.proposal_means.len() != expected_prop || config.proposal_stds.len() != expected_prop {
        return Err(GpuError::ShapeMismatch {
            expected: expected_prop,
            actual: config.proposal_means.len(),
        });
    }
    if let Some(cond) = conditional_states
        && (cond.dim() != d || cond.n_particles() != n)
    {
        return Err(GpuError::ShapeMismatch {
            expected: n * d,
            actual: cond.dim() * cond.n_particles(),
        });
    }

    let total_candidates = n * k;
    let mut proposals_soa = SoaParticleBuffer::with_default_align(d, total_candidates)?;
    let prop_key = Philox4x32::derive_phase_key(config.seed, PhaseDomain::Production);

    // 1. Generate all N * K proposals into flat coalesced SoA `[d, align(N * K)]`.
    let raw_proposals: Vec<Vec<f64>> = (0..total_candidates)
        .into_par_iter()
        .map(|flat| {
            let block_i = flat / k;
            let cand_k = flat % k;
            if cand_k == 0
                && let Some(cond) = conditional_states
            {
                return (0..d).map(|c| cond.get(c, block_i)).collect();
            }
            let mut rng = Substream::from_phase_key(prop_key, flat as u32, config.step_idx);
            let mut x = vec![0.0; d];
            let mut j = 0;
            while j < d {
                let (z0, z1) = next_normal_pair(&mut rng);
                let idx0 = block_i * d + j;
                x[j] = config.proposal_means[idx0] + config.proposal_stds[idx0] * z0;
                if j + 1 < d {
                    let idx1 = block_i * d + j + 1;
                    x[j + 1] = config.proposal_means[idx1] + config.proposal_stds[idx1] * z1;
                }
                j += 2;
            }
            x
        })
        .collect();

    for coord in 0..d {
        let slice = proposals_soa.coord_slice_mut(coord);
        for (dst, row) in slice.iter_mut().zip(&raw_proposals) {
            *dst = row[coord];
        }
    }

    // 2. Coalesced flat evaluation of log importance weights log w_{i,k} = log p_i(x) - log q_i(x).
    let log_weights: Vec<f64> = (0..total_candidates)
        .into_par_iter()
        .map(|flat| {
            let block_i = flat / k;
            let log_p = eval_block_logp(block_i, flat, &proposals_soa);
            let mut log_q = 0.0;
            for coord in 0..d {
                let idx = block_i * d + coord;
                let mu = config.proposal_means[idx];
                let sd = config.proposal_stds[idx];
                let diff = (proposals_soa.get(coord, flat) - mu) / sd;
                log_q -= 0.5 * diff * diff + sd.ln() + HALF_LN_2PI;
            }
            log_p - log_q
        })
        .collect();

    // 3. Per-block log Z_hat_i, ESS, categorical resampling, and Rao-Blackwellized moments.
    let is_conditional = conditional_states.is_some();
    let resamp_key = Philox4x32::derive_phase_key(config.seed, PhaseDomain::Resampling);
    let block_summaries: Vec<Result<BlockSummary, GpuError>> = (0..n)
        .into_par_iter()
        .map(|block_i| {
            let base = block_i * k;
            let lw = &log_weights[base..base + k];
            let lse = log_sum_exp(lw);
            if !lse.is_finite() {
                return Err(GpuError::WeightExtinction {
                    detail: format!(
                        "batched block CSIR block {block_i}: non-finite log-sum-exp ({lse}) across {k} candidates"
                    ),
                });
            }
            // In conditional mode (incumbent at slot 0), unbiased block evidence averages
            // strictly over the K - 1 fresh candidate weights (slots 1..K); categorical
            // transition resampling and Rao-Blackwellized moments still use all K candidates.
            let log_z = if is_conditional {
                let lse_fresh = log_sum_exp(&lw[1..]);
                lse_fresh - ((k - 1) as f64).ln()
            } else {
                lse - (k as f64).ln()
            };

            let mut norm_w = vec![0.0; k];
            let mut sum_w2 = 0.0;
            for j in 0..k {
                let w = (lw[j] - lse).exp();
                norm_w[j] = w;
                sum_w2 += w * w;
            }
            let ess = if sum_w2 > 0.0 { 1.0 / sum_w2 } else { 0.0 };

            // Categorical resampling draw: track `last_finite_idx`, skip `-inf`/zero-weight
            // slots, and check strict `u < cdf` so neither `u == 0.0` nor CDF rounding can
            // ever select a `-inf` candidate (#333).
            let mut rng = Substream::from_phase_key(resamp_key, block_i as u32, config.step_idx);
            let u = rng.uniform_f64_half_open();
            let chosen = select_categorical_from_weights(lw, &norm_w, u);

            // Rao-Blackwellized posterior mean & variance across all K candidates.
            let mut rb_mu = vec![0.0; d];
            let mut rb_var = vec![0.0; d];
            for coord in 0..d {
                let mut mu = 0.0;
                for (j, &weight) in norm_w.iter().enumerate() {
                    mu += weight * proposals_soa.get(coord, base + j);
                }
                let mut var = 0.0;
                for (j, &weight) in norm_w.iter().enumerate() {
                    let diff = proposals_soa.get(coord, base + j) - mu;
                    var += weight * diff * diff;
                }
                rb_mu[coord] = mu;
                rb_var[coord] = var;
            }
            Ok(BlockSummary {
                log_z,
                chosen,
                ess,
                rb_mu,
                rb_var,
            })
        })
        .collect();
    let block_summaries: Vec<BlockSummary> = block_summaries
        .into_iter()
        .collect::<Result<Vec<_>, GpuError>>()?;

    let mut resampled_draws = SoaParticleBuffer::with_default_align(d, n)?;
    let mut rb_means = SoaParticleBuffer::with_default_align(d, n)?;
    let mut rb_vars = SoaParticleBuffer::with_default_align(d, n)?;
    let mut block_log_z = Vec::with_capacity(n);
    let mut selected_indices = Vec::with_capacity(n);
    let mut block_ess = Vec::with_capacity(n);

    for (block_i, summary) in block_summaries.into_iter().enumerate() {
        block_log_z.push(summary.log_z);
        selected_indices.push(summary.chosen);
        block_ess.push(summary.ess);
        let flat_chosen = block_i * k + summary.chosen;
        for coord in 0..d {
            resampled_draws.set(coord, block_i, proposals_soa.get(coord, flat_chosen));
            rb_means.set(coord, block_i, summary.rb_mu[coord]);
            rb_vars.set(coord, block_i, summary.rb_var[coord]);
        }
    }

    Ok(BlockCsirSoaResult {
        resampled_draws,
        selected_indices,
        block_log_z,
        rb_means,
        rb_vars,
        block_ess,
    })
}

// ============================================================================
// 9. Device Free-Width Profiler (`measure_free_width_curve`)
// ============================================================================

/// Single measurement point on the empirical device batch-width cost curve `c(B)`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FreeWidthPoint {
    /// Batch size `B` (number of parallel particles/chains).
    pub batch_size: usize,
    /// Measured wall-clock cost per batched evaluation `c(B)` in seconds.
    pub cost_secs: f64,
    /// Throughput `B / c(B)` in particle-evaluations per second.
    pub throughput: f64,
    /// Estimated working-set memory footprint in bytes for this batch size.
    pub memory_bytes: usize,
}

/// Empirical free-width curve returned by [`measure_free_width_curve`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FreeWidthProfile {
    /// Measured `(B, c(B), B / c(B))` sweep points in increasing order of `B`.
    pub points: Vec<FreeWidthPoint>,
    /// Optimal free parallel width `W = argmax_B (B / c(B))` under `memory_budget_bytes`.
    pub optimal_width: usize,
    /// Peak measured throughput `W / c(W)` in particle-evaluations per second.
    pub peak_throughput: f64,
    /// Configured memory budget `M_mem` in bytes.
    pub memory_budget_bytes: usize,
}

/// Empirically sweep batch sizes `B in {1, 2, 4, 8, ...}` under memory budget
/// `memory_budget_bytes` (`M_mem`) to measure `c(B)` and return `W = argmax_B B / c(B)`
/// for Cascade vNext's §4 zero-magic-number kernel selector.
///
/// # Errors
/// Returns [`GpuError::InvalidLaunchShape`] if `dim == 0`, `max_batch == 0`, or
/// `memory_budget_bytes` cannot fit even `B = 1`.
#[allow(clippy::cast_precision_loss)]
pub fn measure_free_width_curve<T: SoaTarget>(
    target: &T,
    memory_budget_bytes: usize,
    max_batch: usize,
    iters_per_point: usize,
) -> Result<FreeWidthProfile, GpuError> {
    let d = target.dim();
    if d == 0 || max_batch == 0 || iters_per_point == 0 {
        return Err(GpuError::InvalidLaunchShape(
            "dim, max_batch, and iters_per_point must all be >= 1".to_owned(),
        ));
    }

    // Working set per batch: q + grad (2 SoA f64 buffers) + logp (1 f64 per particle).
    let mut points = Vec::new();
    let mut b = 1_usize;
    while b <= max_batch {
        let stride = b.div_ceil(DEFAULT_WARP_ALIGN) * DEFAULT_WARP_ALIGN;
        let mem_bytes =
            2 * d * stride * core::mem::size_of::<f64>() + b * core::mem::size_of::<f64>();
        if mem_bytes > memory_budget_bytes {
            break;
        }

        let mut q = SoaParticleBuffer::with_default_align(d, b)?;
        for coord in 0..d {
            let s = q.coord_slice_mut(coord);
            for (p, v) in s.iter_mut().enumerate() {
                *v = 0.01 * ((p + coord) as f64);
            }
        }
        let mut lp = vec![0.0; b];
        let mut grad = SoaParticleBuffer::with_default_align(d, b)?;

        // Warmup evaluation.
        target.eval_soa(&q, &mut lp, &mut grad);

        // Timed sweep (take median of 3 mini-trials to suppress OS jitter).
        let mut trial_secs = [0.0_f64; 3];
        for slot in &mut trial_secs {
            let t0 = Instant::now();
            for _ in 0..iters_per_point {
                target.eval_soa(&q, &mut lp, &mut grad);
                core::hint::black_box(&lp);
            }
            *slot = t0.elapsed().as_secs_f64() / (iters_per_point as f64);
        }
        trial_secs.sort_by(f64::total_cmp);
        let cost_secs = trial_secs[1].max(1e-12);
        let throughput = (b as f64) / cost_secs;

        points.push(FreeWidthPoint {
            batch_size: b,
            cost_secs,
            throughput,
            memory_bytes: mem_bytes,
        });

        match b.checked_mul(2) {
            Some(next) => b = next,
            None => break,
        }
    }

    let best = points
        .iter()
        .copied()
        .max_by(|a, b| a.throughput.total_cmp(&b.throughput))
        .ok_or_else(|| {
            GpuError::InvalidLaunchShape(format!(
                "memory_budget_bytes ({memory_budget_bytes}) too small for B=1 at dim={d}"
            ))
        })?;

    Ok(FreeWidthProfile {
        points,
        optimal_width: best.batch_size,
        peak_throughput: best.throughput,
        memory_budget_bytes,
    })
}

/// Kernel choice returned by the §4 zero-magic-number predicted wall-clock law.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VnextKernelChoice {
    /// Branchless fixed-shape ChEES-HMC (preferred at wide free parallel width `W`).
    CheesHmc,
    /// Pooled `BdLr`-NUTS (preferred at narrow free parallel width `W`).
    PooledNuts,
}

/// Select between ChEES-HMC and Pooled NUTS using §4's zero-magic-number wall-clock law:
/// minimize `S_k(B) + n_k * tau_k(B)` where `tau_k(B) = c(B) * g_bar_k(B) / (B * e_k)`.
///
/// Requires `batch_size >= 2 * (metric_rank + 2)` to admit cross-fold ChEES-HMC.
#[must_use]
#[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
pub fn select_kernel_by_wall_clock(
    batch_size: usize,
    metric_rank: usize,
    c_batch: f64,
    warmup_cost_chees: f64,
    warmup_cost_nuts: f64,
    n_req_ess: f64,
    g_bar_chees: f64,
    e_chees: f64,
    g_bar_nuts_lockstep: f64,
    e_nuts: f64,
) -> VnextKernelChoice {
    if batch_size < 2 * (metric_rank + 2) || e_chees <= 0.0 {
        return VnextKernelChoice::PooledNuts;
    }
    if e_nuts <= 0.0 {
        return VnextKernelChoice::CheesHmc;
    }
    let b_f = batch_size as f64;
    let tau_chees = (c_batch * g_bar_chees) / (b_f * e_chees);
    let tau_nuts = (c_batch * g_bar_nuts_lockstep) / (b_f * e_nuts);
    let total_chees = warmup_cost_chees + n_req_ess * tau_chees;
    let total_nuts = warmup_cost_nuts + n_req_ess * tau_nuts;
    if total_chees <= total_nuts {
        VnextKernelChoice::CheesHmc
    } else {
        VnextKernelChoice::PooledNuts
    }
}

// ============================================================================
// 10. Lockstep Batched ROW-MHMC (SoA)
// ============================================================================

/// Batched SoA target evaluating log-density and gradient for the first `n_active`
/// particles of a [`SoaParticleBuffer`] in one coalesced call.
///
/// `RowMhmcSoa` runs with `n_active == q.n_particles()` at every substep (zero branch
/// divergence across chains), so a batched GPU oracle sees exactly one call per lockstep
/// leapfrog substep irrespective of the chains' individual window origins; a host-side
/// scalar oracle restricts itself to the active prefix (see [`ScalarAsBatchedTarget`]).
pub trait BatchedSoaTarget: Send + Sync {
    /// Parameter dimension `d`.
    fn dim(&self) -> usize;

    /// Evaluate `logp_out[p]` and `grad_out[d, p]` for `p < n_active` at the positions in
    /// `q`. Entries at `p >= n_active` (if any) are left untouched.
    fn eval_grad_batch_soa(
        &self,
        q: &SoaParticleBuffer,
        n_active: usize,
        logp_out: &mut [f64],
        grad_out: &mut SoaParticleBuffer,
    );
}

/// Adapter exposing any scalar [`SoaTarget`] as a [`BatchedSoaTarget`] over the active
/// prefix `p < n_active` of the SoA buffer.
#[derive(Clone, Copy, Debug)]
pub struct ScalarAsBatchedTarget<'a, T: SoaTarget + ?Sized>(pub &'a T);

impl<T: SoaTarget + ?Sized> BatchedSoaTarget for ScalarAsBatchedTarget<'_, T> {
    fn dim(&self) -> usize {
        self.0.dim()
    }

    fn eval_grad_batch_soa(
        &self,
        q: &SoaParticleBuffer,
        n_active: usize,
        logp_out: &mut [f64],
        grad_out: &mut SoaParticleBuffer,
    ) {
        let n_active = n_active.min(q.n_particles());
        if n_active == 0 {
            return;
        }
        if n_active == q.n_particles() {
            self.0.eval_soa(q, logp_out, grad_out);
            return;
        }
        // Restrict to the active prefix through a temporary SoA buffer: the scalar
        // `SoaTarget` contract evaluates every particle of the buffer it is given.
        let d = q.dim();
        let mut sub = SoaParticleBuffer::new(d, n_active, q.warp_align()).expect("valid SoA shape");
        let mut sub_grad =
            SoaParticleBuffer::new(d, n_active, q.warp_align()).expect("valid SoA shape");
        for coord in 0..d {
            sub.coord_slice_mut(coord)
                .copy_from_slice(&q.coord_slice(coord)[..n_active]);
        }
        self.0
            .eval_soa(&sub, &mut logp_out[..n_active], &mut sub_grad);
        for coord in 0..d {
            grad_out.coord_slice_mut(coord)[..n_active]
                .copy_from_slice(sub_grad.coord_slice(coord));
        }
    }
}

/// Configuration for [`run_row_mhmc_soa_batched`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RowMhmcSoaConfig {
    /// Number of ROW-MHMC windows (transitions) per chain.
    pub n_steps: usize,
    /// Window length `L >= 2` (states per transition, the incoming state included).
    pub window_len: usize,
    /// Leapfrog step size `h > 0`.
    pub step_size: f64,
    /// Antithetic strength `eta in [0, 1)` (`0` is plain Boltzmann selection).
    pub eta: f64,
    /// Diagonal inverse mass (`len == dim`, all `> 0`; empty defaults to all `1.0`).
    /// Fresh momenta are drawn `p0_j ~ N(0, M_j)` with `M_j = 1 / inv_mass_diag[j]`.
    pub inv_mass_diag: Vec<f64>,
    /// Root `Philox-4x32-10` seed.
    pub seed: u64,
    /// Starting step offset for deterministic counter-based RNG substreams.
    pub step_offset: u64,
}

impl Default for RowMhmcSoaConfig {
    fn default() -> Self {
        Self {
            n_steps: 100,
            window_len: 8,
            step_size: 0.25,
            eta: 0.5,
            inv_mass_diag: Vec::new(),
            seed: 42,
            step_offset: 0,
        }
    }
}

/// Output of [`run_row_mhmc_soa_batched`].
#[derive(Clone, Debug, PartialEq)]
pub struct RowMhmcSoaOutput {
    /// Draws `[chain][step][coord]` (`C = q.n_particles()` chains, `n_steps` each).
    pub chains: Vec<Vec<Vec<f64>>>,
    /// Fraction of transitions whose selected window state differs from the origin
    /// (`selected != i0`), pooled over chains and steps (`0` when `n_steps == 0`).
    pub move_rate: f64,
    /// Batched oracle calls made: exactly `1 + n_steps * (window_len - 1)`
    /// (one initial evaluation, then `L - 1` lockstep substeps per window).
    pub batch_eval_calls: u64,
}

/// Per-chain L1-resident state for lockstep batched `ROW-MHMC`.
///
/// Each chain's entire working set (`q0`, `p0`, `grad0`, `cur_q`, `cur_p`, `cur_grad`,
/// `window_q/p/grad`, and selection scratch) is stored contiguously in coordinate order
/// (`[0..dim]`), so every inner leapfrog kick/drift, Boltzmann mean, feature norm, and
/// dot product runs branchlessly with unit-stride SIMD in L1 cache and zero per-step
/// heap allocations.
struct RowMhmcChain {
    c: usize,
    q0: Vec<f64>,
    p0: Vec<f64>,
    grad0: Vec<f64>,
    cur_p: Vec<f64>,
    cur_grad: Vec<f64>,
    p_out: Vec<f64>,
    /// Flat `[L][dim]` window positions.
    window_q: Vec<f64>,
    /// Flat `[L][dim]` window momenta.
    window_p: Vec<f64>,
    /// Flat `[L][dim]` window gradients.
    window_grad: Vec<f64>,
    energies: Vec<f64>,
    lp_win: Vec<f64>,
    lp_cur: f64,
    origin: usize,
    sel_u: f64,
    fwd_alive: bool,
    bwd_alive: bool,
    draws: Vec<Vec<f64>>,
    total_moves: u64,
}

/// Per-worker L1-resident scratch buffers reused across all chains during antithetic
/// Boltzmann selection (`finish_step_and_select`), avoiding per-chain `L * D` allocations.
struct RowMhmcSelectScratch {
    weights: Vec<f64>,
    bar: Vec<f64>,
    features: Vec<f64>,
    row: Vec<f64>,
}

impl RowMhmcSelectScratch {
    fn new(d: usize, l: usize) -> Self {
        Self {
            weights: vec![0.0_f64; l],
            bar: vec![0.0_f64; d],
            features: vec![0.0_f64; l * d],
            row: vec![0.0_f64; l],
        }
    }
}

impl RowMhmcChain {
    fn new(
        c: usize,
        d: usize,
        l: usize,
        n_steps: usize,
        q0: Vec<f64>,
        grad0: Vec<f64>,
        lp_cur: f64,
    ) -> Self {
        Self {
            c,
            q0,
            p0: vec![0.0_f64; d],
            grad0,
            cur_p: vec![0.0_f64; d],
            cur_grad: vec![0.0_f64; d],
            p_out: vec![0.0_f64; d],
            window_q: vec![0.0_f64; l * d],
            window_p: vec![0.0_f64; l * d],
            window_grad: vec![0.0_f64; l * d],
            energies: vec![f64::INFINITY; l],
            lp_win: vec![f64::NEG_INFINITY; l],
            lp_cur,
            origin: 0,
            sel_u: 0.0,
            fwd_alive: true,
            bwd_alive: true,
            draws: Vec::with_capacity(n_steps),
            total_moves: 0,
        }
    }

    /// Initialize step `step_id` (Philox RNG, origin energy/window slot) and immediately
    /// fuse substep `s = 1`'s first half-kick + drift into `cur_q`.
    #[inline]
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::many_single_char_names,
        clippy::too_many_arguments
    )]
    fn begin_step(
        &mut self,
        step_id: u64,
        d: usize,
        l: usize,
        h: f64,
        inv_mass: &[f64],
        sqrt_mass: &[f64],
        phase_key: [u32; 2],
        cur_q: &mut [f64],
    ) {
        let mut rng = Substream::from_phase_key(phase_key, self.c as u32, step_id);
        let mut kin0 = 0.0;
        for coord in 0..d {
            let z = rng.normal_f64();
            let pv = z * sqrt_mass[coord];
            self.p0[coord] = pv;
            kin0 += 0.5 * inv_mass[coord] * pv.powi(2);
        }
        let i0 = ((rng.uniform_f64() * l as f64) as usize).min(l - 1);
        self.origin = i0;
        self.sel_u = rng.uniform_f64();

        self.energies.fill(f64::INFINITY);
        self.lp_win.fill(f64::NEG_INFINITY);
        self.lp_win[i0] = self.lp_cur;
        if self.lp_cur.is_finite() {
            self.energies[i0] = -self.lp_cur + kin0;
        }
        self.fwd_alive = true;
        self.bwd_alive = true;

        self.window_q[i0 * d..(i0 + 1) * d].copy_from_slice(&self.q0);

        // Substep `s = 1` signed half-kick + drift (`hh` is scalar across all `0..d`).
        let hh = if 1 <= l - 1 - i0 { h } else { -h };
        let half_hh = 0.5 * hh;
        for coord in 0..d {
            let pc = self.p0[coord] + half_hh * self.grad0[coord];
            self.cur_p[coord] = pc;
            cur_q[coord] = self.q0[coord] + hh * inv_mass[coord] * pc;
        }
    }

    /// Complete substep `s` from the transposed gradient slice `grad_s` and scalar `lp_s`.
    #[inline]
    #[allow(clippy::many_single_char_names, clippy::too_many_arguments)]
    fn finish_substep(
        &mut self,
        s: usize,
        d: usize,
        l: usize,
        h: f64,
        inv_mass: &[f64],
        lp_s: f64,
        cur_q: &[f64],
        grad_s: &[f64],
    ) {
        let i0 = self.origin;
        let fwd_limit = l - 1 - i0;
        let forward = s <= fwd_limit;
        let hh = if forward { h } else { -h };
        let half_hh = 0.5 * hh;

        let mut valid_bits = u8::from(lp_s.is_finite());
        let mut kin = 0.0;
        for coord in 0..d {
            let g = grad_s[coord];
            let pc = self.cur_p[coord] + half_hh * g;
            self.cur_p[coord] = pc;
            valid_bits &= u8::from(cur_q[coord].is_finite()) & u8::from(g.is_finite());
            kin += 0.5 * inv_mass[coord] * pc.powi(2);
        }
        // Only save `cur_grad` when the next substep continues from this cursor (not at
        // the end of the window or on the backward switch substep).
        if s + 1 < l && s + 1 != fwd_limit + 1 {
            self.cur_grad.copy_from_slice(grad_s);
        }

        if valid_bits == 0 {
            if forward {
                self.fwd_alive = false;
            } else {
                self.bwd_alive = false;
            }
            return;
        }
        if (forward && !self.fwd_alive) || (!forward && !self.bwd_alive) {
            return;
        }
        let target_idx = if forward {
            i0 + s
        } else {
            i0 - (s - fwd_limit)
        };
        let dst = target_idx * d..(target_idx + 1) * d;
        self.window_q[dst.clone()].copy_from_slice(cur_q);
        self.window_p[dst.clone()].copy_from_slice(&self.cur_p);
        self.window_grad[dst].copy_from_slice(grad_s);
        self.lp_win[target_idx] = lp_s;
        self.energies[target_idx] = -lp_s + kin;
    }

    /// Prepare substep `s` (`s >= 2`): optional switch re-seed + branchless half-kick + drift.
    #[inline]
    #[allow(clippy::many_single_char_names)]
    fn prepare_substep(
        &mut self,
        s: usize,
        d: usize,
        l: usize,
        h: f64,
        inv_mass: &[f64],
        cur_q: &mut [f64],
    ) {
        let fwd_limit = l - 1 - self.origin;
        let hh = if s <= fwd_limit { h } else { -h };
        let half_hh = 0.5 * hh;
        if s == fwd_limit + 1 {
            self.bwd_alive = true;
            for coord in 0..d {
                let pc = self.p0[coord] + half_hh * self.grad0[coord];
                self.cur_p[coord] = pc;
                cur_q[coord] = self.q0[coord] + hh * inv_mass[coord] * pc;
            }
        } else {
            for coord in 0..d {
                let pc = self.cur_p[coord] + half_hh * self.cur_grad[coord];
                self.cur_p[coord] = pc;
                cur_q[coord] += hh * inv_mass[coord] * pc;
            }
        }
    }

    /// Antithetic Boltzmann selection in L1 cache, draw recording, and state update.
    #[inline]
    #[allow(clippy::many_single_char_names, clippy::too_many_lines)]
    fn finish_step_and_select(
        &mut self,
        d: usize,
        l: usize,
        eta: f64,
        scratch: &mut RowMhmcSelectScratch,
    ) {
        let i0 = self.origin;
        let mut m = f64::NEG_INFINITY;
        for &e in &self.energies {
            m = m.max(-e);
        }
        if m.is_finite() {
            let mut total = 0.0;
            for j in 0..l {
                let x = -self.energies[j];
                let w = if x.is_finite() { (x - m).exp() } else { 0.0 };
                scratch.weights[j] = w;
                total += w;
            }
            if total > 0.0 && total.is_finite() {
                for wi in &mut scratch.weights {
                    *wi /= total;
                }
            } else {
                scratch.weights.fill(0.0);
            }
        } else {
            scratch.weights.fill(0.0);
        }

        // Boltzmann-centered mean `bar` and raw centered features in L1 cache.
        scratch.bar.fill(0.0);
        for j in 0..l {
            let w = scratch.weights[j];
            if w > 0.0 {
                let pos = &self.window_q[j * d..(j + 1) * d];
                for coord in 0..d {
                    scratch.bar[coord] += w * pos[coord];
                }
            }
        }

        let mut max_norm = 0.0_f64;
        for j in 0..l {
            let feat = &mut scratch.features[j * d..(j + 1) * d];
            if scratch.weights[j] > 0.0 {
                let pos = &self.window_q[j * d..(j + 1) * d];
                let mut sq = 0.0;
                for coord in 0..d {
                    let v = pos[coord] - scratch.bar[coord];
                    feat[coord] = v;
                    sq += v * v;
                }
                max_norm = max_norm.max(sq.sqrt());
            } else {
                feat.fill(0.0);
            }
        }

        let mut total = 0.0;
        if max_norm <= 1e-15 {
            for j in 0..l {
                let pj = scratch.weights[j].max(0.0);
                scratch.row[j] = pj;
                total += pj;
            }
        } else {
            for j in 0..l {
                if scratch.weights[j] > 0.0 {
                    for x in &mut scratch.features[j * d..(j + 1) * d] {
                        *x /= max_norm;
                    }
                }
            }
            let feat_i0 = &scratch.features[i0 * d..(i0 + 1) * d];
            for j in 0..l {
                let w = scratch.weights[j];
                let pj = if w > 0.0 {
                    let feat_j = &scratch.features[j * d..(j + 1) * d];
                    let mut dot = 0.0;
                    for coord in 0..d {
                        dot += feat_i0[coord] * feat_j[coord];
                    }
                    (w * (1.0 - eta * dot)).max(0.0)
                } else {
                    0.0
                };
                scratch.row[j] = pj;
                total += pj;
            }
        }

        let mut selected = i0;
        if total > 0.0 && total.is_finite() {
            let threshold = self.sel_u * total;
            let mut acc = 0.0;
            for (j, &pj) in scratch.row.iter().enumerate() {
                acc += pj;
                if pj > 0.0 && acc >= threshold {
                    selected = j;
                    break;
                }
                if pj > 0.0 {
                    selected = j;
                }
            }
        }

        if selected == i0 {
            self.p_out.copy_from_slice(&self.p0);
        } else {
            self.total_moves += 1;
            let src = selected * d..(selected + 1) * d;
            self.q0.copy_from_slice(&self.window_q[src.clone()]);
            self.grad0.copy_from_slice(&self.window_grad[src.clone()]);
            self.p_out.copy_from_slice(&self.window_p[src]);
            self.lp_cur = self.lp_win[selected];
        }
        self.draws.push(self.q0.clone());
    }
}

/// Cache-blocked 8×8 transpose from `[dim, stride]` SoA buffer slice `c0..c0+len` into
/// contiguous AoS `dst` of shape `[len, dim]`.
#[inline]
fn transpose_soa_slice_to_aos(src: &SoaParticleBuffer, c0: usize, len: usize, dst: &mut [f64]) {
    const B: usize = 8;
    let d = src.dim();
    let stride = src.stride();
    let raw = src.raw_slice();
    let mut coord0 = 0;
    while coord0 < d {
        let d_end = (coord0 + B).min(d);
        let mut i0 = 0;
        while i0 < len {
            let i_end = (i0 + B).min(len);
            for coord in coord0..d_end {
                let row = &raw[coord * stride + c0..coord * stride + c0 + len];
                for i in i0..i_end {
                    dst[i * d + coord] = row[i];
                }
            }
            i0 += B;
        }
        coord0 += B;
    }
}

/// Cache-blocked 8×8 transpose from contiguous AoS `src` (`[n, dim]`) into `[dim, stride]` SoA `dst`.
#[inline]
fn transpose_aos_to_soa(src: &[f64], dst: &mut SoaParticleBuffer) {
    const B: usize = 8;
    let d = dst.dim();
    let n = dst.n_particles();
    let stride = dst.stride();
    let raw = dst.raw_slice_mut();
    let mut c0 = 0;
    while c0 < n {
        let c_end = (c0 + B).min(n);
        let mut coord0 = 0;
        while coord0 < d {
            let d_end = (coord0 + B).min(d);
            for coord in coord0..d_end {
                let row = &mut raw[coord * stride..coord * stride + n];
                for c in c0..c_end {
                    row[c] = src[c * d + coord];
                }
            }
            coord0 += B;
        }
        c0 += B;
    }
}

/// Cache-blocked 8×8 transpose from contiguous AoS `src` (`[len, dim]`) into contiguous
/// tile-SoA `dst` (`[dim, len]`) using plain `f64` slices for full SIMD codegen.
#[inline]
fn transpose_aos_to_tile_soa(src: &[f64], d: usize, len: usize, dst: &mut [f64]) {
    const B: usize = 8;
    let mut i0 = 0;
    while i0 < len {
        let i_end = (i0 + B).min(len);
        let mut coord0 = 0;
        while coord0 < d {
            let d_end = (coord0 + B).min(d);
            for coord in coord0..d_end {
                let row = &mut dst[coord * len..(coord + 1) * len];
                for i in i0..i_end {
                    row[i] = src[i * d + coord];
                }
            }
            coord0 += B;
        }
        i0 += B;
    }
}

/// Panic-safe RAII guard ensuring persistent `ROW-MHMC` scoped workers exit cleanly if the
/// user-supplied `BatchedSoaTarget::eval_grad_batch_soa` unwinds.
struct EpochStopGuard<'a>(&'a AtomicUsize);

impl Drop for EpochStopGuard<'_> {
    fn drop(&mut self) {
        self.0.store(usize::MAX, Ordering::Release);
    }
}

#[cfg(miri)]
const EPOCH_SPIN_LIMIT: u32 = 0;
#[cfg(not(miri))]
const EPOCH_SPIN_LIMIT: u32 = 8_192;

#[inline]
fn wait_while_eq(atom: &AtomicUsize, val: usize) -> usize {
    let mut spins = 0_u32;
    loop {
        let cur = atom.load(Ordering::Acquire);
        if cur != val {
            return cur;
        }
        if spins < EPOCH_SPIN_LIMIT {
            core::hint::spin_loop();
            spins += 1;
        } else {
            std::thread::yield_now();
        }
    }
}

#[inline]
fn wait_until_eq(atom: &AtomicUsize, target: usize) {
    let mut spins = 0_u32;
    while atom.load(Ordering::Acquire) != target {
        if spins < EPOCH_SPIN_LIMIT {
            core::hint::spin_loop();
            spins += 1;
        } else {
            std::thread::yield_now();
        }
    }
}

/// Lockstep batched `ROW-MHMC` over all `C = q.n_particles()` chains at once.
///
/// Each chain `c` independently draws momenta `p0 ~ N(0, M)`
/// (`M_j = 1 / inv_mass_diag[j]`) and a uniform window origin `i0(c) in {0, .., L-1}`
/// (`L = cfg.window_len`) from its deterministic `(seed, Production, c, step_offset + t)`
/// substream — zero branch divergence in the oracle: at substep `s = 1, .., L-1` every
/// chain advances exactly one velocity-Verlet leapfrog step, forward (`+h`) while
/// `s <= L - 1 - i0(c)` and backward (`-h`, re-seeded from `(q0, p0)` at the switch
/// substep `s = L - i0(c)`) afterwards. The `L` window states are therefore
/// `z_{-i0}, .., z_0, .., z_{L-1-i0}` on the orbit through `(q0, p0)`, built with
/// exactly `L - 1` batched [`BatchedSoaTarget::eval_grad_batch_soa`] calls per window
/// (`1 + n_steps * (L - 1)` in total, the `1` being the initial position/gradient
/// evaluation; the selected state's cached gradient is reused by the next window).
///
/// Selection matches the scalar `ROW-MHMC` in `numenomics-cascade`: Boltzmann weights
/// `w_j ∝ exp(-H_j)` over the window (`H_j = -log p(q_j) + 1/2 p_j^T M^-1 p_j`, zero
/// weight for non-finite states, and a direction whose leapfrog step leaves the support
/// is dead — later states on that ray are never stored), Boltzmann-centered features
/// `u_j = (q_j - qbar_w) / max_ell ||q_ell - qbar_w||_2` (`||u_j||_2 <= 1`,
/// `sum_j w_j u_j = 0`, zero vector for zero-weight states and when the spread vanishes),
/// and `j ~ P_{i0, .}` with `P_{i0, j} = max(0, w_j (1 - eta u_{i0}^T u_j))` normalized.
///
/// `q` is updated in place to the final positions; `p` is overwritten with the physical
/// momentum of each chain's selected window state (the fresh `p0` when the origin is
/// re-selected). `p`'s incoming values are ignored (momenta are resampled every window).
///
/// # Errors
/// Returns [`GpuError`] on shape mismatches or invalid configuration (`window_len < 2`,
/// `step_size <= 0`, `eta` outside `[0, 1)`, or a non-positive / wrong-length
/// `inv_mass_diag`).
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::too_many_lines
)]
pub fn run_row_mhmc_soa_batched<T: BatchedSoaTarget + ?Sized>(
    target: &T,
    q: &mut SoaParticleBuffer,
    p: &mut SoaParticleBuffer,
    cfg: &RowMhmcSoaConfig,
) -> Result<RowMhmcSoaOutput, GpuError> {
    let d = target.dim();
    let n_chains = q.n_particles();
    if d == 0 || q.dim() != d || p.dim() != d || p.n_particles() != n_chains {
        return Err(GpuError::ShapeMismatch {
            expected: d * n_chains,
            actual: p.dim() * p.n_particles(),
        });
    }
    if cfg.window_len < 2 {
        return Err(GpuError::InvalidLaunchShape(
            "window_len must be >= 2".to_owned(),
        ));
    }
    if cfg.step_size <= 0.0 || !cfg.step_size.is_finite() {
        return Err(GpuError::InvalidLaunchShape(
            "step_size must be finite and > 0".to_owned(),
        ));
    }
    if !(0.0..1.0).contains(&cfg.eta) {
        return Err(GpuError::InvalidLaunchShape(
            "eta must lie in [0, 1)".to_owned(),
        ));
    }
    let inv_mass: Vec<f64> = if cfg.inv_mass_diag.is_empty() {
        vec![1.0; d]
    } else {
        if cfg.inv_mass_diag.len() != d {
            return Err(GpuError::ShapeMismatch {
                expected: d,
                actual: cfg.inv_mass_diag.len(),
            });
        }
        if cfg
            .inv_mass_diag
            .iter()
            .any(|&im| im <= 0.0 || !im.is_finite())
        {
            return Err(GpuError::InvalidLaunchShape(
                "inv_mass_diag entries must be finite and > 0".to_owned(),
            ));
        }
        cfg.inv_mass_diag.clone()
    };
    // p0_j ~ N(0, M_j), M_j = 1 / inv_mass_j.
    let sqrt_mass: Vec<f64> = inv_mass.iter().map(|&im| (1.0 / im).sqrt()).collect();

    let l = cfg.window_len;
    let h = cfg.step_size;
    let align = q.warp_align();
    let c_count = n_chains;

    // One initial batched evaluation; the selected state's cached gradient/log-density
    // is carried across windows, so no further origin evaluations are spent.
    let mut lp_cur = vec![0.0; c_count];
    let mut grad_cur = SoaParticleBuffer::new(d, c_count, align)?;
    target.eval_grad_batch_soa(q, c_count, &mut lp_cur, &mut grad_cur);
    let mut batch_eval_calls: u64 = 1;

    if cfg.n_steps == 0 {
        return Ok(RowMhmcSoaOutput {
            chains: (0..c_count).map(|_| Vec::new()).collect(),
            move_rate: 0.0,
            batch_eval_calls,
        });
    }

    let mut q_aos_init = vec![0.0_f64; c_count * d];
    let mut g_aos_init = vec![0.0_f64; c_count * d];
    transpose_soa_slice_to_aos(q, 0, c_count, &mut q_aos_init);
    transpose_soa_slice_to_aos(&grad_cur, 0, c_count, &mut g_aos_init);

    let mut chain_states: Vec<RowMhmcChain> = (0..c_count)
        .map(|c| {
            RowMhmcChain::new(
                c,
                d,
                l,
                cfg.n_steps,
                q_aos_init[c * d..(c + 1) * d].to_vec(),
                g_aos_init[c * d..(c + 1) * d].to_vec(),
                lp_cur[c],
            )
        })
        .collect();

    let mut cur_q = SoaParticleBuffer::new(d, c_count, align)?;
    let grad_tmp = SoaParticleBuffer::new(d, c_count, align)?;
    let lp_tmp = vec![0.0_f64; c_count];

    let phase_key = Philox4x32::derive_phase_key(cfg.seed, PhaseDomain::Production);
    let eta = cfg.eta;
    let step0_id = cfg.step_offset;

    // Respect `rayon::current_num_threads()` (e.g. `RAYON_NUM_THREADS=1` runs purely serial),
    // and cap lockstep worker count to avoid cross-socket/SMT spin contention.
    // Under Miri, avoid initializing Rayon's `crossbeam-epoch` pool while still exercising
    // the multi-worker `std::thread::scope` + atomic-epoch path with 2 threads.
    #[cfg(miri)]
    let avail_threads = 2_usize;
    #[cfg(not(miri))]
    let avail_threads = rayon::current_num_threads().max(1);
    let n_workers = if avail_threads > 1 && c_count >= 32 && c_count * d >= 1_024 {
        let max_w = (c_count / 16).max(1);
        avail_threads.min(max_w).min(12)
    } else {
        1
    };

    if n_workers <= 1 {
        let mut grad_tmp = grad_tmp;
        let mut lp_tmp = lp_tmp;
        let mut cur_q_aos = vec![0.0_f64; c_count * d];
        let mut grad_aos_scratch = vec![0.0_f64; c_count * d];
        let mut sel_scratch = RowMhmcSelectScratch::new(d, l);
        for (c, ch) in chain_states.iter_mut().enumerate() {
            let cq = &mut cur_q_aos[c * d..(c + 1) * d];
            ch.begin_step(step0_id, d, l, h, &inv_mass, &sqrt_mass, phase_key, cq);
        }
        for step in 0..cfg.n_steps {
            let next_step_id = if step + 1 < cfg.n_steps {
                Some(cfg.step_offset.wrapping_add((step + 1) as u64))
            } else {
                None
            };
            for s in 1..l {
                transpose_aos_to_soa(&cur_q_aos, &mut cur_q);
                target.eval_grad_batch_soa(&cur_q, c_count, &mut lp_tmp, &mut grad_tmp);
                batch_eval_calls += 1;
                transpose_soa_slice_to_aos(&grad_tmp, 0, c_count, &mut grad_aos_scratch);
                for (c, ch) in chain_states.iter_mut().enumerate() {
                    let cq = &mut cur_q_aos[c * d..(c + 1) * d];
                    let gs = &grad_aos_scratch[c * d..(c + 1) * d];
                    ch.finish_substep(s, d, l, h, &inv_mass, lp_tmp[c], cq, gs);
                    if s + 1 < l {
                        ch.prepare_substep(s + 1, d, l, h, &inv_mass, cq);
                    } else {
                        ch.finish_step_and_select(d, l, eta, &mut sel_scratch);
                        if let Some(next_id) = next_step_id {
                            ch.begin_step(next_id, d, l, h, &inv_mass, &sqrt_mass, phase_key, cq);
                        }
                    }
                }
            }
        }
    } else {
        // Persistent scoped worker pool synchronized by a zero-futex atomic epoch barrier.
        // Oracle outputs `(grad_tmp, lp_tmp)` live inside an uncontended `RwLock` (written by
        // worker 0 only while all background workers are parked at the epoch barrier, read
        // concurrently by all workers directly from plain `&[f64]` with zero copies).
        // Each background worker publishes its transposed `[dim, len]` plain-`f64` tile into
        // its own uncontended `Mutex<Vec<f64>>`, allowing worker 0 to assemble `cur_q` via
        // contiguous `memcpy` slices with zero `unsafe`, zero false sharing, and 0.00e0 parity.
        let chunk_size = c_count.div_ceil(n_workers).next_multiple_of(8);
        let mut all_chunks: Vec<(usize, &mut [RowMhmcChain])> = chain_states
            .chunks_mut(chunk_size)
            .enumerate()
            .map(|(idx, ch)| (idx * chunk_size, ch))
            .collect();
        let active_workers = all_chunks.len();
        let bg_workers = active_workers - 1;
        let (w0_c0, w0_chains) = all_chunks.remove(0);

        let oracle_out = std::sync::RwLock::new((grad_tmp, lp_tmp));
        let bg_tiles: Vec<(usize, usize, std::sync::Mutex<Vec<f64>>)> = all_chunks
            .iter()
            .map(|(c0, ch)| {
                let len = ch.len();
                (*c0, len, std::sync::Mutex::new(vec![0.0_f64; d * len]))
            })
            .collect();

        let epoch = AtomicUsize::new(0);
        let done_count = AtomicUsize::new(0);
        let cur_substep = AtomicUsize::new(0);
        let cur_next_step_has = AtomicUsize::new(0);
        let cur_next_step_id = AtomicU64::new(0);

        let inv_mass_ref: &[f64] = &inv_mass;
        let sqrt_mass_ref: &[f64] = &sqrt_mass;
        let oracle_ref = &oracle_out;
        let bg_tiles_ref = &bg_tiles;
        let epoch_ref = &epoch;
        let done_ref = &done_count;
        let substep_ref = &cur_substep;
        let next_has_ref = &cur_next_step_has;
        let next_id_ref = &cur_next_step_id;

        std::thread::scope(|scope| {
            let _stop_guard = EpochStopGuard(epoch_ref);

            for (bg_idx, (c0, chunk)) in all_chunks.into_iter().enumerate() {
                scope.spawn(move || {
                    let len = chunk.len();
                    let mut local_q = vec![0.0_f64; len * d];
                    let mut local_g = vec![0.0_f64; len * d];
                    let mut sel_scratch = RowMhmcSelectScratch::new(d, l);
                    let tile_lock = &bg_tiles_ref[bg_idx].2;

                    // Epoch 1: initialize step 0 + substep 1 drift + transpose into `tile_lock`.
                    let mut last_ep = wait_while_eq(epoch_ref, 0);
                    if last_ep == usize::MAX {
                        return;
                    }
                    for (i, ch) in chunk.iter_mut().enumerate() {
                        let cq = &mut local_q[i * d..(i + 1) * d];
                        ch.begin_step(
                            step0_id,
                            d,
                            l,
                            h,
                            inv_mass_ref,
                            sqrt_mass_ref,
                            phase_key,
                            cq,
                        );
                    }
                    {
                        let mut tile_soa = tile_lock
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        transpose_aos_to_tile_soa(&local_q, d, len, &mut tile_soa);
                    }
                    done_ref.fetch_add(1, Ordering::Release);

                    // Subsequent epochs: read `(grad_tmp, lp_tmp)` directly without copying,
                    // complete substep `s`, and prepare the next substep/step.
                    loop {
                        let ep = wait_while_eq(epoch_ref, last_ep);
                        if ep == usize::MAX {
                            return;
                        }
                        last_ep = ep;
                        let s = substep_ref.load(Ordering::Relaxed);
                        let has_next = next_has_ref.load(Ordering::Relaxed) != 0;
                        let next_id = next_id_ref.load(Ordering::Relaxed);

                        {
                            let oracle = oracle_ref
                                .read()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            let (ref g_buf, ref lp_buf) = *oracle;
                            transpose_soa_slice_to_aos(g_buf, c0, len, &mut local_g);
                            for (i, ch) in chunk.iter_mut().enumerate() {
                                let cq = &mut local_q[i * d..(i + 1) * d];
                                let gs = &local_g[i * d..(i + 1) * d];
                                ch.finish_substep(s, d, l, h, inv_mass_ref, lp_buf[c0 + i], cq, gs);
                                if s + 1 < l {
                                    ch.prepare_substep(s + 1, d, l, h, inv_mass_ref, cq);
                                } else {
                                    ch.finish_step_and_select(d, l, eta, &mut sel_scratch);
                                    if has_next {
                                        ch.begin_step(
                                            next_id,
                                            d,
                                            l,
                                            h,
                                            inv_mass_ref,
                                            sqrt_mass_ref,
                                            phase_key,
                                            cq,
                                        );
                                    }
                                }
                            }
                        }
                        if s + 1 < l || has_next {
                            let mut tile_soa = tile_lock
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            transpose_aos_to_tile_soa(&local_q, d, len, &mut tile_soa);
                        }
                        done_ref.fetch_add(1, Ordering::Release);
                    }
                });
            }

            // Worker 0 (calling thread): drives lockstep oracle calls and processes chunk 0.
            let w0_len = w0_chains.len();
            let mut w0_q = vec![0.0_f64; w0_len * d];
            let mut w0_g = vec![0.0_f64; w0_len * d];
            let mut w0_tile_soa = vec![0.0_f64; d * w0_len];
            let mut w0_sel_scratch = RowMhmcSelectScratch::new(d, l);
            let mut locked_tiles: Vec<(usize, usize, std::sync::MutexGuard<'_, Vec<f64>>)> =
                Vec::with_capacity(bg_workers);

            // Launch epoch 1 (step 0 init).
            done_ref.store(0, Ordering::Relaxed);
            epoch_ref.store(1, Ordering::Release);
            for (i, ch) in w0_chains.iter_mut().enumerate() {
                let cq = &mut w0_q[i * d..(i + 1) * d];
                ch.begin_step(
                    step0_id,
                    d,
                    l,
                    h,
                    inv_mass_ref,
                    sqrt_mass_ref,
                    phase_key,
                    cq,
                );
            }
            transpose_aos_to_tile_soa(&w0_q, d, w0_len, &mut w0_tile_soa);
            wait_until_eq(done_ref, bg_workers);

            let mut next_ep = 2_usize;
            for step in 0..cfg.n_steps {
                let next_step_id = if step + 1 < cfg.n_steps {
                    Some(cfg.step_offset.wrapping_add((step + 1) as u64))
                } else {
                    None
                };

                for s in 1..l {
                    // Assemble lockstep `cur_q` in `coord`-outer unit-stride order (zero alloc, zero 4KB aliasing).
                    locked_tiles.clear();
                    for (c0, len, lock) in bg_tiles_ref {
                        locked_tiles.push((
                            *c0,
                            *len,
                            lock.lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner),
                        ));
                    }
                    for coord in 0..d {
                        let dst = cur_q.coord_slice_mut(coord);
                        dst[w0_c0..w0_c0 + w0_len]
                            .copy_from_slice(&w0_tile_soa[coord * w0_len..(coord + 1) * w0_len]);
                        for (c0, len, tile) in &locked_tiles {
                            dst[*c0..*c0 + *len]
                                .copy_from_slice(&tile[coord * *len..(coord + 1) * *len]);
                        }
                    }
                    locked_tiles.clear();

                    // Lockstep batched oracle call (`n_active == c_count`) directly into `oracle_out`.
                    {
                        let mut oracle = oracle_ref
                            .write()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        let (ref mut g_buf, ref mut lp_buf) = *oracle;
                        target.eval_grad_batch_soa(&cur_q, c_count, lp_buf, g_buf);
                    }
                    batch_eval_calls += 1;

                    // Release background workers for substep `s`.
                    substep_ref.store(s, Ordering::Relaxed);
                    match next_step_id {
                        Some(nid) => {
                            next_has_ref.store(1, Ordering::Relaxed);
                            next_id_ref.store(nid, Ordering::Relaxed);
                        }
                        None => {
                            next_has_ref.store(0, Ordering::Relaxed);
                        }
                    }
                    done_ref.store(0, Ordering::Relaxed);
                    epoch_ref.store(next_ep, Ordering::Release);
                    next_ep += 1;

                    // Worker 0 processes chunk 0 concurrently with background workers.
                    {
                        let oracle = oracle_ref
                            .read()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        let (ref g_buf, ref lp_buf) = *oracle;
                        transpose_soa_slice_to_aos(g_buf, w0_c0, w0_len, &mut w0_g);
                        for (i, ch) in w0_chains.iter_mut().enumerate() {
                            let cq = &mut w0_q[i * d..(i + 1) * d];
                            let gs = &w0_g[i * d..(i + 1) * d];
                            ch.finish_substep(s, d, l, h, inv_mass_ref, lp_buf[w0_c0 + i], cq, gs);
                            if s + 1 < l {
                                ch.prepare_substep(s + 1, d, l, h, inv_mass_ref, cq);
                            } else {
                                ch.finish_step_and_select(d, l, eta, &mut w0_sel_scratch);
                                if let Some(nid) = next_step_id {
                                    ch.begin_step(
                                        nid,
                                        d,
                                        l,
                                        h,
                                        inv_mass_ref,
                                        sqrt_mass_ref,
                                        phase_key,
                                        cq,
                                    );
                                }
                            }
                        }
                    }
                    if s + 1 < l || next_step_id.is_some() {
                        transpose_aos_to_tile_soa(&w0_q, d, w0_len, &mut w0_tile_soa);
                    }

                    wait_until_eq(done_ref, bg_workers);
                }
            }
            // `_stop_guard` drops here, signaling `epoch = usize::MAX` to exit workers cleanly.
        });
    }

    // Write final `(q, p)` back to caller's SoA buffers and collect chains in exact order `0..C`.
    for coord in 0..d {
        let q_dst = q.coord_slice_mut(coord);
        let p_dst = p.coord_slice_mut(coord);
        for (c, ch) in chain_states.iter().enumerate() {
            q_dst[c] = ch.q0[coord];
            p_dst[c] = ch.p_out[coord];
        }
    }

    let mut chains = Vec::with_capacity(c_count);
    let mut total_moves: u64 = 0;
    for ch in chain_states {
        total_moves += ch.total_moves;
        chains.push(ch.draws);
    }

    let denom = (c_count * cfg.n_steps) as f64;
    Ok(RowMhmcSoaOutput {
        chains,
        move_rate: if denom > 0.0 {
            total_moves as f64 / denom
        } else {
            0.0
        },
        batch_eval_calls,
    })
}

#[cfg(test)]
mod row_mhmc_soa_tests {
    #![allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::many_single_char_names,
        clippy::needless_range_loop
    )]
    use super::*;
    use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering as AtomicOrdering};

    /// Counting wrapper proving lockstep oracle accounting (`n_active == C` every call).
    struct CountingTarget<'a> {
        inner: ScalarAsBatchedTarget<'a, AnisotropicGaussianTarget>,
        calls: AtomicU64,
        bad_n_active: AtomicUsize,
    }

    impl BatchedSoaTarget for CountingTarget<'_> {
        fn dim(&self) -> usize {
            self.inner.dim()
        }

        fn eval_grad_batch_soa(
            &self,
            q: &SoaParticleBuffer,
            n_active: usize,
            logp_out: &mut [f64],
            grad_out: &mut SoaParticleBuffer,
        ) {
            self.calls.fetch_add(1, AtomicOrdering::Relaxed);
            if n_active != q.n_particles() {
                self.bad_n_active.fetch_add(1, AtomicOrdering::Relaxed);
            }
            self.inner
                .eval_grad_batch_soa(q, n_active, logp_out, grad_out);
        }
    }

    fn gaussian_fixture(c: usize) -> (AnisotropicGaussianTarget, Vec<f64>, Vec<f64>) {
        let mean = vec![0.4, -0.7, 0.2, 1.1];
        let var = vec![0.49, 1.0, 2.25, 0.16];
        let inv_var: Vec<f64> = var.iter().map(|v| 1.0 / v).collect();
        let target = AnisotropicGaussianTarget {
            mean: mean.clone(),
            inv_var,
        };
        let mut q = SoaParticleBuffer::with_default_align(4, c).expect("q buffer");
        for p in 0..c {
            let mut rng = Substream::new(9, PhaseDomain::Production, p as u32, 0);
            for coord in 0..4 {
                q.set(
                    coord,
                    p,
                    mean[coord] + 0.1 * var[coord].sqrt() * rng.normal_f64(),
                );
            }
        }
        (target, mean, var)
    }

    #[test]
    fn row_mhmc_soa_batch_calls_exact_across_32_chains() {
        let (target, _, _) = gaussian_fixture(32);
        let counting = CountingTarget {
            inner: ScalarAsBatchedTarget(&target),
            calls: AtomicU64::new(0),
            bad_n_active: AtomicUsize::new(0),
        };
        let mut q = SoaParticleBuffer::with_default_align(4, 32).expect("q");
        let mut p = SoaParticleBuffer::with_default_align(4, 32).expect("p");
        for particle in 0..32 {
            for coord in 0..4 {
                q.set(coord, particle, 0.05 * (particle + coord) as f64);
            }
        }
        let cfg = RowMhmcSoaConfig {
            n_steps: 23,
            window_len: 6,
            step_size: 0.6,
            eta: 0.5,
            inv_mass_diag: vec![0.49, 1.0, 2.25, 0.16],
            seed: 7,
            step_offset: 0,
        };
        let out = run_row_mhmc_soa_batched(&counting, &mut q, &mut p, &cfg).expect("row mhmc soa");
        let expected = 1 + (cfg.n_steps * (cfg.window_len - 1)) as u64;
        assert_eq!(out.batch_eval_calls, expected);
        assert_eq!(counting.calls.load(AtomicOrdering::Relaxed), expected);
        assert_eq!(counting.bad_n_active.load(AtomicOrdering::Relaxed), 0);
        assert_eq!(out.chains.len(), 32);
        assert!(out.chains.iter().all(|ch| ch.len() == cfg.n_steps));
        assert!(
            out.move_rate > 0.0 && out.move_rate <= 1.0,
            "move_rate {}",
            out.move_rate
        );
    }

    #[test]
    fn row_mhmc_soa_stationarity_on_anisotropic_gaussian() {
        let (target, mean, var) = gaussian_fixture(32);
        let batched = ScalarAsBatchedTarget(&target);
        let mut q = SoaParticleBuffer::with_default_align(4, 32).expect("q");
        let mut p = SoaParticleBuffer::with_default_align(4, 32).expect("p");
        for particle in 0..32 {
            for coord in 0..4 {
                q.set(coord, particle, mean[coord]);
            }
        }
        let cfg = RowMhmcSoaConfig {
            n_steps: 3000,
            window_len: 8,
            step_size: 0.85,
            eta: 0.5,
            inv_mass_diag: var.clone(),
            seed: 2026,
            step_offset: 0,
        };
        let out = run_row_mhmc_soa_batched(&batched, &mut q, &mut p, &cfg).expect("row mhmc soa");
        assert_eq!(
            out.batch_eval_calls,
            1 + (cfg.n_steps * (cfg.window_len - 1)) as u64
        );
        let burn = 200;
        for coord in 0..4 {
            let draws: Vec<f64> = out
                .chains
                .iter()
                .flat_map(|ch| ch[burn..].iter().map(move |row| row[coord]))
                .collect();
            let n = draws.len() as f64;
            let m: f64 = draws.iter().sum::<f64>() / n;
            let v: f64 = draws.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1.0);
            assert!(
                (m - mean[coord]).abs() < 0.08,
                "coord {coord}: mean {m} vs {}",
                mean[coord]
            );
            assert!(
                ((v - var[coord]) / var[coord]).abs() < 0.12,
                "coord {coord}: var {v} vs {}",
                var[coord]
            );
        }
    }

    #[test]
    fn scalar_adapter_evaluates_only_the_active_prefix() {
        let (target, _, _) = gaussian_fixture(8);
        let batched = ScalarAsBatchedTarget(&target);
        let mut q = SoaParticleBuffer::with_default_align(4, 8).expect("q");
        for particle in 0..8 {
            for coord in 0..4 {
                q.set(coord, particle, 0.3 * (particle + coord) as f64);
            }
        }
        let mut grad = SoaParticleBuffer::with_default_align(4, 8).expect("grad");
        for coord in 0..4 {
            grad.coord_slice_mut(coord).fill(99.0);
        }
        let mut lp = vec![123.0; 8];
        batched.eval_grad_batch_soa(&q, 3, &mut lp, &mut grad);
        for p in 0..3 {
            let mut row = vec![0.0; 4];
            q.read_particle(p, &mut row).expect("row");
            let expected_lp: f64 = target.log_norm()
                - 0.5
                    * row
                        .iter()
                        .zip(&target.inv_var)
                        .zip(&target.mean)
                        .map(|((x, iv), mu)| iv * (x - mu).powi(2))
                        .sum::<f64>();
            assert!(
                (lp[p] - expected_lp).abs() < 1e-12,
                "lp[{p}] {} vs {expected_lp}",
                lp[p]
            );
            for coord in 0..4 {
                let expected_g = -target.inv_var[coord] * (row[coord] - target.mean[coord]);
                assert!((grad.get(coord, p) - expected_g).abs() < 1e-12);
            }
        }
        for p in 3..8 {
            assert_eq!(lp[p], 123.0);
            for coord in 0..4 {
                assert_eq!(grad.get(coord, p), 99.0);
            }
        }
    }

    #[test]
    fn row_mhmc_soa_rejects_invalid_config() {
        let (target, _, _) = gaussian_fixture(4);
        let batched = ScalarAsBatchedTarget(&target);
        let base = RowMhmcSoaConfig {
            n_steps: 4,
            window_len: 4,
            step_size: 0.5,
            eta: 0.5,
            inv_mass_diag: vec![1.0; 4],
            seed: 1,
            step_offset: 0,
        };
        let fresh = || {
            (
                SoaParticleBuffer::with_default_align(4, 4).expect("q"),
                SoaParticleBuffer::with_default_align(4, 4).expect("p"),
            )
        };
        let (mut q, mut p) = fresh();
        assert!(
            run_row_mhmc_soa_batched(
                &batched,
                &mut q,
                &mut p,
                &RowMhmcSoaConfig {
                    window_len: 1,
                    ..base.clone()
                },
            )
            .is_err()
        );
        let (mut q, mut p) = fresh();
        assert!(
            run_row_mhmc_soa_batched(
                &batched,
                &mut q,
                &mut p,
                &RowMhmcSoaConfig {
                    eta: 1.0,
                    ..base.clone()
                },
            )
            .is_err()
        );
        let (mut q, mut p) = fresh();
        assert!(
            run_row_mhmc_soa_batched(
                &batched,
                &mut q,
                &mut p,
                &RowMhmcSoaConfig {
                    step_size: 0.0,
                    ..base.clone()
                },
            )
            .is_err()
        );
        let (mut q, mut p) = fresh();
        assert!(
            run_row_mhmc_soa_batched(
                &batched,
                &mut q,
                &mut p,
                &RowMhmcSoaConfig {
                    inv_mass_diag: vec![1.0; 3],
                    ..base
                }
            )
            .is_err()
        );
    }
}

#[cfg(test)]
mod weight_extinction_tests {
    use super::*;

    struct ConstantLogpTarget {
        dim: usize,
        logp: f64,
    }

    impl SoaTarget for ConstantLogpTarget {
        fn dim(&self) -> usize {
            self.dim
        }

        fn eval_soa(
            &self,
            q: &SoaParticleBuffer,
            logp_out: &mut [f64],
            grad_out: &mut SoaParticleBuffer,
        ) {
            logp_out[..q.n_particles()].fill(self.logp);
            grad_out.raw_slice_mut().fill(0.0);
        }
    }

    struct SingleBadParticleTarget {
        dim: usize,
        bad_particle: usize,
        bad_logp: f64,
    }

    impl SoaTarget for SingleBadParticleTarget {
        fn dim(&self) -> usize {
            self.dim
        }

        fn eval_soa(
            &self,
            q: &SoaParticleBuffer,
            logp_out: &mut [f64],
            grad_out: &mut SoaParticleBuffer,
        ) {
            let n = q.n_particles();
            for (p, lp_slot) in logp_out.iter_mut().enumerate().take(n) {
                if p == self.bad_particle {
                    *lp_slot = self.bad_logp;
                } else {
                    let mut lp = 0.0;
                    for coord in 0..self.dim {
                        let x = q.get(coord, p);
                        lp -= 0.5 * x * x;
                    }
                    *lp_slot = lp;
                }
            }
            grad_out.raw_slice_mut().fill(0.0);
        }
    }

    fn base_csir_config(
        n_blocks: usize,
        n_candidates: usize,
        block_dim: usize,
    ) -> BlockCsirSoaConfig {
        BlockCsirSoaConfig {
            n_blocks,
            n_candidates,
            block_dim,
            proposal_means: vec![0.0; n_blocks * block_dim],
            proposal_stds: vec![1.0; n_blocks * block_dim],
            seed: 42,
            step_idx: 0,
        }
    }

    fn base_smc_config(dim: usize) -> TemperedSmcSoaConfig {
        TemperedSmcSoaConfig {
            n_particles: 16,
            n_ancestors: 4,
            n_leapfrog: 2,
            step_size: 0.1,
            cess_target_fraction: 0.5,
            max_stages: 8,
            prior_mean: vec![0.0; dim],
            prior_std: vec![1.0; dim],
            seed: 42,
        }
    }

    #[test]
    fn block_csir_all_neg_inf_weights_fails_closed() {
        let cfg = base_csir_config(4, 8, 2);
        let err = run_batched_block_csir_soa(&cfg, None, |_, _, _| f64::NEG_INFINITY)
            .expect_err("all -inf log-weights must fail closed");
        assert!(
            matches!(err, GpuError::WeightExtinction { ref detail } if detail.contains("block 0")),
            "expected deterministic WeightExtinction on block 0, got {err:?}"
        );
    }

    #[test]
    fn block_csir_single_extinct_block_fails_closed() {
        let cfg = base_csir_config(4, 8, 2);
        let err = run_batched_block_csir_soa(&cfg, None, |block_i, flat, proposals| {
            if block_i == 2 {
                f64::NEG_INFINITY
            } else {
                let x0 = proposals.get(0, flat);
                let x1 = proposals.get(1, flat);
                -0.5 * (x0 * x0 + x1 * x1)
            }
        })
        .expect_err("single extinct block must fail closed");
        assert!(
            matches!(err, GpuError::WeightExtinction { ref detail } if detail.contains("block 2")),
            "expected WeightExtinction on block 2, got {err:?}"
        );
    }

    #[test]
    fn block_csir_nan_or_pos_inf_weight_fails_closed() {
        let cfg = base_csir_config(2, 4, 1);
        for bad in [f64::NAN, f64::INFINITY] {
            let err = run_batched_block_csir_soa(&cfg, None, |block_i, flat, proposals| {
                if block_i == 1 && flat == 5 {
                    bad
                } else {
                    let x = proposals.get(0, flat);
                    -0.5 * x * x
                }
            })
            .expect_err("non-finite weight must fail closed");
            assert!(
                matches!(err, GpuError::WeightExtinction { ref detail } if detail.contains("block 1")),
                "expected WeightExtinction on block 1 for {bad}, got {err:?}"
            );
        }
    }

    #[test]
    fn block_csir_conditional_all_neg_inf_fails_closed() {
        let cfg = base_csir_config(3, 4, 2);
        let mut incumbent = SoaParticleBuffer::with_default_align(2, 3).expect("incumbent");
        for b in 0..3 {
            incumbent.set(0, b, 0.25);
            incumbent.set(1, b, -0.5);
        }
        let err = run_batched_block_csir_soa(&cfg, Some(&incumbent), |_, _, _| f64::NEG_INFINITY)
            .expect_err("all -inf conditional weights must fail closed");
        assert!(
            matches!(err, GpuError::WeightExtinction { ref detail } if detail.contains("block 0")),
            "expected WeightExtinction on block 0, got {err:?}"
        );
    }

    #[test]
    fn block_csir_conditional_finite_incumbent_all_neg_inf_fresh_stays_valid() {
        let cfg = base_csir_config(3, 4, 2);
        let mut incumbent = SoaParticleBuffer::with_default_align(2, 3).expect("incumbent");
        for (b, scale) in [1.0_f64, 2.0, 3.0].into_iter().enumerate() {
            incumbent.set(0, b, 0.25 * scale);
            incumbent.set(1, b, -0.5 * scale);
        }
        let res =
            run_batched_block_csir_soa(&cfg, Some(&incumbent), |_block_i, flat, proposals| {
                if flat % cfg.n_candidates == 0 {
                    let x0 = proposals.get(0, flat);
                    let x1 = proposals.get(1, flat);
                    -0.5 * (x0 * x0 + x1 * x1)
                } else {
                    f64::NEG_INFINITY
                }
            })
            .expect("finite incumbent with all -inf fresh proposals should remain valid");
        for b in 0..3 {
            assert_eq!(res.selected_indices[b], 0);
            assert_eq!(res.block_log_z[b], f64::NEG_INFINITY);
            assert!((res.block_ess[b] - 1.0).abs() < 1e-12);
            for coord in 0..2 {
                let expected = incumbent.get(coord, b);
                assert!((res.resampled_draws.get(coord, b) - expected).abs() < 1e-12);
                assert!((res.rb_means.get(coord, b) - expected).abs() < 1e-12);
                assert!(res.rb_vars.get(coord, b).is_finite());
                assert!(res.rb_vars.get(coord, b).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn waste_free_tempered_smc_all_neg_inf_weights_fails_closed() {
        let target = ConstantLogpTarget {
            dim: 2,
            logp: f64::NEG_INFINITY,
        };
        let cfg = base_smc_config(2);
        let err = run_waste_free_tempered_smc_soa(&target, &cfg)
            .expect_err("all -inf target logp must fail closed");
        assert!(
            matches!(err, GpuError::WeightExtinction { ref detail } if detail.contains("stage 0")),
            "expected WeightExtinction at stage 0, got {err:?}"
        );
    }

    #[test]
    fn waste_free_tempered_smc_nan_or_pos_inf_weight_fails_closed() {
        let cfg = base_smc_config(2);
        for bad in [f64::NAN, f64::INFINITY] {
            let target = SingleBadParticleTarget {
                dim: 2,
                bad_particle: 3,
                bad_logp: bad,
            };
            let err = run_waste_free_tempered_smc_soa(&target, &cfg)
                .expect_err("non-finite target logp must fail closed");
            assert!(
                matches!(err, GpuError::WeightExtinction { ref detail } if detail.contains("stage 0")),
                "expected WeightExtinction at stage 0 for {bad}, got {err:?}"
            );
        }
    }

    #[test]
    fn csir_cdf_selection_u_zero_skips_neg_inf_candidate_zero() {
        // Candidate 0 is -inf (zero weight); strict `u < cdf` must skip it even at u == 0.0.
        let log_w = [f64::NEG_INFINITY, 0.0, 0.0];
        let norm_w = [0.0, 0.5, 0.5];
        assert_eq!(select_categorical_from_weights(&log_w, &norm_w, 0.0), 1);

        // Multiple leading -inf candidates must all be skipped at u == 0.0.
        let log_w_multi = [f64::NEG_INFINITY, f64::NEG_INFINITY, 0.0, f64::NEG_INFINITY];
        let norm_w_multi = [0.0, 0.0, 1.0, 0.0];
        assert_eq!(
            select_categorical_from_weights(&log_w_multi, &norm_w_multi, 0.0),
            2
        );
    }

    #[test]
    fn csir_cdf_selection_cdf_rounding_never_selects_neg_inf_last_candidate() {
        // Simulate floating-point CDF rounding where normalized weights sum to < 1.0
        // and candidate K - 1 has log-weight -inf.
        let log_w = [0.0, 0.0, f64::NEG_INFINITY];
        let norm_w = [0.5 - 1e-16, 0.5 - 1e-16, 0.0];
        let sum: f64 = norm_w.iter().sum();
        assert!(sum < 1.0, "test precondition: rounded CDF sum < 1.0");
        let u_in_rounding_gap = f64::midpoint(sum, 1.0);
        assert!(u_in_rounding_gap > sum && u_in_rounding_gap < 1.0);
        assert_eq!(
            select_categorical_from_weights(&log_w, &norm_w, u_in_rounding_gap),
            1,
            "must fall back to last_finite_idx (1), never -inf candidate K-1 (2)"
        );
        // Also verify interior -inf candidate is skipped when u hits exact boundary.
        let log_w_mid = [0.0, f64::NEG_INFINITY, 0.0];
        let norm_w_mid = [0.5, 0.0, 0.5];
        assert_eq!(
            select_categorical_from_weights(&log_w_mid, &norm_w_mid, 0.5),
            2
        );
    }

    #[test]
    fn smc_systematic_resampling_u_zero_and_tail_neg_inf_never_selected() {
        // Particle 0 and particle N - 1 are both -inf; neither u0 == 0.0 nor u near 1.0
        // may ever select a -inf particle.
        let log_w = [
            f64::NEG_INFINITY,
            0.0,
            f64::NEG_INFINITY,
            0.0,
            f64::NEG_INFINITY,
        ];
        let lse = log_sum_exp(&log_w);
        let mut cdf = vec![0.0; log_w.len()];
        let mut ancestors = vec![0_usize; 4];

        // u0 == 0.0 -> u = [0.0, 0.25, 0.5, 0.75]
        systematic_resample_from_log_weights(&log_w, lse, 0.0, &mut cdf, &mut ancestors);
        assert_eq!(ancestors, vec![1, 1, 3, 3]);
        assert!(ancestors.iter().all(|&idx| log_w[idx].is_finite()));

        // u0 very close to 1.0 -> last u = (1 - 1e-16 + 3) / 4 = 1 - 2.5e-17
        let u0_near_one = 1.0 - f64::EPSILON;
        systematic_resample_from_log_weights(&log_w, lse, u0_near_one, &mut cdf, &mut ancestors);
        assert!(
            ancestors.iter().all(|&idx| log_w[idx].is_finite()),
            "selected -inf ancestor near u=1.0: {ancestors:?}"
        );
        assert_eq!(*ancestors.last().expect("non-empty"), 3);

        // Real f64 LSE rounding case: 3 equal finite weights (1/3 each) + trailing -inf.
        let log_w_thirds = [0.0, 0.0, 0.0, f64::NEG_INFINITY];
        let lse_thirds = log_sum_exp(&log_w_thirds);
        let mut cdf_thirds = vec![0.0; 4];
        let mut anc_thirds = vec![0_usize; 1];
        systematic_resample_from_log_weights(
            &log_w_thirds,
            lse_thirds,
            1.0 - f64::EPSILON,
            &mut cdf_thirds,
            &mut anc_thirds,
        );
        assert_eq!(anc_thirds, vec![2]);
    }

    #[test]
    fn block_csir_end_to_end_never_selects_neg_inf_boundary_candidates() {
        let mut cfg = base_csir_config(64, 4, 1);
        for seed in 0..8_u64 {
            cfg.seed = seed;
            let res = run_batched_block_csir_soa(&cfg, None, |_block_i, flat, _props| {
                let k = flat % 4;
                if k == 0 || k == 3 {
                    f64::NEG_INFINITY
                } else {
                    0.0
                }
            })
            .expect("CSIR with finite middle candidates must succeed");
            for (b, &sel) in res.selected_indices.iter().enumerate() {
                assert!(
                    sel == 1 || sel == 2,
                    "seed={seed} block={b} selected -inf candidate {sel}"
                );
            }
        }
    }

    #[cfg(feature = "vulkan")]
    struct CountingGaussian {
        inner: AnisotropicGaussianTarget,
        eval_calls: core::sync::atomic::AtomicUsize,
    }

    #[cfg(feature = "vulkan")]
    impl SoaTarget for CountingGaussian {
        fn dim(&self) -> usize {
            self.inner.dim()
        }

        fn eval_soa(
            &self,
            q: &SoaParticleBuffer,
            logp_out: &mut [f64],
            grad_out: &mut SoaParticleBuffer,
        ) {
            self.eval_calls
                .fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            self.inner.eval_soa(q, logp_out, grad_out);
        }

        fn gpu_target_spec(&self) -> Option<GpuSoaTargetSpec> {
            self.inner.gpu_target_spec()
        }
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn vulkan_soa_pipeline_cache_scratch_pool_and_skip_pre_gpu_eval_soa() {
        use core::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

        let report = validate_vnext_wgsl_shaders().expect("WGSL shaders must validate");
        if !report.wgpu_compiled {
            return;
        }

        // 1. Verify VulkanSoaRuntime shares the exact same VulkanComputeContext device as
        //    `device::vulkan::get_or_init_default_vulkan_context()`.
        let runtime = get_or_init_vulkan_soa_runtime().expect("runtime initialized");
        let shared_ctx = crate::device::vulkan::get_or_init_default_vulkan_context()
            .expect("default vulkan context");
        assert!(
            std::sync::Arc::ptr_eq(&runtime.ctx, &shared_ctx),
            "vnext_soa must share the discrete-GPU-ranked VulkanComputeContext"
        );

        // 2. Verify skipping wasted pre-GPU CPU `target.eval_soa` on the Vulkan GPU fast path.
        let target = CountingGaussian {
            inner: AnisotropicGaussianTarget {
                mean: vec![0.5, -0.25],
                inv_var: vec![1.0, 2.0],
            },
            eval_calls: AtomicUsize::new(0),
        };
        let cfg = CheesHmcSoaConfig {
            n_steps: 4,
            n_leapfrog: 4,
            step_size: 0.1,
            momentum_persistence: 0.0,
            halton_jitter: false,
            inv_mass_diag: Vec::new(),
            force_precision: ForcePrecisionMode::MixedFp32ForcesDoubleFloatMh,
            seed: 99,
            step_offset: 0,
        };
        let mut q = SoaParticleBuffer::with_default_align(2, 64).expect("q");
        let mut p = SoaParticleBuffer::with_default_align(2, 64).expect("p");

        let res1 = run_persistent_chees_hmc_soa(&target, &mut q, &mut p, &cfg)
            .expect("first GPU HMC call");
        assert!(res1.executed_on_device);
        assert!(
            res1.predicted_f32_roundoff_err.is_nan(),
            "GPU fast path must report NaN (not fake 0.0) when pre-GPU eval_soa is skipped"
        );
        assert!(
            !allow_f32_forces(res1.predicted_f32_roundoff_err, 1.0),
            "unevaluated NaN predicted_f32_roundoff_err must fail closed under allow_f32_forces"
        );
        assert_eq!(
            target.eval_calls.load(AtomicOrdering::Relaxed),
            0,
            "pre-GPU CPU target.eval_soa must be skipped on the Vulkan GPU fast path"
        );

        let checkouts_after_1 = runtime.chees_hmc().scratch_pool.stats().total_checkouts;
        let res2 = run_persistent_chees_hmc_soa(&target, &mut q, &mut p, &cfg)
            .expect("second GPU HMC call");
        assert!(res2.executed_on_device);
        assert_eq!(target.eval_calls.load(AtomicOrdering::Relaxed), 0);
        assert!(runtime.chees_hmc().scratch_pool.stats().total_checkouts > checkouts_after_1);
    }

    #[cfg(feature = "vulkan")]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn vulkan_soa_scratch_slots_reuse_buffers_and_wgsl_csir_skips_neg_inf() {
        let report = validate_vnext_wgsl_shaders().expect("WGSL shaders must validate");
        if !report.wgpu_compiled {
            return;
        }
        let runtime = get_or_init_vulkan_soa_runtime().expect("runtime initialized");

        // 1. Steady-state ScratchSlotPool buffer reuse & geometric growth.
        let mut hmc_slot = CheesHmcGpuScratchSlot::default();
        hmc_slot
            .ensure_buffers(
                runtime.ctx.device(),
                runtime.ctx.limits(),
                512,
                512,
                16,
                512,
            )
            .expect("initial HMC slot alloc");
        let initial_hmc_allocs = hmc_slot.alloc_count;
        assert_eq!(initial_hmc_allocs, 12);
        hmc_slot
            .ensure_buffers(
                runtime.ctx.device(),
                runtime.ctx.limits(),
                512,
                512,
                16,
                512,
            )
            .expect("steady-state HMC slot reuse");
        assert_eq!(
            hmc_slot.alloc_count, initial_hmc_allocs,
            "steady-state HMC dispatch must perform zero GPU buffer reallocations"
        );
        hmc_slot
            .ensure_buffers(
                runtime.ctx.device(),
                runtime.ctx.limits(),
                700,
                700,
                16,
                512,
            )
            .expect("geometric HMC slot growth");
        assert!(
            hmc_slot.q_buf.as_ref().expect("q_buf").capacity >= 1024,
            "HMC scratch buffers must grow geometrically (>= 2x)"
        );

        let mut csir_slot = BlockCsirGpuScratchSlot::default();
        csir_slot
            .ensure_buffers(
                runtime.ctx.device(),
                runtime.ctx.limits(),
                256,
                256,
                64,
                64,
                64,
                64,
            )
            .expect("initial CSIR slot alloc");
        let initial_csir_allocs = csir_slot.alloc_count;
        assert_eq!(initial_csir_allocs, 10);
        csir_slot
            .ensure_buffers(
                runtime.ctx.device(),
                runtime.ctx.limits(),
                256,
                256,
                64,
                64,
                64,
                64,
            )
            .expect("steady-state CSIR slot reuse");
        assert_eq!(
            csir_slot.alloc_count, initial_csir_allocs,
            "steady-state CSIR dispatch must perform zero GPU buffer reallocations"
        );

        // 2. WGSL CSIR resampling never selects -inf at u == 0.0 or u near 1.0 (#333).
        let mut props = SoaParticleBuffer::with_default_align(1, 2 * 4).expect("props");
        for i in 0_u32..8 {
            props.set(0, i as usize, f64::from(i));
        }
        let lw = [
            f64::NEG_INFINITY,
            0.0,
            0.0,
            f64::NEG_INFINITY,
            0.0,
            0.0,
            0.0,
            f64::NEG_INFINITY,
        ];
        let uniforms = [0.0_f64, f64::from(1.0_f32 - f32::EPSILON / 2.0)];
        let (_lz, sel, _rb) =
            run_batched_block_csir_wgpu_reduction(&props, &lw, &uniforms, 2, 4, false)
                .expect("WGSL CSIR zero-weight CDF edge cases");
        assert_eq!(sel[0], 1, "WGSL CSIR u==0.0 must skip -inf candidate 0");
        assert_eq!(
            sel[1], 2,
            "WGSL CSIR u near 1.0 must fall back to last_finite (2), never -inf K-1 (3)"
        );

        // 3. WGSL CSIR all--inf block must fail closed with WeightExtinction for lowest failing block.
        let lw_extinct = [
            0.0,
            0.0,
            0.0,
            0.0,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ];
        let extinct_err =
            run_batched_block_csir_wgpu_reduction(&props, &lw_extinct, &[0.5, 0.5], 2, 4, false)
                .expect_err("all--inf CSIR block must fail closed on Vulkan path");
        assert!(
            matches!(extinct_err, GpuError::WeightExtinction { ref detail } if detail.contains("block 1")),
            "expected WeightExtinction on block 1, got {extinct_err:?}"
        );
    }

    #[cfg(feature = "vulkan")]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn vulkan_scratch_slot_invalidates_bind_group_on_partial_growth_error() {
        let report = validate_vnext_wgsl_shaders().expect("WGSL shaders must validate");
        if !report.wgpu_compiled {
            return;
        }
        let runtime = get_or_init_vulkan_soa_runtime().expect("runtime initialized");
        let device = runtime.ctx.device();
        let kernel = runtime.chees_hmc();

        let mut hmc_slot = CheesHmcGpuScratchSlot::default();
        hmc_slot
            .ensure_buffers(device, runtime.ctx.limits(), 64, 64, 16, 64)
            .expect("initial HMC slot alloc");
        hmc_slot.bind_group = Some(
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("test-stale-bg-check"),
                layout: &kernel.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: hmc_slot
                            .params_buf
                            .as_ref()
                            .expect("params")
                            .buffer
                            .as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: hmc_slot
                            .q_buf
                            .as_ref()
                            .expect("q")
                            .buffer
                            .as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: hmc_slot
                            .p_buf
                            .as_ref()
                            .expect("p")
                            .buffer
                            .as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: hmc_slot
                            .mean_buf
                            .as_ref()
                            .expect("mean")
                            .buffer
                            .as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: hmc_slot
                            .inv_var_buf
                            .as_ref()
                            .expect("inv_var")
                            .buffer
                            .as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: hmc_slot
                            .inv_mass_buf
                            .as_ref()
                            .expect("inv_mass")
                            .buffer
                            .as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: hmc_slot
                            .accept_buf
                            .as_ref()
                            .expect("accept")
                            .buffer
                            .as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: hmc_slot
                            .q_prop_buf
                            .as_ref()
                            .expect("q_prop")
                            .buffer
                            .as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: hmc_slot
                            .p_prop_buf
                            .as_ref()
                            .expect("p_prop")
                            .buffer
                            .as_entire_binding(),
                    },
                ],
            }),
        );
        // Tight limits allow `q_buf` to grow (128 <= 256) but fail on `accept_buf` (512 > 256).
        let tight_limits = crate::device::VulkanDeviceLimits {
            max_buffer_size: 256,
            max_storage_buffer_binding_size: 256,
            max_compute_workgroups_per_dimension: 65_535,
        };
        let err = hmc_slot
            .ensure_buffers(device, tight_limits, 128, 64, 16, 512)
            .expect_err("accept_bytes > 256 must fail");
        assert!(matches!(err, GpuError::InvalidLaunchShape(_)));
        assert!(
            hmc_slot.bind_group.is_none(),
            "bind_group must be invalidated immediately when q_buf is replaced before a later error"
        );
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn csir_wgpu_readback_extinction_guard_matches_cpu_parity() {
        // All -inf on block 1 -> deterministic WeightExtinction naming block 1.
        let lw_extinct = [
            0.0_f32,
            0.0,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ];
        let err = validate_csir_wgpu_blocks_not_extinct(
            &lw_extinct,
            &[
                0,
                CSIR_WGSL_EXTINCTION_SENTINEL,
                CSIR_WGSL_EXTINCTION_SENTINEL,
            ],
            3,
            2,
        )
        .expect_err("all--inf block 1 must fail closed");
        assert!(
            matches!(err, GpuError::WeightExtinction { ref detail } if detail.contains("block 1")),
            "expected lowest failing block 1, got {err:?}"
        );

        // Even if GPU driver did not emit sentinel, NaN / +inf / all--inf still fail closed.
        for bad in [f32::NAN, f32::INFINITY] {
            let lw_bad = [0.0_f32, 0.0, 0.0, bad];
            let err = validate_csir_wgpu_blocks_not_extinct(&lw_bad, &[0, 0], 2, 2)
                .expect_err("NaN/+inf must fail closed");
            assert!(
                matches!(err, GpuError::WeightExtinction { ref detail } if detail.contains("block 1")),
                "expected WeightExtinction on block 1 for {bad}, got {err:?}"
            );
        }

        // GPU sentinel alone also fails closed.
        let lw_ok = [0.0_f32, 0.0, 0.0, 0.0];
        let err = validate_csir_wgpu_blocks_not_extinct(
            &lw_ok,
            &[0, CSIR_WGSL_EXTINCTION_SENTINEL],
            2,
            2,
        )
        .expect_err("GPU extinction sentinel must fail closed");
        assert!(
            matches!(err, GpuError::WeightExtinction { ref detail } if detail.contains("block 1"))
        );

        // Conditional finite incumbent (slot 0) + all--inf fresh slots (1..K) stays valid (Ok).
        let lw_cond_valid = [0.0_f32, f32::NEG_INFINITY, f32::NEG_INFINITY];
        validate_csir_wgpu_blocks_not_extinct(&lw_cond_valid, &[0], 1, 3)
            .expect("finite incumbent with all--inf fresh proposals must remain valid");
    }

    #[test]
    fn wgsl_smc_last_positive_idx_algorithm_handles_cdf_undershoot() {
        // Mirror exact O(log N) binary search from `smc_systematic_resample_soa` in f32.
        let wgsl_resample = |cdf: &[f32], u0: f32, aid: u32, n_ancestors: u32| -> usize {
            let n_particles = cdf.len();
            let total_mass = cdf[n_particles - 1];
            let mut lp_lo = 0_usize;
            let mut lp_hi = n_particles - 1;
            while lp_lo < lp_hi {
                let mid = usize::midpoint(lp_lo, lp_hi);
                if cdf[mid] < total_mass {
                    lp_lo = mid + 1;
                } else {
                    lp_hi = mid;
                }
            }
            let last_positive_idx = lp_lo;

            #[allow(clippy::cast_precision_loss)]
            let u = ((u0 + (aid as f32)) / (n_ancestors as f32)) * total_mass;
            let mut lo = 0_usize;
            let mut hi = last_positive_idx;
            while lo < hi {
                let mid = usize::midpoint(lo, hi);
                if cdf[mid] <= u {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            lo
        };

        // Exact Astra counterexample: CDF undershoots 1.0 with trailing zero-weight slot.
        let cdf_undershoot = [0.999_999_94_f32, 0.999_999_94_f32];
        assert_eq!(wgsl_resample(&cdf_undershoot, 0.999_999_94_f32, 0, 1), 0);
        assert_eq!(wgsl_resample(&cdf_undershoot, 0.0_f32, 0, 1), 0);

        // Leading, interior, and trailing zero-weight slots with CDF undershoot.
        let half_mass = 0.5_f32 * 0.999_999_94_f32;
        let cdf_mixed = [
            0.0_f32,
            half_mass,
            half_mass,
            0.999_999_94_f32,
            0.999_999_94_f32,
        ];
        assert_eq!(wgsl_resample(&cdf_mixed, 0.0_f32, 0, 4), 1);
        assert_eq!(wgsl_resample(&cdf_mixed, 0.0_f32, 2, 4), 3);
        assert_eq!(wgsl_resample(&cdf_mixed, 0.999_999_94_f32, 3, 4), 3);
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn vnext_soa_wgsl_shaders_parse_validate_and_compile_to_spirv() {
        use wgpu::naga::back::spv;
        use wgpu::naga::front::wgsl;
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

        for (name, src) in [
            (
                "PERSISTENT_CHEES_HMC_SOA_WGSL",
                PERSISTENT_CHEES_HMC_SOA_WGSL,
            ),
            ("DEKKER_DF_PROBE_WGSL", DEKKER_DF_PROBE_WGSL),
            (
                "WASTE_FREE_TEMPERED_SMC_SOA_WGSL",
                WASTE_FREE_TEMPERED_SMC_SOA_WGSL,
            ),
            ("BATCHED_BLOCK_CSIR_SOA_WGSL", BATCHED_BLOCK_CSIR_SOA_WGSL),
        ] {
            let module = wgsl::parse_str(src).unwrap_or_else(|err| {
                panic!("WGSL parse failed for {name}: {}", err.emit_to_string(src))
            });
            let info = Validator::new(ValidationFlags::all(), Capabilities::empty())
                .validate(&module)
                .unwrap_or_else(|err| panic!("Naga validation failed for {name}: {err:?}"));
            let spv_options = spv::Options {
                lang_version: (1, 3),
                flags: spv::WriterFlags::ADJUST_COORDINATE_SPACE
                    | spv::WriterFlags::FORCE_POINT_SIZE,
                zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::Polyfill,
                ..spv::Options::default()
            };
            let words = spv::write_vec(&module, &info, &spv_options, None)
                .unwrap_or_else(|err| panic!("SPIR-V codegen failed for {name}: {err:?}"));
            assert!(
                !words.is_empty(),
                "SPIR-V output was empty for shader {name}"
            );
            match std::process::Command::new("spirv-val")
                .args(["--target-env", "vulkan1.3", "-"])
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .spawn()
            {
                Ok(mut child) => {
                    use std::io::Write;
                    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                    child
                        .stdin
                        .take()
                        .expect("stdin")
                        .write_all(&bytes)
                        .expect("write spirv");
                    let out = child.wait_with_output().expect("wait spirv-val");
                    assert!(
                        out.status.success(),
                        "spirv-val --target-env vulkan1.3 failed for {name}:\nstdout: {}\nstderr: {}",
                        String::from_utf8_lossy(&out.stdout),
                        String::from_utf8_lossy(&out.stderr),
                    );
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => panic!("failed to spawn spirv-val for {name}: {err}"),
            }
        }
        assert!(
            PERSISTENT_CHEES_HMC_SOA_WGSL.contains("!(abs(delta_h) <= 1000.0f)"),
            "WGSL HMC kernel must use symmetric |delta_h| <= 1000.0f guard"
        );
        assert!(
            !PERSISTENT_CHEES_HMC_SOA_WGSL.contains("(delta_h > 1000.0f)"),
            "WGSL HMC kernel must not use asymmetric (delta_h > 1000.0f) guard"
        );
    }
}

#[cfg(test)]
mod symmetric_divergence_tests {
    use super::*;

    /// Zero-gradient step target: `logp(q) = 0.0` when `|q[0]| < radius`, else `jump_lp`.
    /// Because `grad == 0` everywhere, leapfrog preserves kinetic energy exactly (`kin_prop == kin_cur`),
    /// so every step exiting `|q[0]| < radius` has exact `Delta H = -jump_lp`.
    struct ZeroGradStepLogpTarget {
        dim: usize,
        radius: f64,
        jump_lp: f64,
    }

    impl SoaTarget for ZeroGradStepLogpTarget {
        fn dim(&self) -> usize {
            self.dim
        }

        fn eval_soa(
            &self,
            q: &SoaParticleBuffer,
            logp_out: &mut [f64],
            grad_out: &mut SoaParticleBuffer,
        ) {
            let n = q.n_particles();
            let q0 = q.coord_slice(0);
            for p in 0..n {
                logp_out[p] = if q0[p].abs() < self.radius {
                    0.0
                } else {
                    self.jump_lp
                };
            }
            grad_out.raw_slice_mut().fill(0.0);
        }
    }

    #[test]
    fn chees_divergence_guard_is_symmetric_and_rejects_non_finite() {
        // Exact boundary |Delta H| == 1000.0 is allowed; strictly beyond is divergent on BOTH sides.
        assert!(!is_chees_transition_divergent(0.0, 0.0, 1.0));
        assert!(!is_chees_transition_divergent(1000.0, 1000.0, 1.0));
        assert!(!is_chees_transition_divergent(-1000.0, -1000.0, 1.0));

        // Symmetric rejection for Delta H = -1500.0 (log_alpha = +1500.0) and Delta H = +1500.0.
        assert!(is_chees_transition_divergent(1500.0, 1500.0, 1.0));
        assert!(is_chees_transition_divergent(-1500.0, -1500.0, 1.0));
        assert!(is_chees_transition_divergent(1000.001, 1000.001, 1.0));
        assert!(is_chees_transition_divergent(-1000.001, -1000.001, 1.0));

        // Non-finite log_alpha, lp_prop, or kin_prop are always divergent.
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(is_chees_transition_divergent(bad, 0.0, 1.0));
            assert!(is_chees_transition_divergent(0.0, bad, 1.0));
            assert!(is_chees_transition_divergent(0.0, 0.0, bad));
        }

        // WGSL shader source enforces the same symmetric + NaN/Inf-safe guard.
        assert!(PERSISTENT_CHEES_HMC_SOA_WGSL.contains("!(abs(delta_h) <= 1000.0f)"));
        assert!(!PERSISTENT_CHEES_HMC_SOA_WGSL.contains("(delta_h > 1000.0f)"));
    }

    #[test]
    fn chees_hmc_soa_rejects_negative_delta_h_symmetrically_on_serial_and_chunk_paths() {
        // Test both the serial/mixed path (small N) and the parallel FP64 chunk path
        // (N >= 64 and N * D * n_steps * n_leapfrog >= 131_072).
        for &(dim, n_particles, n_leapfrog, force_precision) in &[
            (2_usize, 8_usize, 1_usize, ForcePrecisionMode::Fp64),
            (
                2_usize,
                8_usize,
                1_usize,
                ForcePrecisionMode::MixedFp32ForcesDoubleFloatMh,
            ),
            (64_usize, 64_usize, 32_usize, ForcePrecisionMode::Fp64),
        ] {
            let cfg = CheesHmcSoaConfig {
                n_steps: 1,
                n_leapfrog,
                step_size: 1.0,
                momentum_persistence: 0.0,
                halton_jitter: false,
                inv_mass_diag: Vec::new(),
                force_precision,
                seed: 2026_0401,
                step_offset: 0,
            };

            // Case 1: Delta H = -1500.0 (log_alpha = +1500.0) -> must be rejected as divergent.
            let target_neg_dh = ZeroGradStepLogpTarget {
                dim,
                radius: 1e-12,
                jump_lp: 1500.0,
            };
            let mut q_neg = SoaParticleBuffer::with_default_align(dim, n_particles).expect("q_neg");
            let mut p_neg = SoaParticleBuffer::with_default_align(dim, n_particles).expect("p_neg");
            let res_neg =
                run_persistent_chees_hmc_soa(&target_neg_dh, &mut q_neg, &mut p_neg, &cfg)
                    .expect("neg delta_h run");

            // Case 2: Delta H = +1500.0 (log_alpha = -1500.0) -> must match rejection identically.
            let target_pos_dh = ZeroGradStepLogpTarget {
                dim,
                radius: 1e-12,
                jump_lp: -1500.0,
            };
            let mut q_pos = SoaParticleBuffer::with_default_align(dim, n_particles).expect("q_pos");
            let mut p_pos = SoaParticleBuffer::with_default_align(dim, n_particles).expect("p_pos");
            let res_pos =
                run_persistent_chees_hmc_soa(&target_pos_dh, &mut q_pos, &mut p_pos, &cfg)
                    .expect("pos delta_h run");

            assert_eq!(res_neg.n_divergent, n_particles);
            assert_eq!(res_pos.n_divergent, n_particles);
            assert_eq!(res_neg.accept_counts, vec![0; n_particles]);
            assert_eq!(res_pos.accept_counts, vec![0; n_particles]);
            assert_eq!(res_neg.accept_rate, 0.0);
            assert_eq!(res_pos.accept_rate, 0.0);

            // Old state q == 0.0 must be preserved and post-reject momentum must match bit-for-bit.
            for coord in 0..dim {
                assert!(
                    q_neg.coord_slice(coord).iter().all(|&v| v == 0.0),
                    "divergent Delta H = -1500.0 must keep old q"
                );
                assert_eq!(q_neg.coord_slice(coord), q_pos.coord_slice(coord));
                assert_eq!(p_neg.coord_slice(coord), p_pos.coord_slice(coord));
            }

            // Control: Delta H = -500.0 (|Delta H| <= 1000.0) is accepted normally.
            let target_ok = ZeroGradStepLogpTarget {
                dim,
                radius: 1e-12,
                jump_lp: 500.0,
            };
            let mut q_ok = SoaParticleBuffer::with_default_align(dim, n_particles).expect("q_ok");
            let mut p_ok = SoaParticleBuffer::with_default_align(dim, n_particles).expect("p_ok");
            let res_ok = run_persistent_chees_hmc_soa(&target_ok, &mut q_ok, &mut p_ok, &cfg)
                .expect("ok delta_h run");
            assert_eq!(res_ok.n_divergent, 0);
            assert_eq!(res_ok.accept_counts, vec![1; n_particles]);
            assert!(q_ok.coord_slice(0).iter().all(|&v| v.abs() >= 1e-12));
        }
    }

    #[test]
    fn waste_free_tempered_smc_soa_rejects_negative_delta_h_symmetrically() {
        // Tight prior around 0 keeps all initial particles inside `|q[0]| < 1e-2` where
        // `logp = 0.0`. With `cess_target_fraction = 0.1`, SMC jumps directly to `beta = 1.0`
        // in one stage so the HMC mutation sees exact `grad == 0` and `Delta H = -jump_lp`.
        let smc_cfg = TemperedSmcSoaConfig {
            n_particles: 16,
            n_ancestors: 8,
            n_leapfrog: 1,
            step_size: 1.0,
            cess_target_fraction: 0.1,
            max_stages: 4,
            prior_mean: vec![0.0],
            prior_std: vec![1e-6],
            seed: 2026_0402,
        };

        // Case 1: Delta H = -1500.0 -> rejected symmetrically, preserving old states.
        let target_neg_dh = ZeroGradStepLogpTarget {
            dim: 1,
            radius: 1e-2,
            jump_lp: 1500.0,
        };
        let smc_neg = run_waste_free_tempered_smc_soa(&target_neg_dh, &smc_cfg)
            .expect("tempered SMC negative dH");
        assert_eq!(smc_neg.betas, vec![0.0, 1.0]);
        assert_eq!(
            smc_neg.mean_accept_rate, 0.0,
            "tempered SMC HMC mutation must reject Delta H = -1500.0"
        );
        assert!(
            smc_neg
                .particles
                .coord_slice(0)
                .iter()
                .all(|&v| v.abs() < 1e-2),
            "rejected Delta H = -1500.0 proposals must preserve old particle states"
        );

        // Case 2: Control Delta H = -500.0 -> accepted normally (proves rejection above is the guard).
        let target_ok = ZeroGradStepLogpTarget {
            dim: 1,
            radius: 1e-2,
            jump_lp: 500.0,
        };
        let smc_ok =
            run_waste_free_tempered_smc_soa(&target_ok, &smc_cfg).expect("tempered SMC ok dH");
        assert_eq!(smc_ok.betas, vec![0.0, 1.0]);
        assert_eq!(
            smc_ok.mean_accept_rate, 1.0,
            "control Delta H = -500.0 must be accepted in tempered SMC mutation"
        );
        // Slots 8..16 are the mutated descendants after slot 0..8 ancestors.
        assert!(
            smc_ok.particles.coord_slice(0)[8..]
                .iter()
                .all(|&v| v.abs() >= 1e-2),
            "accepted Delta H = -500.0 descendants must advance outside the initial ball"
        );
    }
}
