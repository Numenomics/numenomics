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
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::device::{BatchedDeviceBuffer, BufferDtype, GpuError};

/// Default GPU warp alignment (NVIDIA warp width = 32; AMD wavefront = 64).
pub const DEFAULT_WARP_ALIGN: usize = 32;

/// IEEE-754 binary32 unit roundoff `2^-24`.
pub const F32_UNIT_ROUNDOFF: f64 = 5.960_464_477_539_063e-8;

/// `0.5 * ln(2 * pi)` (nearest IEEE-754 double `0x3fed67f1c864beb5`, unified with `numenomics-ir`).
pub const HALF_LN_2PI: f64 = 0.918_938_533_204_672_8;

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
    fn quick_two_sum(a: f32, b: f32) -> Self {
        let s = a + b;
        let e = b - (s - a);
        Self { hi: s, lo: e }
    }

    /// Knuth error-free two-sum (no magnitude assumption).
    #[inline]
    #[must_use]
    fn two_sum(lhs: f32, rhs: f32) -> Self {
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
    fn two_prod(lhs: f32, rhs: f32) -> Self {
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

/// **WGSL Mega-Kernel 1:** Persistent multi-step branchless ChEES-HMC in coalesced SoA
/// layout (`[dim, stride]`), with counter-based `Philox-4x32-10` RNG, partial momentum
/// refreshment, `f32` inner leapfrog forces, target-kind dispatch (diagonal anisotropic
/// Gaussian & coupled-pair hybrid Rosenbrock), and exact Dekker double-float (`vec2<f32>`)
/// Hamiltonian energy difference + Metropolis–Hastings comparison (no `f32` accept/reject).
/// Zero per-step host readback, zero `var<workgroup>` arrays (Vulkan 1.3 `spirv-val` compatible).
pub const PERSISTENT_CHEES_HMC_SOA_WGSL: &str = r"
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
@group(0) @binding(6) var<storage, read_write> accept_counts: array<u32>;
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
    return (f32(w >> 8u) + 0.5f) * 5.960464477539063e-8f;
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

        // 3. Exact Dekker double-float Metropolis-Hastings accept/reject (no f32 comparison!).
        let dh_df = df_sub(h0, h1);
        let mh_rnd = philox4x32_10(vec4<u32>(0xFFFFFFFFu, step_lo, step_hi, pid), vec2<u32>(params.key0, params.key1));
        let u_mh = u32_to_open_uniform(mh_rnd.x);
        let log_u_df = vec2<f32>(log(u_mh), 0.0f);
        let do_accept = df_lt(log_u_df, dh_df);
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
}
";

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
    let u = (params.u0 + f32(aid)) / f32(params.n_ancestors);
    var lo: u32 = 0u;
    var hi: u32 = params.n_particles - 1u;
    while (lo < hi) {
        let mid = (lo + hi) >> 1u;
        if (cdf[mid] < u) {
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
    var max_lw = log_weights[base];
    for (var k: u32 = 1u; k < k_count; k = k + 1u) {
        max_lw = max(max_lw, log_weights[base + k]);
    }
    var sum_w: f32 = 0.0f;
    if (max_lw >= neg_max_f32) {
        for (var k: u32 = 0u; k < k_count; k = k + 1u) {
            let lw = log_weights[base + k];
            if (lw >= neg_max_f32) {
                sum_w = sum_w + exp(lw - max_lw);
            }
        }
    }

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
    var chosen: u32 = 0u;
    if (sum_w > 0.0f) {
        let threshold = uniform_draws[bid] * sum_w;
        var acc: f32 = 0.0f;
        chosen = k_count - 1u;
        var picked: bool = false;
        for (var k: u32 = 0u; k < k_count; k = k + 1u) {
            let lw = log_weights[base + k];
            if (lw >= neg_max_f32) {
                acc = acc + exp(lw - max_lw);
            }
            if (!picked && acc >= threshold) {
                chosen = k;
                picked = true;
            }
        }
    }
    out_selected_idx[bid] = chosen;

    // 4. Rao-Blackwellized posterior mean accumulation across all K candidates.
    for (var d: u32 = 0u; d < params.block_dim; d = d + 1u) {
        var mu: f32 = 0.0f;
        let row = d * params.stride;
        if (sum_w > 0.0f) {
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

    let entry_points = vec![
        "persistent_chees_hmc_soa".to_owned(),
        "smc_log_weights_soa".to_owned(),
        "smc_systematic_resample_soa".to_owned(),
        "batched_block_csir_soa".to_owned(),
    ];

    #[cfg(feature = "vulkan")]
    {
        if let Some((adapter_name, device, _queue)) = get_or_init_vulkan_soa_device() {
            compile_and_verify_wgsl(
                device,
                "vnext-chees-hmc-soa",
                PERSISTENT_CHEES_HMC_SOA_WGSL,
                &["persistent_chees_hmc_soa"],
            );
            compile_and_verify_wgsl(
                device,
                "vnext-smc-soa",
                WASTE_FREE_TEMPERED_SMC_SOA_WGSL,
                &["smc_log_weights_soa", "smc_systematic_resample_soa"],
            );
            compile_and_verify_wgsl(
                device,
                "vnext-block-csir-soa",
                BATCHED_BLOCK_CSIR_SOA_WGSL,
                &["batched_block_csir_soa"],
            );
            return Ok(WgslValidationReport {
                static_checks_passed: true,
                wgpu_compiled: true,
                adapter_name: adapter_name.clone(),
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

#[cfg(feature = "vulkan")]
fn compile_and_verify_wgsl(device: &wgpu::Device, label: &str, src: &str, entry_points: &[&str]) {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    for &ep in entry_points {
        let _pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(ep),
            layout: None,
            module: &module,
            entry_point: Some(ep),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
    }
}

#[cfg(feature = "vulkan")]
fn get_or_init_vulkan_soa_device() -> Option<&'static (String, wgpu::Device, wgpu::Queue)> {
    static DEVICE: std::sync::OnceLock<Option<(String, wgpu::Device, wgpu::Queue)>> =
        std::sync::OnceLock::new();
    DEVICE
        .get_or_init(|| try_create_any_vulkan_device().ok())
        .as_ref()
}

#[cfg(feature = "vulkan")]
fn try_create_any_vulkan_device() -> Result<(String, wgpu::Device, wgpu::Queue), GpuError> {
    use std::future::Future;
    use std::pin::pin;
    use std::sync::{Arc, Condvar, Mutex};
    use std::task::{Context, Poll, Wake, Waker};

    struct SimpleWaker {
        lock: Mutex<bool>,
        cv: Condvar,
    }
    impl Wake for SimpleWaker {
        fn wake(self: Arc<Self>) {
            if let Ok(mut ready) = self.lock.lock() {
                *ready = true;
                self.cv.notify_one();
            }
        }
    }
    fn block_on<F: Future>(fut: F) -> F::Output {
        let state = Arc::new(SimpleWaker {
            lock: Mutex::new(false),
            cv: Condvar::new(),
        });
        let waker = Waker::from(Arc::clone(&state));
        let mut cx = Context::from_waker(&waker);
        let mut fut = pin!(fut);
        loop {
            if let Poll::Ready(val) = fut.as_mut().poll(&mut cx) {
                return val;
            }
            if let Ok(mut ready) = state.lock.lock() {
                while !*ready {
                    ready = match state.cv.wait(ready) {
                        Ok(g) => g,
                        Err(e) => e.into_inner(),
                    };
                }
                *ready = false;
            }
        }
    }

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapters = block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN));
    let adapter = adapters
        .into_iter()
        .next()
        .ok_or_else(|| GpuError::VulkanUnavailable {
            message: "no Vulkan adapter available".to_owned(),
        })?;
    let name = adapter.get_info().name;
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("numenomics-vnext-soa-compute"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        ..wgpu::DeviceDescriptor::default()
    }))
    .map_err(|e| GpuError::VulkanComputeError {
        message: format!("request_device failed: {e}"),
    })?;
    Ok((name, device, queue))
}

#[cfg(feature = "vulkan")]
fn create_buffer_with_bytes(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    bytes: &[u8],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    let size = (bytes.len().max(4) as u64).next_multiple_of(4);
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    if !bytes.is_empty() {
        queue.write_buffer(&buf, 0, bytes);
    }
    buf
}

#[cfg(feature = "vulkan")]
fn f32_slice_as_bytes(slice: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(core::mem::size_of_val(slice));
    for &v in slice {
        out.extend_from_slice(&v.to_ne_bytes());
    }
    out
}

#[cfg(feature = "vulkan")]
fn u32_slice_as_bytes(slice: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(core::mem::size_of_val(slice));
    for &v in slice {
        out.extend_from_slice(&v.to_ne_bytes());
    }
    out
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

#[allow(clippy::cast_possible_truncation)]
fn f32_device_quantization_safe(
    spec: &GpuSoaTargetSpec,
    q: &SoaParticleBuffer,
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
    let d = q.dim();
    for j in 0..d {
        let inv_mass_j = inv_mass[j];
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
        let max_q = q
            .coord_slice(j)
            .iter()
            .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        if !max_q.is_finite() {
            return false;
        }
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
                let ref_scale = max_q.max(mean_j.abs());
                if f32_ulp_at(ref_scale) > tol || (mean_j - f64::from(mean_f32)).abs() > tol {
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
                let ref_scale = max_q.max(a.abs()).max(a * a);
                if f32_ulp_at(ref_scale) > sqrt_eps * drift_scale {
                    return false;
                }
            }
        }
    }
    true
}

/// Execute [`PERSISTENT_CHEES_HMC_SOA_WGSL`] directly on a real Vulkan `wgpu` device,
/// reading back `q`, `momentum`, and `accept_counts`.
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
    pred_roundoff_err: f64,
) -> Option<Result<CheesHmcSoaResult, GpuError>> {
    if !f32_device_quantization_safe(spec, q, inv_mass, config) {
        return None;
    }
    let (_adapter_name, device, queue) = get_or_init_vulkan_soa_device()?;

    let d = q.dim();
    let n = q.n_particles();
    let stride = q.stride();
    let phase_key = Philox4x32::derive_phase_key(config.seed, PhaseDomain::Production);
    let rho = config.momentum_persistence as f32;
    let sqrt_one_minus_rho2 =
        (1.0 - config.momentum_persistence * config.momentum_persistence).sqrt() as f32;

    let (target_kind, param_a, param_b, mean_f32, inv_var_f32) = match spec {
        GpuSoaTargetSpec::AnisotropicGaussian { mean, inv_var } => (
            0_u32,
            0.0_f32,
            0.0_f32,
            mean.iter().map(|&v| v as f32).collect(),
            inv_var.iter().map(|&v| v as f32).collect(),
        ),
        GpuSoaTargetSpec::Rosenbrock { a, b } => (
            1_u32,
            *a as f32,
            *b as f32,
            vec![0.0_f32; d.max(1)],
            vec![1.0_f32; d.max(1)],
        ),
    };
    let inv_mass_f32: Vec<f32> = inv_mass.iter().map(|&v| v as f32).collect();

    // Pack HmcParams (16 x 4 = 64 bytes) matching WGSL struct layout exactly,
    // including both 32-bit words of the 64-bit `step_offset` (`S26`).
    let step_offset_lo = config.step_offset as u32;
    let step_offset_hi = (config.step_offset >> 32) as u32;
    let mut uniform_bytes = Vec::with_capacity(64);
    uniform_bytes.extend_from_slice(&(n as u32).to_ne_bytes());
    uniform_bytes.extend_from_slice(&(d as u32).to_ne_bytes());
    uniform_bytes.extend_from_slice(&(stride as u32).to_ne_bytes());
    uniform_bytes.extend_from_slice(&(config.n_steps as u32).to_ne_bytes());
    uniform_bytes.extend_from_slice(&(config.n_leapfrog as u32).to_ne_bytes());
    uniform_bytes.extend_from_slice(&phase_key[0].to_ne_bytes());
    uniform_bytes.extend_from_slice(&phase_key[1].to_ne_bytes());
    uniform_bytes.extend_from_slice(&step_offset_lo.to_ne_bytes());
    uniform_bytes.extend_from_slice(&(config.step_size as f32).to_ne_bytes());
    uniform_bytes.extend_from_slice(&rho.to_ne_bytes());
    uniform_bytes.extend_from_slice(&sqrt_one_minus_rho2.to_ne_bytes());
    uniform_bytes.extend_from_slice(&u32::from(config.halton_jitter).to_ne_bytes());
    uniform_bytes.extend_from_slice(&target_kind.to_ne_bytes());
    uniform_bytes.extend_from_slice(&param_a.to_ne_bytes());
    uniform_bytes.extend_from_slice(&param_b.to_ne_bytes());
    uniform_bytes.extend_from_slice(&step_offset_hi.to_ne_bytes());

    let q_bytes = f32_slice_as_bytes(&q.to_f32_soa());
    let p_bytes = f32_slice_as_bytes(&momentum.to_f32_soa());
    let zero_accepts = vec![0_u32; n];
    let accept_bytes = u32_slice_as_bytes(&zero_accepts);

    let (pipeline, bind_group_layout) = crate::device::vulkan::compile_pipeline(
        device,
        "vnext-chees-hmc-soa",
        "vnext-chees-hmc-soa-pipeline",
        PERSISTENT_CHEES_HMC_SOA_WGSL,
        "persistent_chees_hmc_soa",
    );

    let params_buf = create_buffer_with_bytes(
        device,
        queue,
        "hmc-params",
        &uniform_bytes,
        wgpu::BufferUsages::UNIFORM,
    );
    let q_buf = create_buffer_with_bytes(
        device,
        queue,
        "hmc-q-soa",
        &q_bytes,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    );
    let p_buf = create_buffer_with_bytes(
        device,
        queue,
        "hmc-p-soa",
        &p_bytes,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    );
    let mean_buf = create_buffer_with_bytes(
        device,
        queue,
        "hmc-target-mean",
        &f32_slice_as_bytes(&mean_f32),
        wgpu::BufferUsages::STORAGE,
    );
    let inv_var_buf = create_buffer_with_bytes(
        device,
        queue,
        "hmc-target-inv-var",
        &f32_slice_as_bytes(&inv_var_f32),
        wgpu::BufferUsages::STORAGE,
    );
    let inv_mass_buf = create_buffer_with_bytes(
        device,
        queue,
        "hmc-inv-mass",
        &f32_slice_as_bytes(&inv_mass_f32),
        wgpu::BufferUsages::STORAGE,
    );
    let accept_buf = create_buffer_with_bytes(
        device,
        queue,
        "hmc-accept-counts",
        &accept_bytes,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    );
    let q_prop_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("hmc-q-prop-soa"),
        size: q_bytes.len() as u64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let p_prop_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("hmc-p-prop-soa"),
        size: p_bytes.len() as u64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });

    let q_staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("hmc-q-staging"),
        size: q_bytes.len() as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let p_staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("hmc-p-staging"),
        size: p_bytes.len() as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let accept_staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("hmc-accept-staging"),
        size: accept_bytes.len() as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("hmc-bind-group"),
        layout: &bind_group_layout,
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
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("hmc-compute-encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("hmc-compute-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        let workgroups = (n as u32).div_ceil(64);
        pass.dispatch_workgroups(workgroups, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&q_buf, 0, &q_staging, 0, q_bytes.len() as u64);
    encoder.copy_buffer_to_buffer(&p_buf, 0, &p_staging, 0, p_bytes.len() as u64);
    encoder.copy_buffer_to_buffer(
        &accept_buf,
        0,
        &accept_staging,
        0,
        accept_bytes.len() as u64,
    );
    queue.submit(Some(encoder.finish()));

    let q_out = match crate::device::vulkan::readback_staging_buffer(
        device,
        &q_staging,
        q_bytes.len() as u64,
        bytes_to_f32_vec,
    ) {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
    };
    let p_out = match crate::device::vulkan::readback_staging_buffer(
        device,
        &p_staging,
        p_bytes.len() as u64,
        bytes_to_f32_vec,
    ) {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
    };
    let accept_out = match crate::device::vulkan::readback_staging_buffer(
        device,
        &accept_staging,
        accept_bytes.len() as u64,
        bytes_to_u32_vec,
    ) {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
    };

    for (dst, &src) in q.raw_slice_mut().iter_mut().zip(&q_out) {
        *dst = f64::from(src);
    }
    for (dst, &src) in momentum.raw_slice_mut().iter_mut().zip(&p_out) {
        *dst = f64::from(src);
    }

    let accept_counts: Vec<usize> = accept_out.iter().map(|&c| c as usize).collect();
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
        used_f32_forces: true,
        executed_on_device: true,
        predicted_f32_roundoff_err: pred_roundoff_err,
        final_means: q.coord_means(),
        final_vars: q.coord_vars(),
        total_grad_evals,
    }))
}

/// Execute [`BATCHED_BLOCK_CSIR_SOA_WGSL`] directly on a real Vulkan `wgpu` device for
/// per-block evidence reduction, categorical resampling, and Rao-Blackwellized means.
///
/// # Errors
/// Returns [`GpuError::VulkanUnavailable`] if no Vulkan adapter is present or
/// [`GpuError::VulkanComputeError`] on device readback failure.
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
    let (_adapter_name, device, queue) =
        get_or_init_vulkan_soa_device().ok_or_else(|| GpuError::VulkanUnavailable {
            message: "no Vulkan adapter available".to_owned(),
        })?;
    let d = proposals_soa.dim();
    let stride = proposals_soa.stride();
    let mut uniform_bytes = Vec::with_capacity(32);
    uniform_bytes.extend_from_slice(&(n_blocks as u32).to_ne_bytes());
    uniform_bytes.extend_from_slice(&(n_candidates as u32).to_ne_bytes());
    uniform_bytes.extend_from_slice(&(d as u32).to_ne_bytes());
    uniform_bytes.extend_from_slice(&(stride as u32).to_ne_bytes());
    uniform_bytes.extend_from_slice(&u32::from(is_conditional).to_ne_bytes());
    uniform_bytes.extend_from_slice(&0_u32.to_ne_bytes());
    uniform_bytes.extend_from_slice(&0_u32.to_ne_bytes());
    uniform_bytes.extend_from_slice(&0_u32.to_ne_bytes());

    let lw_f32: Vec<f32> = log_weights.iter().map(|&v| v as f32).collect();
    let u_f32: Vec<f32> = uniform_draws.iter().map(|&v| v as f32).collect();

    let (pipeline, bind_group_layout) = crate::device::vulkan::compile_pipeline(
        device,
        "vnext-block-csir-soa",
        "vnext-block-csir-soa-pipeline",
        BATCHED_BLOCK_CSIR_SOA_WGSL,
        "batched_block_csir_soa",
    );

    let params_buf = create_buffer_with_bytes(
        device,
        queue,
        "csir-params",
        &uniform_bytes,
        wgpu::BufferUsages::UNIFORM,
    );
    let prop_buf = create_buffer_with_bytes(
        device,
        queue,
        "csir-proposals",
        &f32_slice_as_bytes(&proposals_soa.to_f32_soa()),
        wgpu::BufferUsages::STORAGE,
    );
    let lw_buf = create_buffer_with_bytes(
        device,
        queue,
        "csir-log-weights",
        &f32_slice_as_bytes(&lw_f32),
        wgpu::BufferUsages::STORAGE,
    );
    let u_buf = create_buffer_with_bytes(
        device,
        queue,
        "csir-uniforms",
        &f32_slice_as_bytes(&u_f32),
        wgpu::BufferUsages::STORAGE,
    );

    let log_z_bytes = (n_blocks * 4) as u64;
    let sel_bytes = (n_blocks * 4) as u64;
    let rb_bytes = (d * n_blocks * 4) as u64;

    let out_log_z = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("csir-out-log-z"),
        size: log_z_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let out_sel = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("csir-out-sel"),
        size: sel_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let out_rb = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("csir-out-rb"),
        size: rb_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let st_log_z = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("csir-st-log-z"),
        size: log_z_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let st_sel = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("csir-st-sel"),
        size: sel_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let st_rb = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("csir-st-rb"),
        size: rb_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("csir-bind-group"),
        layout: &bind_group_layout,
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
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("csir-encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("csir-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups((n_blocks as u32).div_ceil(64), 1, 1);
    }
    encoder.copy_buffer_to_buffer(&out_log_z, 0, &st_log_z, 0, log_z_bytes);
    encoder.copy_buffer_to_buffer(&out_sel, 0, &st_sel, 0, sel_bytes);
    encoder.copy_buffer_to_buffer(&out_rb, 0, &st_rb, 0, rb_bytes);
    queue.submit(Some(encoder.finish()));

    let log_z_vec = crate::device::vulkan::readback_staging_buffer(
        device,
        &st_log_z,
        log_z_bytes,
        bytes_to_f32_vec,
    )?;
    let sel_vec = crate::device::vulkan::readback_staging_buffer(
        device,
        &st_sel,
        sel_bytes,
        bytes_to_u32_vec,
    )?;
    let rb_vec =
        crate::device::vulkan::readback_staging_buffer(device, &st_rb, rb_bytes, bytes_to_f32_vec)?;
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
        logp_out[..n].fill(log_norm);

        for coord in 0..d {
            let mu = self.mean[coord];
            let iv = self.inv_var[coord];
            let qs = q.coord_slice(coord);
            let gs = grad_out.coord_slice_mut(coord);
            for p in 0..n {
                let diff = qs[p] - mu;
                logp_out[p] -= 0.5 * iv * diff * diff;
                gs[p] = -iv * diff;
            }
        }
    }

    #[allow(clippy::cast_possible_truncation)]
    fn eval_grad_f32_soa(&self, q: &SoaParticleBuffer, grad_f32_out: &mut [f32]) {
        let n = q.n_particles();
        let stride = q.stride();
        for coord in 0..self.dim() {
            let mu = self.mean[coord];
            let iv = self.inv_var[coord];
            let qs = q.coord_slice(coord);
            let row = &mut grad_f32_out[coord * stride..coord * stride + n];
            for p in 0..n {
                row[p] = (-iv * (qs[p] - mu)) as f32;
            }
        }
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
        logp_out[..n_particles].fill(0.0);
        let shift_a = self.a;
        let curv_b = self.b;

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
    }

    #[allow(clippy::cast_possible_truncation)]
    fn eval_grad_f32_soa(&self, q: &SoaParticleBuffer, grad_f32_out: &mut [f32]) {
        let n_particles = q.n_particles();
        let stride = q.stride();
        let shift_a = self.a;
        let curv_b = self.b;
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

    #[allow(clippy::cast_precision_loss)]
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

        let mut sq_a = vec![0.0; n];
        let mut sq_b = vec![0.0; n];
        for coord in 0..d {
            let ma = self.mode_a[coord];
            let mb = self.mode_b[coord];
            let qs = q.coord_slice(coord);
            for p in 0..n {
                let da = qs[p] - ma;
                let db = qs[p] - mb;
                sq_a[p] += da * da;
                sq_b[p] += db * db;
            }
        }

        let mut resp_a = vec![0.0; n];
        for p in 0..n {
            let la = log_const_first - 0.5 * inv_var_first * sq_a[p];
            let lb = log_const_second - 0.5 * inv_var_second * sq_b[p];
            let m = la.max(lb);
            let ea = (la - m).exp();
            let eb = (lb - m).exp();
            let sum = ea + eb;
            logp_out[p] = m + sum.ln();
            resp_a[p] = ea / sum;
        }

        for coord in 0..d {
            let ma = self.mode_a[coord];
            let mb = self.mode_b[coord];
            let qs = q.coord_slice(coord);
            let gs = grad_out.coord_slice_mut(coord);
            for p in 0..n {
                let ra = resp_a[p];
                let rb = 1.0 - ra;
                gs[p] = -ra * inv_var_first * (qs[p] - ma) - rb * inv_var_second * (qs[p] - mb);
            }
        }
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

/// Output summary from [`run_persistent_chees_hmc_soa`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CheesHmcSoaResult {
    /// Overall Metropolis–Hastings acceptance rate across all particles and steps.
    pub accept_rate: f64,
    /// Per-particle acceptance counts (`len == n_particles`).
    pub accept_counts: Vec<usize>,
    /// Whether mixed `f32` inner forces + Dekker [`DoubleFloat`] MH verification was active.
    pub used_f32_forces: bool,
    /// Whether the kernel executed on a real Vulkan `wgpu` device (vs. CPU SoA host fallback).
    pub executed_on_device: bool,
    /// Predicted `f32` roundoff energy error evaluated by the §4 gate.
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

/// Draw a standard normal pair `(z0, z1)` via Box–Muller from a [`Substream`].
#[inline]
fn next_normal_pair(rng: &mut Substream) -> (f64, f64) {
    let u1 = rng.uniform_f64();
    let u2 = rng.uniform_f64();
    let rad = (-2.0 * u1.ln()).sqrt();
    let (s, c) = (2.0 * PI * u2).sin_cos();
    (rad * c, rad * s)
}

/// Minimum `n_particles * dim` element count required before dispatching counter-based
/// Philox momentum refreshment across Rayon worker threads. Below this threshold, serial
/// in-place refreshment avoids Rayon barrier/synchronization overhead while staying
/// bit-for-bit identical.
const CHEES_RNG_PAR_THRESHOLD: usize = 16_384;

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
    run_persistent_chees_hmc_soa_inner(
        target,
        q,
        momentum,
        config,
        true,
        None::<fn(usize, &SoaParticleBuffer, usize)>,
    )
}

/// Execute persistent multi-step branchless ChEES-HMC in coalesced SoA layout, invoking
/// `on_step(step, q, step_accepts)` after each outer Metropolis–Hastings transition.
///
/// Reuses the cached `(log_density, grad)` buffers across all `config.n_steps` transitions
/// (matching an uncached `n_steps = 1` loop identically while eliminating `n_steps - 1`
/// redundant full-batch target evaluations) and skips unused end-of-run
/// [`SoaParticleBuffer::coord_means`]/[`SoaParticleBuffer::coord_vars`] reductions
/// (`final_means` and `final_vars` are returned empty).
///
/// # Errors
/// Returns [`GpuError`] on invalid shapes, step size, or momentum persistence.
pub fn run_persistent_chees_hmc_soa_with_recorder<T, F>(
    target: &T,
    q: &mut SoaParticleBuffer,
    momentum: &mut SoaParticleBuffer,
    config: &CheesHmcSoaConfig,
    on_step: F,
) -> Result<CheesHmcSoaResult, GpuError>
where
    T: SoaTarget,
    F: FnMut(usize, &SoaParticleBuffer, usize),
{
    run_persistent_chees_hmc_soa_inner(target, q, momentum, config, false, Some(on_step))
}

#[allow(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names
)]
fn run_persistent_chees_hmc_soa_inner<T, F>(
    target: &T,
    q: &mut SoaParticleBuffer,
    momentum: &mut SoaParticleBuffer,
    config: &CheesHmcSoaConfig,
    compute_final_stats: bool,
    mut on_step: Option<F>,
) -> Result<CheesHmcSoaResult, GpuError>
where
    T: SoaTarget,
    F: FnMut(usize, &SoaParticleBuffer, usize),
{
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

    let inv_mass: Vec<f64> = if config.inv_mass_diag.is_empty() {
        vec![1.0; d]
    } else {
        if config.inv_mass_diag.len() != d {
            return Err(GpuError::ShapeMismatch {
                expected: d,
                actual: config.inv_mass_diag.len(),
            });
        }
        config.inv_mass_diag.clone()
    };
    let sqrt_mass: Vec<f64> = inv_mass.iter().map(|&im| (1.0 / im).sqrt()).collect();

    let align = q.warp_align();
    let mut lp_cur = vec![0.0; n];
    let mut lp_prop = vec![0.0; n];
    let mut grad_cur = SoaParticleBuffer::new(d, n, align)?;
    let mut grad_prop = SoaParticleBuffer::new(d, n, align)?;
    let mut q_prop = SoaParticleBuffer::new(d, n, align)?;
    let mut p_prop = SoaParticleBuffer::new(d, n, align)?;

    target.eval_soa(q, &mut lp_cur, &mut grad_cur);

    // Measure initial RMS gradient for §4 zero-magic-number roundoff gate.
    let grad_sq_sum: f64 = (0..d)
        .map(|c| grad_cur.coord_slice(c).iter().map(|&g| g * g).sum::<f64>())
        .sum();
    let grad_rms = (grad_sq_sum / ((d * n) as f64)).sqrt().max(1e-12);
    let pred_roundoff_err =
        estimate_f32_roundoff_energy_err(d, config.n_leapfrog, config.step_size, grad_rms);

    let gpu_spec = target.gpu_target_spec();
    let quant_safe = gpu_spec
        .as_ref()
        .is_none_or(|s| f32_device_quantization_safe(s, q, &inv_mass, config));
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
    let use_f32_forces = match config.force_precision {
        ForcePrecisionMode::Fp64 => false,
        ForcePrecisionMode::MixedFp32ForcesDoubleFloatMh => true,
        ForcePrecisionMode::Auto {
            integrator_err_budget,
        } => {
            quant_safe
                && forces_fit_f32
                && allow_f32_forces(pred_roundoff_err, integrator_err_budget)
        }
    };

    #[cfg(feature = "vulkan")]
    if on_step.is_none()
        && use_f32_forces
        && quant_safe
        && let Some(spec) = gpu_spec
        && let Some(device_res) = try_run_persistent_chees_hmc_wgpu(
            &spec,
            q,
            momentum,
            &inv_mass,
            config,
            pred_roundoff_err,
        )
    {
        return device_res;
    }

    let mut grad_f32_buf = if use_f32_forces {
        vec![0.0_f32; q.backing_len()]
    } else {
        Vec::new()
    };

    let phase_key = Philox4x32::derive_phase_key(config.seed, PhaseDomain::Production);
    let rho = config.momentum_persistence;
    let noise_scale = (1.0 - rho * rho).sqrt();
    let eps = config.step_size;
    let half_eps = 0.5 * eps;

    let mut accept_counts = vec![0_usize; n];
    let mut total_grad_evals = 0_usize;
    let mut kin_cur = vec![0.0; n];
    let mut kin_prop = vec![0.0; n];
    let mut accepted_mask = vec![false; n];

    let parallel_rng = n.saturating_mul(d) >= CHEES_RNG_PAR_THRESHOLD;
    let mut noise_buf = if parallel_rng && config.n_steps > 0 {
        vec![0.0_f64; n * d]
    } else {
        Vec::new()
    };
    let parallel_mh = n >= CHEES_RNG_PAR_THRESHOLD;
    let mut mh_uniforms = if parallel_mh && config.n_steps > 0 {
        vec![0.0_f64; n]
    } else {
        Vec::new()
    };

    let mom_stride = momentum.stride();

    for step in 0..config.n_steps {
        let step_id = config.step_offset + (step as u64);
        let l_steps = if config.halton_jitter && config.n_leapfrog > 1 {
            let h = halton_base2(step_id + 1);
            ((h * (config.n_leapfrog as f64)).ceil() as usize).clamp(1, config.n_leapfrog)
        } else {
            config.n_leapfrog
        };

        // 1. Partial momentum refreshment (deterministic per-particle counter-based Philox).
        // Serial in-place below `CHEES_RNG_PAR_THRESHOLD` to avoid Rayon sync overhead and
        // eliminate per-step heap allocations; flat reusable buffer above threshold.
        if parallel_rng {
            noise_buf
                .par_chunks_exact_mut(d)
                .enumerate()
                .for_each(|(p, z)| {
                    let mut rng = Substream::from_phase_key(phase_key, p as u32, step_id);
                    let mut j = 0;
                    while j < d {
                        let (z0, z1) = next_normal_pair(&mut rng);
                        z[j] = z0;
                        if j + 1 < d {
                            z[j + 1] = z1;
                        }
                        j += 2;
                    }
                });
            for coord in 0..d {
                let sm = sqrt_mass[coord];
                let ps = momentum.coord_slice_mut(coord);
                for p in 0..n {
                    ps[p] = rho * ps[p] + noise_scale * sm * noise_buf[p * d + coord];
                }
            }
        } else {
            let mom_raw = momentum.raw_slice_mut();
            for p in 0..n {
                let mut rng = Substream::from_phase_key(phase_key, p as u32, step_id);
                let mut j = 0;
                while j < d {
                    let (z0, z1) = next_normal_pair(&mut rng);
                    let idx0 = j * mom_stride + p;
                    mom_raw[idx0] = rho * mom_raw[idx0] + noise_scale * sqrt_mass[j] * z0;
                    if j + 1 < d {
                        let idx1 = (j + 1) * mom_stride + p;
                        mom_raw[idx1] = rho * mom_raw[idx1] + noise_scale * sqrt_mass[j + 1] * z1;
                    }
                    j += 2;
                }
            }
        }

        // Compute initial kinetic energy K(p_0).
        kin_cur.fill(0.0);
        for (coord, &im) in inv_mass.iter().enumerate() {
            let ps = momentum.coord_slice(coord);
            let half_im = 0.5 * im;
            for p in 0..n {
                kin_cur[p] += half_im * ps[p] * ps[p];
            }
        }

        // Copy current state into proposal SoA buffers.
        q_prop.raw_slice_mut().copy_from_slice(q.raw_slice());
        p_prop.raw_slice_mut().copy_from_slice(momentum.raw_slice());

        // 2. Branchless symplectic leapfrog rollout (`l_steps` substeps).
        if use_f32_forces {
            // Pure position-only force rule (`S32`): evaluate f32 force at `q_prop`; if any
            // entry overflows f32, substitute the exact f64 force at that position only.
            // Because the force depends solely on `q_prop` (never on trajectory history or
            // direction), the velocity-Verlet rollout is strictly time-reversible.
            let stride = q_prop.stride();
            let kick_symmetric_f32 = |step_mult: f64,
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
                    numenomics_core::simd::axpy(qs, eps * im, ps);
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
            // Exact endpoint potential evaluation for Metropolis–Hastings verification.
            target.eval_soa(&q_prop, &mut lp_prop, &mut grad_prop);
            total_grad_evals += n;
        } else {
            // Pure f64 leapfrog with SIMD coordinate-slice AXPY.
            for coord in 0..d {
                let gs = grad_cur.coord_slice(coord);
                let ps = p_prop.coord_slice_mut(coord);
                numenomics_core::simd::axpy(ps, half_eps, gs);
            }
            for lf in 0..l_steps {
                for (coord, &im) in inv_mass.iter().enumerate() {
                    let qs = q_prop.coord_slice_mut(coord);
                    let ps = p_prop.coord_slice(coord);
                    numenomics_core::simd::axpy(qs, eps * im, ps);
                }
                target.eval_soa(&q_prop, &mut lp_prop, &mut grad_prop);
                let step_mult = if lf + 1 == l_steps { half_eps } else { eps };
                for coord in 0..d {
                    let gs = grad_prop.coord_slice(coord);
                    let ps = p_prop.coord_slice_mut(coord);
                    numenomics_core::simd::axpy(ps, step_mult, gs);
                }
            }
            total_grad_evals += n * l_steps;
        }

        // Compute proposed kinetic energy K(p_1).
        kin_prop.fill(0.0);
        for (coord, &im) in inv_mass.iter().enumerate() {
            let ps = p_prop.coord_slice(coord);
            let half_im = 0.5 * im;
            for p in 0..n {
                kin_prop[p] += half_im * ps[p] * ps[p];
            }
        }

        // 3. Exact Metropolis–Hastings accept/reject in native `f64` (avoids 48-bit
        // `DoubleFloat::from_f64` truncation of 53-bit `f64` energies).
        let mh_step_id = step_id.wrapping_add(0x1000_0000_u64);
        let mut step_accepts = 0_usize;
        if parallel_mh {
            mh_uniforms
                .par_iter_mut()
                .enumerate()
                .for_each(|(p, slot)| {
                    let mut rng = Substream::from_phase_key(phase_key, p as u32, mh_step_id);
                    *slot = rng.uniform_f64();
                });
            for p in 0..n {
                let log_alpha = (-lp_cur[p] + kin_cur[p]) - (-lp_prop[p] + kin_prop[p]);
                let accept = log_alpha.is_finite() && mh_uniforms[p].ln() < log_alpha;
                accepted_mask[p] = accept;
                if accept {
                    step_accepts += 1;
                    accept_counts[p] += 1;
                    lp_cur[p] = lp_prop[p];
                }
            }
        } else {
            for p in 0..n {
                let mut rng = Substream::from_phase_key(phase_key, p as u32, mh_step_id);
                let u = rng.uniform_f64();
                let log_alpha = (-lp_cur[p] + kin_cur[p]) - (-lp_prop[p] + kin_prop[p]);
                let accept = log_alpha.is_finite() && u.ln() < log_alpha;
                accepted_mask[p] = accept;
                if accept {
                    step_accepts += 1;
                    accept_counts[p] += 1;
                    lp_cur[p] = lp_prop[p];
                }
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
                    // Negate momentum on rejection for exact detailed balance with partial refreshment.
                    ps[p] = -ps[p];
                }
            }
        }

        if let Some(ref mut recorder) = on_step {
            recorder(step, q, step_accepts);
        }
    }

    let total_accepts: usize = accept_counts.iter().sum();
    let denom = (n * config.n_steps).max(1) as f64;
    let (final_means, final_vars) = if compute_final_stats {
        (q.coord_means(), q.coord_vars())
    } else {
        (Vec::new(), Vec::new())
    };
    Ok(CheesHmcSoaResult {
        accept_rate: (total_accepts as f64) / denom,
        accept_counts,
        used_f32_forces: use_f32_forces,
        executed_on_device: false,
        predicted_f32_roundoff_err: pred_roundoff_err,
        final_means,
        final_vars,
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
struct TemperedTarget<'a, T: SoaTarget> {
    target: &'a T,
    prior: &'a AnisotropicGaussianTarget,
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
        let mut lp_prior = vec![0.0; n];
        let mut grad_prior = SoaParticleBuffer::new(d, n, q.warp_align()).expect("valid SoA shape");
        self.prior.eval_soa(q, &mut lp_prior, &mut grad_prior);
        self.target.eval_soa(q, logp_out, grad_out);

        let b = self.beta;
        let one_minus_b = 1.0 - b;
        for p in 0..n {
            logp_out[p] = one_minus_b * lp_prior[p] + b * logp_out[p];
        }
        for coord in 0..d {
            let gt = grad_out.coord_slice_mut(coord);
            let gp = grad_prior.coord_slice(coord);
            for p in 0..n {
                gt[p] = one_minus_b * gp[p] + b * gt[p];
            }
        }
    }
}

/// Numerically stable log-sum-exp over a non-empty slice.
#[inline]
#[must_use]
pub fn log_sum_exp(vals: &[f64]) -> f64 {
    let max_v = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !max_v.is_finite() {
        return max_v;
    }
    let sum: f64 = vals.iter().map(|&v| (v - max_v).exp()).sum();
    max_v + sum.ln()
}

/// Compute relative Conditional ESS `CESS(delta_beta) / N` for uniform-weight particles.
#[allow(clippy::cast_precision_loss)]
fn relative_cess(log_potential: &[f64], delta_beta: f64) -> f64 {
    let n = log_potential.len();
    let n_f = n as f64;
    let mut lw = vec![0.0; n];
    let mut lw2 = vec![0.0; n];
    for i in 0..n {
        let v = delta_beta * log_potential[i];
        lw[i] = v;
        lw2[i] = 2.0 * v;
    }
    let lse1 = log_sum_exp(&lw);
    let lse2 = log_sum_exp(&lw2);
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

/// Execute GPU-style Waste-Free Tempered SMC in coalesced SoA layout.
///
/// # Errors
/// Returns [`GpuError`] if configuration shapes or parameters are invalid.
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

    // 1. Initialize N particles from reference prior pi_0 in SoA layout.
    let mut particles = SoaParticleBuffer::with_default_align(d, n)?;
    let init_key = Philox4x32::derive_phase_key(config.seed, PhaseDomain::Pilot);
    let draws: Vec<Vec<f64>> = (0..n)
        .into_par_iter()
        .map(|p| {
            let mut rng = Substream::from_phase_key(init_key, p as u32, 0);
            let mut x = vec![0.0; d];
            let mut j = 0;
            while j < d {
                let (z0, z1) = next_normal_pair(&mut rng);
                x[j] = config.prior_mean[j] + config.prior_std[j] * z0;
                if j + 1 < d {
                    x[j + 1] = config.prior_mean[j + 1] + config.prior_std[j + 1] * z1;
                }
                j += 2;
            }
            x
        })
        .collect();
    for coord in 0..d {
        let qs = particles.coord_slice_mut(coord);
        for (dst, draw) in qs.iter_mut().zip(&draws) {
            *dst = draw[coord];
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
    let mut grad_scratch = SoaParticleBuffer::with_default_align(d, n)?;

    let resamp_key = Philox4x32::derive_phase_key(config.seed, PhaseDomain::Resampling);
    let mut accept_sum = 0.0_f64;
    let mut accept_stages = 0_usize;

    for stage in 0..config.max_stages {
        if beta >= 1.0 - 1e-12 {
            break;
        }
        target.eval_soa(&particles, &mut lp_target, &mut grad_scratch);
        prior.eval_soa(&particles, &mut lp_prior, &mut grad_scratch);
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
        log_z_hat += lse - (n as f64).ln();

        // Normalized CDF for systematic resampling of M ancestors.
        let mut cdf = vec![0.0; n];
        let mut acc = 0.0;
        for p in 0..n {
            acc += (log_w[p] - lse).exp();
            cdf[p] = acc;
        }
        cdf[n - 1] = 1.0;

        let mut rng = Substream::from_phase_key(resamp_key, 0, stage as u64);
        let u0 = rng.uniform_f64_half_open();
        let mut ancestors = SoaParticleBuffer::with_default_align(d, m)?;
        let mut cursor = 0_usize;
        for a in 0..m {
            let u = (u0 + (a as f64)) / (m as f64);
            while cursor + 1 < n && cdf[cursor] < u {
                cursor += 1;
            }
            for coord in 0..d {
                ancestors.set(coord, a, particles.get(coord, cursor));
            }
        }

        // Waste-Free Mutation: retain ancestors (slot 0) + (chain_len - 1) HMC steps,
        // or when chain_len == 1 run 1 HMC step on all M = N particles.
        let tempered = TemperedTarget {
            target,
            prior: &prior,
            beta: next_beta,
        };
        let mut mom = SoaParticleBuffer::with_default_align(d, m)?;
        let mut next_particles = SoaParticleBuffer::with_default_align(d, n)?;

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
            next_particles = ancestors;
        } else {
            // Slot 0 = resampled ancestors themselves.
            for coord in 0..d {
                let dst = next_particles.coord_slice_mut(coord);
                let src = ancestors.coord_slice(coord);
                dst[0..m].copy_from_slice(src);
            }
            // Slots 1..chain_len = sequential HMC transitions of the M ancestors.
            for k in 1..chain_len {
                let hmc_cfg = CheesHmcSoaConfig {
                    n_steps: 1,
                    n_leapfrog: config.n_leapfrog,
                    step_size: config.step_size,
                    momentum_persistence: 0.0,
                    halton_jitter: true,
                    inv_mass_diag: Vec::new(),
                    force_precision: ForcePrecisionMode::Fp64,
                    seed: config.seed.wrapping_add(10_000 + stage as u64),
                    step_offset: k as u64,
                };
                let res =
                    run_persistent_chees_hmc_soa(&tempered, &mut ancestors, &mut mom, &hmc_cfg)?;
                accept_sum += res.accept_rate;
                accept_stages += 1;
                let offset = k * m;
                for coord in 0..d {
                    let dst = next_particles.coord_slice_mut(coord);
                    let src = ancestors.coord_slice(coord);
                    dst[offset..offset + m].copy_from_slice(src);
                }
            }
        }

        particles = next_particles;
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
/// Returns [`GpuError`] on invalid shapes or parameters.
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
    let block_summaries: Vec<BlockSummary> = (0..n)
        .into_par_iter()
        .map(|block_i| {
            let base = block_i * k;
            let lw = &log_weights[base..base + k];
            let lse = log_sum_exp(lw);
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

            // Categorical resampling draw.
            let mut rng = Substream::from_phase_key(resamp_key, block_i as u32, config.step_idx);
            let u = rng.uniform_f64_half_open();
            let mut cdf = 0.0;
            let mut chosen = k - 1;
            for (j, &w) in norm_w.iter().enumerate() {
                cdf += w;
                if u <= cdf {
                    chosen = j;
                    break;
                }
            }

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
            BlockSummary {
                log_z,
                chosen,
                ess,
                rb_mu,
                rb_var,
            }
        })
        .collect();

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
/// Selection matches the scalar `ROW-MHMC` in `numenomics-vnext`: Boltzmann weights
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

    let mut window_q: Vec<SoaParticleBuffer> = (0..l)
        .map(|_| SoaParticleBuffer::new(d, c_count, align))
        .collect::<Result<_, _>>()?;
    let mut window_p: Vec<SoaParticleBuffer> = (0..l)
        .map(|_| SoaParticleBuffer::new(d, c_count, align))
        .collect::<Result<_, _>>()?;
    let mut window_grad: Vec<SoaParticleBuffer> = (0..l)
        .map(|_| SoaParticleBuffer::new(d, c_count, align))
        .collect::<Result<_, _>>()?;
    let mut cur_q = SoaParticleBuffer::new(d, c_count, align)?;
    let mut cur_p = SoaParticleBuffer::new(d, c_count, align)?;
    let mut cur_grad = SoaParticleBuffer::new(d, c_count, align)?;
    let mut grad_tmp = SoaParticleBuffer::new(d, c_count, align)?;
    let mut q0_buf = SoaParticleBuffer::new(d, c_count, align)?;
    let mut p0_buf = SoaParticleBuffer::new(d, c_count, align)?;
    let mut grad0_buf = SoaParticleBuffer::new(d, c_count, align)?;

    let kinetic = |buf: &SoaParticleBuffer, c: usize| -> f64 {
        (0..d)
            .map(|coord| 0.5 * inv_mass[coord] * buf.get(coord, c).powi(2))
            .sum()
    };

    let phase_key = Philox4x32::derive_phase_key(cfg.seed, PhaseDomain::Production);
    let mut chains: Vec<Vec<Vec<f64>>> = (0..c_count)
        .map(|_| Vec::with_capacity(cfg.n_steps))
        .collect();
    let mut total_moves: u64 = 0;

    for step in 0..cfg.n_steps {
        let step_id = cfg.step_offset.wrapping_add(step as u64);

        // Chain-indexed momenta, window origins, and selection uniforms.
        let mut origins = vec![0_usize; c_count];
        let mut sel_uniforms = vec![0.0; c_count];
        p0_buf.raw_slice_mut().fill(0.0);
        for c in 0..c_count {
            let mut rng = Substream::from_phase_key(phase_key, c as u32, step_id);
            for coord in 0..d {
                let z = rng.normal_f64();
                p0_buf.set(coord, c, z * sqrt_mass[coord]);
            }
            origins[c] = ((rng.uniform_f64() * l as f64) as usize).min(l - 1);
            sel_uniforms[c] = rng.uniform_f64();
        }

        // Snapshot the origin state; window slot `origins[c]` holds it per chain.
        q0_buf.raw_slice_mut().copy_from_slice(q.raw_slice());
        grad0_buf
            .raw_slice_mut()
            .copy_from_slice(grad_cur.raw_slice());
        let mut energies = vec![f64::INFINITY; l * c_count];
        let mut lp_win = vec![f64::NEG_INFINITY; l * c_count];
        for c in 0..c_count {
            let j = origins[c];
            for coord in 0..d {
                window_q[j].set(coord, c, q0_buf.get(coord, c));
                window_p[j].set(coord, c, p0_buf.get(coord, c));
                window_grad[j].set(coord, c, grad0_buf.get(coord, c));
            }
            lp_win[j * c_count + c] = lp_cur[c];
            if lp_cur[c].is_finite() {
                energies[j * c_count + c] = -lp_cur[c] + kinetic(&p0_buf, c);
            }
        }

        // Lockstep cursor, seeded at the origin state.
        cur_q.raw_slice_mut().copy_from_slice(q0_buf.raw_slice());
        cur_p.raw_slice_mut().copy_from_slice(p0_buf.raw_slice());
        cur_grad
            .raw_slice_mut()
            .copy_from_slice(grad0_buf.raw_slice());
        let mut fwd_alive = vec![true; c_count];
        let mut bwd_alive = vec![true; c_count];
        let mut lp_tmp = vec![0.0; c_count];

        for s in 1..l {
            // At the switch substep `s = L - i0(c)` re-seed the backward ray from
            // `(q0, p0)`; it then advances with signed step `-h`.
            for c in 0..c_count {
                if s == (l - 1 - origins[c]) + 1 {
                    for coord in 0..d {
                        cur_q.set(coord, c, q0_buf.get(coord, c));
                        cur_p.set(coord, c, p0_buf.get(coord, c));
                        cur_grad.set(coord, c, grad0_buf.get(coord, c));
                    }
                    bwd_alive[c] = true;
                }
            }
            // Signed half-kick + drift interleaved per chain (one batched oracle call).
            for c in 0..c_count {
                let hh = if s <= l - 1 - origins[c] { h } else { -h };
                for coord in 0..d {
                    let pc = cur_p.get(coord, c) + 0.5 * hh * cur_grad.get(coord, c);
                    cur_p.set(coord, c, pc);
                    cur_q.set(coord, c, cur_q.get(coord, c) + hh * inv_mass[coord] * pc);
                }
            }
            target.eval_grad_batch_soa(&cur_q, c_count, &mut lp_tmp, &mut grad_tmp);
            batch_eval_calls += 1;
            for c in 0..c_count {
                let forward = s <= l - 1 - origins[c];
                let hh = if forward { h } else { -h };
                let valid = lp_tmp[c].is_finite()
                    && (0..d).all(|coord| {
                        cur_q.get(coord, c).is_finite() && grad_tmp.get(coord, c).is_finite()
                    });
                for coord in 0..d {
                    let pc = cur_p.get(coord, c) + 0.5 * hh * grad_tmp.get(coord, c);
                    cur_p.set(coord, c, pc);
                }
                if !valid {
                    if forward {
                        fwd_alive[c] = false;
                    } else {
                        bwd_alive[c] = false;
                    }
                    continue;
                }
                if forward && !fwd_alive[c] {
                    continue;
                }
                if !forward && !bwd_alive[c] {
                    continue;
                }
                let target_idx = if forward {
                    origins[c] + s
                } else {
                    origins[c] - (s - (l - 1 - origins[c]))
                };
                for coord in 0..d {
                    window_q[target_idx].set(coord, c, cur_q.get(coord, c));
                    window_p[target_idx].set(coord, c, cur_p.get(coord, c));
                    window_grad[target_idx].set(coord, c, grad_tmp.get(coord, c));
                }
                lp_win[target_idx * c_count + c] = lp_tmp[c];
                energies[target_idx * c_count + c] = -lp_tmp[c] + kinetic(&cur_p, c);
            }
            core::mem::swap(&mut cur_grad, &mut grad_tmp);
        }

        // Antithetic Boltzmann selection per chain, from its own origin row.
        for c in 0..c_count {
            let i0 = origins[c];
            let chain_energies: Vec<f64> = (0..l).map(|j| energies[j * c_count + c]).collect();
            let lw: Vec<f64> = chain_energies.iter().map(|e| -e).collect();
            let m = lw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = if m.is_finite() {
                let mut w: Vec<f64> = lw
                    .iter()
                    .map(|&x| if x.is_finite() { (x - m).exp() } else { 0.0 })
                    .collect();
                let total: f64 = w.iter().sum();
                if total > 0.0 && total.is_finite() {
                    for wi in &mut w {
                        *wi /= total;
                    }
                } else {
                    w.fill(0.0);
                }
                w
            } else {
                vec![0.0; l]
            };
            let positions: Vec<Vec<f64>> = (0..l)
                .map(|j| (0..d).map(|coord| window_q[j].get(coord, c)).collect())
                .collect();
            // Boltzmann-centered features (zero for zero-weight states).
            let mut bar = vec![0.0; d];
            for (pos, &w) in positions.iter().zip(&weights) {
                if w > 0.0 {
                    for (b, x) in bar.iter_mut().zip(pos) {
                        *b += w * x;
                    }
                }
            }
            let mut features: Vec<Vec<f64>> = positions
                .iter()
                .zip(&weights)
                .map(|(pos, &w)| {
                    if w > 0.0 {
                        pos.iter().zip(&bar).map(|(a, b)| a - b).collect()
                    } else {
                        vec![0.0; d]
                    }
                })
                .collect();
            let max_norm = features
                .iter()
                .map(|v| v.iter().map(|x| x * x).sum::<f64>().sqrt())
                .fold(0.0_f64, f64::max);
            if max_norm <= 1e-15 {
                for v in &mut features {
                    v.fill(0.0);
                }
            } else {
                for v in &mut features {
                    for x in v.iter_mut() {
                        *x /= max_norm;
                    }
                }
            }
            let row: Vec<f64> = weights
                .iter()
                .zip(&features)
                .map(|(&w, uj)| {
                    let dot: f64 = features[i0].iter().zip(uj).map(|(a, b)| a * b).sum();
                    (w * (1.0 - cfg.eta * dot)).max(0.0)
                })
                .collect();
            let total: f64 = row.iter().sum();
            let mut selected = i0;
            if total > 0.0 && total.is_finite() {
                let threshold = sel_uniforms[c] * total;
                let mut acc = 0.0;
                for (j, &pj) in row.iter().enumerate() {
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
                for coord in 0..d {
                    p.set(coord, c, p0_buf.get(coord, c));
                }
            } else {
                total_moves += 1;
                for coord in 0..d {
                    q.set(coord, c, window_q[selected].get(coord, c));
                    grad_cur.set(coord, c, window_grad[selected].get(coord, c));
                    p.set(coord, c, window_p[selected].get(coord, c));
                }
                lp_cur[c] = lp_win[selected * c_count + c];
            }
        }

        for c in 0..c_count {
            chains[c].push((0..d).map(|coord| q.get(coord, c)).collect());
        }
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
