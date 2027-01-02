//! Lock-free atomic-bitmap per-slot scratch pool.

use core::cell::UnsafeCell;
use core::fmt;
use core::ops::{Deref, DerefMut};
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use serde::{Deserialize, Serialize};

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
