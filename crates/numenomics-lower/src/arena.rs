//! Pre-allocated, zero-heap-allocation bump scratch arena for Tier 2 fused megakernels.
//!
//! Inspired by Goose's reset-on-eval arena discipline: callers allocate once during
//! evaluator initialization, call [`BumpArena::reset`] at the top of each evaluation,
//! and slice scratch memory in `O(1)` without touching the global allocator.

/// Fixed-capacity `f64` bump arena with high-water-mark tracking.
#[derive(Debug, Clone)]
pub struct BumpArena {
    buf: Vec<f64>,
    cursor: usize,
    high_water: usize,
}

impl BumpArena {
    /// Pre-allocates a bump arena holding `n_f64` contiguous `f64` elements.
    #[must_use]
    pub fn with_capacity(n_f64: usize) -> Self {
        Self {
            buf: vec![0.0_f64; n_f64],
            cursor: 0,
            high_water: 0,
        }
    }

    /// Resets the bump cursor to zero in `O(1)` without releasing memory or zeroing storage.
    #[inline]
    pub const fn reset(&mut self) {
        self.cursor = 0;
    }

    /// Allocates a mutable slice of `len` `f64` elements from the arena.
    ///
    /// # Panics
    /// Panics if the arena does not have at least `len` elements remaining.
    #[inline]
    pub fn alloc_slice(&mut self, len: usize) -> &mut [f64] {
        let start = self.cursor;
        let end = start
            .checked_add(len)
            .expect("BumpArena cursor overflow during alloc_slice");
        assert!(
            end <= self.buf.len(),
            "BumpArena exhausted: requested {len} at cursor {start}, capacity is {}",
            self.buf.len()
        );
        self.cursor = end;
        if end > self.high_water {
            self.high_water = end;
        }
        &mut self.buf[start..end]
    }

    /// Fallible variant of [`Self::alloc_slice`], returning `None` if capacity is insufficient.
    #[inline]
    pub fn try_alloc_slice(&mut self, len: usize) -> Option<&mut [f64]> {
        let start = self.cursor;
        let end = start.checked_add(len)?;
        if end > self.buf.len() {
            return None;
        }
        self.cursor = end;
        if end > self.high_water {
            self.high_water = end;
        }
        Some(&mut self.buf[start..end])
    }

    /// Maximum number of `f64` elements this arena can hold.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.buf.len()
    }

    /// Number of `f64` elements currently allocated since the last [`Self::reset`].
    #[must_use]
    pub const fn used(&self) -> usize {
        self.cursor
    }

    /// Peak number of `f64` elements allocated across the lifetime of this arena.
    #[must_use]
    pub const fn high_water(&self) -> usize {
        self.high_water
    }

    /// Resets the recorded high-water mark to the current cursor position.
    pub const fn reset_high_water(&mut self) {
        self.high_water = self.cursor;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bump_arena_tracks_high_water_across_resets() {
        let mut arena = BumpArena::with_capacity(64);
        assert_eq!(arena.capacity(), 64);
        assert_eq!(arena.used(), 0);
        assert_eq!(arena.high_water(), 0);

        let s1 = arena.alloc_slice(12);
        s1.fill(1.5);
        let s2 = arena.alloc_slice(20);
        s2.fill(2.5);
        assert_eq!(arena.used(), 32);
        assert_eq!(arena.high_water(), 32);

        arena.reset();
        assert_eq!(arena.used(), 0);
        assert_eq!(arena.high_water(), 32);

        let s3 = arena.alloc_slice(40);
        assert_eq!(s3.len(), 40);
        assert_eq!(arena.high_water(), 40);
        assert!(arena.try_alloc_slice(30).is_none());
    }
}
