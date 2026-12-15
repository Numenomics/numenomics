//! `ScratchSlotPool` bitmap index arithmetic, extracted from
//! `numenomics/crates/numenomics-gpu/src/vnext_soa.rs` (lines 460-559, fec635d + working tree).
//!
//! Every expression below is copied verbatim from `ScratchSlotPool::new`,
//! `ScratchSlotPool::try_acquire` and `ScratchSlotPool::release_slot`. The originals are
//! methods on a struct holding `Box<[UnsafeCell<T>]>`, `Box<[AtomicU64]>` and atomics, which
//! anneal cannot model; the free functions take the struct fields / loaded atomic values
//! (`self.capacity`, `self.bitmap.len()`, `word.load(..)`) as plain scalar arguments.

/// `ScratchSlotPool::new`: `let n_words = capacity.div_ceil(64);`
pub fn n_words(capacity: usize) -> usize {
    capacity.div_ceil(64)
}

/// `try_acquire` loop body for one bitmap word, up to the `fetch_or` claim.
///
/// `current` is the value of `word.load(Ordering::Relaxed)`. The original `if free == 0 { break; }`
/// is the caller-side precondition `free != 0` (stated in the spec); the CAS retry loop and the
/// atomics are out of scope, and `let mask = 1_u64 << bit;` is the separate `claim_mask`. Returns `slot_idx`.
pub fn acquire_slot_index(capacity: usize, word_idx: usize, current: u64) -> usize {
    let valid_bits = (capacity - word_idx * 64).min(64);
    let valid_mask = if valid_bits == 64 {
        u64::MAX
    } else {
        (1_u64 << valid_bits) - 1
    };
    let free = (!current) & valid_mask;
    let bit = free.trailing_zeros() as usize;
    let slot_idx = word_idx * 64 + bit;
    slot_idx
}

/// `try_acquire`: `let mask = 1_u64 << bit;` (the bit set by `fetch_or`).
pub fn claim_mask(bit: usize) -> u64 {
    2_u64 << bit // MUTANT
}

/// `release_slot`: `let word_idx = slot_idx / 64;`
pub fn release_word(slot_idx: usize) -> usize {
    slot_idx / 64
}

/// `release_slot`: `let bit = slot_idx % 64;`
pub fn release_bit(slot_idx: usize) -> usize {
    slot_idx % 64
}

/// `release_slot`: `let mask = !(1_u64 << bit);` (the mask passed to `fetch_and`).
pub fn release_mask(bit: usize) -> u64 {
    !(1_u64 << bit)
}
