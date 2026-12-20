//! Mutant m9: `n_words` uses truncating division instead of `div_ceil`.

pub fn n_words(capacity: usize) -> usize {
    capacity.div_ceil(32) // MUTANT
}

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

pub fn claim_mask(bit: usize) -> u64 {
    1_u64 << bit
}

pub fn release_word(slot_idx: usize) -> usize {
    slot_idx / 64
}

pub fn release_bit(slot_idx: usize) -> usize {
    slot_idx % 64
}

pub fn release_mask(bit: usize) -> u64 {
    !(1_u64 << bit)
}
