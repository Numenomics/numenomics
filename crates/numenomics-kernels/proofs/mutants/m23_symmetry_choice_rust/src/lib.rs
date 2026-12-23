/// MUTANT m23: shifts by one bit too few, so that the choice can reach `2 * n - 1`.
pub const fn symmetry_choice(word: u32, n: u32) -> u32 {
    (((word as u64) * (n as u64)) >> 31) as u32
}
