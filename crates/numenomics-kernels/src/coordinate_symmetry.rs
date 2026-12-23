/// Choice of one of `n` symmetries from a uniform 32-bit word, for the draws that Cascade moves
/// to a random copy of the basin its chains warmed up in.
///
/// Returns `floor(word * n / 2^32)`. For `n > 0` this is an index below `n`, and over all `2^32`
/// words every index occurs `floor(2^32 / n)` or `ceil(2^32 / n)` times, so its probability is
/// within `2^-32` of `1 / n`. `n = 0` gives `0`.
///
/// The product of two 32-bit words fits in 64 bits, so nothing can wrap.
pub const fn symmetry_choice(word: u32, n: u32) -> u32 {
    (((word as u64) * (n as u64)) >> 32) as u32
}
