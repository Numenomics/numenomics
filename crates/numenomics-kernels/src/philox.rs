// Verbatim from crates/numenomics-core/src/rng.rs at numenomics@d493d01 (free function
// instead of an associated fn on the unit struct `Philox4x32`; body unchanged).
pub const PHILOX_M4X32_0: u32 = 0xD251_1F53;
pub const PHILOX_M4X32_1: u32 = 0xCD9E_8D57;

pub const fn round(ctr: [u32; 4], key: [u32; 2]) -> [u32; 4] {
    let prod0 = (PHILOX_M4X32_0 as u64).wrapping_mul(ctr[0] as u64);
    let lo0 = prod0 as u32;
    let hi0 = (prod0 >> 32) as u32;

    let prod1 = (PHILOX_M4X32_1 as u64).wrapping_mul(ctr[2] as u64);
    let lo1 = prod1 as u32;
    let hi1 = (prod1 >> 32) as u32;

    [hi1 ^ ctr[1] ^ key[0], lo1, hi0 ^ ctr[3] ^ key[1], lo0]
}
