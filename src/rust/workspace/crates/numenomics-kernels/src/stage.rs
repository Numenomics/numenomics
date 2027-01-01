// Verbatim from crates/numenomics-algo/src/transform.rs at numenomics@d493d01.
pub const fn stage_chain_id(stage_tag: u32, local_id: u32) -> u32 {
    (stage_tag << 20) | (local_id & 0x000F_FFFF)
}
