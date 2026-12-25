/// MUTANT m23: shifts by one bit too few, so that the choice can reach `2 * n - 1`.
pub const fn symmetry_choice(word: u32, n: u32) -> u32 {
    (((word as u64) * (n as u64)) >> 31) as u32
}

pub const fn imh_before_symmetry_gate(
    scout_exhausted: u32,
    multimodal: u32,
    n_basins: u32,
    has_pruned_traps: u32,
    origin_fixed: u32,
    imh_eligible: u32,
) -> u32 {
    (scout_exhausted == 0) as u32
        & (multimodal == 0) as u32
        & (n_basins == 1) as u32
        & (has_pruned_traps == 0) as u32
        & (origin_fixed == 1) as u32
        & (imh_eligible == 1) as u32
}

pub const fn symmetrize_metric_use_dense(
    allow_dense: u32,
    metric_has_dense: u32,
    dim: u32,
    max_dense_dim: u32,
) -> u32 {
    (allow_dense == 1) as u32
        & (metric_has_dense == 1) as u32
        & (dim >= 2) as u32
        & (dim <= max_dense_dim) as u32
}
