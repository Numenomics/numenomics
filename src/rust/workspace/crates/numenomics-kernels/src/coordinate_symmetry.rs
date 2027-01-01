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

/// Gate for trying `FrozenStudentImh` before `CoordinateSymmetry::find`.
///
/// Returns `1` iff the scout did not exhaust its budget (`scout_exhausted == 0`), did not detect
/// multimodality (`multimodal == 0`), found exactly one surviving basin (`n_basins == 1`), pruned
/// no dead traps (`has_pruned_traps == 0`), confirmed the single mode is fixed at the origin under
/// all signed permutations (`origin_fixed == 1`), and IMH admission is eligible
/// (`imh_eligible == 1`), else `0`.
///
/// Any off-origin mode (`origin_fixed == 0`) or multi-basin scout returns `0` so symmetry
/// discovery still runs before IMH admission.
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

/// Gate for dense Reynolds projection in `symmetrize_metric`.
///
/// Returns `1` iff dense metrics are permitted (`allow_dense == 1`), the fitted metric is already
/// dense (`metric_has_dense == 1`), and `2 <= dim <= max_dense_dim`, else `0` (diagonal Reynolds
/// projection). Prevents `symmetrize_metric` from silently materializing a dense `d × d` matrix
/// when `allow_dense_metric = false` or when the input metric is diagonal, low-rank, or
/// plate-shared.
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
