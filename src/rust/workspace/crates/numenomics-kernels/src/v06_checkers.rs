/// Strict structural IR pass admission gate (Astra §2.1).
///
/// Returns `1` iff
/// `has_structural_cert != 0 && has_opaque_touching == 0 && precision_spd_ok != 0`,
/// else `0`.
pub const fn v06_ir_pass_admit_structural(
    has_structural_cert: u32,
    has_opaque_touching: u32,
    precision_spd_ok: u32,
) -> u32 {
    if has_structural_cert != 0 && has_opaque_touching == 0 && precision_spd_ok != 0 {
        1
    } else {
        0
    }
}

/// CPR distance-2 coloring conflict checker primitive.
///
/// Returns `1` iff `same_row_nonzero != 0 && col_a != col_b && color_a == color_b`,
/// else `0`.
pub const fn v06_cpr_color_conflict(
    same_row_nonzero: u32,
    col_a: u32,
    col_b: u32,
    color_a: u32,
    color_b: u32,
) -> u32 {
    if same_row_nonzero != 0 && col_a != col_b && color_a == color_b {
        1
    } else {
        0
    }
}

/// Overflow-free Schur elimination block dimension validator.
///
/// Returns `1` iff
/// `elim_dim > 0 && elim_dim <= max_block_dim && elim_dim <= total_dim && core_dim == total_dim - elim_dim`,
/// else `0`.
pub const fn v06_schur_block_dims_valid(
    total_dim: u32,
    core_dim: u32,
    elim_dim: u32,
    max_block_dim: u32,
) -> u32 {
    if elim_dim > 0
        && elim_dim <= max_block_dim
        && elim_dim <= total_dim
        && core_dim == total_dim - elim_dim
    {
        1
    } else {
        0
    }
}

/// Output contract RQMC admission gate.
///
/// Returns `1` iff `contract_tag == 1` (`IntegralEstimate`), else `0`
/// (strictly denies `IndependentBatch = 0` and any unknown tag).
pub const fn v06_output_contract_allows_rqmc(contract_tag: u32) -> u32 {
    if contract_tag == 1 { 1 } else { 0 }
}

/// Sobol digital shift primitive (bitwise XOR).
///
/// Satisfies involution `(point ^ shift) ^ shift == point` and identity `point ^ 0 == point`.
pub const fn v06_sobol_digital_shift_xor(point: u32, shift: u32) -> u32 {
    point ^ shift
}

/// Defensive mixture weight validator in basis points (`1..=10000`).
///
/// Returns `1` iff
/// `min_alpha_bps > 0 && min_alpha_bps <= 10000 && alpha_bps >= min_alpha_bps && alpha_bps <= 10000`,
/// else `0`.
pub const fn v06_defensive_alpha_bps_valid(alpha_bps: u32, min_alpha_bps: u32) -> u32 {
    if min_alpha_bps > 0
        && min_alpha_bps <= 10_000
        && alpha_bps >= min_alpha_bps
        && alpha_bps <= 10_000
    {
        1
    } else {
        0
    }
}
