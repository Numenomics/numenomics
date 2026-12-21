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

/// MUTANT m16: permits `contract_tag == 0` (`IndependentBatch`) for RQMC.
pub const fn v06_output_contract_allows_rqmc(contract_tag: u32) -> u32 {
    if contract_tag == 1 || contract_tag == 0 {
        1
    } else {
        0
    }
}

pub const fn v06_sobol_digital_shift_xor(point: u32, shift: u32) -> u32 {
    point ^ shift
}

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
