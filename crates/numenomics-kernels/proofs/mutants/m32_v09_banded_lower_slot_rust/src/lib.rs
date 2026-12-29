// Mutant m32: tightens `row - col <= bandwidth` to `row - col < bandwidth` (off-by-one rejecting
// outer band entries like tridiagonal `(1, 0)` for `bandwidth = 1`), failing `v09_sparse_gaussian`.

pub const fn v09_etree_parent_acyclic(col: u32, parent: u32, dim: u32) -> u32 {
    if col < dim && col < parent && parent <= dim {
        1
    } else {
        0
    }
}

pub const fn v09_csc_col_span_valid(col_start: u32, col_end: u32, nnz: u32) -> u32 {
    if col_start < col_end && col_end <= nnz {
        1
    } else {
        0
    }
}

pub const fn v09_arrowhead_blocks_disjoint(
    leaf_count: u32,
    hub_count: u32,
    total_dim: u32,
    max_hub: u32,
) -> u32 {
    if leaf_count > 0
        && hub_count > 0
        && hub_count <= max_hub
        && leaf_count <= total_dim
        && hub_count == total_dim - leaf_count
    {
        1
    } else {
        0
    }
}

pub const fn v09_banded_lower_slot_valid(row: u32, col: u32, dim: u32, bandwidth: u32) -> u32 {
    if col < dim && row < dim && col <= row && row - col < bandwidth {
        1
    } else {
        0
    }
}

pub const fn v09_takahashi_offdiag_valid(
    col_j: u32,
    row_k: u32,
    dim: u32,
    slot: u32,
    col_end: u32,
    nnz: u32,
) -> u32 {
    if col_j < row_k && row_k < dim && slot < col_end && col_end <= nnz {
        1
    } else {
        0
    }
}
