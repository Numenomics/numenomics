//! Pure-integer, overflow-free structural and indexing invariants for `SparseGaussian`
//! elimination trees, CSC/CSR factor spans, arrowhead partitions, banded lower slots, and
//! reverse-order Takahashi selected-inverse sweeps.
//!
//! Exact Rust MIR verified with Anneal (`proofs/v09_sparse_gaussian`).

/// Symbolic elimination-tree parent acyclicity and domain checker (`parent == dim` encodes root).
///
/// Returns `1` iff `col < dim && col < parent && parent <= dim`, else `0`.
/// Because every non-root parent satisfies `col < parent < dim`, the induced parent graph is
/// strictly topological (acyclic) with path depth strictly less than `dim`.
pub const fn v09_etree_parent_acyclic(col: u32, parent: u32, dim: u32) -> u32 {
    if col < dim && col < parent && parent <= dim {
        1
    } else {
        0
    }
}

/// CSC/CSR column-pointer monotonicity and non-empty diagonal-pivot span validator.
///
/// Returns `1` iff `col_start < col_end && col_end <= nnz`, else `0`.
/// Ensures every column of a lower-triangular sparse Cholesky factor `L` contains at least
/// its diagonal entry `L_{jj}` and slices safely within `0..nnz`.
pub const fn v09_csc_col_span_valid(col_start: u32, col_end: u32, nnz: u32) -> u32 {
    if col_start < col_end && col_end <= nnz {
        1
    } else {
        0
    }
}

/// Overflow-free arrowhead leaf/hub block partition and disjointness validator.
///
/// Leaf coordinates occupy `[0, leaf_count)` and hub coordinates occupy
/// `[leaf_count, total_dim)`. Returns `1` iff
/// `leaf_count > 0 && hub_count > 0 && hub_count <= max_hub && leaf_count <= total_dim && hub_count == total_dim - leaf_count`,
/// else `0`.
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

/// Overflow-free lower-triangular banded / tridiagonal index validator.
///
/// Returns `1` iff `col < dim && row < dim && col <= row && row - col <= bandwidth`, else `0`.
/// Subtraction `row - col` is guarded by `col <= row`, avoiding `col + bandwidth` overflow
/// across all `u32` inputs while preserving exactness over `ℕ` (`row <= col + bandwidth`).
pub const fn v09_banded_lower_slot_valid(row: u32, col: u32, dim: u32, bandwidth: u32) -> u32 {
    if col < dim && row < dim && col <= row && row - col <= bandwidth {
        1
    } else {
        0
    }
}

/// Reverse-order Takahashi selected-inverse off-diagonal dependency and slot bounds checker.
///
/// During the reverse sweep `j = dim - 1 .. 0`, off-diagonal entry `(row_k, col_j)` at `slot`
/// may only read column `row_k` of `Z` when `col_j < row_k < dim` (already computed) and
/// `slot < col_end <= nnz` (in-bounds for `row_idx`, `l_vals`, and `z_vals`).
/// Returns `1` iff `col_j < row_k && row_k < dim && slot < col_end && col_end <= nnz`, else `0`.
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
