//! Unified `#![forbid(unsafe_code)]` sparse Gaussian precision, symbolic/numeric simplicial
//! Cholesky, Takahashi selected inverse, and exact `log_marginal` / VJP primitives.
//!
//! This module consolidates the proved sparse-Gaussian linear algebra shared across
//! `numenomics-ir` and `numenomics-cascade`:
//!
//! - [`takahashi_selected_inverse`] computes the exact selected inverse `Z = (L L^T)^{-1}` on the
//!   lower-triangular simplicial CSC sparsity pattern of `L` in reverse column order with zero
//!   heap allocations (`TakahashiSelectedInverse.lean`).
//! - [`SparseGaussianPlan`] builds a pure-Rust symbolic elimination tree (`etree`), lower-CSC
//!   symbolic Cholesky pattern, numeric simplicial LLT factorization, triangular solves, and
//!   exact [`SparseGaussianPlan::log_marginal`] / [`SparseGaussianPlan::log_marginal_vjp`]
//!   validated by the Anneal-verified integer kernels in `numenomics_kernels::v09_sparse_gaussian`.
//! - [`SparseSchurPlan`] (behind the `faer` feature) caches an AMD ordering, permuted
//!   upper-triangular CSC pattern, and `faer` simplicial symbolic Cholesky plan for sparse
//!   conditionally Gaussian Schur blocks.

#![forbid(unsafe_code)]

use core::cell::RefCell;

use numenomics_core::simd;
use numenomics_core::special::HALF_LN_2PI;
use numenomics_kernels::v09_sparse_gaussian::{
    v09_arrowhead_blocks_disjoint, v09_banded_lower_slot_valid, v09_csc_col_span_valid,
    v09_etree_parent_acyclic, v09_takahashi_offdiag_valid,
};

#[cfg(feature = "faer")]
use faer::dyn_stack::{MemStack, StackReq};
#[cfg(feature = "faer")]
use faer::linalg::cholesky::llt::factor::LltRegularization;
#[cfg(feature = "faer")]
use faer::reborrow::ReborrowMut;
#[cfg(feature = "faer")]
use faer::sparse::linalg::SupernodalThreshold;
#[cfg(feature = "faer")]
use faer::sparse::linalg::cholesky::{
    CholeskySymbolicParams, SymbolicCholesky, SymbolicCholeskyRaw, SymmetricOrdering,
    factorize_symbolic_cholesky, simplicial,
};
#[cfg(feature = "faer")]
use faer::sparse::linalg::triangular_solve as sparse_tri_solve;
#[cfg(feature = "faer")]
use faer::sparse::{Pair, SparseColMatRef, SymbolicSparseColMat};
#[cfg(feature = "faer")]
use faer::{Conj, MatMut, Par, Side};

/// Minimum elimination block dimension at which sparse AMD simplicial LLT + Takahashi selected
/// inverse is considered (below this, dense LLT + inverse is sub-microsecond).
pub const SPARSE_SCHUR_MIN_DIM: usize = 16;

/// Exact Takahashi selected inverse on the lower-triangular simplicial CSC sparsity pattern of `L`
/// (`H_perm = L L^T`, `Z = H_perm^{-1}`, proved in `TakahashiSelectedInverse.lean`).
///
/// Computes `Z(row_idx[p], j)` for every nonzero `p` in `L` in reverse column order `j = b-1..0`,
/// using symmetry `Z(k, i) = Z(i, k)` and Cholesky chordality with zero heap allocations.
///
/// Returns `false` if any structural invariant, index bound, diagonal positivity check, or
/// finiteness check fails.
#[must_use]
pub fn takahashi_selected_inverse(
    b: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    l_vals: &[f64],
    z_vals: &mut [f64],
) -> bool {
    if b == 0 || col_ptr.len() <= b {
        return false;
    }
    let l_nnz = col_ptr[b];
    if row_idx.len() < l_nnz || l_vals.len() < l_nnz || z_vals.len() < l_nnz {
        return false;
    }
    let b_u32 = u32::try_from(b).ok();
    let nnz_u32 = u32::try_from(l_nnz).ok();

    for j in (0..b).rev() {
        let start = col_ptr[j];
        let end = col_ptr[j + 1];
        if let Some(nnz32) = nnz_u32 {
            let (Ok(s32), Ok(e32)) = (u32::try_from(start), u32::try_from(end)) else {
                return false;
            };
            if v09_csc_col_span_valid(s32, e32, nnz32) != 1 {
                return false;
            }
        } else if start >= end || end > l_nnz {
            return false;
        }
        if row_idx[start] != j {
            return false;
        }
        let l_jj = l_vals[start];
        if !(l_jj > 0.0) || !l_jj.is_finite() {
            return false;
        }
        let inv_l_jj = l_jj.recip();
        let off_start = start + 1;
        let m = end - off_start;
        if m == 0 {
            let z_jj = inv_l_jj * inv_l_jj;
            if !z_jj.is_finite() || !(z_jj > 0.0) {
                return false;
            }
            z_vals[start] = z_jj;
            continue;
        }
        z_vals[off_start..end].fill(0.0);
        for a in 0..m {
            let pa = off_start + a;
            let col_k = row_idx[pa];
            if let (Some(dim32), Some(nnz32)) = (b_u32, nnz_u32) {
                let (Ok(j32), Ok(k32), Ok(pa32), Ok(e32)) = (
                    u32::try_from(j),
                    u32::try_from(col_k),
                    u32::try_from(pa),
                    u32::try_from(end),
                ) else {
                    return false;
                };
                if v09_takahashi_offdiag_valid(j32, k32, dim32, pa32, e32, nnz32) != 1 {
                    return false;
                }
            } else if col_k <= j || col_k >= b || pa >= end || end > l_nnz {
                return false;
            }
            let l_a = l_vals[pa];
            let c_start = col_ptr[col_k];
            let c_end = col_ptr[col_k + 1];
            if c_start >= c_end || c_end > l_nnz {
                return false;
            }
            let mut sum_a = z_vals[c_start] * l_a;
            let mut ptr = c_start + 1;
            for pb in (pa + 1)..end {
                let r_b = row_idx[pb];
                while ptr < c_end && row_idx[ptr] < r_b {
                    ptr += 1;
                }
                if ptr >= c_end || row_idx[ptr] != r_b {
                    return false;
                }
                let z_kb = z_vals[ptr];
                sum_a += z_kb * l_vals[pb];
                z_vals[pb] += z_kb * l_a;
                ptr += 1;
            }
            z_vals[pa] += sum_a;
        }
        let mut diag_dot = 0.0;
        for p in off_start..end {
            let z_pj = -inv_l_jj * z_vals[p];
            if !z_pj.is_finite() {
                return false;
            }
            z_vals[p] = z_pj;
            diag_dot += l_vals[p] * z_pj;
        }
        let z_jj = inv_l_jj * (inv_l_jj - diag_dot);
        if !z_jj.is_finite() || !(z_jj > 0.0) {
            return false;
        }
        z_vals[start] = z_jj;
    }
    true
}

/// Internal fast Takahashi selected inverse on a pre-validated lower-triangular chordal CSC
/// pattern (`SparseGaussianPlan` / `SparseSchurPlan`).
///
/// Structural invariants (`col_ptr` spans, diagonal-first `row_idx[start] == j`, strictly
/// ascending `row_idx`, and `v09_takahashi_offdiag_valid`) are already certified once at plan
/// construction time. Exploits:
/// - `m == 0` / `m == 1` branch-free scalar recurrences (leaves & tridiagonal columns),
/// - `c_len == rem` supernodal/arrowhead lockstep SIMD `dot` + `axpy` (zero `row_idx` reads),
/// - binary search when `c_len > 8 * rem` (sparse columns touching wide separators).
#[must_use]
fn takahashi_selected_inverse_validated(
    b: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    l_vals: &[f64],
    z_vals: &mut [f64],
) -> bool {
    if b == 0 || col_ptr.len() <= b {
        return false;
    }
    let l_nnz = col_ptr[b];
    if row_idx.len() < l_nnz || l_vals.len() < l_nnz || z_vals.len() < l_nnz {
        return false;
    }

    for j in (0..b).rev() {
        let start = col_ptr[j];
        let end = col_ptr[j + 1];
        let l_jj = l_vals[start];
        if !(l_jj > 0.0) || !l_jj.is_finite() {
            return false;
        }
        let inv_l_jj = l_jj.recip();
        let off_start = start + 1;
        let m = end - off_start;
        if m == 0 {
            let z_jj = inv_l_jj * inv_l_jj;
            if !z_jj.is_finite() || !(z_jj > 0.0) {
                return false;
            }
            z_vals[start] = z_jj;
            continue;
        }
        if m == 1 {
            let col_k = row_idx[off_start];
            let l_a = l_vals[off_start];
            let z_sub = -inv_l_jj * (z_vals[col_ptr[col_k]] * l_a);
            if !z_sub.is_finite() {
                return false;
            }
            let z_jj = inv_l_jj * (inv_l_jj - l_a * z_sub);
            if !z_jj.is_finite() || !(z_jj > 0.0) {
                return false;
            }
            z_vals[off_start] = z_sub;
            z_vals[start] = z_jj;
            continue;
        }

        z_vals[off_start..end].fill(0.0);
        for pa in off_start..end {
            let col_k = row_idx[pa];
            let l_a = l_vals[pa];
            let c_start = col_ptr[col_k];
            let c_end = col_ptr[col_k + 1];
            let mut sum_a = z_vals[c_start] * l_a;
            let rem = end - (pa + 1);
            if rem > 0 {
                let c_off = c_start + 1;
                let c_len = c_end - c_off;
                if c_len == rem {
                    // Exact supernodal/arrowhead lockstep: chordality + equal strictly-increasing
                    // lengths guarantee `row_idx[c_off + t] == row_idx[pa + 1 + t]` for all `t`.
                    let z_k = &z_vals[c_off..c_end];
                    let l_j = &l_vals[pa + 1..end];
                    sum_a += simd::dot(z_k, l_j);
                    // Copy `z_k` pointer-disjointly: `col_k > j` guarantees `c_off >= end`.
                    let (left, right) = z_vals.split_at_mut(c_off);
                    simd::axpy(&mut left[pa + 1..end], l_a, &right[..rem]);
                } else if c_len > 8 * rem {
                    let mut ptr = c_off;
                    for pb in (pa + 1)..end {
                        let r_b = row_idx[pb];
                        let Ok(off) = row_idx[ptr..c_end].binary_search(&r_b) else {
                            return false;
                        };
                        ptr += off;
                        let z_kb = z_vals[ptr];
                        sum_a += z_kb * l_vals[pb];
                        z_vals[pb] += z_kb * l_a;
                        ptr += 1;
                    }
                } else {
                    let mut ptr = c_off;
                    for pb in (pa + 1)..end {
                        let r_b = row_idx[pb];
                        while ptr < c_end && row_idx[ptr] < r_b {
                            ptr += 1;
                        }
                        if ptr >= c_end || row_idx[ptr] != r_b {
                            return false;
                        }
                        let z_kb = z_vals[ptr];
                        sum_a += z_kb * l_vals[pb];
                        z_vals[pb] += z_kb * l_a;
                        ptr += 1;
                    }
                }
            }
            z_vals[pa] += sum_a;
        }
        let mut diag_dot = 0.0;
        for p in off_start..end {
            let z_pj = -inv_l_jj * z_vals[p];
            if !z_pj.is_finite() {
                return false;
            }
            z_vals[p] = z_pj;
            diag_dot += l_vals[p] * z_pj;
        }
        let z_jj = inv_l_jj * (inv_l_jj - diag_dot);
        if !z_jj.is_finite() || !(z_jj > 0.0) {
            return false;
        }
        z_vals[start] = z_jj;
    }
    true
}

thread_local! {
    static SPARSE_LLT_WORK: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

/// Borrow a thread-local `f64` work slice of length `>= dim` with zero steady-state heap
/// allocations (falls back to a local `Vec` only on re-entrant borrows).
#[inline]
fn with_llt_work<R>(dim: usize, f: impl FnOnce(&mut [f64]) -> R) -> R {
    let mut f = Some(f);
    let reused = SPARSE_LLT_WORK.with(|cell| {
        let mut work = cell.try_borrow_mut().ok()?;
        if work.len() < dim {
            work.resize(dim, 0.0);
        }
        let f = f.take()?;
        Some(f(&mut work[..dim]))
    });
    match (reused, f) {
        (Some(r), _) => r,
        (None, Some(f)) => {
            let mut work = vec![0.0; dim];
            f(&mut work)
        }
        (None, None) => unreachable!("closure consumed without a result"),
    }
}

/// Reusable scratch buffers for [`SparseGaussianPlan`] factorization, selected inverse,
/// `log_marginal`, `log_marginal_vjp`, `transport`, and `transport_vjp` (zero per-call heap
/// allocations once warm).
#[derive(Clone, Debug, Default)]
pub struct SparseGaussianWorkspace {
    /// Lower-triangular simplicial Cholesky values `L` (`len >= l_nnz`).
    pub l_vals: Vec<f64>,
    /// Takahashi selected inverse values `Z = H^{-1}` on `L`'s sparsity (`len >= l_nnz`).
    pub z_vals: Vec<f64>,
    /// Conditional mode / solution `w* = H^{-1} h` (`len >= dim`).
    pub w_star: Vec<f64>,
    /// Reusable vector scratch (`len >= dim`) for triangular transport forward/VJP solves.
    pub rhs: Vec<f64>,
    /// Reusable lower-CSC adjoint scratch (`len >= l_nnz`) for reverse-mode Cholesky VJP.
    pub l_adj: Vec<f64>,
    /// Reusable scatter/gather scratch (`len >= dim`) for zero-scan left-looking LLT and VJP.
    pub work: Vec<f64>,
}

impl SparseGaussianWorkspace {
    /// Allocate a workspace sized for `plan`.
    #[must_use]
    pub fn for_plan(plan: &SparseGaussianPlan) -> Self {
        Self {
            l_vals: vec![0.0; plan.l_nnz()],
            z_vals: vec![0.0; plan.l_nnz()],
            w_star: vec![0.0; plan.dim()],
            rhs: vec![0.0; plan.dim()],
            l_adj: vec![0.0; plan.l_nnz()],
            work: vec![0.0; plan.dim()],
        }
    }

    /// Ensure buffers are at least large enough for `plan`.
    pub fn ensure_for(&mut self, plan: &SparseGaussianPlan) {
        let l_nnz = plan.l_nnz();
        let dim = plan.dim();
        if self.l_vals.len() < l_nnz {
            self.l_vals.resize(l_nnz, 0.0);
        }
        if self.z_vals.len() < l_nnz {
            self.z_vals.resize(l_nnz, 0.0);
        }
        if self.w_star.len() < dim {
            self.w_star.resize(dim, 0.0);
        }
        if self.rhs.len() < dim {
            self.rhs.resize(dim, 0.0);
        }
        if self.l_adj.len() < l_nnz {
            self.l_adj.resize(l_nnz, 0.0);
        }
        if self.work.len() < dim {
            self.work.resize(dim, 0.0);
        }
    }
}

/// Pure-Rust symbolic elimination tree, lower-triangular CSC symbolic Cholesky pattern, and
/// exact `log_marginal` / `log_marginal_vjp` plan for a sparse SPD precision matrix `H = L L^T`.
///
/// Storage convention:
/// - Input precision values `a_lower_vals` are stored in sorted lower-triangular CSC order
///   (`row >= col`, diagonal first in every column `0..dim`).
/// - Cholesky factor `L` and Takahashi selected inverse `Z` share the sorted lower-triangular
///   CSC pattern `(l_col_ptr, l_row_idx)` (`row >= col`, diagonal first in every column).
/// - All structural invariants are validated against `numenomics_kernels::v09_sparse_gaussian`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SparseGaussianPlan {
    dim: usize,
    /// Elimination tree (`etree[j] == dim` encodes root; non-root satisfies `j < etree[j] < dim`).
    etree: Vec<usize>,
    /// Input lower-triangular CSC column pointers (`len == dim + 1`).
    a_col_ptr: Vec<usize>,
    /// Input lower-triangular CSC row indices (`len == a_nnz`, strictly ascending per column).
    a_row_idx: Vec<usize>,
    /// Factor `L` lower-triangular CSC column pointers (`len == dim + 1`).
    l_col_ptr: Vec<usize>,
    /// Factor `L` lower-triangular CSC row indices (`len == l_nnz`, strictly ascending per column).
    l_row_idx: Vec<usize>,
    /// Maps each input slot `p in 0..a_nnz` to its slot in `L`/`Z` (`0..l_nnz`).
    a_to_l_pos: Vec<usize>,
    /// Input lower-triangle symmetry weight: `true` if off-diagonal (`row > col`), `false` if diagonal.
    a_is_offdiag: Vec<bool>,
    /// Precomputed CSR row pointers for strictly-lower entries of `L` (`len == dim + 1`),
    /// enabling O(1)-lookup zero-scan left-looking Cholesky and reverse-mode Cholesky VJP.
    l_row_ptr: Vec<usize>,
    /// Column index `k < r` for each strictly-lower entry of `L` in row `r` (`len == l_nnz - dim`).
    l_row_col: Vec<usize>,
    /// CSC slot `p` in `l_vals` for each strictly-lower entry `(r, k)` of `L` (`len == l_nnz - dim`).
    l_row_pos: Vec<usize>,
    /// Cached exact lower half-bandwidth `max_{(r, c) in L} (r - c)` validated at construction.
    max_lower_bandwidth: usize,
    /// Cached structural flag: `true` iff `A` and `L` have canonical zero-fill tridiagonal layout
    /// (`a_nnz == l_nnz == 2 * dim - 1`, slot `2*j` = `(j, j)`, slot `2*j + 1` = `(j + 1, j)`).
    is_tridiagonal_canonical: bool,
}

impl SparseGaussianPlan {
    /// Mix all immutable structural content of [`SparseGaussianPlan`] into `h`.
    pub(crate) fn mix_fingerprint(&self, h: &mut u64) {
        use crate::program::fnv_mix_u64;
        let Self {
            dim,
            etree,
            a_col_ptr,
            a_row_idx,
            l_col_ptr,
            l_row_idx,
            a_to_l_pos,
            a_is_offdiag,
            l_row_ptr,
            l_row_col,
            l_row_pos,
            max_lower_bandwidth,
            is_tridiagonal_canonical,
        } = self;
        fnv_mix_u64(h, *dim as u64);
        for slice in [
            etree.as_slice(),
            a_col_ptr.as_slice(),
            a_row_idx.as_slice(),
            l_col_ptr.as_slice(),
            l_row_idx.as_slice(),
            a_to_l_pos.as_slice(),
            l_row_ptr.as_slice(),
            l_row_col.as_slice(),
            l_row_pos.as_slice(),
        ] {
            fnv_mix_u64(h, slice.len() as u64);
            for &v in slice {
                fnv_mix_u64(h, v as u64);
            }
        }
        fnv_mix_u64(h, a_is_offdiag.len() as u64);
        for &b in a_is_offdiag {
            fnv_mix_u64(h, u64::from(b));
        }
        fnv_mix_u64(h, *max_lower_bandwidth as u64);
        fnv_mix_u64(h, u64::from(*is_tridiagonal_canonical));
    }

    /// Build a symbolic elimination tree and lower-triangular CSC Cholesky pattern from
    /// symmetric support pairs `(r, c)` in `0..dim`.
    ///
    /// Pairs may be given in either triangle (or both); they are symmetrized into the lower
    /// triangle `row >= col`. Returns `None` if `dim == 0`, any index is out of bounds, any
    /// diagonal `(i, i)` is missing, or any `v09_sparse_gaussian` structural invariant fails.
    #[must_use]
    pub fn try_new(dim: usize, sym_pairs: &[(usize, usize)]) -> Option<Self> {
        if dim == 0 {
            return None;
        }
        let dim_u32 = u32::try_from(dim).ok()?;

        // Symmetrize into lower-triangle columns (`row >= col`) and upper-triangle rows
        // (`col < row`) for exact elimination-tree construction.
        let mut lower_cols = vec![Vec::<usize>::new(); dim];
        let mut has_diag = vec![false; dim];
        for &(r, c) in sym_pairs {
            if r >= dim || c >= dim {
                return None;
            }
            let (row, col) = if r >= c { (r, c) } else { (c, r) };
            if row == col {
                has_diag[row] = true;
            }
            lower_cols[col].push(row);
        }
        if has_diag.iter().any(|&d| !d) {
            return None;
        }

        let mut a_col_ptr = Vec::with_capacity(dim + 1);
        a_col_ptr.push(0);
        let mut a_row_idx = Vec::new();
        let mut strictly_lower_by_row = vec![Vec::<usize>::new(); dim];
        for (col, rows) in lower_cols.iter_mut().enumerate() {
            rows.sort_unstable();
            rows.dedup();
            if rows.first().copied() != Some(col) {
                return None;
            }
            for &row in rows.iter() {
                a_row_idx.push(row);
                if row > col {
                    strictly_lower_by_row[row].push(col);
                }
            }
            a_col_ptr.push(a_row_idx.len());
        }

        let a_nnz = a_row_idx.len();
        let a_nnz_u32 = u32::try_from(a_nnz).ok()?;
        for col in 0..dim {
            let s = u32::try_from(a_col_ptr[col]).ok()?;
            let e = u32::try_from(a_col_ptr[col + 1]).ok()?;
            if v09_csc_col_span_valid(s, e, a_nnz_u32) != 1 {
                return None;
            }
        }

        // Exact elimination tree via Liu's path-compressed ancestor walk (`dim` encodes root).
        let mut etree = vec![dim; dim];
        let mut ancestor = vec![dim; dim];
        for row in 0..dim {
            for &col in &strictly_lower_by_row[row] {
                let mut cur = col;
                while cur < row {
                    let next = ancestor[cur];
                    ancestor[cur] = row;
                    if next == dim {
                        etree[cur] = row;
                        break;
                    }
                    cur = next;
                }
            }
        }
        for (col, &parent) in etree.iter().enumerate() {
            let col32 = u32::try_from(col).ok()?;
            let par32 = u32::try_from(parent).ok()?;
            if v09_etree_parent_acyclic(col32, par32, dim_u32) != 1 {
                return None;
            }
        }

        // Exact symbolic Cholesky pattern of `L` via row-wise elimination-tree reach (`ereach`).
        // Because rows `i = 0..dim` are visited in strictly ascending order, each column `k`'s
        // row list is strictly ascending with diagonal `k` at index 0.
        let mut l_cols: Vec<Vec<usize>> = (0..dim).map(|k| vec![k]).collect();
        let mut mark = vec![usize::MAX; dim];
        for row in 0..dim {
            mark[row] = row;
            for &col in &strictly_lower_by_row[row] {
                let mut cur = col;
                while cur < dim && mark[cur] != row {
                    mark[cur] = row;
                    l_cols[cur].push(row);
                    cur = etree[cur];
                }
            }
        }

        let mut l_col_ptr = Vec::with_capacity(dim + 1);
        l_col_ptr.push(0);
        let mut l_row_idx = Vec::new();
        for (col, rows) in l_cols.iter().enumerate() {
            if rows.first().copied() != Some(col) {
                return None;
            }
            l_row_idx.extend_from_slice(rows);
            l_col_ptr.push(l_row_idx.len());
        }

        let l_nnz = l_row_idx.len();
        let l_nnz_u32 = u32::try_from(l_nnz).ok()?;
        let mut max_lower_bandwidth = 0usize;
        let mut row_counts = vec![0usize; dim];
        for col in 0..dim {
            let s = u32::try_from(l_col_ptr[col]).ok()?;
            let e = u32::try_from(l_col_ptr[col + 1]).ok()?;
            if v09_csc_col_span_valid(s, e, l_nnz_u32) != 1 {
                return None;
            }
            let col32 = u32::try_from(col).ok()?;
            let mut prev_row = col;
            for p in (l_col_ptr[col] + 1)..l_col_ptr[col + 1] {
                let row = l_row_idx[p];
                if row <= prev_row {
                    return None;
                }
                prev_row = row;
                let rk32 = u32::try_from(row).ok()?;
                let p32 = u32::try_from(p).ok()?;
                if v09_takahashi_offdiag_valid(col32, rk32, dim_u32, p32, e, l_nnz_u32) != 1 {
                    return None;
                }
                max_lower_bandwidth = max_lower_bandwidth.max(row - col);
                row_counts[row] += 1;
            }
        }
        // Certify cached `max_lower_bandwidth` once via `v09_banded_lower_slot_valid`.
        let bw_u32 = u32::try_from(max_lower_bandwidth).ok()?;
        for col in 0..dim {
            let col32 = u32::try_from(col).ok()?;
            for &row in &l_row_idx[l_col_ptr[col]..l_col_ptr[col + 1]] {
                let row32 = u32::try_from(row).ok()?;
                if v09_banded_lower_slot_valid(row32, col32, dim_u32, bw_u32) != 1 {
                    return None;
                }
            }
        }

        // Build strictly-lower CSR index of `L` for zero-scan left-looking Cholesky and VJP.
        let mut l_row_ptr = vec![0usize; dim + 1];
        for r in 0..dim {
            l_row_ptr[r + 1] = l_row_ptr[r] + row_counts[r];
        }
        let strict_nnz = l_row_ptr[dim];
        let mut l_row_col = vec![0usize; strict_nnz];
        let mut l_row_pos = vec![0usize; strict_nnz];
        let mut row_cursor = l_row_ptr[..dim].to_vec();
        for col in 0..dim {
            for p in (l_col_ptr[col] + 1)..l_col_ptr[col + 1] {
                let row = l_row_idx[p];
                let slot = row_cursor[row];
                l_row_col[slot] = col;
                l_row_pos[slot] = p;
                row_cursor[row] = slot + 1;
            }
        }

        // Map every input lower-triangle slot `p` in `A` into its exact slot in `L`/`Z`.
        let mut a_to_l_pos = Vec::with_capacity(a_nnz);
        let mut a_is_offdiag = Vec::with_capacity(a_nnz);
        for col in 0..dim {
            let l_start = l_col_ptr[col];
            let l_end = l_col_ptr[col + 1];
            let l_rows = &l_row_idx[l_start..l_end];
            for &row in &a_row_idx[a_col_ptr[col]..a_col_ptr[col + 1]] {
                let off = l_rows.binary_search(&row).ok()?;
                a_to_l_pos.push(l_start + off);
                a_is_offdiag.push(row != col);
            }
        }

        let is_tridiagonal_canonical = a_nnz == 2 * dim - 1
            && l_nnz == a_nnz
            && max_lower_bandwidth <= 1
            && (0..dim).all(|col| {
                let base = 2 * col;
                let expected_end = if col + 1 < dim { base + 2 } else { base + 1 };
                a_col_ptr[col] == base
                    && a_col_ptr[col + 1] == expected_end
                    && l_col_ptr[col] == base
                    && l_col_ptr[col + 1] == expected_end
                    && a_row_idx[base] == col
                    && l_row_idx[base] == col
                    && a_to_l_pos[base] == base
                    && (col + 1 == dim
                        || (a_row_idx[base + 1] == col + 1
                            && l_row_idx[base + 1] == col + 1
                            && a_to_l_pos[base + 1] == base + 1))
            });

        Some(Self {
            dim,
            etree,
            a_col_ptr,
            a_row_idx,
            l_col_ptr,
            l_row_idx,
            a_to_l_pos,
            a_is_offdiag,
            l_row_ptr,
            l_row_col,
            l_row_pos,
            max_lower_bandwidth,
            is_tridiagonal_canonical,
        })
    }

    /// Construct the exact zero-fill tridiagonal (`bandwidth = 1`) [`SparseGaussianPlan`]
    /// for a chain of length `dim >= 1`.
    ///
    /// Lower-triangular CSC entries are stored in column order: for `j < dim - 1`, slot `2*j`
    /// is diagonal `(j, j)` and slot `2*j + 1` is subdiagonal `(j + 1, j)`; for `j = dim - 1`,
    /// slot `2*(dim - 1)` is diagonal `(dim - 1, dim - 1)`.
    #[must_use]
    pub fn tridiagonal(dim: usize) -> Option<Self> {
        if dim == 0 {
            return None;
        }
        let mut pairs = Vec::with_capacity(2 * dim - 1);
        for i in 0..dim {
            pairs.push((i, i));
            if i + 1 < dim {
                pairs.push((i + 1, i));
            }
        }
        let plan = Self::try_new(dim, &pairs)?;
        if !plan.is_banded(1) || plan.l_nnz() != plan.a_nnz() {
            return None;
        }
        Some(plan)
    }

    /// Build a symbolic elimination tree and lower-triangular CSC Cholesky pattern using an
    /// Approximate Minimum Degree (AMD) fill-reducing ordering (via `faer` when enabled; identity
    /// ordering otherwise).
    ///
    /// Returns `(plan, perm_fwd, perm_inv)` where `old = perm_fwd[new]` and `new = perm_inv[old]`,
    /// and `plan` encodes the permuted lower-triangular sparsity of `P A P^T`.
    #[must_use]
    pub fn try_new_amd(
        dim: usize,
        sym_pairs: &[(usize, usize)],
    ) -> Option<(Self, Vec<usize>, Vec<usize>)> {
        if dim == 0 {
            return None;
        }
        for &(r, c) in sym_pairs {
            if r >= dim || c >= dim {
                return None;
            }
        }
        #[cfg(feature = "faer")]
        let (perm_fwd, perm_inv) = {
            let mut upper_orig = Vec::with_capacity(sym_pairs.len());
            for &(r, c) in sym_pairs {
                let (ur, uc) = if r <= c { (r, c) } else { (c, r) };
                upper_orig.push(Pair::new(ur, uc));
            }
            let (sym_upper, _) =
                SymbolicSparseColMat::<usize>::try_new_from_indices(dim, dim, &upper_orig).ok()?;
            let params = CholeskySymbolicParams {
                supernodal_flop_ratio_threshold: SupernodalThreshold::FORCE_SIMPLICIAL,
                ..CholeskySymbolicParams::default()
            };
            let symbolic = factorize_symbolic_cholesky(
                sym_upper.as_ref(),
                Side::Upper,
                SymmetricOrdering::Amd,
                params,
            )
            .ok()?;
            if let Some(p) = symbolic.perm() {
                let (fwd, inv) = p.arrays();
                (fwd.to_vec(), inv.to_vec())
            } else {
                ((0..dim).collect(), (0..dim).collect())
            }
        };
        #[cfg(not(feature = "faer"))]
        let (perm_fwd, perm_inv): (Vec<usize>, Vec<usize>) =
            ((0..dim).collect(), (0..dim).collect());

        if perm_fwd.len() != dim || perm_inv.len() != dim {
            return None;
        }
        for (new_idx, &old_idx) in perm_fwd.iter().enumerate() {
            if old_idx >= dim || perm_inv[old_idx] != new_idx {
                return None;
            }
        }

        let mut perm_pairs = Vec::with_capacity(sym_pairs.len());
        for &(r, c) in sym_pairs {
            perm_pairs.push((perm_inv[r], perm_inv[c]));
        }
        let plan = Self::try_new(dim, &perm_pairs)?;
        Some((plan, perm_fwd, perm_inv))
    }

    /// Matrix dimension `b`.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Number of stored lower-triangle nonzeros in the input precision matrix `H`.
    #[must_use]
    pub const fn a_nnz(&self) -> usize {
        self.a_row_idx.len()
    }

    /// Number of stored lower-triangle nonzeros in the Cholesky factor `L` (and selected inverse `Z`).
    #[must_use]
    pub const fn l_nnz(&self) -> usize {
        self.l_row_idx.len()
    }

    /// Elimination tree parents (`etree[j] == dim` denotes root).
    #[must_use]
    pub fn etree(&self) -> &[usize] {
        &self.etree
    }

    /// Input lower-triangular CSC column pointers (`len == dim + 1`).
    #[must_use]
    pub fn a_col_ptr(&self) -> &[usize] {
        &self.a_col_ptr
    }

    /// Input lower-triangular CSC row indices (`len == a_nnz`).
    #[must_use]
    pub fn a_row_idx(&self) -> &[usize] {
        &self.a_row_idx
    }

    /// Factor `L` lower-triangular CSC column pointers (`len == dim + 1`).
    #[must_use]
    pub fn l_col_ptr(&self) -> &[usize] {
        &self.l_col_ptr
    }

    /// Factor `L` lower-triangular CSC row indices (`len == l_nnz`).
    #[must_use]
    pub fn l_row_idx(&self) -> &[usize] {
        &self.l_row_idx
    }

    /// Mapping from input lower-triangle slot `k in 0..a_nnz` to factor slot in `0..l_nnz`.
    #[must_use]
    pub fn a_to_l_pos(&self) -> &[usize] {
        &self.a_to_l_pos
    }

    /// Look up the slot index of `(row, col)` (`row >= col`) in `a_lower_vals`.
    #[must_use]
    pub fn find_a_slot(&self, row: usize, col: usize) -> Option<usize> {
        if col >= self.dim || row >= self.dim || row < col {
            return None;
        }
        let start = self.a_col_ptr[col];
        let end = self.a_col_ptr[col + 1];
        let off = self.a_row_idx[start..end].binary_search(&row).ok()?;
        Some(start + off)
    }

    /// Look up the slot index of `(row, col)` (`row >= col`) in `l_vals` / `z_vals`.
    #[must_use]
    pub fn find_l_slot(&self, row: usize, col: usize) -> Option<usize> {
        if col >= self.dim || row >= self.dim || row < col {
            return None;
        }
        let start = self.l_col_ptr[col];
        let end = self.l_col_ptr[col + 1];
        let off = self.l_row_idx[start..end].binary_search(&row).ok()?;
        Some(start + off)
    }

    /// Exact cached lower half-bandwidth `max_{(row, col) in L} (row - col)`.
    #[inline]
    #[must_use]
    pub const fn lower_bandwidth(&self) -> usize {
        self.max_lower_bandwidth
    }

    /// Returns `true` iff every nonzero of `L` lies within lower half-bandwidth `bandwidth`
    /// (`row - col <= bandwidth`), validated at construction via `v09_banded_lower_slot_valid`
    /// and queried in `O(1)` time.
    #[inline]
    #[must_use]
    pub fn is_banded(&self, bandwidth: usize) -> bool {
        u32::try_from(bandwidth).is_ok() && self.max_lower_bandwidth <= bandwidth
    }

    /// Returns `true` iff this plan has canonical zero-fill tridiagonal layout.
    #[inline]
    #[must_use]
    pub const fn is_tridiagonal_canonical(&self) -> bool {
        self.is_tridiagonal_canonical
    }

    /// Validate an arrowhead leaf/hub block partition `[0, leaf_count)` vs
    /// `[leaf_count, total_dim)` via `v09_arrowhead_blocks_disjoint`.
    #[must_use]
    pub fn arrowhead_partition_valid(
        leaf_count: usize,
        hub_count: usize,
        total_dim: usize,
        max_hub: usize,
    ) -> bool {
        let (Ok(l), Ok(h), Ok(t), Ok(m)) = (
            u32::try_from(leaf_count),
            u32::try_from(hub_count),
            u32::try_from(total_dim),
            u32::try_from(max_hub),
        ) else {
            return false;
        };
        v09_arrowhead_blocks_disjoint(l, h, t, m) == 1
    }

    /// Zero-indirection `O(dim)` tridiagonal Cholesky fast path.
    fn factor_llt_tridiag(&self, a_lower_vals: &[f64], l: &mut [f64]) -> Option<f64> {
        let mut prev_e = 0.0_f64;
        let mut half_log_det = 0.0_f64;
        for k in 0..self.dim {
            let idx = 2 * k;
            let piv = a_lower_vals[idx] - prev_e * prev_e;
            if !(piv > 0.0) || !piv.is_finite() {
                return None;
            }
            let l_kk = piv.sqrt();
            if !(l_kk > 0.0) || !l_kk.is_finite() {
                return None;
            }
            l[idx] = l_kk;
            half_log_det += l_kk.ln();
            if k + 1 < self.dim {
                let e_k = a_lower_vals[idx + 1] / l_kk;
                if !e_k.is_finite() {
                    return None;
                }
                l[idx + 1] = e_k;
                prev_e = e_k;
            }
        }
        let log_det = 2.0 * half_log_det;
        log_det.is_finite().then_some(log_det)
    }

    /// Pure-Rust numeric left-looking simplicial Cholesky factorization `H = L L^T` into
    /// `l_vals[..l_nnz]` using caller-owned `work[..dim]` scratch (zero linear scans, zero
    /// heap allocations).
    #[must_use]
    pub fn factor_llt_with_work(
        &self,
        a_lower_vals: &[f64],
        l_vals: &mut [f64],
        work: &mut [f64],
    ) -> Option<f64> {
        let a_nnz = self.a_nnz();
        let l_nnz = self.l_nnz();
        if a_lower_vals.len() < a_nnz || l_vals.len() < l_nnz || work.len() < self.dim {
            return None;
        }
        if !simd::all_finite(&a_lower_vals[..a_nnz]) {
            return None;
        }
        let l = &mut l_vals[..l_nnz];
        if self.is_tridiagonal_canonical {
            return self.factor_llt_tridiag(a_lower_vals, l);
        }

        let w = &mut work[..self.dim];
        w.fill(0.0);
        let mut half_log_det = 0.0_f64;

        for j in 0..self.dim {
            // 1. Scatter column `j` of lower-triangular `A` into `w`.
            for p in self.a_col_ptr[j]..self.a_col_ptr[j + 1] {
                w[self.a_row_idx[p]] = a_lower_vals[p];
            }

            // 2. Subtract rank-1 updates from every column `k < j` with `L_{j, k} != 0` via
            //    precomputed CSR row pointers (O(1) lookup, zero linear scans).
            for idx in self.l_row_ptr[j]..self.l_row_ptr[j + 1] {
                let k = self.l_row_col[idx];
                let pos_jk = self.l_row_pos[idx];
                let l_jk = l[pos_jk];
                let k_end = self.l_col_ptr[k + 1];
                for p in pos_jk..k_end {
                    w[self.l_row_idx[p]] -= l[p] * l_jk;
                }
            }

            // 3. Extract pivot, scale column `j` of `L`, and reset touched `w` entries to 0.0.
            let j_start = self.l_col_ptr[j];
            let j_end = self.l_col_ptr[j + 1];
            let piv = w[j];
            w[j] = 0.0;
            if !(piv > 0.0) || !piv.is_finite() {
                for &r in &self.l_row_idx[(j_start + 1)..j_end] {
                    w[r] = 0.0;
                }
                return None;
            }
            let l_jj = piv.sqrt();
            if !(l_jj > 0.0) || !l_jj.is_finite() {
                for &r in &self.l_row_idx[(j_start + 1)..j_end] {
                    w[r] = 0.0;
                }
                return None;
            }
            l[j_start] = l_jj;
            half_log_det += l_jj.ln();

            let inv_l_jj = l_jj.recip();
            for p in (j_start + 1)..j_end {
                let r = self.l_row_idx[p];
                let v = w[r] * inv_l_jj;
                w[r] = 0.0;
                if !v.is_finite() {
                    for &rem_r in &self.l_row_idx[(p + 1)..j_end] {
                        w[rem_r] = 0.0;
                    }
                    return None;
                }
                l[p] = v;
            }
        }

        let log_det = 2.0 * half_log_det;
        log_det.is_finite().then_some(log_det)
    }

    /// Pure-Rust numeric simplicial Cholesky factorization `H = L L^T` into `l_vals[..l_nnz]`.
    ///
    /// Returns `Some(log_det_h)` where `log_det_h = 2 * sum_j ln(L_{jj})`, or `None` if `H` is
    /// not strictly positive definite or buffers are undersized. Zero steady-state heap
    /// allocations (uses thread-local scatter scratch on non-tridiagonal plans).
    #[must_use]
    pub fn factor_llt_into(&self, a_lower_vals: &[f64], l_vals: &mut [f64]) -> Option<f64> {
        let a_nnz = self.a_nnz();
        let l_nnz = self.l_nnz();
        if a_lower_vals.len() < a_nnz || l_vals.len() < l_nnz {
            return None;
        }
        if !simd::all_finite(&a_lower_vals[..a_nnz]) {
            return None;
        }
        if self.is_tridiagonal_canonical {
            return self.factor_llt_tridiag(a_lower_vals, &mut l_vals[..l_nnz]);
        }
        with_llt_work(self.dim, |work| {
            self.factor_llt_with_work(a_lower_vals, l_vals, work)
        })
    }

    /// Solve `L y = rhs` in place using lower-triangular CSC factor `l_vals`.
    #[must_use]
    pub fn solve_lower_in_place(&self, l_vals: &[f64], rhs: &mut [f64]) -> bool {
        if l_vals.len() < self.l_nnz() || rhs.len() < self.dim {
            return false;
        }
        if self.is_tridiagonal_canonical {
            let l0 = l_vals[0];
            if !(l0 > 0.0) || !l0.is_finite() {
                return false;
            }
            let mut prev = rhs[0] / l0;
            if !prev.is_finite() {
                return false;
            }
            rhs[0] = prev;
            for j in 1..self.dim {
                let idx = 2 * j;
                let l_jj = l_vals[idx];
                if !(l_jj > 0.0) || !l_jj.is_finite() {
                    return false;
                }
                let y_j = (rhs[j] - l_vals[idx - 1] * prev) / l_jj;
                if !y_j.is_finite() {
                    return false;
                }
                rhs[j] = y_j;
                prev = y_j;
            }
            return true;
        }
        for j in 0..self.dim {
            let start = self.l_col_ptr[j];
            let end = self.l_col_ptr[j + 1];
            let l_jj = l_vals[start];
            if !(l_jj > 0.0) || !l_jj.is_finite() {
                return false;
            }
            let y_j = rhs[j] / l_jj;
            if !y_j.is_finite() {
                return false;
            }
            rhs[j] = y_j;
            for p in (start + 1)..end {
                rhs[self.l_row_idx[p]] -= l_vals[p] * y_j;
            }
        }
        simd::all_finite(&rhs[..self.dim])
    }

    /// Solve `L^T x = rhs` in place using lower-triangular CSC factor `l_vals`.
    #[must_use]
    pub fn solve_lower_transpose_in_place(&self, l_vals: &[f64], rhs: &mut [f64]) -> bool {
        if l_vals.len() < self.l_nnz() || rhs.len() < self.dim {
            return false;
        }
        if self.is_tridiagonal_canonical {
            let last = self.dim - 1;
            let l_last = l_vals[2 * last];
            if !(l_last > 0.0) || !l_last.is_finite() {
                return false;
            }
            let mut next = rhs[last] / l_last;
            if !next.is_finite() {
                return false;
            }
            rhs[last] = next;
            for j in (0..last).rev() {
                let idx = 2 * j;
                let l_jj = l_vals[idx];
                if !(l_jj > 0.0) || !l_jj.is_finite() {
                    return false;
                }
                let x_j = (rhs[j] - l_vals[idx + 1] * next) / l_jj;
                if !x_j.is_finite() {
                    return false;
                }
                rhs[j] = x_j;
                next = x_j;
            }
            return true;
        }
        for j in (0..self.dim).rev() {
            let start = self.l_col_ptr[j];
            let end = self.l_col_ptr[j + 1];
            let mut s = rhs[j];
            for p in (start + 1)..end {
                s -= l_vals[p] * rhs[self.l_row_idx[p]];
            }
            let l_jj = l_vals[start];
            if !(l_jj > 0.0) || !l_jj.is_finite() {
                return false;
            }
            let x_j = s / l_jj;
            if !x_j.is_finite() {
                return false;
            }
            rhs[j] = x_j;
        }
        simd::all_finite(&rhs[..self.dim])
    }

    /// Multiply `out = L^T x` using lower-triangular CSC factor `l_vals`.
    #[must_use]
    pub fn mul_lower_transpose(&self, l_vals: &[f64], x: &[f64], out: &mut [f64]) -> bool {
        if l_vals.len() < self.l_nnz() || x.len() < self.dim || out.len() < self.dim {
            return false;
        }
        if !simd::all_finite(&l_vals[..self.l_nnz()]) || !simd::all_finite(&x[..self.dim]) {
            return false;
        }
        if self.is_tridiagonal_canonical {
            let last = self.dim - 1;
            for j in 0..last {
                let idx = 2 * j;
                let acc = l_vals[idx] * x[j] + l_vals[idx + 1] * x[j + 1];
                if !acc.is_finite() {
                    return false;
                }
                out[j] = acc;
            }
            let acc_last = l_vals[2 * last] * x[last];
            if !acc_last.is_finite() {
                return false;
            }
            out[last] = acc_last;
            return true;
        }
        for j in 0..self.dim {
            let start = self.l_col_ptr[j];
            let end = self.l_col_ptr[j + 1];
            let mut acc = 0.0_f64;
            for p in start..end {
                acc += l_vals[p] * x[self.l_row_idx[p]];
            }
            if !acc.is_finite() {
                return false;
            }
            out[j] = acc;
        }
        true
    }

    /// Solve `H x = rhs` (`L L^T x = rhs`) into `out[..dim]`.
    #[must_use]
    pub fn solve_spd_into(&self, l_vals: &[f64], rhs: &[f64], out: &mut [f64]) -> bool {
        if rhs.len() < self.dim || out.len() < self.dim {
            return false;
        }
        out[..self.dim].copy_from_slice(&rhs[..self.dim]);
        self.solve_lower_in_place(l_vals, out) && self.solve_lower_transpose_in_place(l_vals, out)
    }

    /// Compute the exact Takahashi selected inverse `Z = H^{-1}` on `L`'s sparsity pattern.
    #[must_use]
    pub fn selected_inverse_into(&self, l_vals: &[f64], z_vals: &mut [f64]) -> bool {
        if self.is_tridiagonal_canonical {
            let l_nnz = self.l_nnz();
            if l_vals.len() < l_nnz || z_vals.len() < l_nnz {
                return false;
            }
            let last = self.dim - 1;
            let d_last = l_vals[2 * last];
            if !(d_last > 0.0) || !d_last.is_finite() {
                return false;
            }
            let inv_last = d_last.recip();
            let mut z_next = inv_last * inv_last;
            if !z_next.is_finite() || !(z_next > 0.0) {
                return false;
            }
            z_vals[2 * last] = z_next;
            for k in (0..last).rev() {
                let idx = 2 * k;
                let d_k = l_vals[idx];
                if !(d_k > 0.0) || !d_k.is_finite() {
                    return false;
                }
                let inv_d = d_k.recip();
                let e_k = l_vals[idx + 1];
                let z_sub = -inv_d * (z_next * e_k);
                if !z_sub.is_finite() {
                    return false;
                }
                let z_diag = inv_d * (inv_d - e_k * z_sub);
                if !z_diag.is_finite() || !(z_diag > 0.0) {
                    return false;
                }
                z_vals[idx + 1] = z_sub;
                z_vals[idx] = z_diag;
                z_next = z_diag;
            }
            return true;
        }
        takahashi_selected_inverse_validated(
            self.dim,
            &self.l_col_ptr,
            &self.l_row_idx,
            l_vals,
            z_vals,
        )
    }

    /// Evaluate the exact canonical Gaussian log-marginal integral into caller-owned slices
    /// (zero heap allocations; derivative of `logMarginal` proved in
    /// `Cascade.Transforms.DynamicBlock.dynamicBlock_logMarginal_deriv` and Gaussian integral
    /// normalization `(b/2) ln(2π)` via `Normalization.lean`'s `integral_exp_neg_mul_sqn` /
    /// `lintegral_comp_affine`):
    ///
    /// `log ∫ exp(h^T w - 1/2 w^T H w) dw = 1/2 h^T H^{-1} h - 1/2 log det(H) + (b/2) ln(2π)`.
    ///
    /// Populates `l_vals_out[..l_nnz]` (`H = L L^T`) and `w_star_out[..dim]` (`w* = H^{-1} h`).
    #[must_use]
    pub fn log_marginal_forward_into_slices(
        &self,
        a_lower_vals: &[f64],
        linear_h: &[f64],
        l_vals_out: &mut [f64],
        w_star_out: &mut [f64],
    ) -> Option<f64> {
        if linear_h.len() < self.dim
            || l_vals_out.len() < self.l_nnz()
            || w_star_out.len() < self.dim
            || !simd::all_finite(&linear_h[..self.dim])
        {
            return None;
        }
        let log_det = self.factor_llt_into(a_lower_vals, l_vals_out)?;
        if !self.solve_spd_into(l_vals_out, linear_h, w_star_out) {
            return None;
        }
        let mut quad = 0.0_f64;
        for i in 0..self.dim {
            quad += linear_h[i] * w_star_out[i];
        }
        let lp = 0.5 * quad - 0.5 * log_det + (self.dim as f64) * HALF_LN_2PI;
        if lp.is_finite() { Some(lp) } else { None }
    }

    /// Zero-allocation reverse-mode VJP of [`Self::log_marginal_forward_into_slices`] from
    /// cached `(l_vals, w_star)` using [`takahashi_selected_inverse`]
    /// (`Cascade.Transforms.DynamicBlock.dynamicBlock_logMarginal_deriv` +
    /// `Cascade.Transforms.TakahashiSelectedInverse.trace_mul_eq_sum_support`):
    ///
    /// - `d_linear_h_out[i] += adj * w*_i`
    /// - `d_a_lower_out[p]  += adj * (-0.5 * weight_p * (Z_{rc} + w*_r * w*_c))`
    ///
    /// where `weight_p = 1.0` on the diagonal (`r == c`) and `2.0` on strictly lower entries
    /// (`r > c`). Uses `z_vals_scratch[..l_nnz]` as caller-owned scratch.
    #[must_use]
    pub fn log_marginal_vjp_from_l_into_slices(
        &self,
        l_vals: &[f64],
        w_star: &[f64],
        adj: f64,
        z_vals_scratch: &mut [f64],
        d_a_lower_out: &mut [f64],
        d_linear_h_out: &mut [f64],
    ) -> bool {
        let a_nnz = self.a_nnz();
        let l_nnz = self.l_nnz();
        if !adj.is_finite()
            || l_vals.len() < l_nnz
            || w_star.len() < self.dim
            || z_vals_scratch.len() < l_nnz
            || d_a_lower_out.len() < a_nnz
            || d_linear_h_out.len() < self.dim
        {
            return false;
        }
        if !simd::all_finite(&l_vals[..l_nnz]) || !simd::all_finite(&w_star[..self.dim]) {
            return false;
        }
        if !self.selected_inverse_into(l_vals, z_vals_scratch) {
            return false;
        }

        for i in 0..self.dim {
            d_linear_h_out[i] += adj * w_star[i];
        }

        for col in 0..self.dim {
            let w_c = w_star[col];
            for p in self.a_col_ptr[col]..self.a_col_ptr[col + 1] {
                let row = self.a_row_idx[p];
                let z_rc = z_vals_scratch[self.a_to_l_pos[p]];
                let factor = if self.a_is_offdiag[p] { -1.0 } else { -0.5 };
                d_a_lower_out[p] += adj * factor * (z_rc + w_star[row] * w_c);
            }
        }

        simd::all_finite(&d_a_lower_out[..a_nnz]) && simd::all_finite(&d_linear_h_out[..self.dim])
    }

    /// Exact conditional posterior draw `x | θ ~ N(w*, H^{-1})` from pre-factored `L`
    /// (`H = L L^T`) and conditional mode `w* = H^{-1} h`:
    ///
    /// Solves `L^T δ = z` (`z ~ N(0, I)`) and writes `x_out[i] = w*[i] + δ[i]`, equivalently
    /// `L^T x = L^T w* + z`. Zero heap allocations.
    #[must_use]
    pub fn sample_conditional_from_l(
        &self,
        l_vals: &[f64],
        w_star: &[f64],
        z_std_normal: &[f64],
        x_out: &mut [f64],
    ) -> bool {
        if l_vals.len() < self.l_nnz()
            || w_star.len() < self.dim
            || z_std_normal.len() < self.dim
            || x_out.len() < self.dim
        {
            return false;
        }
        if !simd::all_finite(&w_star[..self.dim]) || !simd::all_finite(&z_std_normal[..self.dim]) {
            return false;
        }
        x_out[..self.dim].copy_from_slice(&z_std_normal[..self.dim]);
        if !self.solve_lower_transpose_in_place(l_vals, x_out) {
            return false;
        }
        for i in 0..self.dim {
            x_out[i] += w_star[i];
        }
        simd::all_finite(&x_out[..self.dim])
    }

    /// Factor `H = L L^T`, solve `w* = H^{-1} h`, and draw an exact conditional sample
    /// `x = w* + L^{-T} z ~ N(H^{-1} h, H^{-1})` into `x_out[..dim]`.
    ///
    /// Returns `Some(log_det_h)` on success, or `None` if `H` is not SPD or inputs are non-finite.
    #[must_use]
    pub fn sample_conditional(
        &self,
        a_lower_vals: &[f64],
        linear_h: &[f64],
        z_std_normal: &[f64],
        ws: &mut SparseGaussianWorkspace,
        x_out: &mut [f64],
    ) -> Option<f64> {
        if linear_h.len() < self.dim
            || z_std_normal.len() < self.dim
            || x_out.len() < self.dim
            || !simd::all_finite(&linear_h[..self.dim])
        {
            return None;
        }
        ws.ensure_for(self);
        let log_det = self.factor_llt_with_work(a_lower_vals, &mut ws.l_vals, &mut ws.work)?;
        if !self.solve_spd_into(&ws.l_vals, linear_h, &mut ws.w_star) {
            return None;
        }
        if !self.sample_conditional_from_l(&ws.l_vals, &ws.w_star, z_std_normal, x_out) {
            return None;
        }
        Some(log_det)
    }

    /// Evaluate the exact canonical Gaussian log-marginal integral:
    ///
    /// `log ∫ exp(h^T w - 1/2 w^T H w) dw = 1/2 h^T H^{-1} h - 1/2 log det(H) + (b/2) ln(2π)`.
    ///
    /// Populates `ws.l_vals` and `ws.w_star = H^{-1} h`.
    #[must_use]
    pub fn log_marginal(
        &self,
        a_lower_vals: &[f64],
        linear_h: &[f64],
        ws: &mut SparseGaussianWorkspace,
    ) -> Option<f64> {
        if linear_h.len() < self.dim || !simd::all_finite(&linear_h[..self.dim]) {
            return None;
        }
        ws.ensure_for(self);
        let log_det = self.factor_llt_with_work(a_lower_vals, &mut ws.l_vals, &mut ws.work)?;
        if !self.solve_spd_into(&ws.l_vals, linear_h, &mut ws.w_star) {
            return None;
        }
        let quad = simd::dot(&linear_h[..self.dim], &ws.w_star[..self.dim]);
        let lp = 0.5 * quad - 0.5 * log_det + (self.dim as f64) * HALF_LN_2PI;
        lp.is_finite().then_some(lp)
    }

    /// Evaluate [`Self::log_marginal`] and accumulate its exact reverse-mode VJP into
    /// `d_a_lower_out[..a_nnz]` and `d_linear_h_out[..dim]` using [`takahashi_selected_inverse`]:
    ///
    /// - `d_linear_h_out[i] += adj * w*_i`
    /// - `d_a_lower_out[p]  += adj * (-0.5 * weight_p * (Z_{rc} + w*_r * w*_c))`
    ///
    /// where `weight_p = 1.0` on the diagonal (`r == c`) and `2.0` on strictly lower entries
    /// (`r > c`, because symmetric entry `a_p` populates both `H_{rc}` and `H_{cr}`).
    #[must_use]
    pub fn log_marginal_vjp(
        &self,
        a_lower_vals: &[f64],
        linear_h: &[f64],
        adj: f64,
        ws: &mut SparseGaussianWorkspace,
        d_a_lower_out: &mut [f64],
        d_linear_h_out: &mut [f64],
    ) -> Option<f64> {
        let lp = self.log_marginal(a_lower_vals, linear_h, ws)?;
        if self.log_marginal_vjp_from_l_into_slices(
            &ws.l_vals,
            &ws.w_star,
            adj,
            &mut ws.z_vals,
            d_a_lower_out,
            d_linear_h_out,
        ) {
            Some(lp)
        } else {
            None
        }
    }

    /// Zero-indirection `O(dim)` tridiagonal Cholesky reverse-mode VJP fast path.
    fn factor_llt_vjp_tridiag(
        &self,
        l_vals: &[f64],
        s: &mut [f64],
        d_a_lower_out: &mut [f64],
    ) -> bool {
        let a_nnz = self.a_nnz();
        for k in (0..self.dim).rev() {
            let idx = 2 * k;
            let l_kk = l_vals[idx];
            if !(l_kk > 0.0) || !l_kk.is_finite() {
                return false;
            }
            let inv_l_kk = l_kk.recip();
            let mut s_diag = s[idx];
            if k + 1 < self.dim {
                let sp = s[idx + 1];
                s_diag -= sp * l_vals[idx + 1] * inv_l_kk;
                s[idx + 1] = sp * inv_l_kk;
            }
            let g_w = 0.5 * s_diag * inv_l_kk;
            s[idx] = g_w;
            if k > 0 {
                s[idx - 1] -= 2.0 * g_w * l_vals[idx - 1];
            }
        }
        for k in 0..a_nnz {
            d_a_lower_out[k] += s[k];
        }
        simd::all_finite(&d_a_lower_out[..a_nnz])
    }

    /// Exact reverse-mode VJP of simplicial Cholesky `A = L L^T` in place on `s_buf[..l_nnz]`
    /// using caller-owned `work[..dim]` scratch (zero linear scans, zero heap allocations).
    #[must_use]
    pub fn factor_llt_vjp_with_work(
        &self,
        l_vals: &[f64],
        s_buf: &mut [f64],
        work: &mut [f64],
        d_a_lower_out: &mut [f64],
    ) -> bool {
        let a_nnz = self.a_nnz();
        let l_nnz = self.l_nnz();
        if l_vals.len() < l_nnz
            || s_buf.len() < l_nnz
            || work.len() < self.dim
            || d_a_lower_out.len() < a_nnz
        {
            return false;
        }
        if !simd::all_finite(&l_vals[..l_nnz]) || !simd::all_finite(&s_buf[..l_nnz]) {
            return false;
        }
        let s = &mut s_buf[..l_nnz];
        if self.is_tridiagonal_canonical {
            return self.factor_llt_vjp_tridiag(l_vals, s, d_a_lower_out);
        }

        let w = &mut work[..self.dim];
        w.fill(0.0);

        // Reverse of left-looking Cholesky in descending column order `j = dim - 1 .. 0`.
        for j in (0..self.dim).rev() {
            let j_start = self.l_col_ptr[j];
            let j_end = self.l_col_ptr[j + 1];
            let l_jj = l_vals[j_start];
            if !(l_jj > 0.0) || !l_jj.is_finite() {
                return false;
            }

            let inv_l_jj = l_jj.recip();
            let mut s_diag = s[j_start];
            for p in (j_start + 1)..j_end {
                let sp = s[p];
                s_diag -= sp * l_vals[p] * inv_l_jj;
                let g = sp * inv_l_jj;
                s[p] = g;
                w[self.l_row_idx[p]] = g;
            }
            let g_diag = 0.5 * s_diag * inv_l_jj;
            s[j_start] = g_diag;
            w[j] = g_diag;

            for idx in self.l_row_ptr[j]..self.l_row_ptr[j + 1] {
                let k = self.l_row_col[idx];
                let pos_jk = self.l_row_pos[idx];
                let l_jk = l_vals[pos_jk];
                let k_end = self.l_col_ptr[k + 1];
                let mut d_ljk = 2.0 * g_diag * l_jk;
                for p in (pos_jk + 1)..k_end {
                    let g = w[self.l_row_idx[p]];
                    s[p] -= g * l_jk;
                    d_ljk += g * l_vals[p];
                }
                s[pos_jk] -= d_ljk;
            }

            for &r in &self.l_row_idx[j_start..j_end] {
                w[r] = 0.0;
            }
        }

        for k in 0..a_nnz {
            d_a_lower_out[k] += s[self.a_to_l_pos[k]];
        }
        simd::all_finite(&d_a_lower_out[..a_nnz])
    }

    /// Exact reverse-mode VJP of simplicial Cholesky `A = L L^T` in place on `s_buf[..l_nnz]`.
    ///
    /// On entry, `s_buf[..l_nnz]` holds the upstream adjoints `∂f/∂L` on `L`'s lower-CSC pattern.
    /// On return, `s_buf[..l_nnz]` is overwritten with intermediate adjoints and `d_a_lower_out[k]`
    /// is incremented by `∂f/∂a_lower[k]` for each stored lower-triangular input entry `k`
    /// (treating each off-diagonal `a_lower[k]` as symmetric across `(r, c)` and `(c, r)`).
    ///
    /// Zero steady-state heap allocations; returns `false` if buffers are undersized or any pivot /
    /// value is non-positive or non-finite.
    #[must_use]
    pub fn factor_llt_vjp_in_place(
        &self,
        l_vals: &[f64],
        s_buf: &mut [f64],
        d_a_lower_out: &mut [f64],
    ) -> bool {
        let a_nnz = self.a_nnz();
        let l_nnz = self.l_nnz();
        if l_vals.len() < l_nnz || s_buf.len() < l_nnz || d_a_lower_out.len() < a_nnz {
            return false;
        }
        if !simd::all_finite(&l_vals[..l_nnz]) || !simd::all_finite(&s_buf[..l_nnz]) {
            return false;
        }
        if self.is_tridiagonal_canonical {
            return self.factor_llt_vjp_tridiag(l_vals, &mut s_buf[..l_nnz], d_a_lower_out);
        }
        with_llt_work(self.dim, |work| {
            self.factor_llt_vjp_with_work(l_vals, s_buf, work, d_a_lower_out)
        })
    }

    /// Exact reverse-mode VJP of [`Self::factor_llt_into`], copying `d_l_vals[..l_nnz]` into
    /// scratch `s_buf[..l_nnz]` and accumulating into `d_a_lower_out[..a_nnz]`.
    #[must_use]
    pub fn factor_llt_vjp_into(
        &self,
        l_vals: &[f64],
        d_l_vals: &[f64],
        s_buf: &mut [f64],
        d_a_lower_out: &mut [f64],
    ) -> bool {
        let l_nnz = self.l_nnz();
        if d_l_vals.len() < l_nnz || s_buf.len() < l_nnz {
            return false;
        }
        s_buf[..l_nnz].copy_from_slice(&d_l_vals[..l_nnz]);
        self.factor_llt_vjp_in_place(l_vals, s_buf, d_a_lower_out)
    }

    /// Exact sparse triangular transport from a pre-factored lower-triangular CSC factor `L`:
    ///
    /// `x = L^{-T} (v + u)`, with exact log-Jacobian `log |det dx/du| = -∑_{i=0}^{n-1} ln(L_{ii})`
    /// (formally proved in `Cascade.Transforms.SparseGaussian.map_backSolve_joint`).
    ///
    /// Returns `None` (fail-closed) if any buffer is undersized, any input/output is non-finite,
    /// any CSC span fails `v09_csc_col_span_valid`, or any diagonal `L_{ii} <= 0`.
    #[must_use]
    pub fn transport_from_l(
        &self,
        l_vals: &[f64],
        v: &[f64],
        u: &[f64],
        x_out: &mut [f64],
    ) -> Option<f64> {
        let l_nnz = self.l_nnz();
        if l_vals.len() < l_nnz
            || v.len() < self.dim
            || u.len() < self.dim
            || x_out.len() < self.dim
        {
            return None;
        }
        if !simd::all_finite(&l_vals[..l_nnz])
            || !simd::all_finite(&v[..self.dim])
            || !simd::all_finite(&u[..self.dim])
        {
            return None;
        }
        let mut sum_log_diag = 0.0_f64;
        for j in 0..self.dim {
            let start = self.l_col_ptr[j];
            let l_jj = l_vals[start];
            if !(l_jj > 0.0) || !l_jj.is_finite() {
                return None;
            }
            sum_log_diag += l_jj.ln();
            x_out[j] = v[j] + u[j];
        }
        if !self.solve_lower_transpose_in_place(l_vals, x_out) {
            return None;
        }
        let log_jac = -sum_log_diag;
        if log_jac.is_finite() {
            Some(log_jac)
        } else {
            None
        }
    }

    /// Exact inverse of [`Self::transport_from_l`]: given `(L, v, x)`, computes
    /// `u = L^T x - v` into `u_out[..dim]` and returns the forward log-Jacobian
    /// `-∑_{i=0}^{n-1} ln(L_{ii})`.
    #[must_use]
    pub fn inverse_transport_from_l(
        &self,
        l_vals: &[f64],
        v: &[f64],
        x: &[f64],
        u_out: &mut [f64],
    ) -> Option<f64> {
        let l_nnz = self.l_nnz();
        if l_vals.len() < l_nnz
            || v.len() < self.dim
            || x.len() < self.dim
            || u_out.len() < self.dim
        {
            return None;
        }
        if !simd::all_finite(&l_vals[..l_nnz])
            || !simd::all_finite(&v[..self.dim])
            || !simd::all_finite(&x[..self.dim])
        {
            return None;
        }
        let mut sum_log_diag = 0.0_f64;
        for j in 0..self.dim {
            let start = self.l_col_ptr[j];
            let end = self.l_col_ptr[j + 1];
            let l_jj = l_vals[start];
            if !(l_jj > 0.0) || !l_jj.is_finite() {
                return None;
            }
            sum_log_diag += l_jj.ln();
            let mut acc = 0.0_f64;
            for p in start..end {
                acc += l_vals[p] * x[self.l_row_idx[p]];
            }
            let uj = acc - v[j];
            if !uj.is_finite() {
                return None;
            }
            u_out[j] = uj;
        }
        let log_jac = -sum_log_diag;
        if log_jac.is_finite() {
            Some(log_jac)
        } else {
            None
        }
    }

    /// Zero-allocation forward pass of [`Self::transport`] writing `L` into `l_vals_out[..l_nnz]`
    /// and `x = L^{-T} (v + u)` into `x_out[..dim]`, returning exact log-Jacobian
    /// `-∑_{i=0}^{n-1} ln(L_{ii})`.
    #[must_use]
    pub fn transport_forward_into_slices(
        &self,
        a_lower_vals: &[f64],
        v: &[f64],
        u: &[f64],
        l_vals_out: &mut [f64],
        x_out: &mut [f64],
    ) -> Option<f64> {
        if v.len() < self.dim
            || u.len() < self.dim
            || x_out.len() < self.dim
            || !simd::all_finite(&v[..self.dim])
            || !simd::all_finite(&u[..self.dim])
        {
            return None;
        }
        let log_det = self.factor_llt_into(a_lower_vals, l_vals_out)?;
        for i in 0..self.dim {
            x_out[i] = v[i] + u[i];
        }
        if !self.solve_lower_transpose_in_place(l_vals_out, x_out) {
            return None;
        }
        let log_jac = -0.5 * log_det;
        if log_jac.is_finite() {
            Some(log_jac)
        } else {
            None
        }
    }

    /// Factor `Q = L L^T` into `ws.l_vals`, solve `x = L^{-T} (v + u)` into `x_out[..dim]`, and
    /// return exact log-Jacobian `-∑_{i=0}^{n-1} ln(L_{ii})`.
    #[must_use]
    pub fn transport(
        &self,
        a_lower_vals: &[f64],
        v: &[f64],
        u: &[f64],
        ws: &mut SparseGaussianWorkspace,
        x_out: &mut [f64],
    ) -> Option<f64> {
        if v.len() < self.dim
            || u.len() < self.dim
            || x_out.len() < self.dim
            || !simd::all_finite(&v[..self.dim])
            || !simd::all_finite(&u[..self.dim])
        {
            return None;
        }
        ws.ensure_for(self);
        let log_det = self.factor_llt_with_work(a_lower_vals, &mut ws.l_vals, &mut ws.work)?;
        for i in 0..self.dim {
            x_out[i] = v[i] + u[i];
        }
        if !self.solve_lower_transpose_in_place(&ws.l_vals, x_out) {
            return None;
        }
        let log_jac = -0.5 * log_det;
        log_jac.is_finite().then_some(log_jac)
    }

    /// Exact reverse-mode VJP of [`Self::transport_from_l`] with respect to `(l_vals, v, u)`.
    ///
    /// Given cached primal factor `l_vals`, primal output `x = L^{-T}(v + u)`, and upstream
    /// adjoints `(g_x, g_log_jac)`, accumulates:
    /// - `w = L^{-1} g_x` (stored in `w_buf[..dim]`, zero heap allocations)
    /// - `d_v_out[j] += w[j]`
    /// - `d_u_out[j] += w[j]`
    /// - `d_l_out[p] += -w[j] * x[row_idx[p]]` (plus `-g_log_jac / L_{jj}` on diagonals `row == j`)
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn transport_from_l_vjp(
        &self,
        l_vals: &[f64],
        x: &[f64],
        g_x: &[f64],
        g_log_jac: f64,
        w_buf: &mut [f64],
        d_l_out: &mut [f64],
        d_v_out: &mut [f64],
        d_u_out: &mut [f64],
    ) -> bool {
        let l_nnz = self.l_nnz();
        if !g_log_jac.is_finite()
            || l_vals.len() < l_nnz
            || x.len() < self.dim
            || g_x.len() < self.dim
            || w_buf.len() < self.dim
            || d_l_out.len() < l_nnz
            || d_v_out.len() < self.dim
            || d_u_out.len() < self.dim
        {
            return false;
        }
        if !simd::all_finite(&l_vals[..l_nnz])
            || !simd::all_finite(&x[..self.dim])
            || !simd::all_finite(&g_x[..self.dim])
        {
            return false;
        }

        w_buf[..self.dim].copy_from_slice(&g_x[..self.dim]);
        if !self.solve_lower_in_place(l_vals, w_buf) {
            return false;
        }

        if self.is_tridiagonal_canonical {
            let last = self.dim - 1;
            for j in 0..self.dim {
                let w_j = w_buf[j];
                d_v_out[j] += w_j;
                d_u_out[j] += w_j;

                let idx = 2 * j;
                let l_jj = l_vals[idx];
                if !(l_jj > 0.0) || !l_jj.is_finite() {
                    return false;
                }
                d_l_out[idx] += -w_j * x[j] - g_log_jac / l_jj;
                if j < last {
                    d_l_out[idx + 1] += -w_j * x[j + 1];
                }
            }
        } else {
            for j in 0..self.dim {
                let w_j = w_buf[j];
                d_v_out[j] += w_j;
                d_u_out[j] += w_j;

                let start = self.l_col_ptr[j];
                let end = self.l_col_ptr[j + 1];
                let l_jj = l_vals[start];
                if !(l_jj > 0.0) || !l_jj.is_finite() {
                    return false;
                }
                d_l_out[start] += -w_j * x[j] - g_log_jac / l_jj;
                for p in (start + 1)..end {
                    let row = self.l_row_idx[p];
                    d_l_out[p] += -w_j * x[row];
                }
            }
        }

        simd::all_finite(&d_l_out[..l_nnz])
            && simd::all_finite(&d_v_out[..self.dim])
            && simd::all_finite(&d_u_out[..self.dim])
    }

    /// Zero-allocation reverse-mode VJP of [`Self::transport`] from cached `(l_vals, x)`
    /// back through sparse Cholesky into `(d_a_lower_out, d_v_out, d_u_out)`.
    ///
    /// Uses `s_buf[..l_nnz]` and `w_buf[..dim]` as caller-owned scratch.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn transport_vjp_from_l_into_slices(
        &self,
        l_vals: &[f64],
        x: &[f64],
        g_x: &[f64],
        g_log_jac: f64,
        s_buf: &mut [f64],
        w_buf: &mut [f64],
        d_a_lower_out: &mut [f64],
        d_v_out: &mut [f64],
        d_u_out: &mut [f64],
    ) -> bool {
        let l_nnz = self.l_nnz();
        if s_buf.len() < l_nnz {
            return false;
        }
        s_buf[..l_nnz].fill(0.0);
        if !self.transport_from_l_vjp(l_vals, x, g_x, g_log_jac, w_buf, s_buf, d_v_out, d_u_out) {
            return false;
        }
        self.factor_llt_vjp_in_place(l_vals, s_buf, d_a_lower_out)
    }

    /// Evaluate [`Self::transport`] and accumulate its exact reverse-mode VJP with respect to
    /// `(a_lower_vals, v, u)` into `(d_a_lower_out, d_v_out, d_u_out)`.
    ///
    /// Populates `ws.l_vals` and `x_out[..dim]`, returning exact `log_jac = -∑ ln(L_{ii})`.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn transport_vjp(
        &self,
        a_lower_vals: &[f64],
        v: &[f64],
        u: &[f64],
        g_x: &[f64],
        g_log_jac: f64,
        ws: &mut SparseGaussianWorkspace,
        x_out: &mut [f64],
        d_a_lower_out: &mut [f64],
        d_v_out: &mut [f64],
        d_u_out: &mut [f64],
    ) -> Option<f64> {
        let log_jac = self.transport(a_lower_vals, v, u, ws, x_out)?;
        let l_nnz = self.l_nnz();
        ws.l_adj[..l_nnz].fill(0.0);
        if !self.transport_from_l_vjp(
            &ws.l_vals,
            x_out,
            g_x,
            g_log_jac,
            &mut ws.rhs,
            &mut ws.l_adj,
            d_v_out,
            d_u_out,
        ) {
            return None;
        }
        if !self.factor_llt_vjp_with_work(&ws.l_vals, &mut ws.l_adj, &mut ws.work, d_a_lower_out) {
            return None;
        }
        Some(log_jac)
    }
}

/// Populate the lower-triangular CSC entries of the stationary stochastic-volatility precision
/// matrix `Q(φ, σ) = B_φ^T B_φ + σ^2 diag(D)` (proved strictly SPD for `|φ| < 1`, `D >= 0` in
/// `Cascade.Transforms.SparseGaussian.svPrecision_posDef`).
///
/// Never forms `σ^{-2}`: as `σ → 0` (including `σ = e^{-40}`), `σ^2 D → 0` smoothly and `Q`
/// remains strictly positive definite (`Q → B_φ^T B_φ ≻ 0`).
///
/// Returns `false` (fail-closed) if `plan` is not a valid tridiagonal plan, `|φ| >= 1`, `σ < 0`,
/// any `obs_prec[i] < 0`, or any input is non-finite.
#[must_use]
pub fn sv_precision_fill(
    plan: &SparseGaussianPlan,
    phi: f64,
    sigma: f64,
    obs_prec: &[f64],
    a_lower_out: &mut [f64],
) -> bool {
    let dim = plan.dim();
    if dim == 0
        || obs_prec.len() != dim
        || a_lower_out.len() < plan.a_nnz()
        || !plan.is_tridiagonal_canonical()
    {
        return false;
    }
    if !phi.is_finite() || !(phi.abs() < 1.0) || !sigma.is_finite() {
        return false;
    }
    let sigma2 = sigma * sigma;
    if !sigma2.is_finite() {
        return false;
    }

    if dim == 1 {
        let d0 = obs_prec[0];
        if !d0.is_finite() || d0 < 0.0 {
            return false;
        }
        let diag = (1.0 - phi) * (1.0 + phi) + sigma2 * d0;
        if !(diag > 0.0) || !diag.is_finite() {
            return false;
        }
        a_lower_out[0] = diag;
        return true;
    }

    let phi2 = phi * phi;
    let last = dim - 1;
    let neg_phi = -phi;
    for col in 0..dim {
        let d_c = obs_prec[col];
        if !d_c.is_finite() || d_c < 0.0 {
            return false;
        }
        let base_diag = if col == 0 || col == last {
            1.0
        } else {
            1.0 + phi2
        };
        let diag = base_diag + sigma2 * d_c;
        if !(diag > 0.0) || !diag.is_finite() {
            return false;
        }
        let base = 2 * col;
        a_lower_out[base] = diag;
        if col < last {
            a_lower_out[base + 1] = neg_phi;
        }
    }
    true
}

/// Exact reverse-mode VJP of [`sv_precision_fill`] returning `(d_phi, d_sigma)` given upstream
/// adjoints `d_a_lower[..a_nnz]` with respect to the stored lower-triangular CSC entries of `Q`.
///
/// Completely smooth and finite down to `σ = e^{-40}` (never divides by `σ`).
#[must_use]
pub fn sv_precision_vjp(
    plan: &SparseGaussianPlan,
    phi: f64,
    sigma: f64,
    obs_prec: &[f64],
    d_a_lower: &[f64],
) -> Option<(f64, f64)> {
    let dim = plan.dim();
    if dim == 0
        || obs_prec.len() != dim
        || d_a_lower.len() < plan.a_nnz()
        || !plan.is_tridiagonal_canonical()
    {
        return None;
    }
    if !phi.is_finite()
        || !(phi.abs() < 1.0)
        || !sigma.is_finite()
        || !simd::all_finite(&d_a_lower[..plan.a_nnz()])
    {
        return None;
    }

    if dim == 1 {
        let g0 = d_a_lower[0];
        let d_phi = -2.0 * phi * g0;
        let d_sigma = 2.0 * sigma * obs_prec[0] * g0;
        return (d_phi.is_finite() && d_sigma.is_finite()).then_some((d_phi, d_sigma));
    }

    let last = dim - 1;
    let two_phi = 2.0 * phi;
    let mut d_phi = 0.0_f64;
    let mut d_sigma_sum = 0.0_f64;
    for col in 0..dim {
        let base = 2 * col;
        let g_diag = d_a_lower[base];
        if col > 0 && col < last {
            d_phi += two_phi * g_diag;
        }
        d_sigma_sum += obs_prec[col] * g_diag;
        if col < last {
            d_phi -= d_a_lower[base + 1];
        }
    }
    let d_sigma = 2.0 * sigma * d_sigma_sum;
    (d_phi.is_finite() && d_sigma.is_finite()).then_some((d_phi, d_sigma))
}

/// Apply the lower-bidiagonal stationary AR(1) innovations operator `y = B_φ x`:
/// - `y[0] = sqrt(1 - φ^2) * x[0]`
/// - `y[t] = x[t] - φ * x[t - 1]` for `t >= 1`
///
/// Returns `Some(log det B_φ) = Some(0.5 * ln(1 - φ^2))`, or `None` if `|φ| >= 1` or non-finite.
#[must_use]
pub fn sv_apply_innovations(phi: f64, x: &[f64], out: &mut [f64]) -> Option<f64> {
    let n = x.len();
    if n == 0 || out.len() < n || !phi.is_finite() || !(phi.abs() < 1.0) || !simd::all_finite(x) {
        return None;
    }
    let one_minus_phi2 = (1.0 - phi) * (1.0 + phi);
    let s0 = one_minus_phi2.sqrt();
    if !(s0 > 0.0) || !s0.is_finite() {
        return None;
    }
    out[0] = s0 * x[0];
    for t in 1..n {
        out[t] = x[t] - phi * x[t - 1];
    }
    let log_det = s0.ln();
    (log_det.is_finite() && simd::all_finite(&out[..n])).then_some(log_det)
}

/// Exact inverse of [`sv_apply_innovations`]: solve `B_φ x = y` for `x` in `O(n)` time,
/// returning `Some(log det B_φ) = Some(0.5 * ln(1 - φ^2))`.
#[must_use]
pub fn sv_solve_innovations(phi: f64, y: &[f64], x_out: &mut [f64]) -> Option<f64> {
    let n = y.len();
    if n == 0 || x_out.len() < n || !phi.is_finite() || !(phi.abs() < 1.0) || !simd::all_finite(y) {
        return None;
    }
    let one_minus_phi2 = (1.0 - phi) * (1.0 + phi);
    let s0 = one_minus_phi2.sqrt();
    if !(s0 > 0.0) || !s0.is_finite() {
        return None;
    }
    x_out[0] = y[0] / s0;
    for t in 1..n {
        x_out[t] = y[t] + phi * x_out[t - 1];
    }
    let log_det = s0.ln();
    (log_det.is_finite() && simd::all_finite(&x_out[..n])).then_some(log_det)
}

/// Exact reverse-mode VJP of [`sv_apply_innovations`] with respect to `(phi, x)`.
///
/// Accumulates `g_x_out[..n]` and returns `Some(d_phi)` given upstream adjoints `(g_y, g_log_det)`.
#[must_use]
pub fn sv_apply_innovations_vjp(
    phi: f64,
    x: &[f64],
    g_y: &[f64],
    g_log_det: f64,
    g_x_out: &mut [f64],
) -> Option<f64> {
    let n = x.len();
    if n == 0
        || g_y.len() < n
        || g_x_out.len() < n
        || !phi.is_finite()
        || !(phi.abs() < 1.0)
        || !g_log_det.is_finite()
        || !simd::all_finite(x)
        || !simd::all_finite(&g_y[..n])
    {
        return None;
    }
    let one_minus_phi2 = (1.0 - phi) * (1.0 + phi);
    let s0 = one_minus_phi2.sqrt();
    if !(s0 > 0.0) || !s0.is_finite() {
        return None;
    }
    g_x_out[0] += s0 * g_y[0];
    let mut d_phi = -(phi / s0) * g_y[0] * x[0] - (phi / one_minus_phi2) * g_log_det;
    for t in 1..n {
        let g = g_y[t];
        g_x_out[t] += g;
        g_x_out[t - 1] -= phi * g;
        d_phi -= g * x[t - 1];
    }
    (d_phi.is_finite() && simd::all_finite(&g_x_out[..n])).then_some(d_phi)
}

/// Fit a frozen Stage-0 second-order Laplace observation quadratic `(D, b)` for stochastic
/// volatility observations `y[t] ~ normal(0, exp(0.5 * h[t]))` (`T >= 4`), using zero target
/// evaluations.
///
/// Around a smooth MAP trajectory `h_hat` solved via damped tridiagonal Newton under a mild
/// stationary AR(1) prior (`phi_0 = 0.90`, `sigma_0 = 0.30`, `mu_0 = mean(ln(max(y^2, 1e-8))) +
/// 1.2703628454614782`), expands `log p(y_t | h_t) = -0.5 * h_t - 0.5 * y_t^2 * exp(-h_t)` as:
/// - `D_t = 0.5 * y_t^2 * exp(-h_hat_t) >= 0` (exact local curvature, clamped to `[0, 20]`)
/// - `b_t = D_t * (h_hat_t + 1.0) - 0.5` (exact local linear term so `b_t - D_t * h_hat_t = g_t`)
///
/// Any finite `(D, b)` with `D >= 0` defines an exact, globally invertible `SparseGaussian`
/// diffeomorphism (`svPrecision_posDef` + `map_backSolve_joint`); this Laplace choice places
/// the transport mode and local curvature right on the SV posterior ridge before warmup starts.
#[must_use]
pub fn fit_sv_laplace_obs_quadratic(y: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> {
    let t_len = y.len();
    if t_len < 4 || !simd::all_finite(y) {
        return None;
    }
    let plan = SparseGaussianPlan::tridiagonal(t_len)?;
    let mut ws = SparseGaussianWorkspace::for_plan(&plan);

    // E[ln(Z^2)] = -gamma - ln(2) ≈ -1.2703628454614782 for Z ~ N(0, 1).
    const NEG_E_LOG_CHI2_1: f64 = 1.270_362_845_461_478_2;
    let mut mu0_sum = 0.0_f64;
    for &yt in y {
        let y2 = (yt * yt).max(1e-8);
        mu0_sum += y2.ln() + NEG_E_LOG_CHI2_1;
    }
    let mu0 = (mu0_sum / (t_len as f64)).clamp(-20.0, 20.0);
    let phi0 = 0.90_f64;
    let sigma0 = 0.30_f64;
    let sigma0_sq = sigma0 * sigma0;

    let mut h_hat = vec![mu0; t_len];
    let mut d_vec = vec![0.5_f64; t_len];
    let mut b_vec = vec![0.0_f64; t_len];
    let mut q_vals = vec![0.0_f64; plan.a_nnz()];
    let mut rhs = vec![0.0_f64; t_len];
    let mut delta = vec![0.0_f64; t_len];

    for iter in 0..12usize {
        for t in 0..t_len {
            let y2 = y[t] * y[t];
            let d_raw = 0.5 * y2 * (-h_hat[t]).exp();
            let d_t = if d_raw.is_finite() && d_raw >= 0.0 {
                d_raw.min(20.0)
            } else {
                0.5
            };
            d_vec[t] = d_t;
            b_vec[t] = d_t * (h_hat[t] + 1.0) - 0.5;
            rhs[t] = b_vec[t] - d_t * mu0;
        }
        if !sv_precision_fill(&plan, phi0, sigma0, &d_vec, &mut q_vals) {
            return None;
        }
        plan.factor_llt_into(&q_vals, &mut ws.l_vals)?;
        if !plan.solve_spd_into(&ws.l_vals, &rhs, &mut delta) {
            return None;
        }
        let step_size = if iter < 3 { 0.5 } else { 1.0 };
        let mut max_step = 0.0_f64;
        for t in 0..t_len {
            let target_h = (mu0 + sigma0_sq * delta[t]).clamp(-25.0, 25.0);
            let next_h = h_hat[t] + step_size * (target_h - h_hat[t]);
            max_step = max_step.max((next_h - h_hat[t]).abs());
            h_hat[t] = next_h;
        }
        if iter >= 4 && max_step < 1e-8 {
            break;
        }
    }

    // Final exact Laplace expansion at the converged `h_hat`.
    for t in 0..t_len {
        let y2 = y[t] * y[t];
        let d_raw = 0.5 * y2 * (-h_hat[t]).exp();
        let d_t = if d_raw.is_finite() && d_raw >= 0.0 {
            d_raw.min(20.0)
        } else {
            0.5
        };
        d_vec[t] = d_t;
        b_vec[t] = d_t * (h_hat[t] + 1.0) - 0.5;
    }
    if !simd::all_finite(&d_vec) || !simd::all_finite(&b_vec) {
        return None;
    }
    Some((d_vec, b_vec))
}

/// Rationalized rank-1 precision-root coefficient `alpha(q) = 1 / (sqrt(1 + q) + 1)`
/// (`Cascade.Transforms.GuardedRoot.alpha` & `alpha_spec`), well-defined for all `q >= 0`.
#[must_use]
pub fn guarded_root_alpha(q: f64) -> Option<f64> {
    if !q.is_finite() || q < 0.0 {
        return None;
    }
    let denom = (1.0 + q).sqrt() + 1.0;
    let a = denom.recip();
    (a.is_finite() && a > 0.0).then_some(a)
}

/// Forward rank-1 inverse coefficient `beta(q) = alpha(q) / sqrt(1 + q)`
/// (`Cascade.Transforms.GuardedRoot.rankOne_core_inv`), satisfying
/// `(I + alpha v v^T)(I - beta v v^T) = I` for `q = v^T v >= 0`.
#[must_use]
pub fn guarded_root_beta(q: f64) -> Option<f64> {
    let alpha = guarded_root_alpha(q)?;
    let s = (1.0 + q).sqrt();
    if !(s > 0.0) || !s.is_finite() {
        return None;
    }
    let b = alpha / s;
    (b.is_finite() && b > 0.0).then_some(b)
}

/// Verify that an undirected weighted graph on `0..n_nodes` has strictly positive finite edge
/// weights, no self-loops or out-of-bounds endpoints, and is connected
/// (`Cascade.Transforms.GuardedRoot.connected_softSum_posDef`).
#[must_use]
pub fn is_graph_connected(n_nodes: usize, edges: &[(usize, usize, f64)]) -> bool {
    if n_nodes == 0 {
        return false;
    }
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
    for &(u, v, w) in edges {
        if u >= n_nodes || v >= n_nodes || u == v || !w.is_finite() || !(w > 0.0) {
            return false;
        }
        adj[u].push(v);
        adj[v].push(u);
    }
    if n_nodes == 1 {
        return true;
    }
    let mut visited = vec![false; n_nodes];
    let mut queue = std::collections::VecDeque::with_capacity(n_nodes);
    visited[0] = true;
    queue.push_back(0);
    let mut count = 1usize;
    while let Some(u) = queue.pop_front() {
        for &v in &adj[u] {
            if !visited[v] {
                visited[v] = true;
                count += 1;
                queue.push_back(v);
            }
        }
    }
    count == n_nodes
}

/// Populate the lower-triangular CSC entries of the permuted grounded graph Laplacian
/// `P_perm = Pi (L_G + diag(diag_add)) Pi^T` into `a_lower_out[..plan.a_nnz()]`, where
/// `perm_inv[old] = new`.
///
/// Fails closed (`false`) on out-of-bounds indices, self-loops, non-positive/non-finite edge
/// weights, missing sparsity slots, or non-finite diagonal additions.
#[must_use]
pub fn fill_laplacian_lower_csc(
    plan: &SparseGaussianPlan,
    perm_inv: &[usize],
    edges: &[(usize, usize, f64)],
    diag_add: &[f64],
    a_lower_out: &mut [f64],
) -> bool {
    let n = plan.dim();
    let a_nnz = plan.a_nnz();
    if n == 0 || perm_inv.len() != n || diag_add.len() != n || a_lower_out.len() < a_nnz {
        return false;
    }
    if !simd::all_finite(diag_add) {
        return false;
    }
    a_lower_out[..a_nnz].fill(0.0);
    for old_i in 0..n {
        let p = perm_inv[old_i];
        if p >= n {
            return false;
        }
        let Some(slot) = plan.find_a_slot(p, p) else {
            return false;
        };
        a_lower_out[slot] += diag_add[old_i];
    }
    for &(u, v, w) in edges {
        if u >= n || v >= n || u == v || !w.is_finite() || !(w > 0.0) {
            return false;
        }
        let pu = perm_inv[u];
        let pv = perm_inv[v];
        if pu >= n || pv >= n || pu == pv {
            return false;
        }
        let (Some(su), Some(sv)) = (plan.find_a_slot(pu, pu), plan.find_a_slot(pv, pv)) else {
            return false;
        };
        a_lower_out[su] += w;
        a_lower_out[sv] += w;
        let (row, col) = if pu > pv { (pu, pv) } else { (pv, pu) };
        let Some(soff) = plan.find_a_slot(row, col) else {
            return false;
        };
        a_lower_out[soff] -= w;
    }
    simd::all_finite(&a_lower_out[..a_nnz])
}

/// Decoded CPR entry mapping an original `(row, col)` entry straight to its permuted
/// upper-triangular CSC slot `a_slot`.
#[cfg(feature = "faer")]
#[derive(Clone, Copy, Debug)]
pub struct SparseColorEntry {
    /// Original local row index in `0..b`.
    pub row: usize,
    /// Original local column index in `0..b`.
    pub col: usize,
    /// Target slot in the permuted upper-triangular CSC value buffer `a_perm_vals`.
    pub a_slot: usize,
}

/// Cached AMD ordering, permuted upper-triangular CSC pattern, and `faer` simplicial symbolic
/// Cholesky plan for sparse conditionally Gaussian precision blocks.
#[cfg(feature = "faer")]
#[derive(Debug)]
pub struct SparseSchurPlan {
    b: usize,
    /// Forward AMD permutation (`old = perm_fwd[new]`).
    perm_fwd: Vec<usize>,
    /// Sorted permuted upper-triangular CSC symbolic structure of `P H P^T`.
    a_perm_sym: SymbolicSparseColMat<usize>,
    /// Cached simplicial symbolic Cholesky factorization of `P H P^T = L L^T`.
    symbolic: SymbolicCholesky<usize>,
    /// Per-color decoding entries scattering directly into `a_perm_vals`.
    color_entries: Vec<Vec<SparseColorEntry>>,
    /// Maps each entry `k` in `a_perm_vals` to its position in `L`/`Z`'s lower-triangular CSC.
    a_to_l_pos: Vec<usize>,
    /// Trace weight per entry `k` in `a_perm_vals` (`1.0` on diagonal, `2.0` off-diagonal).
    a_trace_weight: Vec<f64>,
    /// Maps original row `r` to diagonal `(r, r)` slot in `a_perm_vals`.
    diag_a_slot: Vec<usize>,
    /// Maps original row `r` to diagonal `(perm_inv[r], perm_inv[r])` slot in `L`/`Z`.
    diag_l_slot: Vec<usize>,
}

#[cfg(feature = "faer")]
impl SparseSchurPlan {
    /// Attempt to construct a sparse AMD simplicial Cholesky + Takahashi selected-inverse plan.
    ///
    /// Returns `None` when `b < SPARSE_SCHUR_MIN_DIM`, fill-in or Takahashi work exceeds the
    /// dense crossover budget, or symbolic Cholesky fails.
    #[must_use]
    pub fn try_new(
        b: usize,
        sym_pairs: &[(usize, usize)],
        color_support_pairs: &[Vec<(usize, usize)>],
    ) -> Option<Self> {
        if b < SPARSE_SCHUR_MIN_DIM {
            return None;
        }
        let tri_cap = b.checked_mul(b + 1)? / 2;
        let mut upper_orig = Vec::new();
        for &(r, c) in sym_pairs {
            if r <= c {
                upper_orig.push(Pair::new(r, c));
            }
        }
        if upper_orig.len().saturating_mul(2) > tri_cap {
            return None;
        }
        let (sym_orig_upper, _) =
            SymbolicSparseColMat::<usize>::try_new_from_indices(b, b, &upper_orig).ok()?;
        let params = CholeskySymbolicParams {
            supernodal_flop_ratio_threshold: SupernodalThreshold::FORCE_SIMPLICIAL,
            ..CholeskySymbolicParams::default()
        };
        let symbolic = factorize_symbolic_cholesky(
            sym_orig_upper.as_ref(),
            Side::Upper,
            SymmetricOrdering::Amd,
            params,
        )
        .ok()?;
        let SymbolicCholeskyRaw::Simplicial(simplicial) = symbolic.raw() else {
            return None;
        };
        let l_col_ptr = simplicial.col_ptr();
        let l_row_idx = simplicial.row_idx();
        let l_nnz = simplicial.len_val();

        // Certify simplicial CSC invariants once at construction so `factor_and_selected_inverse`
        // can run `takahashi_selected_inverse_validated` without per-eval structural rescans.
        let b_u32 = u32::try_from(b).ok()?;
        let l_nnz_u32 = u32::try_from(l_nnz).ok()?;
        for col in 0..b {
            let start = l_col_ptr[col];
            let end = l_col_ptr[col + 1];
            let s32 = u32::try_from(start).ok()?;
            let e32 = u32::try_from(end).ok()?;
            if v09_csc_col_span_valid(s32, e32, l_nnz_u32) != 1 || l_row_idx[start] != col {
                return None;
            }
            let col32 = u32::try_from(col).ok()?;
            let mut prev_row = col;
            for p in (start + 1)..end {
                let row = l_row_idx[p];
                if row <= prev_row {
                    return None;
                }
                prev_row = row;
                let rk32 = u32::try_from(row).ok()?;
                let p32 = u32::try_from(p).ok()?;
                if v09_takahashi_offdiag_valid(col32, rk32, b_u32, p32, e32, l_nnz_u32) != 1 {
                    return None;
                }
            }
        }

        // Require genuinely sparse fill-in and low Takahashi work relative to dense O(b^3).
        let mut takahashi_work: u128 = 0;
        for j in 0..b {
            let len = (l_col_ptr[j + 1] - l_col_ptr[j]) as u128;
            takahashi_work = takahashi_work.saturating_add(len * len);
        }
        let b128 = b as u128;
        let dense_cube = b128 * b128 * b128;
        if l_nnz.saturating_mul(2) > tri_cap || takahashi_work.saturating_mul(4) > dense_cube {
            return None;
        }

        let (perm_fwd, perm_inv) = if let Some(p) = symbolic.perm() {
            let (fwd, inv) = p.arrays();
            (fwd.to_vec(), inv.to_vec())
        } else {
            ((0..b).collect(), (0..b).collect())
        };

        // Build sorted permuted upper-triangular CSC of `A_perm = P H P^T`.
        let mut perm_upper: Vec<(usize, usize)> = Vec::with_capacity(upper_orig.len());
        for pair in &upper_orig {
            let pr = perm_inv[pair.row];
            let pc = perm_inv[pair.col];
            let (ur, uc) = if pr <= pc { (pr, pc) } else { (pc, pr) };
            perm_upper.push((uc, ur));
        }
        perm_upper.sort_unstable();
        perm_upper.dedup();

        let a_nnz = perm_upper.len();
        let mut a_col_ptr = vec![0usize; b + 1];
        let mut a_row_idx = Vec::with_capacity(a_nnz);
        for &(uc, ur) in &perm_upper {
            a_col_ptr[uc + 1] += 1;
            a_row_idx.push(ur);
        }
        for c in 0..b {
            a_col_ptr[c + 1] += a_col_ptr[c];
        }
        let a_perm_sym = SymbolicSparseColMat::<usize>::new_checked(
            b,
            b,
            a_col_ptr.clone(),
            None,
            a_row_idx.clone(),
        );

        let find_a_slot = |ur: usize, uc: usize| -> Option<usize> {
            let start = a_col_ptr[uc];
            let end = a_col_ptr[uc + 1];
            let off = a_row_idx[start..end].binary_search(&ur).ok()?;
            Some(start + off)
        };

        let mut color_entries = Vec::with_capacity(color_support_pairs.len());
        for pairs in color_support_pairs {
            let mut entries = Vec::with_capacity(pairs.len());
            for &(row, col) in pairs {
                let pr = perm_inv[row];
                let pc = perm_inv[col];
                let (ur, uc) = if pr <= pc { (pr, pc) } else { (pc, pr) };
                let a_slot = find_a_slot(ur, uc)?;
                entries.push(SparseColorEntry { row, col, a_slot });
            }
            // Populate diagonal slots before off-diagonal slots within each color so both
            // `diag[row]` and `diag[col]` are ready when the second mirror of `(row, col)` arrives.
            entries.sort_by_key(|e| e.row != e.col);
            color_entries.push(entries);
        }

        // Map every upper entry `(ur, uc)` of `A_perm` (`ur <= uc`) to `(uc, ur)` in lower CSC `L`.
        let mut a_to_l_pos = Vec::with_capacity(a_nnz);
        let mut a_trace_weight = Vec::with_capacity(a_nnz);
        for uc in 0..b {
            for &ur in &a_row_idx[a_col_ptr[uc]..a_col_ptr[uc + 1]] {
                let l_start = l_col_ptr[ur];
                let l_end = l_col_ptr[ur + 1];
                let off = l_row_idx[l_start..l_end].binary_search(&uc).ok()?;
                a_to_l_pos.push(l_start + off);
                a_trace_weight.push(if ur == uc { 1.0 } else { 2.0 });
            }
        }

        let mut diag_a_slot = Vec::with_capacity(b);
        let mut diag_l_slot = Vec::with_capacity(b);
        for &pr in &perm_inv {
            diag_a_slot.push(find_a_slot(pr, pr)?);
            let l_start = l_col_ptr[pr];
            if l_start >= l_col_ptr[pr + 1] || l_row_idx[l_start] != pr {
                return None;
            }
            diag_l_slot.push(l_start);
        }

        Some(Self {
            b,
            perm_fwd,
            a_perm_sym,
            symbolic,
            color_entries,
            a_to_l_pos,
            a_trace_weight,
            diag_a_slot,
            diag_l_slot,
        })
    }

    #[inline]
    fn simplicial(&self) -> &simplicial::SymbolicSimplicialCholesky<usize> {
        match self.symbolic.raw() {
            SymbolicCholeskyRaw::Simplicial(s) => s,
            SymbolicCholeskyRaw::Supernodal(_) => {
                unreachable!("SparseSchurPlan enforces FORCE_SIMPLICIAL")
            }
        }
    }

    /// Eliminated block dimension `b`.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.b
    }

    /// Number of stored upper-triangle nonzeros in permuted `A_perm`.
    #[inline]
    #[must_use]
    pub const fn a_nnz(&self) -> usize {
        self.a_to_l_pos.len()
    }

    /// Number of stored lower-triangle nonzeros in simplicial Cholesky factor `L` / `Z`.
    #[inline]
    #[must_use]
    pub fn l_nnz(&self) -> usize {
        self.symbolic.len_val()
    }

    /// Forward AMD permutation (`old = perm_fwd[new]`).
    #[inline]
    #[must_use]
    pub fn perm_fwd(&self) -> &[usize] {
        &self.perm_fwd
    }

    /// Per-color CPR decoding entries scattering directly into `a_perm_vals`.
    #[inline]
    #[must_use]
    pub fn color_entries(&self) -> &[Vec<SparseColorEntry>] {
        &self.color_entries
    }

    /// Maps each entry `k` in `a_perm_vals` to its position in `L`/`Z`'s lower-triangular CSC.
    #[inline]
    #[must_use]
    pub fn a_to_l_pos(&self) -> &[usize] {
        &self.a_to_l_pos
    }

    /// Trace weight per entry `k` in `a_perm_vals` (`1.0` on diagonal, `2.0` off-diagonal).
    #[inline]
    #[must_use]
    pub fn a_trace_weight(&self) -> &[f64] {
        &self.a_trace_weight
    }

    /// Maps original row `r` to diagonal `(r, r)` slot in `a_perm_vals`.
    #[inline]
    #[must_use]
    pub fn diag_a_slot(&self) -> &[usize] {
        &self.diag_a_slot
    }

    /// Maps original row `r` to diagonal `(perm_inv[r], perm_inv[r])` slot in `L`/`Z`.
    #[inline]
    #[must_use]
    pub fn diag_l_slot(&self) -> &[usize] {
        &self.diag_l_slot
    }

    /// Scratch stack requirement for [`Self::factor_and_selected_inverse`].
    #[inline]
    #[must_use]
    pub fn factor_scratch_req(&self) -> StackReq {
        simplicial::factorize_simplicial_numeric_llt_scratch::<usize, f64>(self.b)
    }

    /// Factorize permuted upper-triangular `A_perm = L L^T` via `faer` simplicial LLT
    /// (`Par::Seq`), compute `log_det_h = 2 * sum ln(L_jj)`, and populate the exact Takahashi
    /// selected inverse `Z = (P H P^T)^{-1}` in `z_vals[..l_nnz]`.
    #[must_use]
    pub fn factor_and_selected_inverse(
        &self,
        a_perm_vals: &[f64],
        l_vals: &mut [f64],
        z_vals: &mut [f64],
        stack: &mut MemStack,
    ) -> Option<f64> {
        let a_nnz = self.a_nnz();
        let l_nnz = self.l_nnz();
        if a_perm_vals.len() < a_nnz || l_vals.len() < l_nnz || z_vals.len() < l_nnz {
            return None;
        }
        let a_ref =
            SparseColMatRef::<'_, usize, f64>::new(self.a_perm_sym.as_ref(), &a_perm_vals[..a_nnz]);
        let sym_simp = self.simplicial();
        if simplicial::factorize_simplicial_numeric_llt::<usize, f64>(
            &mut l_vals[..l_nnz],
            a_ref,
            LltRegularization::default(),
            sym_simp,
            stack,
        )
        .is_err()
        {
            return None;
        }

        let col_ptr = sym_simp.col_ptr();
        let row_idx = sym_simp.row_idx();
        let mut log_det_h = 0.0_f64;
        for j in 0..self.b {
            let l_jj = l_vals[col_ptr[j]];
            if !(l_jj > 0.0) || !l_jj.is_finite() {
                return None;
            }
            log_det_h += l_jj.ln();
        }
        log_det_h *= 2.0;
        if !log_det_h.is_finite() {
            return None;
        }

        if !takahashi_selected_inverse_validated(
            self.b,
            col_ptr,
            row_idx,
            &l_vals[..l_nnz],
            &mut z_vals[..l_nnz],
        ) {
            return None;
        }

        Some(log_det_h)
    }

    /// Compute `tr(H^{-1})` from the exact Takahashi selected inverse diagonal entries, returning
    /// `None` if any diagonal entry is non-positive or non-finite.
    #[must_use]
    pub fn trace_inverse(&self, z_vals: &[f64]) -> Option<f64> {
        if z_vals.len() < self.l_nnz() {
            return None;
        }
        let mut trace_inv = 0.0_f64;
        for &l_diag in &self.diag_l_slot {
            let z_rr = z_vals[l_diag];
            if !z_rr.is_finite() || !(z_rr > 0.0) {
                return None;
            }
            trace_inv += z_rr;
        }
        if trace_inv.is_finite() {
            Some(trace_inv)
        } else {
            None
        }
    }

    /// Compute the support-restricted trace `tr(H^{-1} dH)` from permuted upper-triangular
    /// central-difference precision buffers `a_plus` and `a_minus`.
    #[inline]
    #[must_use]
    pub fn selected_trace_central_diff(
        &self,
        z_vals: &[f64],
        a_plus: &[f64],
        a_minus: &[f64],
        inv_2eps: f64,
    ) -> f64 {
        let mut tr = 0.0;
        for k in 0..self.a_nnz() {
            let z_val = z_vals[self.a_to_l_pos[k]];
            let dh = (a_plus[k] - a_minus[k]) * inv_2eps;
            tr += self.a_trace_weight[k] * z_val * dh;
        }
        tr
    }

    /// Solve `H w = rhs_orig` via `P H P^T (P w) = P rhs_orig` (`L L^T y = P rhs_orig`,
    /// `w = P^T y`), writing into `out_orig[..b]` using `perm_rhs[..b]` as scratch.
    #[must_use]
    pub fn solve_permuted(
        &self,
        l_vals: &[f64],
        rhs_orig: &[f64],
        perm_rhs: &mut [f64],
        out_orig: &mut [f64],
    ) -> bool {
        let b = self.b;
        let l_nnz = self.l_nnz();
        if l_vals.len() < l_nnz || rhs_orig.len() < b || perm_rhs.len() < b || out_orig.len() < b {
            return false;
        }
        for (new_i, &old_i) in self.perm_fwd.iter().enumerate() {
            perm_rhs[new_i] = rhs_orig[old_i];
        }
        let sym_simp = self.simplicial();
        let l_mat = SparseColMatRef::<'_, usize, f64>::new(sym_simp.factor(), &l_vals[..l_nnz]);
        let mut y_mat = MatMut::from_column_major_slice_mut(&mut perm_rhs[..b], b, 1);
        sparse_tri_solve::solve_lower_triangular_in_place(
            l_mat,
            Conj::No,
            y_mat.rb_mut(),
            Par::Seq,
        );
        sparse_tri_solve::solve_lower_triangular_transpose_in_place(
            l_mat,
            Conj::No,
            y_mat.rb_mut(),
            Par::Seq,
        );
        for (new_i, &old_i) in self.perm_fwd.iter().enumerate() {
            out_orig[old_i] = perm_rhs[new_i];
        }
        simd::all_finite(&out_orig[..b])
    }

    /// Apply `L^{-T}` in permuted coordinates (`P^T L^{-T} P xi`) to sample conditional Gaussian
    /// draws `delta ~ N(0, H^{-1})`.
    #[must_use]
    pub fn apply_sqrt_cov(&self, l_vals: &[f64], xi: &[f64]) -> Vec<f64> {
        let b = self.b;
        let sym_simp = self.simplicial();
        let mut y: Vec<f64> = self.perm_fwd.iter().map(|&old| xi[old]).collect();
        let l_mat = SparseColMatRef::<'_, usize, f64>::new(sym_simp.factor(), l_vals);
        sparse_tri_solve::solve_lower_triangular_transpose_in_place(
            l_mat,
            Conj::No,
            MatMut::from_column_major_slice_mut(&mut y, b, 1),
            Par::Seq,
        );
        let mut delta = vec![0.0; b];
        for (new_i, &old_i) in self.perm_fwd.iter().enumerate() {
            delta[old_i] = y[new_i];
        }
        delta
    }

    /// Materialize the dense `b x b` row-major conditional covariance `H^{-1} = P^T (L L^T)^{-1} P`
    /// for Rao-Blackwellized moment estimation.
    #[must_use]
    pub fn full_covariance(&self, l_vals: &[f64]) -> Vec<f64> {
        let b = self.b;
        let sym_simp = self.simplicial();
        let mut inv_perm = vec![0.0; b * b];
        for i in 0..b {
            inv_perm[i * b + i] = 1.0;
        }
        let l_mat = SparseColMatRef::<'_, usize, f64>::new(sym_simp.factor(), l_vals);
        let mut rhs_mat = MatMut::from_column_major_slice_mut(&mut inv_perm, b, b);
        sparse_tri_solve::solve_lower_triangular_in_place(
            l_mat,
            Conj::No,
            rhs_mat.rb_mut(),
            Par::Seq,
        );
        sparse_tri_solve::solve_lower_triangular_transpose_in_place(
            l_mat,
            Conj::No,
            rhs_mat.rb_mut(),
            Par::Seq,
        );
        let mut cov = vec![0.0; b * b];
        for (new_c, &old_c) in self.perm_fwd.iter().enumerate() {
            let base = new_c * b;
            for (new_r, &old_r) in self.perm_fwd.iter().enumerate() {
                cov[old_r * b + old_c] = inv_perm[base + new_r];
            }
        }
        cov
    }
}

#[cfg(test)]
/// Assemble a dense row-major symmetric `b x b` matrix from `plan`'s lower-triangular CSC values.
fn dense_from_lower_csc(plan: &SparseGaussianPlan, a_lower_vals: &[f64]) -> Vec<f64> {
    let b = plan.dim();
    let mut h = vec![0.0; b * b];
    for col in 0..b {
        for p in plan.a_col_ptr()[col]..plan.a_col_ptr()[col + 1] {
            let row = plan.a_row_idx()[p];
            let v = a_lower_vals[p];
            h[row * b + col] = v;
            h[col * b + row] = v;
        }
    }
    h
}

#[cfg(test)]
/// Dense reference for `log_marginal` using generic pure-Rust Cholesky (Miri-safe).
fn dense_log_marginal_ref(h_dense: &[f64], linear_h: &[f64], b: usize) -> f64 {
    let mut l = h_dense.to_vec();
    crate::linalg::cholesky_in_place(&mut l, b).expect("dense SPD");
    let log_det = crate::linalg::chol_log_det(&l, b);
    let h_inv = crate::linalg::chol_inverse(&l, b);
    let mut quad = 0.0;
    for i in 0..b {
        for j in 0..b {
            quad += linear_h[i] * h_inv[i * b + j] * linear_h[j];
        }
    }
    0.5 * quad - 0.5 * log_det + (b as f64) * HALF_LN_2PI
}

#[cfg(test)]
#[test]
fn miri_takahashi_selected_inverse_tridiagonal_and_arrowhead() {
    use crate::linalg::{chol_inverse, chol_log_det, cholesky_in_place};
    // 1. 5x5 tridiagonal SPD precision matrix.
    let b = 5usize;
    let mut tri_pairs = Vec::new();
    for i in 0..b {
        tri_pairs.push((i, i));
        if i + 1 < b {
            tri_pairs.push((i + 1, i));
        }
    }
    let tri_plan = SparseGaussianPlan::try_new(b, &tri_pairs).expect("tridiagonal plan");
    assert!(tri_plan.is_banded(1));
    assert!(!tri_plan.is_banded(0));
    assert_eq!(tri_plan.l_nnz(), tri_plan.a_nnz()); // zero fill-in

    let mut tri_vals = vec![0.0; tri_plan.a_nnz()];
    for i in 0..b {
        tri_vals[tri_plan.find_a_slot(i, i).unwrap()] = 3.5 + 0.4 * (i as f64);
        if i + 1 < b {
            tri_vals[tri_plan.find_a_slot(i + 1, i).unwrap()] = -0.7 - 0.1 * (i as f64);
        }
    }
    let mut l_vals = vec![0.0; tri_plan.l_nnz()];
    let mut z_vals = vec![0.0; tri_plan.l_nnz()];
    let log_det = tri_plan
        .factor_llt_into(&tri_vals, &mut l_vals)
        .expect("tridiagonal SPD");
    assert!(tri_plan.selected_inverse_into(&l_vals, &mut z_vals));

    let mut dense_l = dense_from_lower_csc(&tri_plan, &tri_vals);
    cholesky_in_place(&mut dense_l, b).expect("dense SPD");
    assert!((log_det - chol_log_det(&dense_l, b)).abs() < 1e-13);
    let dense_inv = chol_inverse(&dense_l, b);
    for col in 0..b {
        for p in tri_plan.l_col_ptr()[col]..tri_plan.l_col_ptr()[col + 1] {
            let row = tri_plan.l_row_idx()[p];
            let expected = dense_inv[row * b + col];
            assert!(
                (z_vals[p] - expected).abs() < 1e-13,
                "tridiagonal Z({row},{col}): {} vs {expected}",
                z_vals[p]
            );
        }
    }

    // 2. 6x6 arrowhead (4 leaves in 0..4, 2 hubs in 4..6 -> zero fill-in).
    let ah_dim = 6usize;
    assert!(SparseGaussianPlan::arrowhead_partition_valid(
        4, 2, ah_dim, 64
    ));
    let mut ah_pairs = Vec::new();
    for i in 0..ah_dim {
        ah_pairs.push((i, i));
    }
    for leaf in 0..4 {
        ah_pairs.push((4, leaf));
        ah_pairs.push((5, leaf));
    }
    ah_pairs.push((5, 4));
    let ah_plan = SparseGaussianPlan::try_new(ah_dim, &ah_pairs).expect("arrowhead plan");
    assert_eq!(ah_plan.l_nnz(), ah_plan.a_nnz());

    let mut ah_vals = vec![0.0; ah_plan.a_nnz()];
    for i in 0..ah_dim {
        ah_vals[ah_plan.find_a_slot(i, i).unwrap()] = 6.0 + 0.5 * (i as f64);
    }
    for leaf in 0..4 {
        ah_vals[ah_plan.find_a_slot(4, leaf).unwrap()] = -0.35 - 0.05 * (leaf as f64);
        ah_vals[ah_plan.find_a_slot(5, leaf).unwrap()] = 0.25 + 0.03 * (leaf as f64);
    }
    ah_vals[ah_plan.find_a_slot(5, 4).unwrap()] = -0.4;

    let mut ah_l = vec![0.0; ah_plan.l_nnz()];
    let mut ah_z = vec![0.0; ah_plan.l_nnz()];
    let ah_ld = ah_plan
        .factor_llt_into(&ah_vals, &mut ah_l)
        .expect("arrowhead SPD");
    assert!(ah_plan.selected_inverse_into(&ah_l, &mut ah_z));

    let mut ah_dense = dense_from_lower_csc(&ah_plan, &ah_vals);
    cholesky_in_place(&mut ah_dense, ah_dim).expect("arrowhead dense SPD");
    assert!((ah_ld - chol_log_det(&ah_dense, ah_dim)).abs() < 1e-13);
    let ah_inv = chol_inverse(&ah_dense, ah_dim);
    for col in 0..ah_dim {
        for p in ah_plan.l_col_ptr()[col]..ah_plan.l_col_ptr()[col + 1] {
            let row = ah_plan.l_row_idx()[p];
            let expected = ah_inv[row * ah_dim + col];
            assert!(
                (ah_z[p] - expected).abs() < 1e-13,
                "arrowhead Z({row},{col}): {} vs {expected}",
                ah_z[p]
            );
        }
    }

    // 3. Malformed Takahashi inputs must return `false` cleanly (zero UB / zero panics).
    let mut tiny_z = vec![0.0; 1];
    assert!(!takahashi_selected_inverse(0, &[0], &[], &[], &mut tiny_z));
    assert!(!takahashi_selected_inverse(
        2,
        &[0, 1], // col_ptr too short
        &[0, 1],
        &[1.0, 1.0],
        &mut [0.0; 2],
    ));
    assert!(!takahashi_selected_inverse(
        2,
        &[0, 0, 1], // empty column 0
        &[1],
        &[1.0],
        &mut [0.0; 1],
    ));
    assert!(!takahashi_selected_inverse(
        2,
        &[0, 2, 3],
        &[0, 0, 1], // off-diagonal row_k == j (not strictly > j)
        &[1.0, 0.2, 1.0],
        &mut [0.0; 3],
    ));
    assert!(!takahashi_selected_inverse(
        2,
        &[0, 1, 2],
        &[0, 1],
        &[0.0, 1.0], // non-positive pivot
        &mut [0.0; 2],
    ));
}

#[cfg(test)]
#[test]
fn miri_sparse_cholesky_symbolic_and_numeric_bounds() {
    use crate::linalg::{chol_log_det, cholesky_in_place};
    // 1. 2x3 grid graph (6 nodes) with nontrivial fill-in and elimination tree.
    let b = 6usize;
    let edges = [(0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5)];
    let mut pairs: Vec<(usize, usize)> = (0..b).map(|i| (i, i)).collect();
    for &(u, v) in &edges {
        pairs.push((u, v));
        pairs.push((v, u));
    }
    let plan = SparseGaussianPlan::try_new(b, &pairs).expect("grid plan");
    // Verify elimination-tree acyclicity: every col < parent <= b.
    for (col, &parent) in plan.etree().iter().enumerate() {
        assert!(col < parent && parent <= b);
    }
    // Grid has fill-in beyond original input nonzeros.
    assert!(plan.l_nnz() > plan.a_nnz());

    let mut a_vals = vec![0.0; plan.a_nnz()];
    for i in 0..b {
        a_vals[plan.find_a_slot(i, i).unwrap()] = 5.0 + 0.3 * (i as f64);
    }
    for &(u, v) in &edges {
        let (r, c) = if u > v { (u, v) } else { (v, u) };
        a_vals[plan.find_a_slot(r, c).unwrap()] = -0.6;
    }

    let mut l_vals = vec![0.0; plan.l_nnz()];
    let log_det = plan
        .factor_llt_into(&a_vals, &mut l_vals)
        .expect("grid SPD");

    // Reconstruct L L^T densely and verify exact equality with A.
    let mut l_dense = vec![0.0; b * b];
    for col in 0..b {
        for p in plan.l_col_ptr()[col]..plan.l_col_ptr()[col + 1] {
            let row = plan.l_row_idx()[p];
            l_dense[row * b + col] = l_vals[p];
        }
    }
    let a_dense = dense_from_lower_csc(&plan, &a_vals);
    for i in 0..b {
        for j in 0..b {
            let mut dot = 0.0;
            for k in 0..b {
                dot += l_dense[i * b + k] * l_dense[j * b + k];
            }
            assert!(
                (dot - a_dense[i * b + j]).abs() < 1e-13,
                "L L^T mismatch at ({i},{j}): {dot} vs {}",
                a_dense[i * b + j]
            );
        }
    }
    let mut ref_l = a_dense;
    cholesky_in_place(&mut ref_l, b).expect("dense SPD");
    assert!((log_det - chol_log_det(&ref_l, b)).abs() < 1e-13);

    // 2. Hub-first star (hub at 0, leaves 1..5 -> full fill-in in lower triangle).
    let star_b = 5usize;
    let mut star_pairs: Vec<(usize, usize)> = (0..star_b).map(|i| (i, i)).collect();
    for leaf in 1..star_b {
        star_pairs.push((0, leaf));
    }
    let star_plan = SparseGaussianPlan::try_new(star_b, &star_pairs).expect("star plan");
    assert_eq!(star_plan.l_nnz(), star_b * (star_b + 1) / 2);

    // 3. Invalid symbolic/numeric edge cases return `None` cleanly.
    assert!(SparseGaussianPlan::try_new(0, &[]).is_none());
    assert!(SparseGaussianPlan::try_new(3, &[(0, 0), (1, 1)]).is_none()); // missing (2,2)
    assert!(SparseGaussianPlan::try_new(2, &[(0, 0), (1, 1), (2, 0)]).is_none()); // oob
    assert!(!SparseGaussianPlan::arrowhead_partition_valid(0, 2, 2, 64));
    assert!(!SparseGaussianPlan::arrowhead_partition_valid(
        4, 65, 69, 64
    ));

    // Indefinite matrix must reject cleanly.
    let mut bad_a = a_vals.clone();
    bad_a[plan.find_a_slot(0, 0).unwrap()] = -1.0;
    assert!(plan.factor_llt_into(&bad_a, &mut l_vals).is_none());

    // Short output buffer must reject cleanly.
    let mut short_l = vec![0.0; plan.l_nnz() - 1];
    assert!(plan.factor_llt_into(&a_vals, &mut short_l).is_none());
}

#[cfg(test)]
#[test]
fn miri_log_marginal_vjp_fd_parity() {
    // Test across 3 topologies: tridiagonal (b=5), arrowhead (b=5), and 2x3 grid (b=6).
    let cases: Vec<(&str, usize, Vec<(usize, usize)>, Vec<f64>)> = vec![
        (
            "tridiagonal",
            5,
            (0..5)
                .map(|i| (i, i))
                .chain((0..4).map(|i| (i + 1, i)))
                .collect(),
            vec![0.4, -0.7, 1.1, -0.3, 0.8],
        ),
        (
            "arrowhead",
            5,
            (0..5)
                .map(|i| (i, i))
                .chain((0..4).map(|i| (4, i)))
                .collect(),
            vec![-0.5, 0.9, -0.2, 0.6, 1.3],
        ),
        (
            "grid_2x3",
            6,
            (0..6)
                .map(|i| (i, i))
                .chain([(0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5)])
                .collect(),
            vec![0.2, -0.8, 0.5, 1.0, -0.6, 0.3],
        ),
    ];

    let adj = 1.75_f64;
    let eps = 1e-6_f64;

    for (name, b, pairs, h_vec) in cases {
        let plan = SparseGaussianPlan::try_new(b, &pairs).expect("valid plan");
        let mut a_vals = vec![0.0; plan.a_nnz()];
        for col in 0..b {
            for p in plan.a_col_ptr()[col]..plan.a_col_ptr()[col + 1] {
                let row = plan.a_row_idx()[p];
                a_vals[p] = if row == col {
                    5.2 + 0.35 * (row as f64)
                } else {
                    -0.42 + 0.03 * ((row + col) as f64)
                };
            }
        }

        let mut ws = SparseGaussianWorkspace::for_plan(&plan);
        // Pre-seed non-zero values to verify VJP accumulation semantics.
        let seed_a = 0.25_f64;
        let seed_h = -0.5_f64;
        let mut d_a = vec![seed_a; plan.a_nnz()];
        let mut d_h = vec![seed_h; b];

        let lp = plan
            .log_marginal_vjp(&a_vals, &h_vec, adj, &mut ws, &mut d_a, &mut d_h)
            .expect("log_marginal_vjp ok");
        let lp_ref = dense_log_marginal_ref(&dense_from_lower_csc(&plan, &a_vals), &h_vec, b);
        assert!(
            (lp - lp_ref).abs() < 1e-13,
            "{name}: log_marginal {lp} vs dense {lp_ref}"
        );

        // Central FD check for every component of `linear_h`.
        for i in 0..b {
            let mut hp = h_vec.clone();
            let mut hm = h_vec.clone();
            hp[i] += eps;
            hm[i] -= eps;
            let fp = plan.log_marginal(&a_vals, &hp, &mut ws).unwrap();
            let fm = plan.log_marginal(&a_vals, &hm, &mut ws).unwrap();
            let fd = adj * (fp - fm) / (2.0 * eps);
            let got = d_h[i] - seed_h;
            assert!(
                (got - fd).abs() < 1e-7 * (1.0 + fd.abs()),
                "{name}: d_h[{i}] got={got} fd={fd}"
            );
        }

        // Central FD check for every stored lower-triangular nonzero of `H`.
        for p in 0..plan.a_nnz() {
            let mut ap = a_vals.clone();
            let mut am = a_vals.clone();
            ap[p] += eps;
            am[p] -= eps;
            let fp = plan.log_marginal(&ap, &h_vec, &mut ws).unwrap();
            let fm = plan.log_marginal(&am, &h_vec, &mut ws).unwrap();
            let fd = adj * (fp - fm) / (2.0 * eps);
            let got = d_a[p] - seed_a;
            assert!(
                (got - fd).abs() < 1e-7 * (1.0 + fd.abs()),
                "{name}: d_a[{p}] got={got} fd={fd}"
            );
        }

        // Undersized gradient outputs or non-finite adj must return `None` cleanly.
        let mut short_da = vec![0.0; plan.a_nnz() - 1];
        assert!(
            plan.log_marginal_vjp(&a_vals, &h_vec, adj, &mut ws, &mut short_da, &mut d_h)
                .is_none()
        );
        assert!(
            plan.log_marginal_vjp(&a_vals, &h_vec, f64::NAN, &mut ws, &mut d_a, &mut d_h)
                .is_none()
        );
    }
}

#[cfg(test)]
/// 6th-order Richardson-extrapolated central finite difference (truncation `O(h^6)`).
fn richardson_fd4(mut f: impl FnMut(f64) -> f64, x0: f64, h: f64) -> f64 {
    let fd4 = |step: f64, f: &mut dyn FnMut(f64) -> f64| {
        let fm2 = f(x0 - 2.0 * step);
        let fm1 = f(x0 - step);
        let fp1 = f(x0 + step);
        let fp2 = f(x0 + 2.0 * step);
        (fm2 - 8.0 * fm1 + 8.0 * fp1 - fp2) / (12.0 * step)
    };
    let coarse = fd4(h, &mut f);
    let fine = fd4(0.5 * h, &mut f);
    (16.0 * fine - coarse) / 15.0
}

#[cfg(test)]
#[test]
fn miri_transport_roundtrip_and_jacobian_topologies() {
    use crate::linalg::{chol_log_det, cholesky_in_place};
    // Verify `x = L^{-T} (v + u)`, exact inverse `u = L^T x - v`, and `log_jac == -sum ln L_ii`
    // across tridiagonal, arrowhead, and 2x3 grid topologies (with fill-in).
    let cases: Vec<(&str, usize, Vec<(usize, usize)>)> = vec![
        (
            "tridiagonal",
            5,
            (0..5)
                .map(|i| (i, i))
                .chain((0..4).map(|i| (i + 1, i)))
                .collect(),
        ),
        (
            "arrowhead",
            5,
            (0..5)
                .map(|i| (i, i))
                .chain((0..4).map(|i| (4, i)))
                .collect(),
        ),
        (
            "grid_2x3",
            6,
            (0..6)
                .map(|i| (i, i))
                .chain([(0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5)])
                .collect(),
        ),
    ];

    for (name, b, pairs) in cases {
        let plan = SparseGaussianPlan::try_new(b, &pairs).expect("valid plan");
        let mut a_vals = vec![0.0; plan.a_nnz()];
        for col in 0..b {
            for p in plan.a_col_ptr()[col]..plan.a_col_ptr()[col + 1] {
                let row = plan.a_row_idx()[p];
                a_vals[p] = if row == col {
                    4.8 + 0.3 * (row as f64)
                } else {
                    -0.38 + 0.02 * ((row + col) as f64)
                };
            }
        }
        let v: Vec<f64> = (0..b).map(|i| 0.3 * (i as f64) - 0.5).collect();
        let u: Vec<f64> = (0..b).map(|i| -0.4 * (i as f64) + 0.7).collect();

        let mut ws = SparseGaussianWorkspace::for_plan(&plan);
        let mut x = vec![0.0; b];
        let log_jac = plan
            .transport(&a_vals, &v, &u, &mut ws, &mut x)
            .expect("transport ok");

        let mut dense_l = dense_from_lower_csc(&plan, &a_vals);
        cholesky_in_place(&mut dense_l, b).expect("dense SPD");
        let expected_lj = -0.5 * chol_log_det(&dense_l, b);
        assert!(
            (log_jac - expected_lj).abs() < 1e-13,
            "{name}: log_jac {log_jac} vs {expected_lj}"
        );

        // Exact inverse roundtrip: `L^T x - v == u`.
        let mut u_rt = vec![0.0; b];
        let inv_lj = plan
            .inverse_transport_from_l(&ws.l_vals, &v, &x, &mut u_rt)
            .expect("inverse ok");
        assert!((inv_lj - log_jac).abs() < 1e-14);
        for i in 0..b {
            assert!(
                (u_rt[i] - u[i]).abs() < 1e-13,
                "{name}: u_rt[{i}]={} vs u[{i}]={}",
                u_rt[i],
                u[i]
            );
        }
    }
}

#[cfg(test)]
#[test]
fn miri_transport_vjp_fd_parity_and_tiny_sigma() {
    // 1. General sparse topology (2x3 grid with fill-in): exact < 1e-12 VJP w.r.t. (L, v, u)
    //    AND w.r.t. (Q_lower, v, u) via sparse Cholesky reverse-mode VJP.
    let b = 6usize;
    let pairs: Vec<(usize, usize)> = (0..b)
        .map(|i| (i, i))
        .chain([(0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5)])
        .collect();
    let plan = SparseGaussianPlan::try_new(b, &pairs).expect("grid plan");
    let mut a_vals = vec![0.0; plan.a_nnz()];
    for col in 0..b {
        for p in plan.a_col_ptr()[col]..plan.a_col_ptr()[col + 1] {
            let row = plan.a_row_idx()[p];
            a_vals[p] = if row == col {
                5.4 + 0.25 * (row as f64)
            } else {
                -0.35 + 0.02 * ((row + col) as f64)
            };
        }
    }
    let v = vec![0.3, -0.6, 0.9, -0.2, 0.5, -0.4];
    let u = vec![-0.7, 0.4, -0.1, 0.8, -0.5, 0.6];
    let g_x = vec![1.2, -0.8, 0.5, 0.9, -1.1, 0.3];
    let g_lj = 1.7_f64;

    let mut ws = SparseGaussianWorkspace::for_plan(&plan);
    let mut x = vec![0.0; b];
    let mut d_a = vec![0.0; plan.a_nnz()];
    let mut d_v = vec![0.0; b];
    let mut d_u = vec![0.0; b];
    let lj = plan
        .transport_vjp(
            &a_vals, &v, &u, &g_x, g_lj, &mut ws, &mut x, &mut d_a, &mut d_v, &mut d_u,
        )
        .expect("transport_vjp ok");
    assert!(lj.is_finite());

    let scalar_obj = |a: &[f64], vv: &[f64], uu: &[f64]| -> f64 {
        let mut w_local = SparseGaussianWorkspace::for_plan(&plan);
        let mut x_local = vec![0.0; b];
        let j = plan
            .transport(a, vv, uu, &mut w_local, &mut x_local)
            .expect("fd eval");
        let dot: f64 = g_x.iter().zip(&x_local).map(|(g, xi)| g * xi).sum();
        dot + g_lj * j
    };

    let h = 5e-3;
    for p in 0..plan.a_nnz() {
        let fd = richardson_fd4(
            |val| {
                let mut a_tmp = a_vals.clone();
                a_tmp[p] = val;
                scalar_obj(&a_tmp, &v, &u)
            },
            a_vals[p],
            h,
        );
        assert!(
            (d_a[p] - fd).abs() < 1e-12 * (1.0 + fd.abs()),
            "grid d_a[{p}]: got={} fd={} diff={:.3e}",
            d_a[p],
            fd,
            (d_a[p] - fd).abs()
        );
    }
    for i in 0..b {
        let fd_v = richardson_fd4(
            |val| {
                let mut v_tmp = v.clone();
                v_tmp[i] = val;
                scalar_obj(&a_vals, &v_tmp, &u)
            },
            v[i],
            h,
        );
        assert!(
            (d_v[i] - fd_v).abs() < 1e-12 * (1.0 + fd_v.abs()),
            "grid d_v[{i}]: got={} fd={}",
            d_v[i],
            fd_v
        );
        let fd_u = richardson_fd4(
            |val| {
                let mut u_tmp = u.clone();
                u_tmp[i] = val;
                scalar_obj(&a_vals, &v, &u_tmp)
            },
            u[i],
            h,
        );
        assert!(
            (d_u[i] - fd_u).abs() < 1e-12 * (1.0 + fd_u.abs()),
            "grid d_u[{i}]: got={} fd={}",
            d_u[i],
            fd_u
        );
    }

    // Also verify `transport_from_l_vjp` directly w.r.t. `l_vals`.
    let l_base = ws.l_vals.clone();
    let mut w_buf = vec![0.0; b];
    let mut d_l = vec![0.0; plan.l_nnz()];
    let mut d_v2 = vec![0.0; b];
    let mut d_u2 = vec![0.0; b];
    assert!(plan.transport_from_l_vjp(
        &l_base, &x, &g_x, g_lj, &mut w_buf, &mut d_l, &mut d_v2, &mut d_u2
    ));
    for p in 0..plan.l_nnz() {
        let fd = richardson_fd4(
            |val| {
                let mut l_tmp = l_base.clone();
                l_tmp[p] = val;
                let mut x_tmp = vec![0.0; b];
                let j = plan
                    .transport_from_l(&l_tmp, &v, &u, &mut x_tmp)
                    .expect("fd l");
                g_x.iter().zip(&x_tmp).map(|(g, xi)| g * xi).sum::<f64>() + g_lj * j
            },
            l_base[p],
            h,
        );
        assert!(
            (d_l[p] - fd).abs() < 1e-12 * (1.0 + fd.abs()),
            "grid d_l[{p}]: got={} fd={} diff={:.3e}",
            d_l[p],
            fd,
            (d_l[p] - fd).abs()
        );
    }

    // 2. SV tridiagonal precision `Q(phi, sigma) = B_phi^T B_phi + sigma^2 D` + innovations
    //    `h_std = B_phi L^{-T}(v + u)`, verified at normal sigma AND extreme `sigma = exp(-40)`.
    let t_len = 8usize;
    let tri = SparseGaussianPlan::tridiagonal(t_len).expect("tridiag plan");
    let obs_prec = vec![0.5, 0.0, 1.2, 0.3, 0.8, 0.0, 2.1, 0.4];
    let v_sv: Vec<f64> = (0..t_len).map(|i| 0.15 * (i as f64) - 0.4).collect();
    let u_sv: Vec<f64> = (0..t_len).map(|i| -0.25 * (i as f64) + 0.5).collect();
    let g_hstd: Vec<f64> = (0..t_len).map(|i| 0.4 - 0.1 * (i as f64)).collect();
    let g_lj_sv = 1.3_f64;

    for &sigma in &[0.35_f64, 1e-6_f64, (-40.0_f64).exp()] {
        let phi = 0.85_f64;
        let eval_sv = |phi_in: f64, sigma_in: f64| -> (Vec<f64>, f64) {
            let mut q_vals = vec![0.0; tri.a_nnz()];
            assert!(sv_precision_fill(
                &tri,
                phi_in,
                sigma_in,
                &obs_prec,
                &mut q_vals
            ));
            let mut w = SparseGaussianWorkspace::for_plan(&tri);
            let mut x_tmp = vec![0.0; t_len];
            let lj_q = tri
                .transport(&q_vals, &v_sv, &u_sv, &mut w, &mut x_tmp)
                .expect("sv transport finite");
            let mut h_std = vec![0.0; t_len];
            let lj_b = sv_apply_innovations(phi_in, &x_tmp, &mut h_std).expect("sv innovations");
            let total_lj = lj_b + lj_q;
            assert!(total_lj.is_finite());
            assert!(h_std.iter().all(|v| v.is_finite()));
            (h_std, total_lj)
        };

        // Forward + exact VJP w.r.t. (phi, sigma).
        let mut q_vals = vec![0.0; tri.a_nnz()];
        assert!(sv_precision_fill(&tri, phi, sigma, &obs_prec, &mut q_vals));
        let mut w_sv = SparseGaussianWorkspace::for_plan(&tri);
        let mut x_sv = vec![0.0; t_len];
        let lj_q = tri
            .transport(&q_vals, &v_sv, &u_sv, &mut w_sv, &mut x_sv)
            .expect("sv transport");
        let mut h_std = vec![0.0; t_len];
        let lj_b = sv_apply_innovations(phi, &x_sv, &mut h_std).expect("sv innovations");
        assert!((lj_b + lj_q).is_finite());

        // At sigma = exp(-40), Q == B_phi^T B_phi so total_lj == 0 and B_phi L^{-T} is orthogonal!
        if sigma < 1e-15 {
            assert!(
                (lj_b + lj_q).abs() < 1e-14,
                "tiny-sigma log_jac={}",
                lj_b + lj_q
            );
            // Check exact orthogonality: ||B_phi L^{-T} u|| == ||u|| when v = 0.
            let zeros = vec![0.0; t_len];
            let mut x0 = vec![0.0; t_len];
            let mut y0 = vec![0.0; t_len];
            let _ = tri
                .transport(&q_vals, &zeros, &u_sv, &mut w_sv, &mut x0)
                .unwrap();
            let _ = sv_apply_innovations(phi, &x0, &mut y0).unwrap();
            let norm_u: f64 = u_sv.iter().map(|z| z * z).sum();
            let norm_y: f64 = y0.iter().map(|z| z * z).sum();
            assert!((norm_u - norm_y).abs() < 1e-13);
            // Restore ws.l_vals for VJP test.
            let _ = tri
                .transport(&q_vals, &v_sv, &u_sv, &mut w_sv, &mut x_sv)
                .unwrap();
        }

        // Exact inverse roundtrip through innovations + transport.
        let mut x_rt = vec![0.0; t_len];
        let _ = sv_solve_innovations(phi, &h_std, &mut x_rt).expect("inv innovations");
        let mut u_rt = vec![0.0; t_len];
        let _ = tri
            .inverse_transport_from_l(&w_sv.l_vals, &v_sv, &x_rt, &mut u_rt)
            .expect("inv transport");
        for i in 0..t_len {
            assert!((u_rt[i] - u_sv[i]).abs() < 1e-12);
        }

        // Backprop from (h_std, lj_b + lj_q) -> (phi, sigma).
        let mut g_x_sv = vec![0.0; t_len];
        let d_phi_b = sv_apply_innovations_vjp(phi, &x_sv, &g_hstd, g_lj_sv, &mut g_x_sv)
            .expect("innovations vjp");
        let mut d_q = vec![0.0; tri.a_nnz()];
        let mut d_v_sv = vec![0.0; t_len];
        let mut d_u_sv = vec![0.0; t_len];
        assert!(tri.transport_vjp_from_l_into_slices(
            &w_sv.l_vals,
            &x_sv,
            &g_x_sv,
            g_lj_sv,
            &mut w_sv.l_adj,
            &mut w_sv.rhs,
            &mut d_q,
            &mut d_v_sv,
            &mut d_u_sv,
        ));
        let (d_phi_q, d_sigma) =
            sv_precision_vjp(&tri, phi, sigma, &obs_prec, &d_q).expect("sv_precision_vjp");
        let d_phi = d_phi_b + d_phi_q;
        assert!(d_phi.is_finite() && d_sigma.is_finite());

        let sv_obj = |p: f64, s: f64| -> f64 {
            let (hs, lj_tot) = eval_sv(p, s);
            g_hstd.iter().zip(&hs).map(|(g, hi)| g * hi).sum::<f64>() + g_lj_sv * lj_tot
        };
        let fd_phi = richardson_fd4(|p| sv_obj(p, sigma), phi, 1.2e-3);
        assert!(
            (d_phi - fd_phi).abs() < 1e-12 * (1.0 + fd_phi.abs()),
            "sv(sigma={sigma:.3e}) d_phi={d_phi} fd={fd_phi} diff={:.3e}",
            (d_phi - fd_phi).abs()
        );
        if sigma >= 1e-2 {
            let fd_sigma = richardson_fd4(|s| sv_obj(phi, s), sigma, 5e-3);
            assert!(
                (d_sigma - fd_sigma).abs() < 1e-12 * (1.0 + fd_sigma.abs()),
                "sv(sigma={sigma:.3e}) d_sigma={d_sigma} fd={fd_sigma} diff={:.3e}",
                (d_sigma - fd_sigma).abs()
            );
        } else {
            // At tiny sigma = exp(-40), d_sigma = O(sigma) must stay finite and tiny.
            assert!(d_sigma.abs() < 1e-4);
        }
    }
}

#[cfg(test)]
#[test]
fn miri_transport_negative_controls_fail_closed() {
    let tri = SparseGaussianPlan::tridiagonal(4).expect("tridiag");
    let mut ws = SparseGaussianWorkspace::for_plan(&tri);
    let v = [0.1, -0.2, 0.3, -0.4];
    let u = [0.5, 0.2, -0.1, 0.3];
    let mut x = [0.0; 4];
    let mut q = vec![0.0; tri.a_nnz()];

    // |phi| >= 1, NaN/Inf/overflowing sigma, negative obs_prec all fail closed.
    assert!(!sv_precision_fill(&tri, 1.0, 0.2, &[0.5; 4], &mut q));
    assert!(!sv_precision_fill(&tri, -1.0, 0.2, &[0.5; 4], &mut q));
    assert!(!sv_precision_fill(&tri, 1.05, 0.2, &[0.5; 4], &mut q));
    assert!(!sv_precision_fill(&tri, f64::NAN, 0.2, &[0.5; 4], &mut q));
    assert!(!sv_precision_fill(&tri, 0.5, f64::NAN, &[0.5; 4], &mut q));
    assert!(!sv_precision_fill(
        &tri,
        0.5,
        f64::INFINITY,
        &[0.5; 4],
        &mut q
    ));
    assert!(!sv_precision_fill(&tri, 0.5, 1e200, &[0.5; 4], &mut q));
    assert!(!sv_precision_fill(
        &tri,
        0.5,
        0.2,
        &[0.5, -0.01, 0.5, 0.5],
        &mut q
    ));
    assert!(!sv_precision_fill(
        &tri,
        0.5,
        0.2,
        &[0.5, f64::NAN, 0.5, 0.5],
        &mut q
    ));
    // Signed and zero finite sigma are valid (svPrecision_posDef depends only on sigma^2 >= 0).
    let mut q_neg = vec![0.0; tri.a_nnz()];
    let mut q_pos = vec![0.0; tri.a_nnz()];
    assert!(sv_precision_fill(&tri, 0.5, -0.35, &[0.5; 4], &mut q_neg));
    assert!(sv_precision_fill(&tri, 0.5, 0.35, &[0.5; 4], &mut q_pos));
    assert_eq!(q_neg, q_pos);
    let (dp_neg, ds_neg) =
        sv_precision_vjp(&tri, 0.5, -0.35, &[0.5; 4], &vec![1.0; tri.a_nnz()]).expect("neg vjp");
    let (dp_pos, ds_pos) =
        sv_precision_vjp(&tri, 0.5, 0.35, &[0.5; 4], &vec![1.0; tri.a_nnz()]).expect("pos vjp");
    assert!((dp_neg - dp_pos).abs() < 1e-15);
    assert!((ds_neg + ds_pos).abs() < 1e-15);
    assert!(sv_precision_fill(&tri, 0.5, 0.0, &[0.5; 4], &mut q_neg));
    assert!(sv_apply_innovations(1.0, &u, &mut x).is_none());
    assert!(sv_apply_innovations(-1.0, &u, &mut x).is_none());

    // Non-SPD matrix (negative pivot or indefinite off-diagonal) fails closed.
    assert!(sv_precision_fill(&tri, 0.5, 0.2, &[0.5; 4], &mut q));
    let mut bad_q = q.clone();
    bad_q[tri.find_a_slot(1, 0).unwrap()] = 10.0; // makes matrix indefinite
    assert!(tri.transport(&bad_q, &v, &u, &mut ws, &mut x).is_none());

    let mut nan_q = q.clone();
    nan_q[0] = f64::NAN;
    assert!(tri.transport(&nan_q, &v, &u, &mut ws, &mut x).is_none());

    // Non-positive diagonal in L fails closed in transport_from_l.
    let _ = tri.transport(&q, &v, &u, &mut ws, &mut x).unwrap();
    let mut bad_l = ws.l_vals.clone();
    bad_l[tri.l_col_ptr()[2]] = 0.0;
    assert!(tri.transport_from_l(&bad_l, &v, &u, &mut x).is_none());
    bad_l[tri.l_col_ptr()[2]] = -1.0;
    assert!(tri.transport_from_l(&bad_l, &v, &u, &mut x).is_none());

    // Non-finite v or u fails closed.
    assert!(
        tri.transport(&q, &[0.0, f64::NAN, 0.0, 0.0], &u, &mut ws, &mut x)
            .is_none()
    );
    assert!(
        tri.transport(&q, &v, &[0.0, f64::INFINITY, 0.0, 0.0], &mut ws, &mut x)
            .is_none()
    );
}

#[cfg(test)]
#[test]
fn multi_shape_sparse_gaussian_parity_tridiag_banded_arrowhead_and_grid() {
    // Verify exact <= 1e-12 parity across small, awkward prime (137), medium, and large (500)
    // dimensions for:
    // - cached `is_banded` / `lower_bandwidth` / `is_tridiagonal_canonical`
    // - left-looking `factor_llt_into` & tridiagonal fast path
    // - reverse left-looking `factor_llt_vjp_in_place`
    // - fast `selected_inverse_into` vs standalone `takahashi_selected_inverse`
    // - `log_marginal_vjp` & `transport_vjp`
    let verify_plan = |name: &str, plan: &SparseGaussianPlan, a_vals: &[f64]| {
        let n = plan.dim();
        let mut ws = SparseGaussianWorkspace::for_plan(plan);

        // 1. Factor LLT via workspace and via slice API must agree bit-for-bit.
        let mut l_slice = vec![0.0; plan.l_nnz()];
        let ld_ws = plan
            .factor_llt_with_work(a_vals, &mut ws.l_vals, &mut ws.work)
            .unwrap_or_else(|| panic!("{name}: ws factor_llt failed"));
        let ld_sl = plan
            .factor_llt_into(a_vals, &mut l_slice)
            .unwrap_or_else(|| panic!("{name}: slice factor_llt failed"));
        assert!((ld_ws - ld_sl).abs() <= 1e-14, "{name}: log_det mismatch");
        assert_eq!(
            ws.l_vals, l_slice,
            "{name}: L mismatch between ws and slice"
        );

        // 2. Selected inverse via fast plan method must match standalone `takahashi_selected_inverse`.
        let mut z_fast = vec![0.0; plan.l_nnz()];
        let mut z_ref = vec![0.0; plan.l_nnz()];
        assert!(plan.selected_inverse_into(&ws.l_vals, &mut z_fast));
        assert!(takahashi_selected_inverse(
            n,
            plan.l_col_ptr(),
            plan.l_row_idx(),
            &ws.l_vals,
            &mut z_ref,
        ));
        let mut max_z_err = 0.0_f64;
        for (a, b) in z_fast.iter().zip(&z_ref) {
            max_z_err = max_z_err.max((a - b).abs() / (1.0 + b.abs()));
        }
        assert!(
            max_z_err <= 1e-12,
            "{name}: Takahashi selected inverse mismatch {max_z_err:.3e}"
        );

        // 3. Verify `L L^T x == A x` for a deterministic probe vector `x`.
        let x: Vec<f64> = (0..n)
            .map(|i| (((i * 13 + 7) as f64) * 0.27).sin())
            .collect();
        let mut ax = vec![0.0; n];
        for col in 0..n {
            for p in plan.a_col_ptr()[col]..plan.a_col_ptr()[col + 1] {
                let row = plan.a_row_idx()[p];
                let v = a_vals[p];
                ax[row] += v * x[col];
                if row != col {
                    ax[col] += v * x[row];
                }
            }
        }
        let mut solved = vec![0.0; n];
        assert!(plan.solve_spd_into(&ws.l_vals, &ax, &mut solved));
        let mut max_solve_err = 0.0_f64;
        for i in 0..n {
            max_solve_err = max_solve_err.max((solved[i] - x[i]).abs());
        }
        assert!(
            max_solve_err <= 1e-11,
            "{name}: solve_spd roundtrip error {max_solve_err:.3e}"
        );

        // 4. Verify `log_marginal_vjp` and `transport_vjp` consistency (and FD spot-checks).
        let h: Vec<f64> = (0..n).map(|i| 0.3 * ((i as f64) * 0.19).cos()).collect();
        let mut d_a_lm = vec![0.0; plan.a_nnz()];
        let mut d_h_lm = vec![0.0; n];
        let lp = plan
            .log_marginal_vjp(a_vals, &h, 1.0, &mut ws, &mut d_a_lm, &mut d_h_lm)
            .unwrap_or_else(|| panic!("{name}: log_marginal_vjp failed"));
        assert!(lp.is_finite());

        let v: Vec<f64> = (0..n).map(|i| 0.15 * ((i as f64) * 0.23).sin()).collect();
        let u: Vec<f64> = (0..n).map(|i| -0.2 * ((i as f64) * 0.17).cos()).collect();
        let g_x: Vec<f64> = (0..n)
            .map(|i| 0.25 * (((i + 3) as f64) * 0.31).sin())
            .collect();
        let mut x_tr = vec![0.0; n];
        let mut d_a_tr = vec![0.0; plan.a_nnz()];
        let mut d_v_tr = vec![0.0; n];
        let mut d_u_tr = vec![0.0; n];
        let lj = plan
            .transport_vjp(
                a_vals,
                &v,
                &u,
                &g_x,
                1.25,
                &mut ws,
                &mut x_tr,
                &mut d_a_tr,
                &mut d_v_tr,
                &mut d_u_tr,
            )
            .unwrap_or_else(|| panic!("{name}: transport_vjp failed"));
        assert!(lj.is_finite());

        // 6th-order Richardson directional FD check along dense perturbation `delta_a` for both VJPs.
        let delta_a: Vec<f64> = (0..plan.a_nnz())
            .map(|k| 0.05 * (((k * 11 + 3) as f64) * 0.41).sin())
            .collect();
        let h_fd = 2e-3;
        let fd_lm = richardson_fd4(
            |t| {
                let a_t: Vec<f64> = a_vals
                    .iter()
                    .zip(&delta_a)
                    .map(|(&a, &da)| a + t * da)
                    .collect();
                plan.log_marginal(&a_t, &h, &mut ws).unwrap()
            },
            0.0,
            h_fd,
        );
        let dir_lm: f64 = d_a_lm.iter().zip(&delta_a).map(|(g, d)| g * d).sum();
        assert!(
            (dir_lm - fd_lm).abs() <= 1e-10 * (1.0 + lp.abs() + fd_lm.abs()),
            "{name}: log_marginal directional VJP got={dir_lm} fd={fd_lm} diff={:.3e}",
            (dir_lm - fd_lm).abs()
        );

        let mut x_tmp = vec![0.0; n];
        let fd_tr = richardson_fd4(
            |t| {
                let a_t: Vec<f64> = a_vals
                    .iter()
                    .zip(&delta_a)
                    .map(|(&a, &da)| a + t * da)
                    .collect();
                let lj_t = plan.transport(&a_t, &v, &u, &mut ws, &mut x_tmp).unwrap();
                g_x.iter().zip(&x_tmp).map(|(g, x)| g * x).sum::<f64>() + 1.25 * lj_t
            },
            0.0,
            h_fd,
        );
        let dir_tr: f64 = d_a_tr.iter().zip(&delta_a).map(|(g, d)| g * d).sum();
        assert!(
            (dir_tr - fd_tr).abs() <= 1e-10 * (1.0 + lj.abs() + fd_tr.abs()),
            "{name}: transport directional VJP got={dir_tr} fd={fd_tr} diff={:.3e}",
            (dir_tr - fd_tr).abs()
        );
    };

    for &n in &[16usize, 64, 137, 500] {
        // 1. Tridiagonal
        let tri = SparseGaussianPlan::tridiagonal(n).expect("tridiag");
        assert!(tri.is_tridiagonal_canonical());
        assert_eq!(tri.lower_bandwidth(), 1);
        assert!(tri.is_banded(1));
        assert!(!tri.is_banded(0));
        let obs_prec: Vec<f64> = (0..n).map(|i| 0.4 + 0.1 * ((i % 5) as f64)).collect();
        let mut q = vec![0.0; tri.a_nnz()];
        assert!(sv_precision_fill(&tri, 0.89, 0.25, &obs_prec, &mut q));
        verify_plan(&format!("tridiag_{n}"), &tri, &q);

        // 2. Banded (bw = 4)
        let bw = 4usize;
        let mut b_pairs = Vec::new();
        for j in 0..n {
            for i in j..=(j + bw).min(n - 1) {
                b_pairs.push((i, j));
            }
        }
        let banded = SparseGaussianPlan::try_new(n, &b_pairs).expect("banded");
        assert!(!banded.is_tridiagonal_canonical());
        assert_eq!(banded.lower_bandwidth(), bw);
        assert!(banded.is_banded(bw));
        assert!(!banded.is_banded(bw - 1));
        let mut a_b = vec![0.0; banded.a_nnz()];
        for col in 0..n {
            for p in banded.a_col_ptr()[col]..banded.a_col_ptr()[col + 1] {
                let row = banded.a_row_idx()[p];
                a_b[p] = if row == col {
                    6.0 + 0.01 * (row as f64)
                } else {
                    -0.25 / ((row - col) as f64)
                };
            }
        }
        verify_plan(&format!("banded4_{n}"), &banded, &a_b);

        // 3. Arrowhead (8 hubs)
        let hubs = 8usize;
        let leaves = n - hubs;
        let mut ah_pairs = Vec::new();
        for i in 0..n {
            ah_pairs.push((i, i));
        }
        for l in 0..leaves {
            for h in leaves..n {
                ah_pairs.push((h, l));
            }
        }
        for h1 in leaves..n {
            for h2 in (h1 + 1)..n {
                ah_pairs.push((h2, h1));
            }
        }
        let ah = SparseGaussianPlan::try_new(n, &ah_pairs).expect("arrowhead");
        assert!(!ah.is_tridiagonal_canonical());
        assert!(!ah.is_banded(1));
        let mut a_ah = vec![0.0; ah.a_nnz()];
        for col in 0..n {
            for p in ah.a_col_ptr()[col]..ah.a_col_ptr()[col + 1] {
                let row = ah.a_row_idx()[p];
                a_ah[p] = if row == col {
                    (n as f64) * 0.2 + 5.0
                } else {
                    -0.05
                };
            }
        }
        verify_plan(&format!("arrow8_{n}"), &ah, &a_ah);
    }

    // 4. 2D AMD grids (non-banded with fill-in): 4x4, 8x8, 12x12, 22x22 (484).
    for &side in &[4usize, 8, 12, 22] {
        let n = side * side;
        let mut pairs = Vec::new();
        for i in 0..n {
            pairs.push((i, i));
        }
        for r in 0..side {
            for c in 0..side {
                let u = r * side + c;
                if c + 1 < side {
                    pairs.push((u, u + 1));
                }
                if r + 1 < side {
                    pairs.push((u, u + side));
                }
            }
        }
        let (grid, _, _) = SparseGaussianPlan::try_new_amd(n, &pairs).expect("grid amd");
        assert!(!grid.is_tridiagonal_canonical());
        let mut a_g = vec![0.0; grid.a_nnz()];
        for col in 0..n {
            for p in grid.a_col_ptr()[col]..grid.a_col_ptr()[col + 1] {
                let row = grid.a_row_idx()[p];
                a_g[p] = if row == col { 5.5 } else { -0.4 };
            }
        }
        verify_plan(&format!("grid_{side}x{side}"), &grid, &a_g);
    }
}
