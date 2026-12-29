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

/// Reusable scratch buffers for [`SparseGaussianPlan`] factorization, selected inverse,
/// `log_marginal`, and `log_marginal_vjp` (zero per-call heap allocations once warm).
#[derive(Clone, Debug, Default)]
pub struct SparseGaussianWorkspace {
    /// Lower-triangular simplicial Cholesky values `L` (`len >= l_nnz`).
    pub l_vals: Vec<f64>,
    /// Takahashi selected inverse values `Z = H^{-1}` on `L`'s sparsity (`len >= l_nnz`).
    pub z_vals: Vec<f64>,
    /// Conditional mode / solution `w* = H^{-1} h` (`len >= dim`).
    pub w_star: Vec<f64>,
}

impl SparseGaussianWorkspace {
    /// Allocate a workspace sized for `plan`.
    #[must_use]
    pub fn for_plan(plan: &SparseGaussianPlan) -> Self {
        Self {
            l_vals: vec![0.0; plan.l_nnz()],
            z_vals: vec![0.0; plan.l_nnz()],
            w_star: vec![0.0; plan.dim()],
        }
    }

    /// Ensure buffers are at least large enough for `plan`.
    pub fn ensure_for(&mut self, plan: &SparseGaussianPlan) {
        let l_nnz = plan.l_nnz();
        if self.l_vals.len() < l_nnz {
            self.l_vals.resize(l_nnz, 0.0);
        }
        if self.z_vals.len() < l_nnz {
            self.z_vals.resize(l_nnz, 0.0);
        }
        if self.w_star.len() < plan.dim() {
            self.w_star.resize(plan.dim(), 0.0);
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
}

impl SparseGaussianPlan {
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
        for col in 0..dim {
            let s = u32::try_from(l_col_ptr[col]).ok()?;
            let e = u32::try_from(l_col_ptr[col + 1]).ok()?;
            if v09_csc_col_span_valid(s, e, l_nnz_u32) != 1 {
                return None;
            }
            let col32 = u32::try_from(col).ok()?;
            for p in (l_col_ptr[col] + 1)..l_col_ptr[col + 1] {
                let rk32 = u32::try_from(l_row_idx[p]).ok()?;
                let p32 = u32::try_from(p).ok()?;
                if v09_takahashi_offdiag_valid(col32, rk32, dim_u32, p32, e, l_nnz_u32) != 1 {
                    return None;
                }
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

        Some(Self {
            dim,
            etree,
            a_col_ptr,
            a_row_idx,
            l_col_ptr,
            l_row_idx,
            a_to_l_pos,
            a_is_offdiag,
        })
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

    /// Returns `true` iff every nonzero of `L` lies within lower half-bandwidth `bandwidth`
    /// (`row - col <= bandwidth`), checked via `v09_banded_lower_slot_valid`.
    #[must_use]
    pub fn is_banded(&self, bandwidth: usize) -> bool {
        let (Ok(dim32), Ok(bw32)) = (u32::try_from(self.dim), u32::try_from(bandwidth)) else {
            return false;
        };
        for col in 0..self.dim {
            let Ok(col32) = u32::try_from(col) else {
                return false;
            };
            for &row in &self.l_row_idx[self.l_col_ptr[col]..self.l_col_ptr[col + 1]] {
                let Ok(row32) = u32::try_from(row) else {
                    return false;
                };
                if v09_banded_lower_slot_valid(row32, col32, dim32, bw32) != 1 {
                    return false;
                }
            }
        }
        true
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

    /// Pure-Rust numeric right-looking simplicial Cholesky factorization `H = L L^T` into
    /// `l_vals[..l_nnz]`.
    ///
    /// Returns `Some(log_det_h)` where `log_det_h = 2 * sum_j ln(L_{jj})`, or `None` if `H` is
    /// not strictly positive definite or buffers are undersized.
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

        let l = &mut l_vals[..l_nnz];
        l.fill(0.0);
        for k in 0..a_nnz {
            l[self.a_to_l_pos[k]] = a_lower_vals[k];
        }

        let mut half_log_det = 0.0_f64;
        for k in 0..self.dim {
            let k_start = self.l_col_ptr[k];
            let k_end = self.l_col_ptr[k + 1];
            let piv = l[k_start];
            if !(piv > 0.0) || !piv.is_finite() {
                return None;
            }
            let l_kk = piv.sqrt();
            if !(l_kk > 0.0) || !l_kk.is_finite() {
                return None;
            }
            l[k_start] = l_kk;
            half_log_det += l_kk.ln();

            let inv_l_kk = l_kk.recip();
            for p in (k_start + 1)..k_end {
                let v = l[p] * inv_l_kk;
                if !v.is_finite() {
                    return None;
                }
                l[p] = v;
            }

            // Rank-1 trailing update on every target column `col_j > k` in `L_{*, k}`.
            for pa in (k_start + 1)..k_end {
                let col_j = self.l_row_idx[pa];
                let l_jk = l[pa];
                let mut ptr = self.l_col_ptr[col_j];
                let c_end = self.l_col_ptr[col_j + 1];
                for pb in pa..k_end {
                    let r_b = self.l_row_idx[pb];
                    while ptr < c_end && self.l_row_idx[ptr] < r_b {
                        ptr += 1;
                    }
                    if ptr >= c_end || self.l_row_idx[ptr] != r_b {
                        return None;
                    }
                    l[ptr] -= l[pb] * l_jk;
                    ptr += 1;
                }
            }
        }

        let log_det = 2.0 * half_log_det;
        if log_det.is_finite() {
            Some(log_det)
        } else {
            None
        }
    }

    /// Solve `L y = rhs` in place using lower-triangular CSC factor `l_vals`.
    #[must_use]
    pub fn solve_lower_in_place(&self, l_vals: &[f64], rhs: &mut [f64]) -> bool {
        if l_vals.len() < self.l_nnz() || rhs.len() < self.dim {
            return false;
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
        takahashi_selected_inverse(self.dim, &self.l_col_ptr, &self.l_row_idx, l_vals, z_vals)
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
        let log_det = self.factor_llt_into(a_lower_vals, &mut ws.l_vals)?;
        if !self.solve_spd_into(&ws.l_vals, linear_h, &mut ws.w_star) {
            return None;
        }
        let mut quad = 0.0_f64;
        for i in 0..self.dim {
            quad += linear_h[i] * ws.w_star[i];
        }
        let lp = 0.5 * quad - 0.5 * log_det + (self.dim as f64) * HALF_LN_2PI;
        if lp.is_finite() { Some(lp) } else { None }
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
        let a_nnz = self.a_nnz();
        if !adj.is_finite() || d_a_lower_out.len() < a_nnz || d_linear_h_out.len() < self.dim {
            return None;
        }
        let lp = self.log_marginal(a_lower_vals, linear_h, ws)?;
        if !self.selected_inverse_into(&ws.l_vals, &mut ws.z_vals) {
            return None;
        }

        for i in 0..self.dim {
            d_linear_h_out[i] += adj * ws.w_star[i];
        }

        for col in 0..self.dim {
            let w_c = ws.w_star[col];
            for p in self.a_col_ptr[col]..self.a_col_ptr[col + 1] {
                let row = self.a_row_idx[p];
                let z_rc = ws.z_vals[self.a_to_l_pos[p]];
                let factor = if self.a_is_offdiag[p] { -1.0 } else { -0.5 };
                d_a_lower_out[p] += adj * factor * (z_rc + ws.w_star[row] * w_c);
            }
        }

        if simd::all_finite(&d_a_lower_out[..a_nnz])
            && simd::all_finite(&d_linear_h_out[..self.dim])
        {
            Some(lp)
        } else {
            None
        }
    }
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

        if !takahashi_selected_inverse(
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
