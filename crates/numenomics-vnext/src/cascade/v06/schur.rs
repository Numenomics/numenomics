//! Certified conditional-Gaussian Schur collapse over metered Hessian-vector products
//! (`SchurCollapseV06.lean` + `StructuralPassAndContractV06.lean`, Astra §2.1).
//!
//! Eliminates a conditionally Gaussian block `w` given core coordinates `u` via:
//! 1. Strict admission checks backed by `numenomics_kernels::v06_checkers::*`
//!    ([`SchurCollapseSpec::new`]).
//! 2. Masked distance-2 CPR recovery of the conditional precision `H_WW(u) = -∇²_WW log γ(u, w)`
//!    using `n_colors` metered HVP calls (`1 HVP = 2 grad-equivs`).
//! 3. Stabilized mode-anchored evaluation at `(u, w*)` with `w* = H_WW(u)^{-1} g_W(u, 0)` and
//!    exact conditional Gaussian lifting (`w = w* + L^{-T} ξ`).
//! 4. Envelope-theorem marginal gradient with central finite differences only over declared
//!    `prec_parent_core_indices`.

use core::cell::RefCell;
use core::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::linalg::cholesky::llt::factor::{
    LltRegularization, cholesky_in_place, cholesky_in_place_scratch,
};
use faer::linalg::cholesky::llt::inverse::{
    inverse as llt_inverse, inverse_scratch as llt_inverse_scratch,
};
use faer::linalg::cholesky::llt::solve::{
    solve_in_place_scratch as llt_solve_scratch, solve_in_place_with_conj as llt_solve_in_place,
};
use faer::linalg::matmul::triangular::{BlockStructure, matmul as tri_matmul};
use faer::linalg::triangular_inverse::invert_lower_triangular;
use faer::linalg::triangular_solve::{
    solve_lower_triangular_in_place, solve_upper_triangular_in_place,
};
use faer::reborrow::ReborrowMut;
use faer::sparse::linalg::SupernodalThreshold;
use faer::sparse::linalg::cholesky::{
    CholeskySymbolicParams, SymbolicCholesky, SymbolicCholeskyRaw, SymmetricOrdering,
    factorize_symbolic_cholesky, simplicial,
};
use faer::sparse::linalg::triangular_solve as sparse_tri_solve;
use faer::sparse::{Pair, SparseColMatRef, SymbolicSparseColMat};
use faer::{Accum, Conj, MatMut, MatRef, Par, Side, Spec};
use numenomics_core::oracle::NormalizationProvenance;
use numenomics_core::rng::Substream;
use numenomics_core::simd;
use numenomics_ir::{
    CompiledScalarExpr, ExprBatch, ExprBatchScratch, TapeScratch, WoodburyLinearBlock,
};
use numenomics_kernels::v06_checkers::{
    v06_cpr_color_conflict, v06_ir_pass_admit_structural, v06_output_contract_allows_rqmc,
    v06_schur_block_dims_valid,
};

use crate::cascade::v06::OutputContract;
#[cfg(test)]
use crate::linalg;
use crate::num::HALF_LN_2PI;
use crate::target::Target;

/// Maximum elimination block dimension accepted by [`SchurCollapseSpec::new`].
pub const MAX_SCHUR_BLOCK_DIM: u32 = 4096;

/// Minimum elimination block dimension at which sparse AMD simplicial LLT + Takahashi selected
/// inverse is considered (below this, dense `faer` LLT + inverse is sub-microsecond).
const SPARSE_SCHUR_MIN_DIM: usize = 16;

/// Maximum tolerable relative rounding error `eps * max(|g0|, |g1|) / H_{ii}` when recovering
/// conditional precisions via exact unit-step gradient secants. This is a screening threshold
/// against catastrophic cancellation when `|g_W(u, 0)| >> |H(u) v_c|` (retaining `>= ~7`
/// significant digits on diagonal entries; dense blocks additionally check `||H^{-1}||_inf * ||ΔH||_inf`).
const MAX_SECANT_REL_ROUND_ERR: f64 = 1e-7;

/// Maximum eliminated coefficient dimension `P` accepted by [`WoodburyLinearSpec`].
pub const MAX_WOODBURY_P_DIM: usize = 256;

/// Number of bit-plane `±1` probe vectors for dimension `b`: `ceil(log2(b)).min(8)`.
const fn bit_plane_probe_count(b: usize) -> usize {
    if b < 2 {
        return 0;
    }
    let mut bits = 0usize;
    let mut x = b - 1;
    while x > 0 && bits < 8 {
        bits += 1;
        x >>= 1;
    }
    bits
}

/// Exact number of directions returned by [`non_constant_probe_dirs`].
const fn non_constant_probe_count(b: usize) -> usize {
    if b < 2 {
        0
    } else if b < 3 {
        bit_plane_probe_count(b)
    } else {
        bit_plane_probe_count(b) + 1
    }
}

/// Deterministic non-constant probe directions in eliminated space `R^b`.
///
/// Generates bit-plane `±1` vectors for `k = 0..ceil(log2(b)).min(8)` so that for all
/// `b <= 256`, every distinct coordinate pair `(i, j)` differs on at least one bit-plane
/// probe (deterministically catching every graph-Laplacian edge `(e_i - e_j)(e_i - e_j)^T`),
/// plus 1 seeded splitmix64 Rademacher vector for `b >= 3`.
fn non_constant_probe_dirs(b: usize) -> Vec<Vec<f64>> {
    if b < 2 {
        return Vec::new();
    }
    let n_bits = bit_plane_probe_count(b);
    let mut dirs = Vec::with_capacity(non_constant_probe_count(b));
    for k in 0..n_bits {
        let v: Vec<f64> = (0..b)
            .map(|i| if ((i >> k) & 1) == 0 { 1.0 } else { -1.0 })
            .collect();
        dirs.push(v);
    }
    if b < 3 {
        return dirs;
    }
    let mut state = 0x9e37_79b9_7f4a_7c15_u64 ^ (b as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let mut hashed = Vec::with_capacity(b);
    for _ in 0..b {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        hashed.push(if (z & 1) == 0 { 1.0 } else { -1.0 });
    }
    let collides = |cand: &[f64]| -> bool {
        cand.iter().all(|&v| v == cand[0])
            || dirs.iter().any(|d| {
                cand.iter().zip(d).all(|(&a, &b)| a == b)
                    || cand.iter().zip(d).all(|(&a, &b)| a == -b)
            })
    };
    if collides(&hashed) {
        let fallback: Vec<f64> = (0..b)
            .map(|i| {
                let s = (i / 2) ^ (i / 4);
                if (s & 1) == 0 { 1.0 } else { -1.0 }
            })
            .collect();
        if !collides(&fallback) {
            hashed = fallback;
        }
    }
    dirs.push(hashed);
    dirs
}

/// Stationarity check at conditional mode `w*`, scaling the allowed residual by the
/// floating-point roundoff bound `eps * h_max * 1e4 * (1 + ||u||_inf + ||x||_inf)` so extreme
/// funnel points (`h_max ~ 1e13` under `AffinePeel`) do not falsely trip structural failures
/// while moderate-`h_max` mismatches remain strictly rejected.
#[inline]
fn stationarity_ok(g_w_star_inf: f64, g_w0_inf: f64, h_max: f64, u_norm: f64, x_norm: f64) -> bool {
    if !g_w_star_inf.is_finite()
        || !g_w0_inf.is_finite()
        || !h_max.is_finite()
        || !u_norm.is_finite()
        || !x_norm.is_finite()
    {
        return false;
    }
    let tol =
        1e-3 * (1.0 + g_w0_inf) + f64::EPSILON * h_max.max(0.0) * 1e4 * (1.0 + u_norm + x_norm);
    g_w_star_inf <= tol
}

#[inline]
fn inf_norm(xs: &[f64]) -> f64 {
    xs.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
}

/// Verify that `g_w(u, 0) - g_w(u, v) == expected_action` entrywise for a probe direction `v`.
fn check_probe_grad_diff(
    g_w0: &[f64],
    g1_full: &[f64],
    elim_coords: &[usize],
    expected_action: &[f64],
    scale_hint: f64,
) -> bool {
    for (i, &idx) in elim_coords.iter().enumerate() {
        let g0_i = g_w0[i];
        let g1_i = g1_full[idx];
        let diff = g0_i - g1_i;
        let exp_i = expected_action[i];
        if !g0_i.is_finite() || !g1_i.is_finite() || !diff.is_finite() || !exp_i.is_finite() {
            return false;
        }
        let round_scale = g0_i.abs().max(g1_i.abs());
        if round_scale > 0.0
            && exp_i.abs() > 0.0
            && f64::EPSILON * round_scale > MAX_SECANT_REL_ROUND_ERR * exp_i.abs()
        {
            return false;
        }
        let tol = 1e-7 * exp_i.abs().max(scale_hint);
        if (diff - exp_i).abs() > tol {
            return false;
        }
    }
    true
}

#[inline]
fn secant_diag_well_conditioned(g0: f64, g1: f64, diff: f64) -> bool {
    if !g0.is_finite() || !g1.is_finite() || !diff.is_finite() || !(diff > 0.0) {
        return false;
    }
    let scale = g0.abs().max(g1.abs());
    !(scale > 0.0 && f64::EPSILON * scale > MAX_SECANT_REL_ROUND_ERR * diff)
}

/// Compute `||ΔH||_inf` for symmetric perturbation bounds `row_delta` over `support_pairs`,
/// reusing `dh_row_sums[..b]` without heap allocation.
#[inline]
fn support_delta_inf_norm(
    b: usize,
    support_pairs: &[(usize, usize)],
    row_delta: &[f64],
    dh_row_sums: &mut [f64],
) -> f64 {
    let sums = &mut dh_row_sums[..b];
    sums.fill(0.0);
    for &(r, c) in support_pairs {
        let d = if r == c {
            row_delta[r]
        } else {
            row_delta[r].max(row_delta[c])
        };
        sums[r] += d;
    }
    sums.iter().copied().fold(0.0_f64, f64::max)
}

/// Verify that a recovered dense precision matrix `H` (with symmetric inverse `h_inv` in
/// column-major or row-major layout of size `b * b`) is well-conditioned relative to its
/// row-wise entrywise recovery uncertainty `row_delta`:
/// `||H^{-1}||_2 * ||ΔH||_2 <= ||H^{-1}||_inf * ||ΔH||_inf <= MAX_SECANT_REL_ROUND_ERR`.
/// Rejects blocks where small entry rounding errors dominate weak eigenvalues (and therefore
/// conditional variances in `H^{-1}`).
fn dense_cond_well_conditioned(
    h_inv: &[f64],
    b: usize,
    support_pairs: &[(usize, usize)],
    row_delta: &[f64],
    dh_row_sums: &mut [f64],
) -> bool {
    if h_inv.len() < b * b
        || row_delta.len() < b
        || dh_row_sums.len() < b
        || !simd::all_finite(&h_inv[..b * b])
    {
        return false;
    }
    // Symmetric matrix: column L1 sums equal row L1 sums, so contiguous col-major sum = ||H^{-1}||_inf.
    let mut h_inv_inf = 0.0_f64;
    for col in 0..b {
        let base = col * b;
        let mut col_sum = 0.0_f64;
        for &v in &h_inv[base..base + b] {
            col_sum += v.abs();
        }
        h_inv_inf = h_inv_inf.max(col_sum);
    }
    let dh_inf = support_delta_inf_norm(b, support_pairs, row_delta, dh_row_sums);
    if !h_inv_inf.is_finite() || !dh_inf.is_finite() {
        return false;
    }
    h_inv_inf * dh_inf <= MAX_SECANT_REL_ROUND_ERR
}

/// Exact Takahashi selected inverse on the lower-triangular simplicial CSC sparsity pattern of `L`
/// (`H_perm = L L^T`, `Z = H_perm^{-1}`, proved in `TakahashiSelectedInverse.lean`).
///
/// Computes `Z(row_idx[p], j)` for every nonzero `p` in `L` in reverse column order `j = b-1..0`,
/// using symmetry `Z(k, i) = Z(i, k)` and Cholesky chordality with zero heap allocations.
fn takahashi_selected_inverse(
    b: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    l_vals: &[f64],
    z_vals: &mut [f64],
) -> bool {
    let l_nnz = col_ptr[b];
    if l_vals.len() < l_nnz || z_vals.len() < l_nnz {
        return false;
    }
    for j in (0..b).rev() {
        let start = col_ptr[j];
        let end = col_ptr[j + 1];
        if start >= end || row_idx[start] != j {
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
            let l_a = l_vals[pa];
            let c_start = col_ptr[col_k];
            let c_end = col_ptr[col_k + 1];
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

/// Sound conditioning check for sparse SPD precision matrices using the exact Takahashi selected
/// inverse diagonal: for any SPD `H` and symmetric `ΔH`,
/// `||H^{-1}||_2 * ||ΔH||_2 <= tr(H^{-1}) * ||ΔH||_inf <= MAX_SECANT_REL_ROUND_ERR`.
fn sparse_cond_well_conditioned(
    plan: &SparseSchurPlan,
    z_vals: &[f64],
    support_pairs: &[(usize, usize)],
    row_delta: &[f64],
    dh_row_sums: &mut [f64],
) -> bool {
    let b = plan.b;
    let l_nnz = plan.l_nnz();
    if z_vals.len() < l_nnz || row_delta.len() < b || dh_row_sums.len() < b {
        return false;
    }
    let mut trace_inv = 0.0_f64;
    for &l_diag in &plan.diag_l_slot {
        let z_rr = z_vals[l_diag];
        if !z_rr.is_finite() || !(z_rr > 0.0) {
            return false;
        }
        trace_inv += z_rr;
    }
    let dh_inf = support_delta_inf_norm(b, support_pairs, row_delta, dh_row_sums);
    if !trace_inv.is_finite() || !dh_inf.is_finite() {
        return false;
    }
    trace_inv * dh_inf <= MAX_SECANT_REL_ROUND_ERR
}

/// Decoded CPR entry mapping an original `(row, col)` entry straight to its permuted
/// upper-triangular CSC slot `a_slot`.
#[derive(Clone, Copy, Debug)]
struct SparseColorEntry {
    row: usize,
    col: usize,
    a_slot: usize,
}

/// Cached AMD ordering, permuted upper-triangular CSC pattern, and simplicial symbolic Cholesky
/// plan for sparse conditionally Gaussian precision blocks.
#[derive(Debug)]
struct SparseSchurPlan {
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

impl SparseSchurPlan {
    fn try_new(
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

        // Require genuinely sparse fill-in and low Takahashi work relative to dense BLAS-3 O(b^3).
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

    #[inline]
    fn a_nnz(&self) -> usize {
        self.a_to_l_pos.len()
    }

    #[inline]
    fn l_nnz(&self) -> usize {
        self.symbolic.len_val()
    }
}

/// Verified specification for conditional-Gaussian Schur collapse.
#[derive(Clone, Debug)]
pub struct SchurCollapseSpec {
    /// Total dimension `d = core_coords.len() + elim_coords.len()`.
    pub total_dim: usize,
    /// Indices of eliminated conditionally Gaussian coordinates `w` in `0..total_dim`.
    pub elim_coords: Vec<usize>,
    /// Indices of retained core coordinates `u` in `0..total_dim`.
    pub core_coords: Vec<usize>,
    /// Symmetrized sparsity pattern of `H_WW` in local `elim_coords` indices `0..b`.
    pub support_pairs: Vec<(usize, usize)>,
    /// Distance-2 CPR color assignment for each eliminated coordinate (`len == elim_coords.len()`).
    pub cpr_colors: Vec<usize>,
    /// Number of CPR colors (`>= 1`).
    pub n_colors: usize,
    /// Indices into `core_coords` (`0..c`) that may influence `H_WW(u)`.
    pub prec_parent_core_indices: Vec<usize>,
    /// True iff `n_colors == 1` and all entries in `support_pairs` lie on the diagonal.
    pub is_diagonal: bool,
    /// Grouped column indices per color `0..n_colors`.
    color_groups: Vec<Vec<usize>>,
    /// Support pairs `(row, col)` pre-grouped by `cpr_colors[col]` for `O(nnz)` CPR decoding.
    color_support_pairs: Vec<Vec<(usize, usize)>>,
    /// Strict upper-triangle support pairs `(r, c)` with `r < c` for fast symmetrization.
    upper_support_pairs: Vec<(usize, usize)>,
    /// Cached sparse AMD simplicial Cholesky + Takahashi plan when `support_pairs` is sparse.
    sparse_plan: Option<Arc<SparseSchurPlan>>,
}

impl PartialEq for SchurCollapseSpec {
    fn eq(&self, other: &Self) -> bool {
        self.total_dim == other.total_dim
            && self.elim_coords == other.elim_coords
            && self.core_coords == other.core_coords
            && self.support_pairs == other.support_pairs
            && self.cpr_colors == other.cpr_colors
            && self.n_colors == other.n_colors
            && self.prec_parent_core_indices == other.prec_parent_core_indices
            && self.is_diagonal == other.is_diagonal
            && self.color_groups == other.color_groups
    }
}

impl Eq for SchurCollapseSpec {}

impl SchurCollapseSpec {
    /// Construct a certified [`SchurCollapseSpec`], returning `None` if any structural,
    /// dimension, partition, or CPR distance-2 coloring check fails.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn new(
        total_dim: usize,
        elim_coords: Vec<usize>,
        core_coords: Vec<usize>,
        support_pairs: Vec<(usize, usize)>,
        cpr_colors: Vec<usize>,
        n_colors: usize,
        prec_parent_core_indices: Vec<usize>,
        has_structural_cert: u32,
        has_opaque_touching: u32,
    ) -> Option<Self> {
        // Strict IR structural admission gate (SPD is additionally checked dynamically per eval).
        if v06_ir_pass_admit_structural(has_structural_cert, has_opaque_touching, 1) != 1 {
            return None;
        }

        let total_u32 = u32::try_from(total_dim).ok()?;
        let core_u32 = u32::try_from(core_coords.len()).ok()?;
        let elim_u32 = u32::try_from(elim_coords.len()).ok()?;
        if v06_schur_block_dims_valid(total_u32, core_u32, elim_u32, MAX_SCHUR_BLOCK_DIM) != 1 {
            return None;
        }

        // Verify `elim_coords` and `core_coords` form an exact partition of `0..total_dim`.
        let mut seen = vec![false; total_dim];
        for &idx in elim_coords.iter().chain(core_coords.iter()) {
            if idx >= total_dim || seen[idx] {
                return None;
            }
            seen[idx] = true;
        }
        if seen.iter().any(|&s| !s) {
            return None;
        }

        let b = elim_coords.len();
        if n_colors == 0 || cpr_colors.len() != b || cpr_colors.iter().any(|&c| c >= n_colors) {
            return None;
        }

        // Validate precision parent indices against `0..core_coords.len()`.
        let mut seen_parent = vec![false; core_coords.len()];
        let mut dedup_parents = Vec::with_capacity(prec_parent_core_indices.len());
        for j in prec_parent_core_indices {
            if j >= core_coords.len() {
                return None;
            }
            if !seen_parent[j] {
                seen_parent[j] = true;
                dedup_parents.push(j);
            }
        }

        // Symmetrize and deduplicate `support_pairs` so symmetric entries are both validated
        // and decoded consistently.
        let mut row_cols = vec![Vec::<usize>::new(); b];
        let mut has_diag = vec![false; b];
        for (r, c) in support_pairs {
            if r >= b || c >= b {
                return None;
            }
            if r == c {
                has_diag[r] = true;
            }
            if !row_cols[r].contains(&c) {
                row_cols[r].push(c);
            }
            if !row_cols[c].contains(&r) {
                row_cols[c].push(r);
            }
        }
        if has_diag.iter().any(|&d| !d) {
            return None;
        }

        // Check every pair `(col_a, col_b)` sharing a nonzero row via `v06_cpr_color_conflict`.
        let mut sym_pairs = Vec::new();
        for (row, cols) in row_cols.iter_mut().enumerate() {
            cols.sort_unstable();
            for (i, &col_a) in cols.iter().enumerate() {
                sym_pairs.push((row, col_a));
                for &col_b in &cols[i + 1..] {
                    if v06_cpr_color_conflict(
                        1,
                        u32::try_from(col_a).ok()?,
                        u32::try_from(col_b).ok()?,
                        u32::try_from(cpr_colors[col_a]).ok()?,
                        u32::try_from(cpr_colors[col_b]).ok()?,
                    ) != 0
                    {
                        return None;
                    }
                }
            }
        }

        let is_diagonal = n_colors == 1 && sym_pairs.iter().all(|&(r, c)| r == c);

        let mut color_groups = vec![Vec::<usize>::new(); n_colors];
        for (local_col, &color) in cpr_colors.iter().enumerate() {
            color_groups[color].push(local_col);
        }

        let mut color_support_pairs = vec![Vec::<(usize, usize)>::new(); n_colors];
        let mut upper_support_pairs = Vec::new();
        for &(row, col) in &sym_pairs {
            color_support_pairs[cpr_colors[col]].push((row, col));
            if row < col {
                upper_support_pairs.push((row, col));
            }
        }

        let sparse_plan = if is_diagonal {
            None
        } else {
            SparseSchurPlan::try_new(b, &sym_pairs, &color_support_pairs).map(Arc::new)
        };

        Some(Self {
            total_dim,
            elim_coords,
            core_coords,
            support_pairs: sym_pairs,
            cpr_colors,
            n_colors,
            prec_parent_core_indices: dedup_parents,
            is_diagonal,
            color_groups,
            color_support_pairs,
            upper_support_pairs,
            sparse_plan,
        })
    }

    /// Number of eliminated coordinates `b`.
    #[must_use]
    pub const fn elim_dim(&self) -> usize {
        self.elim_coords.len()
    }

    /// Number of retained core coordinates `c`.
    #[must_use]
    pub const fn core_dim(&self) -> usize {
        self.core_coords.len()
    }

    /// True if this block uses the cached sparse AMD simplicial LLT + Takahashi selected-inverse
    /// execution path (non-diagonal sparse block with low Cholesky fill-in).
    #[must_use]
    pub const fn uses_sparse_plan(&self) -> bool {
        self.sparse_plan.is_some()
    }
}

/// Factorization of the conditional precision `H_WW(u)`.
enum PrecisionFactor {
    Diagonal(Vec<f64>),
    /// Column-major lower-triangular Cholesky factor `L` (`b x b`).
    Dense(Vec<f64>),
    /// Simplicial lower-triangular Cholesky values `L` in AMD-permuted order.
    Sparse(Vec<f64>),
}

/// Conditional Gaussian solution `(w*, H_WW)` at a fixed core state `u`.
struct ConditionalSolution {
    w_star: Vec<f64>,
    factor: PrecisionFactor,
}

/// Strategy used by [`SchurCollapsedTarget`] to recover `H_WW(u)` on structurally certified
/// conditionally Gaussian blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SchurHessianMode {
    /// Call `Target::log_density_hvp` (`1 HVP = 2` grad-equivs).
    MeteredHvp,
    /// Use the exact unit-step gradient secant identity `H_WW v_c = g_W(u, 0) - g_W(u, v_c)`
    /// (proved in `SchurCollapseV06.lean` for structurally certified quadratic fibers;
    /// exact to machine precision in `1` `log_density_grad` call per color even when
    /// `BRIDGESTAN_AD_HESSIAN=false`).
    ExactSecant,
}

/// Symbolic diagonal precision: the distinct expressions, evaluated in one batch, and the
/// eliminated coordinates in `0..b` that share each of them.
struct SymDiagPrec {
    exprs: ExprBatch,
    members: Vec<Vec<usize>>,
}

/// Thread-local zero-allocation scratch buffers for [`SchurCollapsedTarget`].
struct SchurScratch {
    x0: Vec<f64>,
    g0: Vec<f64>,
    x1: Vec<f64>,
    g1: Vec<f64>,
    x_star: Vec<f64>,
    g_star: Vec<f64>,
    x_pert: Vec<f64>,
    g_tmp: Vec<f64>,
    g_w0: Vec<f64>,
    gw_tmp: Vec<f64>,
    w_star: Vec<f64>,
    perm_rhs: Vec<f64>,
    diag: Vec<f64>,
    diag_plus: Vec<f64>,
    diag_minus: Vec<f64>,
    row_max_g_scale: Vec<f64>,
    row_delta: Vec<f64>,
    dh_row_sums: Vec<f64>,
    group_h: Vec<f64>,
    /// Column-major dense `b x b` buffers (`H`/`L`, `H^{-1}`, `H_+`, `H_-`).
    h_mat: Vec<f64>,
    h_inv: Vec<f64>,
    h_plus: Vec<f64>,
    h_minus: Vec<f64>,
    /// Sparse permuted CSC value buffers (`A_perm`, `A_+`, `A_-`, `L`, `Z`).
    sparse_a: Vec<f64>,
    sparse_a_plus: Vec<f64>,
    sparse_a_minus: Vec<f64>,
    sparse_l: Vec<f64>,
    sparse_z: Vec<f64>,
    faer_mem: MemBuffer,
    faer_req: StackReq,
    g_u: Vec<f64>,
    exprs: ExprBatchScratch,
    group_seed: Vec<f64>,
}

impl SchurScratch {
    fn new() -> Self {
        Self {
            x0: Vec::new(),
            g0: Vec::new(),
            x1: Vec::new(),
            g1: Vec::new(),
            x_star: Vec::new(),
            g_star: Vec::new(),
            x_pert: Vec::new(),
            g_tmp: Vec::new(),
            g_w0: Vec::new(),
            gw_tmp: Vec::new(),
            w_star: Vec::new(),
            perm_rhs: Vec::new(),
            diag: Vec::new(),
            diag_plus: Vec::new(),
            diag_minus: Vec::new(),
            row_max_g_scale: Vec::new(),
            row_delta: Vec::new(),
            dh_row_sums: Vec::new(),
            group_h: Vec::new(),
            h_mat: Vec::new(),
            h_inv: Vec::new(),
            h_plus: Vec::new(),
            h_minus: Vec::new(),
            sparse_a: Vec::new(),
            sparse_a_plus: Vec::new(),
            sparse_a_minus: Vec::new(),
            sparse_l: Vec::new(),
            sparse_z: Vec::new(),
            faer_mem: MemBuffer::new(StackReq::EMPTY),
            faer_req: StackReq::EMPTY,
            g_u: Vec::new(),
            exprs: ExprBatchScratch::default(),
            group_seed: Vec::new(),
        }
    }

    #[inline]
    fn ensure_faer_req(&mut self, req: StackReq) {
        if req.size_bytes() > self.faer_req.size_bytes()
            || req.align_bytes() > self.faer_req.align_bytes()
        {
            let combined = StackReq::or(self.faer_req, req);
            self.faer_mem = MemBuffer::new(combined);
            self.faer_req = combined;
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn ensure_dims(
        &mut self,
        d: usize,
        b: usize,
        c: usize,
        n_groups: usize,
        need_dense: bool,
        need_dense_pert: bool,
        sparse_dims: Option<(usize, usize)>,
    ) {
        if self.x0.len() < d {
            self.x0.resize(d, 0.0);
            self.g0.resize(d, 0.0);
            self.x1.resize(d, 0.0);
            self.g1.resize(d, 0.0);
            self.x_star.resize(d, 0.0);
            self.g_star.resize(d, 0.0);
            self.x_pert.resize(d, 0.0);
            self.g_tmp.resize(d, 0.0);
        }
        if self.g_w0.len() < b {
            self.g_w0.resize(b, 0.0);
            self.gw_tmp.resize(b, 0.0);
            self.w_star.resize(b, 0.0);
            self.perm_rhs.resize(b, 0.0);
            self.diag.resize(b, 0.0);
            self.diag_plus.resize(b, 0.0);
            self.diag_minus.resize(b, 0.0);
            self.row_max_g_scale.resize(b, 0.0);
            self.row_delta.resize(b, 0.0);
            self.dh_row_sums.resize(b, 0.0);
        }
        if self.g_u.len() < c {
            self.g_u.resize(c, 0.0);
        }
        if self.group_h.len() < n_groups {
            self.group_h.resize(n_groups, 0.0);
            self.group_seed.resize(n_groups, 0.0);
        }
        if need_dense {
            let bb = b * b;
            if self.h_mat.len() < bb {
                self.h_mat.resize(bb, 0.0);
                self.h_inv.resize(bb, 0.0);
            }
            if need_dense_pert && self.h_plus.len() < bb {
                self.h_plus.resize(bb, 0.0);
                self.h_minus.resize(bb, 0.0);
            }
            let req = StackReq::any_of(&[
                cholesky_in_place_scratch::<f64>(b, Par::Seq, Spec::default()),
                llt_solve_scratch::<f64>(b, 1, Par::Seq),
                llt_inverse_scratch::<f64>(b, Par::Seq),
            ]);
            self.ensure_faer_req(req);
        }
        if let Some((a_nnz, l_nnz)) = sparse_dims {
            if self.sparse_a.len() < a_nnz {
                self.sparse_a.resize(a_nnz, 0.0);
                self.sparse_a_plus.resize(a_nnz, 0.0);
                self.sparse_a_minus.resize(a_nnz, 0.0);
            }
            if self.sparse_l.len() < l_nnz {
                self.sparse_l.resize(l_nnz, 0.0);
                self.sparse_z.resize(l_nnz, 0.0);
            }
            let req = simplicial::factorize_simplicial_numeric_llt_scratch::<usize, f64>(b);
            self.ensure_faer_req(req);
        }
    }
}

thread_local! {
    static SCHUR_TLS: RefCell<SchurScratch> = RefCell::new(SchurScratch::new());
}

/// Marginalized [`Target`] obtained by analytically integrating out a certified
/// conditionally Gaussian block `w` over metered Hessian-vector products or exact unit-step
/// gradient secants (optionally accelerated with setup-verified symbolic diagonal precisions).
pub struct SchurCollapsedTarget<'a, T: Target + ?Sized> {
    inner: &'a T,
    spec: SchurCollapseSpec,
    hessian_mode: SchurHessianMode,
    symbolic_diag_prec: Option<SymDiagPrec>,
    stationarity_failures: AtomicU64,
    recovery_failures: AtomicU64,
}

impl<T: Target + ?Sized> core::fmt::Debug for SchurCollapsedTarget<'_, T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SchurCollapsedTarget")
            .field("core_dim", &self.spec.core_dim())
            .field("elim_dim", &self.spec.elim_dim())
            .field("n_colors", &self.spec.n_colors)
            .field("is_diagonal", &self.spec.is_diagonal)
            .field("hessian_mode", &self.hessian_mode)
            .field("symbolic_diag_prec", &self.symbolic_diag_prec.is_some())
            .finish_non_exhaustive()
    }
}

impl<'a, T: Target + ?Sized> SchurCollapsedTarget<'a, T> {
    /// Wrap `inner` with a verified [`SchurCollapseSpec`] using metered HVPs.
    #[must_use]
    pub const fn new(inner: &'a T, spec: SchurCollapseSpec) -> Self {
        Self {
            inner,
            spec,
            hessian_mode: SchurHessianMode::MeteredHvp,
            symbolic_diag_prec: None,
            stationarity_failures: AtomicU64::new(0),
            recovery_failures: AtomicU64::new(0),
        }
    }

    /// Wrap `inner` with a verified [`SchurCollapseSpec`] using the exact unit-step gradient
    /// secant identity `H_WW v_c = g_W(u, 0) - g_W(u, v_c)` (zero FD-HVP overhead).
    #[must_use]
    pub const fn new_exact_secant(inner: &'a T, spec: SchurCollapseSpec) -> Self {
        Self {
            inner,
            spec,
            hessian_mode: SchurHessianMode::ExactSecant,
            symbolic_diag_prec: None,
            stationarity_failures: AtomicU64::new(0),
            recovery_failures: AtomicU64::new(0),
        }
    }

    /// Number of conditional-mode stationarity guard failures observed so far.
    #[must_use]
    pub fn stationarity_failures(&self) -> u64 {
        self.stationarity_failures.load(Ordering::Relaxed)
    }

    /// Reset the stationarity guard failure counter.
    pub fn reset_stationarity_failures(&self) {
        self.stationarity_failures.store(0, Ordering::Relaxed);
    }

    /// Number of numerical precision recovery / conditioning failures observed outside setup
    /// probes (e.g., rejected `ExactSecant` cancellations, ill-conditioned dense solves, or
    /// non-PD factorizations at in-support points).
    #[must_use]
    pub fn recovery_failures(&self) -> u64 {
        self.recovery_failures.load(Ordering::Relaxed)
    }

    /// Reset the numerical recovery failure counter.
    pub fn reset_recovery_failures(&self) {
        self.recovery_failures.store(0, Ordering::Relaxed);
    }

    #[inline]
    fn record_recovery_failure(&self) {
        self.recovery_failures.fetch_add(1, Ordering::Relaxed);
    }

    /// True if verified symbolic diagonal precisions are active (2 metered grads per core step,
    /// 1 metered grad per conditional draw lift, zero FD-HVP loops).
    #[must_use]
    pub const fn has_symbolic_diag_prec(&self) -> bool {
        self.symbolic_diag_prec.is_some()
    }

    /// Metered evaluation cost of one [`Self::lift_draw`] call in gradient-equivalent units.
    #[must_use]
    pub const fn lift_draw_eval_cost(&self) -> u64 {
        if self.symbolic_diag_prec.is_some() {
            1
        } else {
            match self.hessian_mode {
                SchurHessianMode::ExactSecant => 1 + (self.spec.n_colors as u64),
                SchurHessianMode::MeteredHvp => 1 + 2 * (self.spec.n_colors as u64),
            }
        }
    }

    /// Exact metered evaluation count performed by
    /// [`SchurCollapsedTarget::try_enable_symbolic_diag_prec`] for an eliminated block of size `b`.
    #[must_use]
    pub const fn symbolic_diag_probe_cost(elim_dim: usize) -> u64 {
        2 * (2 + non_constant_probe_count(elim_dim) as u64)
    }

    /// Verify candidate L2 symbolic diagonal precision expressions `H_{kk}(u_core)` against
    /// the real target's exact unit-step gradient secant at two distinct seeded spread probe
    /// points covering different signs and scales, AND along deterministic non-constant
    /// orthogonal/Rademacher directions (catching missing graph-Laplacian couplings `K` with
    /// `K 1 = 0`). Activates the `O(b)` analytical `log det H_WW` + exact gradient fast path
    /// ONLY if every entry, full gradient-difference vector, and `log det H_WW` match within
    /// strict relative tolerance `1e-7`. Returns `(verified, probe_evals_used)`.
    pub fn try_enable_symbolic_diag_prec(&mut self, exprs: Vec<CompiledScalarExpr>) -> (bool, u64) {
        let b = self.spec.elim_dim();
        let c = self.spec.core_dim();
        if !self.spec.is_diagonal || exprs.len() != b {
            return (false, 0);
        }
        let u_probe_1: Vec<f64> = (0..c)
            .map(|j| 0.17 * (((j % 5) as f64) - 2.0) + 0.05)
            .collect();
        let u_probe_2: Vec<f64> = (0..c)
            .map(|j| -0.73 * (((j % 7) as f64) - 3.0) - 0.31)
            .collect();
        let probes = [u_probe_1, u_probe_2];
        let extra_dirs = non_constant_probe_dirs(b);
        let d = self.spec.total_dim;
        let mut x0 = vec![0.0; d];
        let mut x1 = vec![0.0; d];
        let mut g0 = vec![0.0; d];
        let mut g1 = vec![0.0; d];
        let mut g_w0 = vec![0.0; b];
        let mut h_secant = vec![0.0; b];
        let mut h_sym_vec = vec![0.0; b];
        let mut expected_action = vec![0.0; b];
        let mut scratch = TapeScratch::default();
        let mut evals = 0u64;

        for u_probe in &probes {
            self.assemble(u_probe, None, &mut x0);
            let lp0 = self.inner.log_density_grad(&x0, &mut g0);
            evals += 1;
            if !lp0.is_finite() {
                return (false, evals);
            }
            for (i, &idx) in self.spec.elim_coords.iter().enumerate() {
                g_w0[i] = g0[idx];
            }
            let ok_secant = self.recover_h_ww_diag_secant(&x0, &g_w0, &mut h_secant);
            evals += 1;
            if !ok_secant {
                return (false, evals);
            }
            let mut log_det_sym = 0.0_f64;
            let mut log_det_ref = 0.0_f64;
            let mut max_h = 0.0_f64;
            for (i, expr) in exprs.iter().enumerate() {
                let h_sym = expr.eval_val(u_probe, &mut scratch);
                let h_ref = h_secant[i];
                if !h_sym.is_finite()
                    || !h_ref.is_finite()
                    || !(h_sym > 0.0)
                    || !(h_ref > 0.0)
                    || (h_sym - h_ref).abs() > 1e-7 * h_ref.abs()
                {
                    return (false, evals);
                }
                h_sym_vec[i] = h_sym;
                max_h = max_h.max(h_sym.abs());
                log_det_sym += h_sym.ln();
                log_det_ref += h_ref.ln();
            }
            if !log_det_sym.is_finite()
                || !log_det_ref.is_finite()
                || (log_det_sym - log_det_ref).abs()
                    > 1e-7 * log_det_ref.abs().max((b as f64) * 1e-1)
            {
                return (false, evals);
            }
            // Check full gradient-difference vector along non-constant orthogonal/Rademacher
            // directions to catch any missing off-diagonal coupling K with K * 1 = 0.
            let scale_hint = max_h * 1e-9;
            for dir in &extra_dirs {
                x1.copy_from_slice(&x0);
                for (i, &idx) in self.spec.elim_coords.iter().enumerate() {
                    x1[idx] += dir[i];
                    expected_action[i] = h_sym_vec[i] * dir[i];
                }
                let lp1 = self.inner.log_density_grad(&x1, &mut g1);
                evals += 1;
                if !lp1.is_finite()
                    || !check_probe_grad_diff(
                        &g_w0,
                        &g1,
                        &self.spec.elim_coords,
                        &expected_action,
                        scale_hint,
                    )
                {
                    return (false, evals);
                }
            }
        }
        let mut distinct: Vec<CompiledScalarExpr> = Vec::new();
        let mut members: Vec<Vec<usize>> = Vec::new();
        for (i, expr) in exprs.into_iter().enumerate() {
            if let Some(g) = distinct.iter().position(|e| *e == expr) {
                members[g].push(i);
            } else {
                distinct.push(expr);
                members.push(vec![i]);
            }
        }
        let Ok(exprs) = ExprBatch::compile(&distinct, self.spec.core_dim()) else {
            return (false, evals);
        };
        self.symbolic_diag_prec = Some(SymDiagPrec { exprs, members });
        (true, evals)
    }

    #[inline]
    fn with_scratch<R>(&self, f: impl FnOnce(&mut SchurScratch) -> R) -> R {
        let d = self.spec.total_dim;
        let b = self.spec.elim_dim();
        let c = self.spec.core_dim();
        let n_groups = self
            .symbolic_diag_prec
            .as_ref()
            .map_or(0, |p| p.members.len());
        let sparse_dims = self
            .spec
            .sparse_plan
            .as_ref()
            .map(|p| (p.a_nnz(), p.l_nnz()));
        let need_dense = !self.spec.is_diagonal && sparse_dims.is_none();
        let need_dense_pert = need_dense && !self.spec.prec_parent_core_indices.is_empty();
        SCHUR_TLS.with(|cell| {
            if let Ok(mut sc) = cell.try_borrow_mut() {
                sc.ensure_dims(d, b, c, n_groups, need_dense, need_dense_pert, sparse_dims);
                f(&mut sc)
            } else {
                let mut sc = SchurScratch::new();
                sc.ensure_dims(d, b, c, n_groups, need_dense, need_dense_pert, sparse_dims);
                f(&mut sc)
            }
        })
    }

    /// Access the verified collapse specification.
    #[must_use]
    pub const fn spec(&self) -> &SchurCollapseSpec {
        &self.spec
    }

    /// Assemble full coordinate vector `x` placing `u` at `core_coords` and `w` at `elim_coords`.
    fn assemble(&self, u: &[f64], w: Option<&[f64]>, out: &mut [f64]) {
        out.fill(0.0);
        for (&idx, &val) in self.spec.core_coords.iter().zip(u.iter()) {
            out[idx] = val;
        }
        if let Some(wv) = w {
            for (&idx, &val) in self.spec.elim_coords.iter().zip(wv.iter()) {
                out[idx] = val;
            }
        }
    }

    /// Recover diagonal entries of `H_WW(x)` via the exact unit-step gradient secant
    /// `H_{ii} = g_W(u, 0)_i - g_W(u, 1)_i` (1 metered `log_density_grad` call),
    /// reusing caller scratch buffers `x1` and `g1`.
    fn recover_h_ww_diag_secant_into(
        &self,
        x0: &[f64],
        g_w0: &[f64],
        diag_out: &mut [f64],
        x1: &mut [f64],
        g1: &mut [f64],
    ) -> bool {
        let d = self.spec.total_dim;
        let b = self.spec.elim_dim();
        let x1 = &mut x1[..d];
        let g1 = &mut g1[..d];
        x1.copy_from_slice(&x0[..d]);
        for &local_col in &self.spec.color_groups[0] {
            x1[self.spec.elim_coords[local_col]] += 1.0;
        }
        let lp1 = self.inner.log_density_grad(x1, g1);
        if !lp1.is_finite() {
            return false;
        }
        for i in 0..b {
            let g0_i = g_w0[i];
            let g1_i = g1[self.spec.elim_coords[i]];
            let val = g0_i - g1_i;
            if !secant_diag_well_conditioned(g0_i, g1_i, val) {
                return false;
            }
            diag_out[i] = val;
        }
        true
    }

    /// Recover diagonal entries of `H_WW(x)` via the exact unit-step gradient secant
    /// `H_{ii} = g_W(u, 0)_i - g_W(u, 1)_i` (1 metered `log_density_grad` call).
    fn recover_h_ww_diag_secant(&self, x0: &[f64], g_w0: &[f64], diag_out: &mut [f64]) -> bool {
        let d = self.spec.total_dim;
        let mut x1 = vec![0.0; d];
        let mut g1 = vec![0.0; d];
        self.recover_h_ww_diag_secant_into(x0, g_w0, diag_out, &mut x1, &mut g1)
    }

    /// Recover dense `H_WW(x)` (column-major `b x b`) via `n_colors` exact unit-step gradient
    /// secant calls using pre-grouped `color_support_pairs` (`O(nnz)` decoding, zero allocation).
    ///
    /// Populates `row_delta_out[..b]` with per-row entrywise rounding uncertainty bounds
    /// `f64::EPSILON * max(|g_W(u, 0)_r|, |g_W(u, v_c)_r|, |H_{rr}|)` for conditioning checks.
    #[allow(clippy::too_many_arguments)]
    fn recover_h_ww_dense_secant_into(
        &self,
        x0: &[f64],
        g_w0: &[f64],
        h_out: &mut [f64],
        row_delta_out: &mut [f64],
        x1: &mut [f64],
        g1: &mut [f64],
        row_max_g_scale: &mut [f64],
    ) -> bool {
        let d = self.spec.total_dim;
        let b = self.spec.elim_dim();
        let x1 = &mut x1[..d];
        let g1 = &mut g1[..d];
        h_out[..b * b].fill(0.0);
        for r in 0..b {
            row_max_g_scale[r] = g_w0[r].abs();
        }
        for (color, cols) in self.spec.color_groups.iter().enumerate() {
            x1.copy_from_slice(&x0[..d]);
            for &local_col in cols {
                x1[self.spec.elim_coords[local_col]] += 1.0;
            }
            let lp1 = self.inner.log_density_grad(x1, g1);
            if !lp1.is_finite() {
                return false;
            }
            for &(row, col) in &self.spec.color_support_pairs[color] {
                let g0_r = g_w0[row];
                let g1_r = g1[self.spec.elim_coords[row]];
                let val = g0_r - g1_r;
                if !g0_r.is_finite() || !g1_r.is_finite() || !val.is_finite() {
                    return false;
                }
                if row == col && !secant_diag_well_conditioned(g0_r, g1_r, val) {
                    return false;
                }
                row_max_g_scale[row] = row_max_g_scale[row].max(g1_r.abs());
                // Column-major storage: entry `(row, col)` at `col * b + row`.
                h_out[col * b + row] = val;
            }
        }
        // Guard every row (including off-diagonal entries, which may legitimately be 0.0)
        // against rounding noise from extreme linear gradients `|g_W| >> H_{rr}`.
        for r in 0..b {
            let h_diag = h_out[r * b + r];
            if !h_diag.is_finite()
                || !(h_diag > 0.0)
                || (row_max_g_scale[r] > 0.0
                    && f64::EPSILON * row_max_g_scale[r] > MAX_SECANT_REL_ROUND_ERR * h_diag)
            {
                return false;
            }
            row_delta_out[r] = f64::EPSILON * row_max_g_scale[r].max(h_diag.abs());
        }
        for &(row, col) in &self.spec.upper_support_pairs {
            let idx_rc = col * b + row;
            let idx_cr = row * b + col;
            let avg = 0.5 * (h_out[idx_rc] + h_out[idx_cr]);
            h_out[idx_rc] = avg;
            h_out[idx_cr] = avg;
        }
        true
    }

    /// Recover diagonal entries of `H_WW(x)` via a single metered HVP (`is_diagonal` fast path),
    /// reusing caller scratch buffers `color_vec` and `hvp_out`.
    fn recover_h_ww_diag_into(
        &self,
        x: &[f64],
        diag_out: &mut [f64],
        color_vec: &mut [f64],
        hvp_out: &mut [f64],
    ) -> bool {
        let d = self.spec.total_dim;
        let b = self.spec.elim_dim();
        let color_vec = &mut color_vec[..d];
        let hvp_out = &mut hvp_out[..d];
        color_vec.fill(0.0);
        for &local_col in &self.spec.color_groups[0] {
            color_vec[self.spec.elim_coords[local_col]] = 1.0;
        }
        let Some(lp) = self.inner.log_density_hvp(&x[..d], color_vec, hvp_out) else {
            return false;
        };
        if !lp.is_finite() {
            return false;
        }
        for i in 0..b {
            let val = -hvp_out[self.spec.elim_coords[i]];
            if !val.is_finite() {
                return false;
            }
            diag_out[i] = val;
        }
        true
    }

    /// Recover dense `H_WW(x)` (column-major `b x b`) via `n_colors` metered HVPs with strict
    /// pre-grouped masked CPR decoding (`O(nnz)` total, zero allocation).
    fn recover_h_ww_dense_into(
        &self,
        x: &[f64],
        h_out: &mut [f64],
        color_vec: &mut [f64],
        hvp_out: &mut [f64],
    ) -> bool {
        let d = self.spec.total_dim;
        let b = self.spec.elim_dim();
        let color_vec = &mut color_vec[..d];
        let hvp_out = &mut hvp_out[..d];
        h_out[..b * b].fill(0.0);
        for (color, cols) in self.spec.color_groups.iter().enumerate() {
            color_vec.fill(0.0);
            for &local_col in cols {
                color_vec[self.spec.elim_coords[local_col]] = 1.0;
            }
            let Some(lp) = self.inner.log_density_hvp(&x[..d], color_vec, hvp_out) else {
                return false;
            };
            if !lp.is_finite() {
                return false;
            }
            for &(row, col) in &self.spec.color_support_pairs[color] {
                let val = -hvp_out[self.spec.elim_coords[row]];
                if !val.is_finite() {
                    return false;
                }
                h_out[col * b + row] = val;
            }
        }
        for &(row, col) in &self.spec.upper_support_pairs {
            let idx_rc = col * b + row;
            let idx_cr = row * b + col;
            let avg = 0.5 * (h_out[idx_rc] + h_out[idx_cr]);
            h_out[idx_rc] = avg;
            h_out[idx_cr] = avg;
        }
        true
    }

    /// Recover sparse permuted upper-triangular `H_perm = P H_WW(x) P^T` via `n_colors` exact
    /// unit-step gradient secants directly into `a_perm_vals[..a_nnz]` (zero dense matrix).
    #[allow(clippy::too_many_arguments)]
    fn recover_h_ww_sparse_secant_into(
        &self,
        plan: &SparseSchurPlan,
        x0: &[f64],
        g_w0: &[f64],
        a_perm_vals: &mut [f64],
        row_delta_out: &mut [f64],
        x1: &mut [f64],
        g1: &mut [f64],
        row_max_g_scale: &mut [f64],
    ) -> bool {
        let d = self.spec.total_dim;
        let b = self.spec.elim_dim();
        let a_nnz = plan.a_nnz();
        let x1 = &mut x1[..d];
        let g1 = &mut g1[..d];
        a_perm_vals[..a_nnz].fill(0.0);
        for r in 0..b {
            row_max_g_scale[r] = g_w0[r].abs();
        }
        for (color, cols) in self.spec.color_groups.iter().enumerate() {
            x1.copy_from_slice(&x0[..d]);
            for &local_col in cols {
                x1[self.spec.elim_coords[local_col]] += 1.0;
            }
            let lp1 = self.inner.log_density_grad(x1, g1);
            if !lp1.is_finite() {
                return false;
            }
            for &entry in &plan.color_entries[color] {
                let row = entry.row;
                let col = entry.col;
                let g0_r = g_w0[row];
                let g1_r = g1[self.spec.elim_coords[row]];
                let val = g0_r - g1_r;
                if !g0_r.is_finite() || !g1_r.is_finite() || !val.is_finite() {
                    return false;
                }
                if row == col {
                    if !secant_diag_well_conditioned(g0_r, g1_r, val) {
                        return false;
                    }
                    a_perm_vals[entry.a_slot] = val;
                } else {
                    // Both `(row, col)` and `(col, row)` accumulate `0.5 * val` -> exact average.
                    a_perm_vals[entry.a_slot] += 0.5 * val;
                }
                row_max_g_scale[row] = row_max_g_scale[row].max(g1_r.abs());
            }
        }
        for r in 0..b {
            let h_diag = a_perm_vals[plan.diag_a_slot[r]];
            if !h_diag.is_finite()
                || !(h_diag > 0.0)
                || (row_max_g_scale[r] > 0.0
                    && f64::EPSILON * row_max_g_scale[r] > MAX_SECANT_REL_ROUND_ERR * h_diag)
            {
                return false;
            }
            row_delta_out[r] = f64::EPSILON * row_max_g_scale[r].max(h_diag.abs());
        }
        true
    }

    /// Recover sparse permuted upper-triangular `H_perm = P H_WW(x) P^T` via `n_colors` metered
    /// HVPs directly into `a_perm_vals[..a_nnz]` (zero dense matrix).
    fn recover_h_ww_sparse_hvp_into(
        &self,
        plan: &SparseSchurPlan,
        x: &[f64],
        a_perm_vals: &mut [f64],
        color_vec: &mut [f64],
        hvp_out: &mut [f64],
    ) -> bool {
        let d = self.spec.total_dim;
        let a_nnz = plan.a_nnz();
        let color_vec = &mut color_vec[..d];
        let hvp_out = &mut hvp_out[..d];
        a_perm_vals[..a_nnz].fill(0.0);
        for (color, cols) in self.spec.color_groups.iter().enumerate() {
            color_vec.fill(0.0);
            for &local_col in cols {
                color_vec[self.spec.elim_coords[local_col]] = 1.0;
            }
            let Some(lp) = self.inner.log_density_hvp(&x[..d], color_vec, hvp_out) else {
                return false;
            };
            if !lp.is_finite() {
                return false;
            }
            for &entry in &plan.color_entries[color] {
                let val = -hvp_out[self.spec.elim_coords[entry.row]];
                if !val.is_finite() {
                    return false;
                }
                if entry.row == entry.col {
                    a_perm_vals[entry.a_slot] = val;
                } else {
                    a_perm_vals[entry.a_slot] += 0.5 * val;
                }
            }
        }
        true
    }

    /// Factorize dense column-major `H` in-place via `faer` `Par::Seq` LLT, compute `H^{-1}` ONCE,
    /// check conditioning, compute `log_det_h`, and solve `w* = H^{-1} g_w0`.
    fn factor_solve_dense_in_scratch(&self, sc: &mut SchurScratch) -> Option<(f64, f64)> {
        let b = self.spec.elim_dim();
        let bb = b * b;
        let h_max = inf_norm(&sc.h_mat[..bb]);
        let mut l_mut = MatMut::from_column_major_slice_mut(&mut sc.h_mat[..bb], b, b);
        if cholesky_in_place(
            l_mut.rb_mut(),
            LltRegularization::default(),
            Par::Seq,
            MemStack::new(&mut sc.faer_mem),
            Spec::default(),
        )
        .is_err()
        {
            return None;
        }
        let mut log_det_h = 0.0_f64;
        for i in 0..b {
            let l_ii = sc.h_mat[i * b + i];
            if !(l_ii > 0.0) || !l_ii.is_finite() {
                return None;
            }
            log_det_h += l_ii.ln();
        }
        log_det_h *= 2.0;
        if !log_det_h.is_finite() {
            return None;
        }

        let l_ref = MatRef::from_column_major_slice(&sc.h_mat[..bb], b, b);
        llt_inverse(
            MatMut::from_column_major_slice_mut(&mut sc.h_inv[..bb], b, b),
            l_ref,
            Par::Seq,
            MemStack::new(&mut sc.faer_mem),
        );
        // Mirror lower triangle of symmetric `H^{-1}` to upper triangle.
        for c in 0..b {
            for r in (c + 1)..b {
                sc.h_inv[r * b + c] = sc.h_inv[c * b + r];
            }
        }
        if !dense_cond_well_conditioned(
            &sc.h_inv[..bb],
            b,
            &self.spec.support_pairs,
            &sc.row_delta[..b],
            &mut sc.dh_row_sums[..b],
        ) {
            return None;
        }

        sc.w_star[..b].copy_from_slice(&sc.g_w0[..b]);
        llt_solve_in_place(
            l_ref,
            Conj::No,
            MatMut::from_column_major_slice_mut(&mut sc.w_star[..b], b, 1),
            Par::Seq,
            MemStack::new(&mut sc.faer_mem),
        );
        if !simd::all_finite(&sc.w_star[..b]) {
            return None;
        }
        Some((h_max, log_det_h))
    }

    /// Factorize sparse permuted `A_perm` via cached simplicial LLT (`Par::Seq`), compute exact
    /// Takahashi selected inverse `Z`, check conditioning, compute `log_det_h`, and solve `w*`.
    fn factor_solve_sparse_in_scratch(
        &self,
        plan: &SparseSchurPlan,
        sc: &mut SchurScratch,
    ) -> Option<(f64, f64)> {
        let b = plan.b;
        let a_nnz = plan.a_nnz();
        let l_nnz = plan.l_nnz();
        let h_max = inf_norm(&sc.sparse_a[..a_nnz]);
        let a_ref =
            SparseColMatRef::<'_, usize, f64>::new(plan.a_perm_sym.as_ref(), &sc.sparse_a[..a_nnz]);
        let sym_simp = plan.simplicial();
        if simplicial::factorize_simplicial_numeric_llt::<usize, f64>(
            &mut sc.sparse_l[..l_nnz],
            a_ref,
            LltRegularization::default(),
            sym_simp,
            MemStack::new(&mut sc.faer_mem),
        )
        .is_err()
        {
            return None;
        }

        let col_ptr = sym_simp.col_ptr();
        let row_idx = sym_simp.row_idx();
        let mut log_det_h = 0.0_f64;
        for j in 0..b {
            let l_jj = sc.sparse_l[col_ptr[j]];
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
            b,
            col_ptr,
            row_idx,
            &sc.sparse_l[..l_nnz],
            &mut sc.sparse_z[..l_nnz],
        ) {
            return None;
        }
        if !sparse_cond_well_conditioned(
            plan,
            &sc.sparse_z[..l_nnz],
            &self.spec.support_pairs,
            &sc.row_delta[..b],
            &mut sc.dh_row_sums[..b],
        ) {
            return None;
        }

        // Solve `H w* = g_w0` via `P H P^T (P w*) = P g_w0` (`L L^T y = P g_w0`, `w* = P^T y`).
        for (new_i, &old_i) in plan.perm_fwd.iter().enumerate() {
            sc.perm_rhs[new_i] = sc.g_w0[old_i];
        }
        let l_mat =
            SparseColMatRef::<'_, usize, f64>::new(sym_simp.factor(), &sc.sparse_l[..l_nnz]);
        let mut y_mat = MatMut::from_column_major_slice_mut(&mut sc.perm_rhs[..b], b, 1);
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
        for (new_i, &old_i) in plan.perm_fwd.iter().enumerate() {
            sc.w_star[old_i] = sc.perm_rhs[new_i];
        }
        if !simd::all_finite(&sc.w_star[..b]) {
            return None;
        }
        Some((h_max, log_det_h))
    }

    /// Evaluate conditional gradient at `(u, 0)`, recover and factorize `H_WW(u)`,
    /// and solve for the conditional mode `w* = H_WW(u)^{-1} g_W(u, 0)`.
    fn solve_conditional(&self, u: &[f64]) -> Option<ConditionalSolution> {
        let d = self.spec.total_dim;
        let b = self.spec.elim_dim();
        if u.len() != self.spec.core_dim() || !simd::all_finite(u) {
            return None;
        }

        self.with_scratch(|sc| {
            self.assemble(u, None, &mut sc.x0[..d]);
            let lp0 = self.inner.log_density_grad(&sc.x0[..d], &mut sc.g0[..d]);
            if !lp0.is_finite() {
                return None;
            }

            let mut g_w0_inf = 0.0_f64;
            for (i, &idx) in self.spec.elim_coords.iter().enumerate() {
                let gv = sc.g0[idx];
                if !gv.is_finite() {
                    self.record_recovery_failure();
                    return None;
                }
                sc.g_w0[i] = gv;
                g_w0_inf = g_w0_inf.max(gv.abs());
            }
            let _ = g_w0_inf;

            if self.spec.is_diagonal {
                if let Some(prec) = &self.symbolic_diag_prec {
                    let group_h = &mut sc.group_h[..prec.members.len()];
                    prec.exprs.eval(u, group_h, &mut sc.exprs);
                    for (members, &h) in prec.members.iter().zip(group_h.iter()) {
                        for &i in members {
                            sc.diag[i] = h;
                        }
                    }
                } else {
                    let ok = match self.hessian_mode {
                        SchurHessianMode::ExactSecant => self.recover_h_ww_diag_secant_into(
                            &sc.x0,
                            &sc.g_w0,
                            &mut sc.diag,
                            &mut sc.x1,
                            &mut sc.g1,
                        ),
                        SchurHessianMode::MeteredHvp => self.recover_h_ww_diag_into(
                            &sc.x0,
                            &mut sc.diag,
                            &mut sc.x1,
                            &mut sc.g1,
                        ),
                    };
                    if !ok {
                        self.record_recovery_failure();
                        return None;
                    }
                }
                for i in 0..b {
                    let h = sc.diag[i];
                    if !(h > 0.0) || !h.is_finite() {
                        self.record_recovery_failure();
                        return None;
                    }
                    sc.w_star[i] = sc.g_w0[i] / h;
                    if !sc.w_star[i].is_finite() {
                        self.record_recovery_failure();
                        return None;
                    }
                }
                Some(ConditionalSolution {
                    w_star: sc.w_star[..b].to_vec(),
                    factor: PrecisionFactor::Diagonal(sc.diag[..b].to_vec()),
                })
            } else if let Some(plan) = &self.spec.sparse_plan {
                let ok = match self.hessian_mode {
                    SchurHessianMode::ExactSecant => self.recover_h_ww_sparse_secant_into(
                        plan,
                        &sc.x0,
                        &sc.g_w0,
                        &mut sc.sparse_a,
                        &mut sc.row_delta,
                        &mut sc.x1,
                        &mut sc.g1,
                        &mut sc.row_max_g_scale,
                    ),
                    SchurHessianMode::MeteredHvp => {
                        let ok = self.recover_h_ww_sparse_hvp_into(
                            plan,
                            &sc.x0,
                            &mut sc.sparse_a,
                            &mut sc.x1,
                            &mut sc.g1,
                        );
                        if ok {
                            for r in 0..b {
                                sc.row_delta[r] =
                                    f64::EPSILON * sc.sparse_a[plan.diag_a_slot[r]].abs();
                            }
                        }
                        ok
                    }
                };
                if !ok {
                    self.record_recovery_failure();
                    return None;
                }
                if self.factor_solve_sparse_in_scratch(plan, sc).is_none() {
                    self.record_recovery_failure();
                    return None;
                }
                Some(ConditionalSolution {
                    w_star: sc.w_star[..b].to_vec(),
                    factor: PrecisionFactor::Sparse(sc.sparse_l[..plan.l_nnz()].to_vec()),
                })
            } else {
                let ok = match self.hessian_mode {
                    SchurHessianMode::ExactSecant => self.recover_h_ww_dense_secant_into(
                        &sc.x0,
                        &sc.g_w0,
                        &mut sc.h_mat,
                        &mut sc.row_delta,
                        &mut sc.x1,
                        &mut sc.g1,
                        &mut sc.row_max_g_scale,
                    ),
                    SchurHessianMode::MeteredHvp => {
                        let ok = self.recover_h_ww_dense_into(
                            &sc.x0,
                            &mut sc.h_mat,
                            &mut sc.x1,
                            &mut sc.g1,
                        );
                        if ok {
                            for r in 0..b {
                                sc.row_delta[r] = f64::EPSILON * sc.h_mat[r * b + r].abs();
                            }
                        }
                        ok
                    }
                };
                if !ok {
                    self.record_recovery_failure();
                    return None;
                }
                if self.factor_solve_dense_in_scratch(sc).is_none() {
                    self.record_recovery_failure();
                    return None;
                }
                Some(ConditionalSolution {
                    w_star: sc.w_star[..b].to_vec(),
                    factor: PrecisionFactor::Dense(sc.h_mat[..b * b].to_vec()),
                })
            }
        })
    }

    /// Zero-allocation TLS fast path for non-symbolic Schur evaluation (diagonal, sparse
    /// simplicial LLT + Takahashi selected inverse, or dense `faer` `Par::Seq` LLT + single
    /// cached `H^{-1}`).
    #[allow(clippy::too_many_lines)]
    fn eval_non_symbolic_fast(&self, u: &[f64], grad_out: Option<&mut [f64]>) -> f64 {
        let d = self.spec.total_dim;
        let b = self.spec.elim_dim();
        let c = self.spec.core_dim();
        if u.len() != c || !simd::all_finite(u) {
            if let Some(g) = grad_out {
                g.fill(0.0);
            }
            return f64::NEG_INFINITY;
        }

        self.with_scratch(|sc| {
            self.assemble(u, None, &mut sc.x0[..d]);
            let lp0 = self.inner.log_density_grad(&sc.x0[..d], &mut sc.g0[..d]);
            if !lp0.is_finite() {
                if let Some(g) = grad_out {
                    g.fill(0.0);
                }
                return f64::NEG_INFINITY;
            }

            let mut g_w0_inf = 0.0_f64;
            for (i, &idx) in self.spec.elim_coords.iter().enumerate() {
                let gv = sc.g0[idx];
                if !gv.is_finite() {
                    self.record_recovery_failure();
                    if let Some(g) = grad_out {
                        g.fill(0.0);
                    }
                    return f64::NEG_INFINITY;
                }
                sc.g_w0[i] = gv;
                g_w0_inf = g_w0_inf.max(gv.abs());
            }

            let (h_max, log_det_h) = if self.spec.is_diagonal {
                let ok = match self.hessian_mode {
                    SchurHessianMode::ExactSecant => self.recover_h_ww_diag_secant_into(
                        &sc.x0,
                        &sc.g_w0,
                        &mut sc.diag,
                        &mut sc.x1,
                        &mut sc.g1,
                    ),
                    SchurHessianMode::MeteredHvp => {
                        self.recover_h_ww_diag_into(&sc.x0, &mut sc.diag, &mut sc.x1, &mut sc.g1)
                    }
                };
                if !ok {
                    self.record_recovery_failure();
                    if let Some(g) = grad_out {
                        g.fill(0.0);
                    }
                    return f64::NEG_INFINITY;
                }
                let mut log_det = 0.0_f64;
                let mut max_h = 0.0_f64;
                for i in 0..b {
                    let h = sc.diag[i];
                    if !(h > 0.0) || !h.is_finite() {
                        self.record_recovery_failure();
                        if let Some(g) = grad_out {
                            g.fill(0.0);
                        }
                        return f64::NEG_INFINITY;
                    }
                    max_h = max_h.max(h);
                    let wi = sc.g_w0[i] / h;
                    if !wi.is_finite() {
                        self.record_recovery_failure();
                        if let Some(g) = grad_out {
                            g.fill(0.0);
                        }
                        return f64::NEG_INFINITY;
                    }
                    sc.w_star[i] = wi;
                    log_det += h.ln();
                }
                (max_h, log_det)
            } else if let Some(plan) = &self.spec.sparse_plan {
                let ok = match self.hessian_mode {
                    SchurHessianMode::ExactSecant => self.recover_h_ww_sparse_secant_into(
                        plan,
                        &sc.x0,
                        &sc.g_w0,
                        &mut sc.sparse_a,
                        &mut sc.row_delta,
                        &mut sc.x1,
                        &mut sc.g1,
                        &mut sc.row_max_g_scale,
                    ),
                    SchurHessianMode::MeteredHvp => {
                        let ok = self.recover_h_ww_sparse_hvp_into(
                            plan,
                            &sc.x0,
                            &mut sc.sparse_a,
                            &mut sc.x1,
                            &mut sc.g1,
                        );
                        if ok {
                            for r in 0..b {
                                sc.row_delta[r] =
                                    f64::EPSILON * sc.sparse_a[plan.diag_a_slot[r]].abs();
                            }
                        }
                        ok
                    }
                };
                if !ok {
                    self.record_recovery_failure();
                    if let Some(g) = grad_out {
                        g.fill(0.0);
                    }
                    return f64::NEG_INFINITY;
                }
                let Some(pair) = self.factor_solve_sparse_in_scratch(plan, sc) else {
                    self.record_recovery_failure();
                    if let Some(g) = grad_out {
                        g.fill(0.0);
                    }
                    return f64::NEG_INFINITY;
                };
                pair
            } else {
                let ok = match self.hessian_mode {
                    SchurHessianMode::ExactSecant => self.recover_h_ww_dense_secant_into(
                        &sc.x0,
                        &sc.g_w0,
                        &mut sc.h_mat,
                        &mut sc.row_delta,
                        &mut sc.x1,
                        &mut sc.g1,
                        &mut sc.row_max_g_scale,
                    ),
                    SchurHessianMode::MeteredHvp => {
                        let ok = self.recover_h_ww_dense_into(
                            &sc.x0,
                            &mut sc.h_mat,
                            &mut sc.x1,
                            &mut sc.g1,
                        );
                        if ok {
                            for r in 0..b {
                                sc.row_delta[r] = f64::EPSILON * sc.h_mat[r * b + r].abs();
                            }
                        }
                        ok
                    }
                };
                if !ok {
                    self.record_recovery_failure();
                    if let Some(g) = grad_out {
                        g.fill(0.0);
                    }
                    return f64::NEG_INFINITY;
                }
                let Some(pair) = self.factor_solve_dense_in_scratch(sc) else {
                    self.record_recovery_failure();
                    if let Some(g) = grad_out {
                        g.fill(0.0);
                    }
                    return f64::NEG_INFINITY;
                };
                pair
            };

            self.assemble(u, Some(&sc.w_star[..b]), &mut sc.x_star[..d]);
            let lp_star = self
                .inner
                .log_density_grad(&sc.x_star[..d], &mut sc.g_star[..d]);
            if !lp_star.is_finite() {
                self.record_recovery_failure();
                if let Some(g) = grad_out {
                    g.fill(0.0);
                }
                return f64::NEG_INFINITY;
            }

            // Stationarity guard at conditional mode `w*` (rejecting any NaN/Inf).
            let mut g_w_star_inf = 0.0_f64;
            for &idx in &self.spec.elim_coords {
                let gv = sc.g_star[idx];
                if !gv.is_finite() {
                    self.stationarity_failures.fetch_add(1, Ordering::Relaxed);
                    if let Some(g) = grad_out {
                        g.fill(0.0);
                    }
                    return f64::NEG_INFINITY;
                }
                g_w_star_inf = g_w_star_inf.max(gv.abs());
            }
            if !stationarity_ok(
                g_w_star_inf,
                g_w0_inf,
                h_max,
                inf_norm(u),
                inf_norm(&sc.x_star[..d]),
            ) {
                self.stationarity_failures.fetch_add(1, Ordering::Relaxed);
                if let Some(g) = grad_out {
                    g.fill(0.0);
                }
                return f64::NEG_INFINITY;
            }

            let lp_u = lp_star + (b as f64) * HALF_LN_2PI - 0.5 * log_det_h;
            if !lp_u.is_finite() {
                self.record_recovery_failure();
                if let Some(g) = grad_out {
                    g.fill(0.0);
                }
                return f64::NEG_INFINITY;
            }

            if let Some(grad) = grad_out {
                for (j, &idx) in self.spec.core_coords.iter().enumerate() {
                    let gv = sc.g_star[idx];
                    if !gv.is_finite() {
                        self.record_recovery_failure();
                        grad.fill(0.0);
                        return f64::NEG_INFINITY;
                    }
                    sc.g_u[j] = gv;
                }

                if !self.spec.prec_parent_core_indices.is_empty() {
                    self.assemble(u, None, &mut sc.x_pert[..d]);

                    if self.spec.is_diagonal {
                        for &j in &self.spec.prec_parent_core_indices {
                            let uj = u[j];
                            let eps = 1e-5 * (1.0 + uj.abs());
                            let full_idx = self.spec.core_coords[j];

                            sc.x_pert[full_idx] = uj + eps;
                            let ok_p = match self.hessian_mode {
                                SchurHessianMode::ExactSecant => {
                                    let lp = self
                                        .inner
                                        .log_density_grad(&sc.x_pert[..d], &mut sc.g_tmp[..d]);
                                    if !lp.is_finite() {
                                        false
                                    } else {
                                        for (i, &idx) in self.spec.elim_coords.iter().enumerate() {
                                            sc.gw_tmp[i] = sc.g_tmp[idx];
                                        }
                                        self.recover_h_ww_diag_secant_into(
                                            &sc.x_pert,
                                            &sc.gw_tmp,
                                            &mut sc.diag_plus,
                                            &mut sc.x1,
                                            &mut sc.g1,
                                        )
                                    }
                                }
                                SchurHessianMode::MeteredHvp => self.recover_h_ww_diag_into(
                                    &sc.x_pert,
                                    &mut sc.diag_plus,
                                    &mut sc.x1,
                                    &mut sc.g1,
                                ),
                            };
                            if !ok_p {
                                self.record_recovery_failure();
                                grad.fill(0.0);
                                return f64::NEG_INFINITY;
                            }

                            sc.x_pert[full_idx] = uj - eps;
                            let ok_m = match self.hessian_mode {
                                SchurHessianMode::ExactSecant => {
                                    let lp = self
                                        .inner
                                        .log_density_grad(&sc.x_pert[..d], &mut sc.g_tmp[..d]);
                                    if !lp.is_finite() {
                                        false
                                    } else {
                                        for (i, &idx) in self.spec.elim_coords.iter().enumerate() {
                                            sc.gw_tmp[i] = sc.g_tmp[idx];
                                        }
                                        self.recover_h_ww_diag_secant_into(
                                            &sc.x_pert,
                                            &sc.gw_tmp,
                                            &mut sc.diag_minus,
                                            &mut sc.x1,
                                            &mut sc.g1,
                                        )
                                    }
                                }
                                SchurHessianMode::MeteredHvp => self.recover_h_ww_diag_into(
                                    &sc.x_pert,
                                    &mut sc.diag_minus,
                                    &mut sc.x1,
                                    &mut sc.g1,
                                ),
                            };
                            if !ok_m {
                                self.record_recovery_failure();
                                grad.fill(0.0);
                                return f64::NEG_INFINITY;
                            }
                            sc.x_pert[full_idx] = uj;

                            let mut tr = 0.0;
                            for i in 0..b {
                                tr +=
                                    (sc.diag_plus[i] - sc.diag_minus[i]) / (2.0 * eps * sc.diag[i]);
                            }
                            sc.g_u[j] -= 0.5 * tr;
                        }
                    } else if let Some(plan) = &self.spec.sparse_plan {
                        let a_nnz = plan.a_nnz();
                        for &j in &self.spec.prec_parent_core_indices {
                            let uj = u[j];
                            let eps = 1e-5 * (1.0 + uj.abs());
                            let full_idx = self.spec.core_coords[j];

                            sc.x_pert[full_idx] = uj + eps;
                            let ok_p = match self.hessian_mode {
                                SchurHessianMode::ExactSecant => {
                                    let lp = self
                                        .inner
                                        .log_density_grad(&sc.x_pert[..d], &mut sc.g_tmp[..d]);
                                    if !lp.is_finite() {
                                        false
                                    } else {
                                        for (i, &idx) in self.spec.elim_coords.iter().enumerate() {
                                            sc.gw_tmp[i] = sc.g_tmp[idx];
                                        }
                                        self.recover_h_ww_sparse_secant_into(
                                            plan,
                                            &sc.x_pert,
                                            &sc.gw_tmp,
                                            &mut sc.sparse_a_plus,
                                            &mut sc.row_delta,
                                            &mut sc.x1,
                                            &mut sc.g1,
                                            &mut sc.row_max_g_scale,
                                        )
                                    }
                                }
                                SchurHessianMode::MeteredHvp => self.recover_h_ww_sparse_hvp_into(
                                    plan,
                                    &sc.x_pert,
                                    &mut sc.sparse_a_plus,
                                    &mut sc.x1,
                                    &mut sc.g1,
                                ),
                            };
                            if !ok_p {
                                self.record_recovery_failure();
                                grad.fill(0.0);
                                return f64::NEG_INFINITY;
                            }

                            sc.x_pert[full_idx] = uj - eps;
                            let ok_m = match self.hessian_mode {
                                SchurHessianMode::ExactSecant => {
                                    let lp = self
                                        .inner
                                        .log_density_grad(&sc.x_pert[..d], &mut sc.g_tmp[..d]);
                                    if !lp.is_finite() {
                                        false
                                    } else {
                                        for (i, &idx) in self.spec.elim_coords.iter().enumerate() {
                                            sc.gw_tmp[i] = sc.g_tmp[idx];
                                        }
                                        self.recover_h_ww_sparse_secant_into(
                                            plan,
                                            &sc.x_pert,
                                            &sc.gw_tmp,
                                            &mut sc.sparse_a_minus,
                                            &mut sc.row_delta,
                                            &mut sc.x1,
                                            &mut sc.g1,
                                            &mut sc.row_max_g_scale,
                                        )
                                    }
                                }
                                SchurHessianMode::MeteredHvp => self.recover_h_ww_sparse_hvp_into(
                                    plan,
                                    &sc.x_pert,
                                    &mut sc.sparse_a_minus,
                                    &mut sc.x1,
                                    &mut sc.g1,
                                ),
                            };
                            if !ok_m {
                                self.record_recovery_failure();
                                grad.fill(0.0);
                                return f64::NEG_INFINITY;
                            }
                            sc.x_pert[full_idx] = uj;

                            // Exact support-restricted trace using Takahashi selected inverse `sc.sparse_z`.
                            let mut tr = 0.0;
                            let inv_2eps = 0.5 / eps;
                            for k in 0..a_nnz {
                                let z_val = sc.sparse_z[plan.a_to_l_pos[k]];
                                let dh = (sc.sparse_a_plus[k] - sc.sparse_a_minus[k]) * inv_2eps;
                                tr += plan.a_trace_weight[k] * z_val * dh;
                            }
                            sc.g_u[j] -= 0.5 * tr;
                        }
                    } else {
                        // Reuse already-computed `sc.h_inv[..b*b]` (zero duplicate `chol_inverse`!).
                        for &j in &self.spec.prec_parent_core_indices {
                            let uj = u[j];
                            let eps = 1e-5 * (1.0 + uj.abs());
                            let full_idx = self.spec.core_coords[j];

                            sc.x_pert[full_idx] = uj + eps;
                            let ok_p = match self.hessian_mode {
                                SchurHessianMode::ExactSecant => {
                                    let lp = self
                                        .inner
                                        .log_density_grad(&sc.x_pert[..d], &mut sc.g_tmp[..d]);
                                    if !lp.is_finite() {
                                        false
                                    } else {
                                        for (i, &idx) in self.spec.elim_coords.iter().enumerate() {
                                            sc.gw_tmp[i] = sc.g_tmp[idx];
                                        }
                                        self.recover_h_ww_dense_secant_into(
                                            &sc.x_pert,
                                            &sc.gw_tmp,
                                            &mut sc.h_plus,
                                            &mut sc.row_delta,
                                            &mut sc.x1,
                                            &mut sc.g1,
                                            &mut sc.row_max_g_scale,
                                        )
                                    }
                                }
                                SchurHessianMode::MeteredHvp => self.recover_h_ww_dense_into(
                                    &sc.x_pert,
                                    &mut sc.h_plus,
                                    &mut sc.x1,
                                    &mut sc.g1,
                                ),
                            };
                            if !ok_p {
                                self.record_recovery_failure();
                                grad.fill(0.0);
                                return f64::NEG_INFINITY;
                            }

                            sc.x_pert[full_idx] = uj - eps;
                            let ok_m = match self.hessian_mode {
                                SchurHessianMode::ExactSecant => {
                                    let lp = self
                                        .inner
                                        .log_density_grad(&sc.x_pert[..d], &mut sc.g_tmp[..d]);
                                    if !lp.is_finite() {
                                        false
                                    } else {
                                        for (i, &idx) in self.spec.elim_coords.iter().enumerate() {
                                            sc.gw_tmp[i] = sc.g_tmp[idx];
                                        }
                                        self.recover_h_ww_dense_secant_into(
                                            &sc.x_pert,
                                            &sc.gw_tmp,
                                            &mut sc.h_minus,
                                            &mut sc.row_delta,
                                            &mut sc.x1,
                                            &mut sc.g1,
                                            &mut sc.row_max_g_scale,
                                        )
                                    }
                                }
                                SchurHessianMode::MeteredHvp => self.recover_h_ww_dense_into(
                                    &sc.x_pert,
                                    &mut sc.h_minus,
                                    &mut sc.x1,
                                    &mut sc.g1,
                                ),
                            };
                            if !ok_m {
                                self.record_recovery_failure();
                                grad.fill(0.0);
                                return f64::NEG_INFINITY;
                            }
                            sc.x_pert[full_idx] = uj;

                            let mut tr = 0.0;
                            let inv_2eps = 0.5 / eps;
                            for &(r, col) in &self.spec.support_pairs {
                                let idx = col * b + r;
                                tr += sc.h_inv[idx] * (sc.h_plus[idx] - sc.h_minus[idx]) * inv_2eps;
                            }
                            sc.g_u[j] -= 0.5 * tr;
                        }
                    }
                }

                if !simd::all_finite(&sc.g_u[..c]) {
                    self.record_recovery_failure();
                    grad.fill(0.0);
                    return f64::NEG_INFINITY;
                }
                grad.copy_from_slice(&sc.g_u[..c]);
            }
            lp_u
        })
    }

    /// Zero-allocation fast path for diagonal symbolic precision evaluation (log-density and
    /// optional exact gradient), evaluating the distinct precisions in one batch.
    fn eval_symbolic_diag_fast(&self, u: &[f64], grad_out: Option<&mut [f64]>) -> f64 {
        let d = self.spec.total_dim;
        let b = self.spec.elim_dim();
        let c = self.spec.core_dim();
        if u.len() != c || !simd::all_finite(u) {
            if let Some(g) = grad_out {
                g.fill(0.0);
            }
            return f64::NEG_INFINITY;
        }
        let Some(prec) = &self.symbolic_diag_prec else {
            if let Some(g) = grad_out {
                g.fill(0.0);
            }
            return f64::NEG_INFINITY;
        };

        self.with_scratch(|sc| {
            let x0 = &mut sc.x0[..d];
            self.assemble(u, None, x0);
            let g0 = &mut sc.g0[..d];
            let lp0 = self.inner.log_density_grad(x0, g0);
            if !lp0.is_finite() {
                if let Some(g) = grad_out {
                    g.fill(0.0);
                }
                return f64::NEG_INFINITY;
            }

            let mut g_w0_inf = 0.0_f64;
            for (i, &idx) in self.spec.elim_coords.iter().enumerate() {
                let gv = g0[idx];
                if !gv.is_finite() {
                    self.record_recovery_failure();
                    if let Some(g) = grad_out {
                        g.fill(0.0);
                    }
                    return f64::NEG_INFINITY;
                }
                sc.g_w0[i] = gv;
                g_w0_inf = g_w0_inf.max(gv.abs());
            }

            let mut log_det_h = 0.0_f64;
            let mut h_max = 0.0_f64;
            let group_h = &mut sc.group_h[..prec.members.len()];
            prec.exprs.eval(u, group_h, &mut sc.exprs);
            for (members, &h) in prec.members.iter().zip(group_h.iter()) {
                if !(h > 0.0) || !h.is_finite() {
                    self.record_recovery_failure();
                    if let Some(g) = grad_out {
                        g.fill(0.0);
                    }
                    return f64::NEG_INFINITY;
                }
                h_max = h_max.max(h);
                let inv_h = h.recip();
                log_det_h += (members.len() as f64) * h.ln();
                for &i in members {
                    let wi = sc.g_w0[i] * inv_h;
                    if !wi.is_finite() {
                        self.record_recovery_failure();
                        if let Some(g) = grad_out {
                            g.fill(0.0);
                        }
                        return f64::NEG_INFINITY;
                    }
                    sc.w_star[i] = wi;
                }
            }

            let x_star = &mut sc.x_star[..d];
            self.assemble(u, Some(&sc.w_star[..b]), x_star);
            let g_star = &mut sc.g_star[..d];
            let lp_star = self.inner.log_density_grad(x_star, g_star);
            if !lp_star.is_finite() {
                self.record_recovery_failure();
                if let Some(g) = grad_out {
                    g.fill(0.0);
                }
                return f64::NEG_INFINITY;
            }

            // Stationarity guard at conditional mode `w*` (rejecting any non-finite entry).
            let mut g_w_star_inf = 0.0_f64;
            for &idx in &self.spec.elim_coords {
                let gv = g_star[idx];
                if !gv.is_finite() {
                    self.stationarity_failures.fetch_add(1, Ordering::Relaxed);
                    if let Some(g) = grad_out {
                        g.fill(0.0);
                    }
                    return f64::NEG_INFINITY;
                }
                g_w_star_inf = g_w_star_inf.max(gv.abs());
            }
            if !stationarity_ok(g_w_star_inf, g_w0_inf, h_max, inf_norm(u), inf_norm(x_star)) {
                self.stationarity_failures.fetch_add(1, Ordering::Relaxed);
                if let Some(g) = grad_out {
                    g.fill(0.0);
                }
                return f64::NEG_INFINITY;
            }

            let lp_u = lp_star + (b as f64) * HALF_LN_2PI - 0.5 * log_det_h;
            if !lp_u.is_finite() {
                self.record_recovery_failure();
                if let Some(g) = grad_out {
                    g.fill(0.0);
                }
                return f64::NEG_INFINITY;
            }

            if let Some(grad) = grad_out {
                let g_u = &mut sc.g_u[..c];
                for (j, &idx) in self.spec.core_coords.iter().enumerate() {
                    let gv = g_star[idx];
                    if !gv.is_finite() {
                        self.record_recovery_failure();
                        grad.fill(0.0);
                        return f64::NEG_INFINITY;
                    }
                    g_u[j] = gv;
                }
                // d(-ln det H / 2) = -sum_g n_g dh_g / (2 h_g), in one reverse pass.
                let seeds = &mut sc.group_seed[..prec.members.len()];
                for ((s, members), h) in seeds.iter_mut().zip(&prec.members).zip(group_h.iter()) {
                    *s = -0.5 * (members.len() as f64) / h;
                }
                prec.exprs.accumulate_vjp(seeds, g_u, &mut sc.exprs);
                if !simd::all_finite(g_u) {
                    self.record_recovery_failure();
                    grad.fill(0.0);
                    return f64::NEG_INFINITY;
                }
                grad.copy_from_slice(g_u);
            }
            lp_u
        })
    }

    /// Compute exact conditional full-coordinate mean `E[x | u]` and covariance matrix of `w`
    /// `(w_mean_full, cov_w)` for Rao-Blackwellized original-coordinate integral estimation.
    #[must_use]
    pub fn conditional_full_moments(&self, u: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> {
        let sol = self.solve_conditional(u)?;
        let d = self.spec.total_dim;
        let b = self.spec.elim_dim();
        let mut mean_full = vec![0.0; d];
        self.assemble(u, Some(&sol.w_star), &mut mean_full);
        let cov_w = match sol.factor {
            PrecisionFactor::Diagonal(diag) => {
                let mut m = vec![0.0; b * b];
                for (i, &h) in diag.iter().enumerate() {
                    m[i * b + i] = h.recip();
                }
                m
            }
            PrecisionFactor::Dense(l) => {
                let mut inv = vec![0.0; b * b];
                let mut mem = MemBuffer::new(llt_inverse_scratch::<f64>(b, Par::Seq));
                llt_inverse(
                    MatMut::from_column_major_slice_mut(&mut inv, b, b),
                    MatRef::from_column_major_slice(&l, b, b),
                    Par::Seq,
                    MemStack::new(&mut mem),
                );
                for c in 0..b {
                    for r in (c + 1)..b {
                        inv[r * b + c] = inv[c * b + r];
                    }
                }
                inv
            }
            PrecisionFactor::Sparse(l_vals) => {
                let plan = self.spec.sparse_plan.as_ref()?;
                let sym_simp = plan.simplicial();
                let mut inv_perm = vec![0.0; b * b];
                for i in 0..b {
                    inv_perm[i * b + i] = 1.0;
                }
                let l_mat = SparseColMatRef::<'_, usize, f64>::new(sym_simp.factor(), &l_vals);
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
                for (new_c, &old_c) in plan.perm_fwd.iter().enumerate() {
                    let base = new_c * b;
                    for (new_r, &old_r) in plan.perm_fwd.iter().enumerate() {
                        cov[old_r * b + old_c] = inv_perm[base + new_r];
                    }
                }
                cov
            }
        };
        if !simd::all_finite(&mean_full) || !simd::all_finite(&cov_w) {
            self.record_recovery_failure();
            return None;
        }
        Some((mean_full, cov_w))
    }

    /// Sample one exact conditional draw `(u, w)` with `w ~ N(w*, H_WW(u)^{-1})`.
    #[must_use]
    pub fn lift_draw(&self, u: &[f64], rng: &mut Substream) -> Option<Vec<f64>> {
        let sol = self.solve_conditional(u)?;
        let b = self.spec.elim_dim();
        let xi: Vec<f64> = (0..b).map(|_| rng.normal_f64()).collect();
        let delta = self.apply_sqrt_cov(&sol.factor, b, &xi)?;
        let w: Vec<f64> = sol
            .w_star
            .iter()
            .zip(delta.iter())
            .map(|(m, d)| m + d)
            .collect();
        let mut x = vec![0.0; self.spec.total_dim];
        self.assemble(u, Some(&w), &mut x);
        if !simd::all_finite(&x) {
            return None;
        }
        Some(x)
    }

    /// Sample an antithetic conditional pair `(u, w* + δ)` and `(u, w* - δ)` with
    /// `δ = L^{-T} ξ`. Strictly restricted to [`OutputContract::IntegralEstimate`] via
    /// [`v06_output_contract_allows_rqmc`].
    #[must_use]
    pub fn lift_draw_antithetic(
        &self,
        u: &[f64],
        contract: OutputContract,
        rng: &mut Substream,
    ) -> Option<(Vec<f64>, Vec<f64>)> {
        let tag = match contract {
            OutputContract::IndependentBatch => 0,
            OutputContract::IntegralEstimate => 1,
        };
        if v06_output_contract_allows_rqmc(tag) != 1 {
            return None;
        }
        let sol = self.solve_conditional(u)?;
        let b = self.spec.elim_dim();
        let xi: Vec<f64> = (0..b).map(|_| rng.normal_f64()).collect();
        let delta = self.apply_sqrt_cov(&sol.factor, b, &xi)?;
        let w_plus: Vec<f64> = sol
            .w_star
            .iter()
            .zip(delta.iter())
            .map(|(m, d)| m + d)
            .collect();
        let w_minus: Vec<f64> = sol
            .w_star
            .iter()
            .zip(delta.iter())
            .map(|(m, d)| m - d)
            .collect();
        let mut x_plus = vec![0.0; self.spec.total_dim];
        let mut x_minus = vec![0.0; self.spec.total_dim];
        self.assemble(u, Some(&w_plus), &mut x_plus);
        self.assemble(u, Some(&w_minus), &mut x_minus);
        if !simd::all_finite(&x_plus) || !simd::all_finite(&x_minus) {
            return None;
        }
        Some((x_plus, x_minus))
    }

    fn apply_sqrt_cov(&self, factor: &PrecisionFactor, b: usize, xi: &[f64]) -> Option<Vec<f64>> {
        match factor {
            PrecisionFactor::Diagonal(diag) => Some(
                xi.iter()
                    .zip(diag.iter())
                    .map(|(&z, &h)| z / h.sqrt())
                    .collect(),
            ),
            PrecisionFactor::Dense(l) => {
                let mut delta = xi.to_vec();
                let l_ref = MatRef::from_column_major_slice(l, b, b);
                solve_upper_triangular_in_place(
                    l_ref.transpose(),
                    MatMut::from_column_major_slice_mut(&mut delta, b, 1),
                    Par::Seq,
                );
                Some(delta)
            }
            PrecisionFactor::Sparse(l_vals) => {
                let plan = self.spec.sparse_plan.as_ref()?;
                let sym_simp = plan.simplicial();
                let mut y: Vec<f64> = plan.perm_fwd.iter().map(|&old| xi[old]).collect();
                let l_mat = SparseColMatRef::<'_, usize, f64>::new(sym_simp.factor(), l_vals);
                sparse_tri_solve::solve_lower_triangular_transpose_in_place(
                    l_mat,
                    Conj::No,
                    MatMut::from_column_major_slice_mut(&mut y, b, 1),
                    Par::Seq,
                );
                let mut delta = vec![0.0; b];
                for (new_i, &old_i) in plan.perm_fwd.iter().enumerate() {
                    delta[old_i] = y[new_i];
                }
                Some(delta)
            }
        }
    }
}

impl<T: Target + ?Sized> Target for SchurCollapsedTarget<'_, T> {
    fn dim(&self) -> usize {
        self.spec.core_dim()
    }

    fn log_density(&self, u: &[f64]) -> f64 {
        if self.symbolic_diag_prec.is_some() {
            return self.eval_symbolic_diag_fast(u, None);
        }
        self.eval_non_symbolic_fast(u, None)
    }

    fn log_density_grad(&self, u: &[f64], grad: &mut [f64]) -> f64 {
        let c = self.spec.core_dim();
        if grad.len() != c {
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        }
        if self.symbolic_diag_prec.is_some() {
            return self.eval_symbolic_diag_fast(u, Some(grad));
        }
        self.eval_non_symbolic_fast(u, Some(grad))
    }

    fn normalization(&self) -> NormalizationProvenance {
        self.inner.normalization()
    }

    fn param_names(&self) -> Vec<String> {
        let parent_names = self.inner.param_names();
        self.spec
            .core_coords
            .iter()
            .map(|&idx| parent_names[idx].clone())
            .collect()
    }
}

// =======================================================================================
// Certified Woodbury low-rank Gaussian conditional block (N < P <= 256)
// =======================================================================================

/// Validated specification for a conditionally Gaussian block with precision
/// `P(u) = D(u)^{-1} + X^T Sigma(u)^{-1} X`, `X in R^{N x P}`, `N < P <= 256`.
#[derive(Clone, Debug)]
pub struct WoodburyLinearSpec {
    /// Total parameter dimension `d = core_coords.len() + elim_coords.len()`.
    pub total_dim: usize,
    /// Indices of eliminated regression coefficients `w` (`len == p_dim`).
    pub elim_coords: Vec<usize>,
    /// Indices of retained core parameters `u`.
    pub core_coords: Vec<usize>,
    /// Number of observations `N`.
    pub n_obs: usize,
    /// Number of eliminated regression coefficients `P`.
    pub p_dim: usize,
    /// Row-major `N x P` design matrix `X`.
    pub design_x: Vec<f64>,
    /// Strictly positive diagonal prior variance expressions `d_j(u)` (`len == p_dim`).
    pub prior_var_exprs: Vec<CompiledScalarExpr>,
    /// Strictly positive diagonal observation variance expressions `sigma_i^2(u)`
    /// (`len == 1` for scalar shared variance or `len == n_obs` for heteroscedastic noise).
    pub obs_var_exprs: Vec<CompiledScalarExpr>,
    /// Precomputed column-major `N x P` design matrix `X` for BLAS-3 GEMM/TRSM and SIMD dots.
    design_x_col_major: Vec<f64>,
    /// Precomputed row L1 norms `sum_j |X_{ij}|` (`len == n_obs`).
    x_row_l1: Vec<f64>,
    /// Precomputed `sum_i |X_{ij}| * x_row_l1[i]` (`len == p_dim`) for `O(P)` `h_max` under shared `sigma^2`.
    x_abs_weighted_l1: Vec<f64>,
    /// Fused batched program evaluating `prior_var_exprs` followed by `obs_var_exprs`.
    var_batch: Option<ExprBatch>,
}

impl WoodburyLinearSpec {
    /// Validate and construct a [`WoodburyLinearSpec`].
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn new(
        total_dim: usize,
        elim_coords: Vec<usize>,
        core_coords: Vec<usize>,
        n_obs: usize,
        p_dim: usize,
        design_x: Vec<f64>,
        prior_var_exprs: Vec<CompiledScalarExpr>,
        obs_var_exprs: Vec<CompiledScalarExpr>,
    ) -> Option<Self> {
        if n_obs == 0
            || n_obs >= p_dim
            || p_dim > MAX_WOODBURY_P_DIM
            || elim_coords.len() != p_dim
            || prior_var_exprs.len() != p_dim
            || (obs_var_exprs.len() != 1 && obs_var_exprs.len() != n_obs)
            || design_x.len() != n_obs.checked_mul(p_dim)?
            || design_x.iter().any(|x| !x.is_finite())
            || core_coords.is_empty()
            || core_coords.len().checked_add(p_dim)? != total_dim
        {
            return None;
        }
        let mut seen = vec![false; total_dim];
        for &idx in elim_coords.iter().chain(core_coords.iter()) {
            if idx >= total_dim || seen[idx] {
                return None;
            }
            seen[idx] = true;
        }
        if seen.iter().any(|&s| !s) {
            return None;
        }

        let mut design_x_col_major = vec![0.0_f64; n_obs * p_dim];
        let mut x_row_l1 = vec![0.0_f64; n_obs];
        for i in 0..n_obs {
            let row = &design_x[i * p_dim..(i + 1) * p_dim];
            let mut l1 = 0.0_f64;
            for (j, &xij) in row.iter().enumerate() {
                design_x_col_major[j * n_obs + i] = xij;
                l1 += xij.abs();
            }
            x_row_l1[i] = l1;
        }
        let mut x_abs_weighted_l1 = vec![0.0_f64; p_dim];
        for j in 0..p_dim {
            let col = &design_x_col_major[j * n_obs..(j + 1) * n_obs];
            let mut acc = 0.0_f64;
            for i in 0..n_obs {
                acc += col[i].abs() * x_row_l1[i];
            }
            x_abs_weighted_l1[j] = acc;
        }
        let var_batch = ExprBatch::compile(
            prior_var_exprs.iter().chain(obs_var_exprs.iter()),
            core_coords.len(),
        )
        .ok();

        Some(Self {
            total_dim,
            elim_coords,
            core_coords,
            n_obs,
            p_dim,
            design_x,
            prior_var_exprs,
            obs_var_exprs,
            design_x_col_major,
            x_row_l1,
            x_abs_weighted_l1,
            var_batch,
        })
    }

    /// Construct from an IR [`WoodburyLinearBlock`].
    #[must_use]
    pub fn from_model_block(total_dim: usize, block: &WoodburyLinearBlock) -> Option<Self> {
        Self::new(
            total_dim,
            block.elim_coords.clone(),
            block.core_coords.clone(),
            block.n_obs,
            block.p_dim,
            block.design_x.clone(),
            block.prior_var_exprs.clone(),
            block.obs_var_exprs.clone(),
        )
    }

    /// Number of eliminated regression coefficients `P`.
    #[must_use]
    pub const fn elim_dim(&self) -> usize {
        self.p_dim
    }

    /// Number of retained core coordinates.
    #[must_use]
    pub const fn core_dim(&self) -> usize {
        self.core_coords.len()
    }
}

/// Thread-local zero-allocation scratch buffers for [`WoodburyCollapsedTarget`].
struct WoodburyScratch {
    x0: Vec<f64>,
    g0: Vec<f64>,
    x_star: Vec<f64>,
    g_star: Vec<f64>,
    g_w0: Vec<f64>,
    dg0: Vec<f64>,
    w_star: Vec<f64>,
    d_vec: Vec<f64>,
    sigma2_vec: Vec<f64>,
    row_scale: Vec<f64>,
    rhs: Vec<f64>,
    var_vals: Vec<f64>,
    var_seeds: Vec<f64>,
    /// Column-major `N x P` scaled design `X * diag(sqrt(d))`.
    xd_col: Vec<f64>,
    /// Column-major `N x N` matrix `M = Sigma + X D X^T` overwritten in-place by `L_M`.
    m_col: Vec<f64>,
    /// Column-major `N x N` lower-triangular inverse `L_M^{-1}`.
    l_inv_col: Vec<f64>,
    /// Column-major `N x P` matrix `L_M^{-1} X`.
    z_col: Vec<f64>,
    faer_mem: MemBuffer,
    faer_req: StackReq,
    expr_scratch: ExprBatchScratch,
    tape_scratch: TapeScratch,
}

impl WoodburyScratch {
    fn new() -> Self {
        Self {
            x0: Vec::new(),
            g0: Vec::new(),
            x_star: Vec::new(),
            g_star: Vec::new(),
            g_w0: Vec::new(),
            dg0: Vec::new(),
            w_star: Vec::new(),
            d_vec: Vec::new(),
            sigma2_vec: Vec::new(),
            row_scale: Vec::new(),
            rhs: Vec::new(),
            var_vals: Vec::new(),
            var_seeds: Vec::new(),
            xd_col: Vec::new(),
            m_col: Vec::new(),
            l_inv_col: Vec::new(),
            z_col: Vec::new(),
            faer_mem: MemBuffer::new(StackReq::EMPTY),
            faer_req: StackReq::EMPTY,
            expr_scratch: ExprBatchScratch::default(),
            tape_scratch: TapeScratch::default(),
        }
    }

    #[inline]
    fn ensure_dims(&mut self, d: usize, n: usize, p: usize, n_obs_exprs: usize) {
        if self.x0.len() < d {
            self.x0.resize(d, 0.0);
            self.g0.resize(d, 0.0);
            self.x_star.resize(d, 0.0);
            self.g_star.resize(d, 0.0);
        }
        if self.g_w0.len() < p {
            self.g_w0.resize(p, 0.0);
            self.dg0.resize(p, 0.0);
            self.w_star.resize(p, 0.0);
            self.d_vec.resize(p, 0.0);
        }
        if self.sigma2_vec.len() < n {
            self.sigma2_vec.resize(n, 0.0);
            self.row_scale.resize(n, 0.0);
            self.rhs.resize(n, 0.0);
        }
        let n_vars = p + n_obs_exprs;
        if self.var_vals.len() < n_vars {
            self.var_vals.resize(n_vars, 0.0);
            self.var_seeds.resize(n_vars, 0.0);
        }
        let np = n * p;
        if self.xd_col.len() < np {
            self.xd_col.resize(np, 0.0);
            self.z_col.resize(np, 0.0);
        }
        let nn = n * n;
        if self.m_col.len() < nn {
            self.m_col.resize(nn, 0.0);
            self.l_inv_col.resize(nn, 0.0);
        }
        let req = StackReq::any_of(&[
            cholesky_in_place_scratch::<f64>(n, Par::Seq, Spec::default()),
            llt_solve_scratch::<f64>(n, 1, Par::Seq),
        ]);
        if req.size_bytes() > self.faer_req.size_bytes()
            || req.align_bytes() > self.faer_req.align_bytes()
        {
            let combined = StackReq::or(self.faer_req, req);
            self.faer_mem = MemBuffer::new(combined);
            self.faer_req = combined;
        }
    }
}

thread_local! {
    static WOODBURY_TLS: RefCell<WoodburyScratch> = RefCell::new(WoodburyScratch::new());
}

struct WoodburySolution {
    d_vec: Vec<f64>,
    sigma2_vec: Vec<f64>,
    w_star: Vec<f64>,
    /// Column-major lower Cholesky factor `L_M` (`N x N`) of `M = Sigma + X D X^T`.
    chol_m: Vec<f64>,
}

/// Marginalized [`Target`] collapsing a `P`-dimensional conditionally Gaussian regression
/// block (`N < P <= 256`) via the Woodbury identity and matrix determinant lemma in
/// `O(N^2 P + N^3)` time per evaluation.
pub struct WoodburyCollapsedTarget<'a, T: Target + ?Sized> {
    inner: &'a T,
    spec: WoodburyLinearSpec,
    stationarity_failures: AtomicU64,
    recovery_failures: AtomicU64,
}

impl<T: Target + ?Sized> core::fmt::Debug for WoodburyCollapsedTarget<'_, T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("WoodburyCollapsedTarget")
            .field("core_dim", &self.spec.core_dim())
            .field("n_obs", &self.spec.n_obs)
            .field("p_dim", &self.spec.p_dim)
            .finish_non_exhaustive()
    }
}

impl<'a, T: Target + ?Sized> WoodburyCollapsedTarget<'a, T> {
    /// Wrap `inner` with a validated [`WoodburyLinearSpec`].
    #[must_use]
    pub const fn new(inner: &'a T, spec: WoodburyLinearSpec) -> Self {
        Self {
            inner,
            spec,
            stationarity_failures: AtomicU64::new(0),
            recovery_failures: AtomicU64::new(0),
        }
    }

    /// Construct directly from an IR [`WoodburyLinearBlock`].
    #[must_use]
    pub fn from_model_block(
        inner: &'a T,
        total_dim: usize,
        block: &WoodburyLinearBlock,
    ) -> Option<Self> {
        let spec = WoodburyLinearSpec::from_model_block(total_dim, block)?;
        Some(Self::new(inner, spec))
    }

    /// Access the underlying specification.
    #[must_use]
    pub const fn spec(&self) -> &WoodburyLinearSpec {
        &self.spec
    }

    /// Number of conditional-mode stationarity guard failures observed so far.
    #[must_use]
    pub fn stationarity_failures(&self) -> u64 {
        self.stationarity_failures.load(Ordering::Relaxed)
    }

    /// Number of numerical failures observed so far.
    #[must_use]
    pub fn recovery_failures(&self) -> u64 {
        self.recovery_failures.load(Ordering::Relaxed)
    }

    #[inline]
    fn with_scratch<R>(&self, f: impl FnOnce(&mut WoodburyScratch) -> R) -> R {
        let d = self.spec.total_dim;
        let n = self.spec.n_obs;
        let p = self.spec.p_dim;
        let n_obs_exprs = self.spec.obs_var_exprs.len();
        WOODBURY_TLS.with(|cell| {
            if let Ok(mut sc) = cell.try_borrow_mut() {
                sc.ensure_dims(d, n, p, n_obs_exprs);
                f(&mut sc)
            } else {
                let mut sc = WoodburyScratch::new();
                sc.ensure_dims(d, n, p, n_obs_exprs);
                f(&mut sc)
            }
        })
    }

    fn assemble(&self, u: &[f64], w: Option<&[f64]>, out: &mut [f64]) {
        out.fill(0.0);
        for (&idx, &val) in self.spec.core_coords.iter().zip(u.iter()) {
            out[idx] = val;
        }
        if let Some(wv) = w {
            for (&idx, &val) in self.spec.elim_coords.iter().zip(wv.iter()) {
                out[idx] = val;
            }
        }
    }

    fn eval_variances_into(&self, u: &[f64], sc: &mut WoodburyScratch) -> bool {
        let n = self.spec.n_obs;
        let p = self.spec.p_dim;
        let n_obs_exprs = self.spec.obs_var_exprs.len();
        let n_vars = p + n_obs_exprs;
        if let Some(batch) = &self.spec.var_batch {
            batch.eval(u, &mut sc.var_vals[..n_vars], &mut sc.expr_scratch);
            for j in 0..p {
                let v = sc.var_vals[j];
                if !v.is_finite() || !(v > 0.0) {
                    return false;
                }
                sc.d_vec[j] = v;
            }
            if n_obs_exprs == 1 {
                let s2 = sc.var_vals[p];
                if !s2.is_finite() || !(s2 > 0.0) {
                    return false;
                }
                sc.sigma2_vec[..n].fill(s2);
            } else {
                for i in 0..n {
                    let s2 = sc.var_vals[p + i];
                    if !s2.is_finite() || !(s2 > 0.0) {
                        return false;
                    }
                    sc.sigma2_vec[i] = s2;
                }
            }
            true
        } else {
            for (j, expr) in self.spec.prior_var_exprs.iter().enumerate() {
                let v = expr.eval_val(u, &mut sc.tape_scratch);
                if !v.is_finite() || !(v > 0.0) {
                    return false;
                }
                sc.d_vec[j] = v;
            }
            if n_obs_exprs == 1 {
                let s2 = self.spec.obs_var_exprs[0].eval_val(u, &mut sc.tape_scratch);
                if !s2.is_finite() || !(s2 > 0.0) {
                    return false;
                }
                sc.sigma2_vec[..n].fill(s2);
            } else {
                for (i, expr) in self.spec.obs_var_exprs.iter().enumerate() {
                    let s2 = expr.eval_val(u, &mut sc.tape_scratch);
                    if !s2.is_finite() || !(s2 > 0.0) {
                        return false;
                    }
                    sc.sigma2_vec[i] = s2;
                }
            }
            true
        }
    }

    fn eval_variances(&self, u: &[f64], scratch: &mut TapeScratch) -> Option<(Vec<f64>, Vec<f64>)> {
        let n = self.spec.n_obs;
        let p = self.spec.p_dim;
        let mut d_vec = Vec::with_capacity(p);
        for expr in &self.spec.prior_var_exprs {
            let v = expr.eval_val(u, scratch);
            if !v.is_finite() || !(v > 0.0) {
                return None;
            }
            d_vec.push(v);
        }
        let sigma2_vec: Vec<f64> = if self.spec.obs_var_exprs.len() == 1 {
            let s2 = self.spec.obs_var_exprs[0].eval_val(u, scratch);
            if !s2.is_finite() || !(s2 > 0.0) {
                return None;
            }
            vec![s2; n]
        } else {
            let mut out = Vec::with_capacity(n);
            for expr in &self.spec.obs_var_exprs {
                let s2 = expr.eval_val(u, scratch);
                if !s2.is_finite() || !(s2 > 0.0) {
                    return None;
                }
                out.push(s2);
            }
            out
        };
        Some((d_vec, sigma2_vec))
    }

    /// Compute the exact precision action `(D^{-1} + X^T Sigma^{-1} X) v`.
    fn precision_action(&self, d_vec: &[f64], sigma2_vec: &[f64], v: &[f64], out: &mut [f64]) {
        let n = self.spec.n_obs;
        let p = self.spec.p_dim;
        let x = &self.spec.design_x;
        let mut xv = vec![0.0; n];
        for i in 0..n {
            let row = &x[i * p..(i + 1) * p];
            let s = simd::dot(row, v);
            xv[i] = s / sigma2_vec[i];
        }
        for j in 0..p {
            out[j] = v[j] / d_vec[j];
        }
        for i in 0..n {
            let row = &x[i * p..(i + 1) * p];
            simd::axpy(out, xv[i], row);
        }
    }

    /// Verify the Woodbury block's precision `P(u) = D(u)^{-1} + X^T Sigma(u)^{-1} X` against
    /// `self.inner.log_density_grad` at two distinct seeded probe points using the constant
    /// vector and deterministic non-constant orthogonal/Rademacher directions (metered through
    /// `self.inner`). Returns `(verified, probe_evals_used)`.
    pub fn try_verify_probes(&self) -> (bool, u64) {
        let c = self.spec.core_dim();
        let p = self.spec.p_dim;
        let d = self.spec.total_dim;
        let u_probe_1: Vec<f64> = (0..c)
            .map(|j| 0.17 * (((j % 5) as f64) - 2.0) + 0.05)
            .collect();
        let u_probe_2: Vec<f64> = (0..c)
            .map(|j| -0.73 * (((j % 7) as f64) - 3.0) - 0.31)
            .collect();
        let mut dirs = vec![vec![1.0; p]];
        dirs.extend(non_constant_probe_dirs(p));

        let mut x0 = vec![0.0; d];
        let mut x1 = vec![0.0; d];
        let mut g0 = vec![0.0; d];
        let mut g1 = vec![0.0; d];
        let mut g_w0 = vec![0.0; p];
        let mut expected = vec![0.0; p];
        let mut scratch = TapeScratch::default();
        let mut evals = 0u64;

        for u_probe in [&u_probe_1, &u_probe_2] {
            let Some((d_vec, sigma2_vec)) = self.eval_variances(u_probe, &mut scratch) else {
                return (false, evals);
            };
            self.assemble(u_probe, None, &mut x0);
            let lp0 = self.inner.log_density_grad(&x0, &mut g0);
            evals += 1;
            if !lp0.is_finite() {
                return (false, evals);
            }
            for (j, &idx) in self.spec.elim_coords.iter().enumerate() {
                g_w0[j] = g0[idx];
            }
            for dir in &dirs {
                self.precision_action(&d_vec, &sigma2_vec, dir, &mut expected);
                let max_e = expected.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
                let scale_hint = max_e * 1e-9;
                x1.copy_from_slice(&x0);
                for (j, &idx) in self.spec.elim_coords.iter().enumerate() {
                    x1[idx] += dir[j];
                }
                let lp1 = self.inner.log_density_grad(&x1, &mut g1);
                evals += 1;
                if !lp1.is_finite()
                    || !check_probe_grad_diff(
                        &g_w0,
                        &g1,
                        &self.spec.elim_coords,
                        &expected,
                        scale_hint,
                    )
                {
                    return (false, evals);
                }
            }
        }
        (true, evals)
    }

    /// Solve Woodbury conditional system in TLS scratch using `faer` `Par::Seq` BLAS-3 SYRK + LLT.
    ///
    /// On success, populates `sc.d_vec`, `sc.sigma2_vec`, `sc.m_col` (lower Cholesky `L_M`),
    /// and `sc.w_star`, returning `(g_w0_inf, h_max, log_det_p)`.
    fn solve_woodbury_in_scratch(
        &self,
        u: &[f64],
        sc: &mut WoodburyScratch,
    ) -> Option<(f64, f64, f64)> {
        let d = self.spec.total_dim;
        let n = self.spec.n_obs;
        let p = self.spec.p_dim;
        if u.len() != self.spec.core_dim() || !simd::all_finite(u) {
            return None;
        }
        if !self.eval_variances_into(u, sc) {
            return None;
        }

        self.assemble(u, None, &mut sc.x0[..d]);
        let lp0 = self.inner.log_density_grad(&sc.x0[..d], &mut sc.g0[..d]);
        if !lp0.is_finite() {
            return None;
        }
        let mut g_w0_inf = 0.0_f64;
        for (j, &idx) in self.spec.elim_coords.iter().enumerate() {
            let gv = sc.g0[idx];
            if !gv.is_finite() {
                self.recovery_failures.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            sc.g_w0[j] = gv;
            g_w0_inf = g_w0_inf.max(gv.abs());
        }

        // Form X_sqrtD = X * diag(sqrt(d)) (column-major N x P) and compute lower triangle of
        // M = Sigma + X_sqrtD * X_sqrtD^T via BLAS-3 triangular matmul (`Par::Seq`).
        let x_col = &self.spec.design_x_col_major;
        for j in 0..p {
            let s = sc.d_vec[j].sqrt();
            let base = j * n;
            let src = &x_col[base..base + n];
            let dst = &mut sc.xd_col[base..base + n];
            for i in 0..n {
                dst[i] = src[i] * s;
            }
        }
        let nn = n * n;
        let xd_ref = MatRef::from_column_major_slice(&sc.xd_col[..n * p], n, p);
        {
            let mut m_mut = MatMut::from_column_major_slice_mut(&mut sc.m_col[..nn], n, n);
            tri_matmul(
                m_mut.rb_mut(),
                BlockStructure::TriangularLower,
                Accum::Replace,
                xd_ref,
                BlockStructure::Rectangular,
                xd_ref.transpose(),
                BlockStructure::Rectangular,
                1.0,
                Par::Seq,
            );
            for i in 0..n {
                m_mut[(i, i)] += sc.sigma2_vec[i];
            }
            if cholesky_in_place(
                m_mut.rb_mut(),
                LltRegularization::default(),
                Par::Seq,
                MemStack::new(&mut sc.faer_mem),
                Spec::default(),
            )
            .is_err()
            {
                self.recovery_failures.fetch_add(1, Ordering::Relaxed);
                return None;
            }
        }

        // log|P| = log|M| - log|Sigma| - log|D| (matrix determinant lemma).
        let mut log_det_m = 0.0_f64;
        for i in 0..n {
            let l_ii = sc.m_col[i * n + i];
            if !(l_ii > 0.0) || !l_ii.is_finite() {
                self.recovery_failures.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            log_det_m += l_ii.ln();
        }
        log_det_m *= 2.0;
        let log_det_sigma: f64 = if self.spec.obs_var_exprs.len() == 1 {
            (n as f64) * sc.sigma2_vec[0].ln()
        } else {
            sc.sigma2_vec[..n].iter().map(|s2| s2.ln()).sum()
        };
        let log_det_d: f64 = sc.d_vec[..p].iter().map(|dj| dj.ln()).sum();
        let log_det_p = log_det_m - log_det_sigma - log_det_d;
        if !log_det_p.is_finite() {
            self.recovery_failures.fetch_add(1, Ordering::Relaxed);
            return None;
        }

        // w* = D g_0 - D X^T M^{-1} (X D g_0) using contiguous col-major SIMD axpy/dot + faer solve.
        sc.rhs[..n].fill(0.0);
        for j in 0..p {
            let v = sc.d_vec[j] * sc.g_w0[j];
            sc.dg0[j] = v;
            let base = j * n;
            simd::axpy(&mut sc.rhs[..n], v, &x_col[base..base + n]);
        }
        let l_m_ref = MatRef::from_column_major_slice(&sc.m_col[..nn], n, n);
        llt_solve_in_place(
            l_m_ref,
            Conj::No,
            MatMut::from_column_major_slice_mut(&mut sc.rhs[..n], n, 1),
            Par::Seq,
            MemStack::new(&mut sc.faer_mem),
        );
        for j in 0..p {
            let base = j * n;
            let xtr = simd::dot(&x_col[base..base + n], &sc.rhs[..n]);
            sc.w_star[j] = sc.dg0[j] - sc.d_vec[j] * xtr;
        }
        if !simd::all_finite(&sc.w_star[..p]) {
            self.recovery_failures.fetch_add(1, Ordering::Relaxed);
            return None;
        }

        // Precomputed row L1 norms: O(P) for shared sigma^2, O(NP) with contiguous col-major dots otherwise.
        let mut h_max = 0.0_f64;
        if self.spec.obs_var_exprs.len() == 1 {
            let inv_s2 = sc.sigma2_vec[0].recip();
            for j in 0..p {
                let bound = sc.d_vec[j].recip() + inv_s2 * self.spec.x_abs_weighted_l1[j];
                h_max = h_max.max(bound);
            }
        } else {
            for i in 0..n {
                sc.row_scale[i] = self.spec.x_row_l1[i] * sc.sigma2_vec[i].recip();
            }
            for j in 0..p {
                let col = &x_col[j * n..(j + 1) * n];
                let mut xtx_j = 0.0_f64;
                for i in 0..n {
                    xtx_j += col[i].abs() * sc.row_scale[i];
                }
                h_max = h_max.max(sc.d_vec[j].recip() + xtx_j);
            }
        }

        Some((g_w0_inf, h_max, log_det_p))
    }

    fn solve_woodbury(&self, u: &[f64]) -> Option<WoodburySolution> {
        let n = self.spec.n_obs;
        let p = self.spec.p_dim;
        self.with_scratch(|sc| {
            self.solve_woodbury_in_scratch(u, sc)?;
            Some(WoodburySolution {
                d_vec: sc.d_vec[..p].to_vec(),
                sigma2_vec: sc.sigma2_vec[..n].to_vec(),
                w_star: sc.w_star[..p].to_vec(),
                chol_m: sc.m_col[..n * n].to_vec(),
            })
        })
    }

    #[allow(clippy::too_many_lines)]
    fn eval_marginal(&self, u: &[f64], grad_out: Option<&mut [f64]>) -> f64 {
        let d = self.spec.total_dim;
        let n = self.spec.n_obs;
        let p = self.spec.p_dim;
        let c = self.spec.core_dim();
        if let Some(grad) = &grad_out
            && grad.len() != c
        {
            if let Some(g) = grad_out {
                g.fill(0.0);
            }
            return f64::NEG_INFINITY;
        }

        self.with_scratch(|sc| {
            let Some((g_w0_inf, h_max, log_det_p)) = self.solve_woodbury_in_scratch(u, sc) else {
                if let Some(g) = grad_out {
                    g.fill(0.0);
                }
                return f64::NEG_INFINITY;
            };

            self.assemble(u, Some(&sc.w_star[..p]), &mut sc.x_star[..d]);
            let lp_star = self
                .inner
                .log_density_grad(&sc.x_star[..d], &mut sc.g_star[..d]);
            if !lp_star.is_finite() {
                self.recovery_failures.fetch_add(1, Ordering::Relaxed);
                if let Some(g) = grad_out {
                    g.fill(0.0);
                }
                return f64::NEG_INFINITY;
            }

            let mut g_w_star_inf = 0.0_f64;
            for &idx in &self.spec.elim_coords {
                let gv = sc.g_star[idx];
                if !gv.is_finite() {
                    self.stationarity_failures.fetch_add(1, Ordering::Relaxed);
                    if let Some(g) = grad_out {
                        g.fill(0.0);
                    }
                    return f64::NEG_INFINITY;
                }
                g_w_star_inf = g_w_star_inf.max(gv.abs());
            }
            if !stationarity_ok(
                g_w_star_inf,
                g_w0_inf,
                h_max,
                inf_norm(u),
                inf_norm(&sc.x_star[..d]),
            ) {
                self.stationarity_failures.fetch_add(1, Ordering::Relaxed);
                if let Some(g) = grad_out {
                    g.fill(0.0);
                }
                return f64::NEG_INFINITY;
            }

            let lp_u = lp_star + (p as f64) * HALF_LN_2PI - 0.5 * log_det_p;
            if !lp_u.is_finite() {
                self.recovery_failures.fetch_add(1, Ordering::Relaxed);
                if let Some(g) = grad_out {
                    g.fill(0.0);
                }
                return f64::NEG_INFINITY;
            }

            if let Some(grad) = grad_out {
                for (j, &idx) in self.spec.core_coords.iter().enumerate() {
                    let gv = sc.g_star[idx];
                    if !gv.is_finite() {
                        self.recovery_failures.fetch_add(1, Ordering::Relaxed);
                        grad.fill(0.0);
                        return f64::NEG_INFINITY;
                    }
                    grad[j] = gv;
                }

                // Single BLAS-3 TRSM: Z = L_M^{-1} X (column-major N x P) -> x_j^T M^{-1} x_j = ||z_j||^2.
                let np = n * p;
                let nn = n * n;
                sc.z_col[..np].copy_from_slice(&self.spec.design_x_col_major[..np]);
                let l_m_ref = MatRef::from_column_major_slice(&sc.m_col[..nn], n, n);
                solve_lower_triangular_in_place(
                    l_m_ref,
                    MatMut::from_column_major_slice_mut(&mut sc.z_col[..np], n, p),
                    Par::Seq,
                );

                // Invert lower triangular L_M -> diag(M^{-1})_i = ||(L_M^{-1})_{i..n, i}||_2^2
                // (proved in `TakahashiSelectedInverse.lean`, avoiding full off-diagonal M^{-1}).
                invert_lower_triangular(
                    MatMut::from_column_major_slice_mut(&mut sc.l_inv_col[..nn], n, n),
                    l_m_ref,
                    Par::Seq,
                );

                let n_obs_exprs = self.spec.obs_var_exprs.len();
                let n_vars = p + n_obs_exprs;
                for j in 0..p {
                    let col = &sc.z_col[j * n..(j + 1) * n];
                    let quad = simd::dot(col, col);
                    sc.var_seeds[j] = -0.5 * (quad - sc.d_vec[j].recip());
                }
                if n_obs_exprs == 1 {
                    let inv_s2 = sc.sigma2_vec[0].recip();
                    let mut mult_sum = 0.0_f64;
                    for i in 0..n {
                        let col_tail = &sc.l_inv_col[i * n + i..(i + 1) * n];
                        let m_inv_ii = simd::dot(col_tail, col_tail);
                        mult_sum += -0.5 * (m_inv_ii - inv_s2);
                    }
                    sc.var_seeds[p] = mult_sum;
                } else {
                    for i in 0..n {
                        let col_tail = &sc.l_inv_col[i * n + i..(i + 1) * n];
                        let m_inv_ii = simd::dot(col_tail, col_tail);
                        sc.var_seeds[p + i] = -0.5 * (m_inv_ii - sc.sigma2_vec[i].recip());
                    }
                }

                if let Some(batch) = &self.spec.var_batch {
                    batch.accumulate_vjp(&sc.var_seeds[..n_vars], grad, &mut sc.expr_scratch);
                } else {
                    for j in 0..p {
                        let _ = self.spec.prior_var_exprs[j].eval_val_and_accum_grad(
                            u,
                            sc.var_seeds[j],
                            grad,
                            &mut sc.tape_scratch,
                        );
                    }
                    for (i, expr) in self.spec.obs_var_exprs.iter().enumerate() {
                        let _ = expr.eval_val_and_accum_grad(
                            u,
                            sc.var_seeds[p + i],
                            grad,
                            &mut sc.tape_scratch,
                        );
                    }
                }

                if !simd::all_finite(grad) {
                    self.recovery_failures.fetch_add(1, Ordering::Relaxed);
                    grad.fill(0.0);
                    return f64::NEG_INFINITY;
                }
            }
            lp_u
        })
    }

    /// Compute exact conditional mean `E[x | u]` and covariance `Cov(w | u) = D - D X^T M^{-1} X D`.
    #[must_use]
    pub fn conditional_full_moments(&self, u: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> {
        let sol = self.solve_woodbury(u)?;
        let d = self.spec.total_dim;
        let n = self.spec.n_obs;
        let p = self.spec.p_dim;
        let mut mean_full = vec![0.0; d];
        self.assemble(u, Some(&sol.w_star), &mut mean_full);

        // Compute ZD = L_M^{-1} X D (col-major N x P) via BLAS-3 TRSM, then Cov = D - (ZD)^T (ZD).
        let x_col = &self.spec.design_x_col_major;
        let mut zd_col = vec![0.0_f64; n * p];
        for j in 0..p {
            let dj = sol.d_vec[j];
            let base = j * n;
            let src = &x_col[base..base + n];
            let dst = &mut zd_col[base..base + n];
            for i in 0..n {
                dst[i] = src[i] * dj;
            }
        }
        let l_m_ref = MatRef::from_column_major_slice(&sol.chol_m, n, n);
        solve_lower_triangular_in_place(
            l_m_ref,
            MatMut::from_column_major_slice_mut(&mut zd_col, n, p),
            Par::Seq,
        );
        let mut cov_w = vec![0.0_f64; p * p];
        let zd_ref = MatRef::from_column_major_slice(&zd_col, n, p);
        {
            let mut cov_mut = MatMut::from_column_major_slice_mut(&mut cov_w, p, p);
            tri_matmul(
                cov_mut.rb_mut(),
                BlockStructure::TriangularLower,
                Accum::Replace,
                zd_ref.transpose(),
                BlockStructure::Rectangular,
                zd_ref,
                BlockStructure::Rectangular,
                -1.0,
                Par::Seq,
            );
            for j in 0..p {
                cov_mut[(j, j)] += sol.d_vec[j];
            }
        }
        for c in 0..p {
            for r in (c + 1)..p {
                cov_w[r * p + c] = cov_w[c * p + r];
            }
        }
        if !simd::all_finite(&mean_full) || !simd::all_finite(&cov_w) {
            self.recovery_failures.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        Some((mean_full, cov_w))
    }

    /// Exact conditional Gaussian draw `w ~ N(w*, P^{-1})` in `O(N P + N^2)` time via the
    /// Matheron / Bhattacharya identity (zero `P x P` Cholesky factorization).
    #[must_use]
    pub fn lift_draw(&self, u: &[f64], rng: &mut Substream) -> Option<Vec<f64>> {
        let sol = self.solve_woodbury(u)?;
        let n = self.spec.n_obs;
        let p = self.spec.p_dim;
        let x_col = &self.spec.design_x_col_major;

        let eps_w: Vec<f64> = (0..p)
            .map(|j| sol.d_vec[j].sqrt() * rng.normal_f64())
            .collect();
        let mut rhs: Vec<f64> = (0..n)
            .map(|i| sol.sigma2_vec[i].sqrt() * rng.normal_f64())
            .collect();
        for j in 0..p {
            let base = j * n;
            simd::axpy(&mut rhs, eps_w[j], &x_col[base..base + n]);
        }
        let l_m_ref = MatRef::from_column_major_slice(&sol.chol_m, n, n);
        let mut mem = MemBuffer::new(llt_solve_scratch::<f64>(n, 1, Par::Seq));
        llt_solve_in_place(
            l_m_ref,
            Conj::No,
            MatMut::from_column_major_slice_mut(&mut rhs, n, 1),
            Par::Seq,
            MemStack::new(&mut mem),
        );

        let mut w = sol.w_star;
        for j in 0..p {
            let base = j * n;
            let xtr = simd::dot(&x_col[base..base + n], &rhs);
            w[j] += eps_w[j] - sol.d_vec[j] * xtr;
        }
        let mut full = vec![0.0; self.spec.total_dim];
        self.assemble(u, Some(&w), &mut full);
        if !simd::all_finite(&full) {
            return None;
        }
        Some(full)
    }
}

impl<T: Target + ?Sized> Target for WoodburyCollapsedTarget<'_, T> {
    fn dim(&self) -> usize {
        self.spec.core_dim()
    }

    fn log_density(&self, u: &[f64]) -> f64 {
        self.eval_marginal(u, None)
    }

    fn log_density_grad(&self, u: &[f64], grad: &mut [f64]) -> f64 {
        self.eval_marginal(u, Some(grad))
    }

    fn normalization(&self) -> NormalizationProvenance {
        self.inner.normalization()
    }

    fn param_names(&self) -> Vec<String> {
        let parent_names = self.inner.param_names();
        self.spec
            .core_coords
            .iter()
            .map(|&idx| parent_names[idx].clone())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::target::{Counted, EvalCounter};
    use numenomics_core::rng::PhaseDomain;

    /// Hierarchical diagonal conditional Gaussian:
    ///   u_0 ~ N(0, 1), u_1 ~ N(0, 1)
    ///   w_i | u_0, u_1 ~ N(u_0 + 0.25 * i, exp(u_1))  for i = 0..b
    /// Precision is `tau = exp(-2 * u_1)` (depends on `u_1` only).
    struct DiagCondGaussian {
        b: usize,
    }

    impl DiagCondGaussian {
        fn exact_marginal_lp(u: &[f64]) -> f64 {
            // Exact integral over w integrates the conditional Gaussian to 1, leaving only p(u).
            -0.5 * (u[0] * u[0] + u[1] * u[1])
        }

        fn exact_marginal_grad(u: &[f64]) -> [f64; 2] {
            [-u[0], -u[1]]
        }
    }

    impl Target for DiagCondGaussian {
        fn dim(&self) -> usize {
            2 + self.b
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            let mut g = vec![0.0; self.dim()];
            self.log_density_grad(x, &mut g)
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let u0 = x[0];
            let u1 = x[1];
            let tau = (-2.0 * u1).exp();
            let mut lp = -0.5 * (u0 * u0 + u1 * u1) + (self.b as f64) * (-HALF_LN_2PI - u1);
            grad[0] = -u0;
            grad[1] = -u1 - (self.b as f64);
            for i in 0..self.b {
                let mu = u0 + 0.25 * (i as f64);
                let diff = x[2 + i] - mu;
                lp -= 0.5 * tau * diff * diff;
                grad[0] += tau * diff;
                grad[1] += tau * diff * diff;
                grad[2 + i] = -tau * diff;
            }
            lp
        }
        fn log_density_hvp(&self, x: &[f64], v: &[f64], hvp_out: &mut [f64]) -> Option<f64> {
            let u0 = x[0];
            let u1 = x[1];
            let tau = (-2.0 * u1).exp();
            let lp = self.log_density(x);
            hvp_out.fill(0.0);
            // d^2/du0^2
            hvp_out[0] += (-1.0 - (self.b as f64) * tau) * v[0];
            // d^2/du1^2
            hvp_out[1] += -v[1];
            for i in 0..self.b {
                let mu = u0 + 0.25 * (i as f64);
                let diff = x[2 + i] - mu;
                let vu0 = v[0];
                let vu1 = v[1];
                let vw = v[2 + i];
                // u0 row
                hvp_out[0] += -2.0 * tau * diff * vu1 + tau * vw;
                // u1 row
                hvp_out[1] +=
                    -2.0 * tau * diff * vu0 - 2.0 * tau * diff * diff * vu1 + 2.0 * tau * diff * vw;
                // w_i row
                hvp_out[2 + i] = tau * vu0 + 2.0 * tau * diff * vu1 - tau * vw;
            }
            Some(lp)
        }
    }

    /// Tridiagonal conditional Gaussian (`b = 5`, `c = 2`, `n_colors = 3`):
    ///   H_WW(u_1)[i, i] = 2.0 * exp(u_1)
    ///   H_WW(u_1)[i, i±1] = -0.5 * exp(u_1)
    ///   m(u_0)[i] = u_0 * (0.2 + 0.1 * i)
    /// Unnormalized in w (omits `log det(H_WW)` in the joint), so the marginal carries
    /// `+0.5 * b * ln(2π) - 0.5 * log det(H_WW(u_1))` analytically!
    struct TridiagCondGaussian {
        b: usize,
    }

    impl TridiagCondGaussian {
        fn build_h(&self, u1: f64) -> Vec<f64> {
            let s = u1.exp();
            let mut h = vec![0.0; self.b * self.b];
            for i in 0..self.b {
                h[i * self.b + i] = 2.0 * s;
                if i + 1 < self.b {
                    h[i * self.b + i + 1] = -0.5 * s;
                    h[(i + 1) * self.b + i] = -0.5 * s;
                }
            }
            h
        }

        fn exact_marginal_lp(&self, u: &[f64]) -> f64 {
            let mut h = self.build_h(u[1]);
            linalg::cholesky(&mut h, self.b).unwrap();
            let log_det = linalg::chol_log_det(&h, self.b);
            -0.5 * (u[0] * u[0] + u[1] * u[1]) + (self.b as f64) * HALF_LN_2PI - 0.5 * log_det
        }

        fn exact_marginal_grad(&self, u: &[f64]) -> [f64; 2] {
            // Since H(u1) = exp(u1) * H_0, log det H(u1) = b * u1 + const.
            [-u[0], -u[1] - 0.5 * (self.b as f64)]
        }
    }

    impl Target for TridiagCondGaussian {
        fn dim(&self) -> usize {
            2 + self.b
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            let mut g = vec![0.0; self.dim()];
            self.log_density_grad(x, &mut g)
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let u0 = x[0];
            let u1 = x[1];
            let s = u1.exp();
            let b = self.b;
            let mut r = vec![0.0; b];
            let mut c_vec = vec![0.0; b];
            for i in 0..b {
                c_vec[i] = 0.2 + 0.1 * (i as f64);
                r[i] = x[2 + i] - u0 * c_vec[i];
            }
            // q = r^T H0 r
            let mut h0r = vec![0.0; b];
            let mut q = 0.0;
            for i in 0..b {
                let mut val = 2.0 * r[i];
                if i > 0 {
                    val -= 0.5 * r[i - 1];
                }
                if i + 1 < b {
                    val -= 0.5 * r[i + 1];
                }
                h0r[i] = val;
                q += r[i] * val;
            }
            let lp = -0.5 * (u0 * u0 + u1 * u1) - 0.5 * s * q;
            grad[0] = -u0 + s * (0..b).map(|i| c_vec[i] * h0r[i]).sum::<f64>();
            grad[1] = -u1 - 0.5 * s * q;
            for i in 0..b {
                grad[2 + i] = -s * h0r[i];
            }
            lp
        }
        fn log_density_hvp(&self, x: &[f64], v: &[f64], hvp_out: &mut [f64]) -> Option<f64> {
            // Only the w-block H_WW v_w is needed by Schur collapse; compute exact w-row HVP
            // with full finite-difference precision for u0/u1 cross terms.
            let u0 = x[0];
            let u1 = x[1];
            let s = u1.exp();
            let b = self.b;
            let lp = self.log_density(x);
            hvp_out.fill(0.0);
            for i in 0..b {
                let mut h0vw = 2.0 * v[2 + i];
                if i > 0 {
                    h0vw -= 0.5 * v[2 + i - 1];
                }
                if i + 1 < b {
                    h0vw -= 0.5 * v[2 + i + 1];
                }
                let mut r_i_h0 = 2.0 * (x[2 + i] - u0 * (0.2 + 0.1 * (i as f64)));
                if i > 0 {
                    r_i_h0 -= 0.5 * (x[2 + i - 1] - u0 * (0.2 + 0.1 * ((i - 1) as f64)));
                }
                if i + 1 < b {
                    r_i_h0 -= 0.5 * (x[2 + i + 1] - u0 * (0.2 + 0.1 * ((i + 1) as f64)));
                }
                let ci = 0.2 + 0.1 * (i as f64);
                hvp_out[2 + i] = -s * h0vw + s * r_i_h0 * (-v[1]) + s * ci * v[0];
            }
            Some(lp)
        }
    }

    #[test]
    fn spec_rejects_missing_cert_opaque_and_color_conflicts() {
        let diag_support: Vec<(usize, usize)> = (0..4).map(|i| (i, i)).collect();
        // Missing structural cert
        assert!(
            SchurCollapseSpec::new(
                6,
                vec![2, 3, 4, 5],
                vec![0, 1],
                diag_support.clone(),
                vec![0; 4],
                1,
                vec![1],
                0,
                0,
            )
            .is_none()
        );
        // Opaque touching
        assert!(
            SchurCollapseSpec::new(
                6,
                vec![2, 3, 4, 5],
                vec![0, 1],
                diag_support,
                vec![0; 4],
                1,
                vec![1],
                1,
                1,
            )
            .is_none()
        );
        // Conflicting CPR coloring on tridiagonal block (cols 0 and 2 share row 1 and color 0)
        let mut tri_support = Vec::new();
        for i in 0..5 {
            tri_support.push((i, i));
            if i + 1 < 5 {
                tri_support.push((i, i + 1));
                tri_support.push((i + 1, i));
            }
        }
        assert!(
            SchurCollapseSpec::new(
                7,
                vec![2, 3, 4, 5, 6],
                vec![0, 1],
                tri_support,
                vec![0, 1, 0, 1, 0],
                2,
                vec![1],
                1,
                0,
            )
            .is_none()
        );
    }

    #[test]
    fn diagonal_schur_matches_analytic_value_grad_lift_and_metering() {
        let b = 6;
        let base = DiagCondGaussian { b };
        let counter = EvalCounter::new();
        let counted = Counted::new(&base, &counter);

        let support: Vec<(usize, usize)> = (0..b).map(|i| (i, i)).collect();
        let spec = SchurCollapseSpec::new(
            2 + b,
            (2..2 + b).collect(),
            vec![0, 1],
            support,
            vec![0; b],
            1,
            vec![1],
            1,
            0,
        )
        .expect("valid diagonal spec");
        assert!(spec.is_diagonal);

        let collapsed = SchurCollapsedTarget::new(&counted, spec);
        let u = [0.7, -0.4];

        let mut grad = [0.0; 2];
        let lp = collapsed.log_density_grad(&u, &mut grad);
        let lp_exact = DiagCondGaussian::exact_marginal_lp(&u);
        let grad_exact = DiagCondGaussian::exact_marginal_grad(&u);

        assert!(
            (lp - lp_exact).abs() < 1e-10,
            "lp={lp} exact={lp_exact} diff={}",
            (lp - lp_exact).abs()
        );
        for j in 0..2 {
            assert!(
                (grad[j] - grad_exact[j]).abs() < 1e-6,
                "grad[{j}]={} exact={} diff={}",
                grad[j],
                grad_exact[j],
                (grad[j] - grad_exact[j]).abs()
            );
        }

        // Exact metering check: 1 grad (x0) + 1 HVP (2) + 1 grad (x*) + 2*1 HVPs for 1 prec parent (4) = 8.
        assert_eq!(counter.total(), 8);

        // Verify exact conditional lifting mean and variance.
        let n_draws = 8_000;
        let mut sums = vec![0.0; b];
        let mut sq_sums = vec![0.0; b];
        let expected_var = (2.0 * u[1]).exp();
        for s in 0..n_draws {
            let mut rng = Substream::new(12345, PhaseDomain::Production, s as u32, 0);
            let x = collapsed.lift_draw(&u, &mut rng).expect("lift ok");
            for i in 0..b {
                let mu = u[0] + 0.25 * (i as f64);
                let d = x[2 + i] - mu;
                sums[i] += d;
                sq_sums[i] += d * d;
            }
        }
        for i in 0..b {
            let emp_mean = sums[i] / (n_draws as f64);
            let emp_var = sq_sums[i] / (n_draws as f64) - emp_mean * emp_mean;
            assert!(emp_mean.abs() < 0.03, "coord {i} emp_mean={emp_mean}");
            assert!(
                (emp_var - expected_var).abs() < 0.04 * expected_var,
                "coord {i} emp_var={emp_var} expected={expected_var}"
            );
        }
    }

    #[test]
    fn tridiagonal_schur_cpr_matches_analytic_value_and_grad() {
        let b = 5;
        let base = TridiagCondGaussian { b };
        let counter = EvalCounter::new();
        let counted = Counted::new(&base, &counter);

        let mut support = Vec::new();
        for i in 0..b {
            support.push((i, i));
            if i + 1 < b {
                support.push((i, i + 1));
                support.push((i + 1, i));
            }
        }
        let spec = SchurCollapseSpec::new(
            2 + b,
            (2..2 + b).collect(),
            vec![0, 1],
            support,
            vec![0, 1, 2, 0, 1],
            3,
            vec![1],
            1,
            0,
        )
        .expect("valid tridiagonal spec");
        assert!(!spec.is_diagonal);

        let collapsed = SchurCollapsedTarget::new(&counted, spec);
        let u = [-0.6, 0.35];
        let mut grad = [0.0; 2];
        let lp = collapsed.log_density_grad(&u, &mut grad);
        let lp_exact = base.exact_marginal_lp(&u);
        let grad_exact = base.exact_marginal_grad(&u);

        assert!(
            (lp - lp_exact).abs() < 1e-10,
            "lp={lp} exact={lp_exact} diff={}",
            (lp - lp_exact).abs()
        );
        for j in 0..2 {
            assert!(
                (grad[j] - grad_exact[j]).abs() < 1e-6,
                "grad[{j}]={} exact={} diff={}",
                grad[j],
                grad_exact[j],
                (grad[j] - grad_exact[j]).abs()
            );
        }

        // Exact metering: 1 grad (x0) + 3 HVPs (6) + 1 grad (x*) + 2*3 HVPs for 1 prec parent (12) = 20.
        assert_eq!(counter.total(), 20);
    }

    #[test]
    fn exact_secant_and_symbolic_diag_prec_cut_metered_cost_to_two_grads() {
        use numenomics_ir::graph::Expr;

        let b = 6;
        let base = DiagCondGaussian { b };
        let counter = EvalCounter::new();
        let counted = Counted::new(&base, &counter);

        let spec = SchurCollapseSpec::new(
            2 + b,
            (2..2 + b).collect(),
            vec![0, 1],
            (0..b).map(|i| (i, i)).collect(),
            vec![0; b],
            1,
            vec![1],
            1,
            0,
        )
        .expect("valid diagonal spec");

        let mut collapsed = SchurCollapsedTarget::new_exact_secant(&counted, spec);
        // Wrong symbolic expression must be rejected by setup verification.
        let wrong_exprs: Vec<CompiledScalarExpr> = (0..b)
            .map(|_| {
                CompiledScalarExpr::from_expr(
                    &(Expr::c(2.0) * (Expr::c(-2.0) * Expr::Slot(1)).exp()),
                )
            })
            .collect();
        let (ok_wrong, _) = collapsed.try_enable_symbolic_diag_prec(wrong_exprs);
        assert!(!ok_wrong);
        assert!(!collapsed.has_symbolic_diag_prec());

        // Exact symbolic diagonal precision `exp(-2 * u_1)` must verify and activate.
        let exact_exprs: Vec<CompiledScalarExpr> = (0..b)
            .map(|_| CompiledScalarExpr::from_expr(&(Expr::c(-2.0) * Expr::Slot(1)).exp()))
            .collect();
        let (ok_exact, probe_evals) = collapsed.try_enable_symbolic_diag_prec(exact_exprs);
        assert!(ok_exact);
        assert_eq!(
            probe_evals,
            SchurCollapsedTarget::<Counted<'_, DiagCondGaussian>>::symbolic_diag_probe_cost(b)
        );
        assert_eq!(probe_evals, 12);
        assert!(collapsed.has_symbolic_diag_prec());

        let before = counter.total();
        let u = [0.7, -0.4];
        let mut grad = [0.0; 2];
        let lp = collapsed.log_density_grad(&u, &mut grad);
        let lp_exact = DiagCondGaussian::exact_marginal_lp(&u);
        let grad_exact = DiagCondGaussian::exact_marginal_grad(&u);
        assert!((lp - lp_exact).abs() < 1e-10);
        assert!((grad[0] - grad_exact[0]).abs() < 1e-10);
        assert!((grad[1] - grad_exact[1]).abs() < 1e-10);
        // Strictly 2 metered grad calls (zero FD-HVPs!).
        assert_eq!(counter.total() - before, 2);

        // Conditional draw lift uses strictly 1 metered grad call!
        let before_lift = counter.total();
        let mut rng = crate::sampling::stream(
            99,
            PhaseDomain::Production,
            0,
            crate::sampling::StreamTag::BackSample,
            0,
        );
        let x = collapsed.lift_draw(&u, &mut rng).expect("lift ok");
        assert_eq!(x.len(), 2 + b);
        assert_eq!(counter.total() - before_lift, 1);
    }

    #[test]
    fn adversarial_std_normal_exp_u_w_exact_marginal_grad_even_with_empty_parents() {
        // Astra P0.1: `u ~ N(0,1); exp(u)*w_i ~ N(0,1)` for i=0..4 ->
        //   int prod_i exp(-0.5 * exp(2u) * w_i^2) dw = (2pi)^2 * exp(-4u)
        //   => marginal grad d/du = -u - 4.0 at u = 0.3 => -4.3!
        use numenomics_ir::graph::Expr;

        struct ScaledStdNormal;
        impl Target for ScaledStdNormal {
            fn dim(&self) -> usize {
                5
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                let mut g = [0.0; 5];
                self.log_density_grad(x, &mut g)
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                let u = x[0];
                let e2u = (2.0 * u).exp();
                let mut lp = -0.5 * u * u;
                let mut gu = -u;
                for i in 0..4 {
                    let w = x[1 + i];
                    lp -= 0.5 * e2u * w * w;
                    gu -= e2u * w * w;
                    grad[1 + i] = -e2u * w;
                }
                grad[0] = gu;
                lp
            }
        }

        let target = ScaledStdNormal;
        // Deliberately pass empty `prec_parent_core_indices` to prove active symbolic
        // precision tapes are ALWAYS differentiated!
        let spec = SchurCollapseSpec::new(
            5,
            vec![1, 2, 3, 4],
            vec![0],
            (0..4).map(|i| (i, i)).collect(),
            vec![0; 4],
            1,
            vec![],
            1,
            0,
        )
        .expect("spec valid");
        let mut collapsed = SchurCollapsedTarget::new_exact_secant(&target, spec);
        let sym: Vec<CompiledScalarExpr> = (0..4)
            .map(|_| CompiledScalarExpr::from_expr(&(Expr::c(2.0) * Expr::Slot(0)).exp()))
            .collect();
        let (ok, _) = collapsed.try_enable_symbolic_diag_prec(sym);
        assert!(ok);

        let mut g = [0.0; 1];
        let lp = collapsed.log_density_grad(&[0.3], &mut g);
        assert!(lp.is_finite());
        assert!((g[0] - (-4.3)).abs() < 1e-10, "expected -4.3, got {}", g[0]);
    }

    #[test]
    fn adversarial_tiny_precision_mismatch_and_nan_stationarity_guard() {
        use numenomics_ir::graph::Expr;

        // Precision 1e-12 vs symbolic 1e-8 (diff ~1e-8 << 1.0 additive slack, >> 1e-7 relative).
        struct TinyPrecTarget;
        impl Target for TinyPrecTarget {
            fn dim(&self) -> usize {
                2
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                let mut g = [0.0; 2];
                self.log_density_grad(x, &mut g)
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                grad[0] = -x[0];
                grad[1] = -1e-12 * x[1];
                -0.5 * x[0] * x[0] - 0.5 * 1e-12 * x[1] * x[1]
            }
        }
        let tiny = TinyPrecTarget;
        let spec_tiny =
            SchurCollapseSpec::new(2, vec![1], vec![0], vec![(0, 0)], vec![0], 1, vec![], 1, 0)
                .unwrap();
        let mut schur_tiny = SchurCollapsedTarget::new_exact_secant(&tiny, spec_tiny);
        let bad_sym = vec![CompiledScalarExpr::from_expr(&Expr::c(1e-8))];
        let (ok, _) = schur_tiny.try_enable_symbolic_diag_prec(bad_sym);
        assert!(
            !ok,
            "Astra P0.3: 1e-8 must be rejected when true precision is 1e-12"
        );

        // NaN gradient component at conditional mode w* must fail stationarity guard (never swallowed by f64::max).
        struct NanModeGradTarget;
        impl Target for NanModeGradTarget {
            fn dim(&self) -> usize {
                3
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                -0.5 * (x[0] * x[0] + x[1] * x[1] + x[2] * x[2])
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                grad[0] = -x[0];
                grad[1] = -x[1];
                grad[2] = if x[1].abs() < 1e-9 && x[2].abs() < 1e-9 {
                    f64::NAN
                } else {
                    -x[2]
                };
                -0.5 * (x[0] * x[0] + x[1] * x[1] + x[2] * x[2])
            }
        }
        let nan_t = NanModeGradTarget;
        let spec_nan = SchurCollapseSpec::new(
            3,
            vec![1, 2],
            vec![0],
            vec![(0, 0), (1, 1)],
            vec![0, 0],
            1,
            vec![],
            1,
            0,
        )
        .unwrap();
        let schur_nan = SchurCollapsedTarget::new_exact_secant(&nan_t, spec_nan);
        // At (u, w)=(0.2, 0.0, 0.0): g_w0 = [0, NaN] -> rejected immediately or on mode check.
        // Force w0 != 0 so w* = (0, 0) triggers NaN specifically in `eval_marginal_core`!
        let mut grad = [0.0; 1];
        let lp = schur_nan.log_density_grad(&[0.2], &mut grad);
        assert!(!lp.is_finite());
        assert_eq!(schur_nan.log_density(&[0.2]), f64::NEG_INFINITY);
    }

    #[test]
    fn adversarial_exact_secant_rejects_catastrophic_cancellation() {
        use numenomics_ir::graph::Expr;

        // Quadratic target `lp(u, w) = -0.5 * u^2 - 0.5 * h * w^2 + lin * w` where `lin >> h`.
        // At `lin = 1e14, h = 1.01`, `ulp(1e14) = 1/64 = 0.015625`, so `g(0) - g(1)` rounds
        // inaccurately while remaining strictly positive (`~1.015625`); at `lin = 2^54, h = 1.0`,
        // it cancels to exact `0.0`.
        struct HugeLinearQuad {
            h: f64,
            lin: f64,
        }
        impl Target for HugeLinearQuad {
            fn dim(&self) -> usize {
                2
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                -0.5 * x[0] * x[0] - 0.5 * self.h * x[1] * x[1] + self.lin * x[1]
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                grad[0] = -x[0];
                grad[1] = self.lin - self.h * x[1];
                self.log_density(x)
            }
        }

        for (h, lin) in [(1.01_f64, 1e14_f64), (1.0_f64, (1_u64 << 54) as f64)] {
            let t = HugeLinearQuad { h, lin };
            let spec =
                SchurCollapseSpec::new(2, vec![1], vec![0], vec![(0, 0)], vec![0], 1, vec![], 1, 0)
                    .unwrap();
            let mut schur = SchurCollapsedTarget::new_exact_secant(&t, spec);
            let mut g = [0.0; 1];
            assert!(
                !schur.log_density_grad(&[0.0], &mut g).is_finite(),
                "h={h}, lin={lin}: cancelled ExactSecant must fail closed"
            );
            assert!(
                schur.recovery_failures() > 0,
                "h={h}, lin={lin}: rejected secant must record recovery_failures"
            );
            schur.reset_recovery_failures();
            assert!(schur.solve_conditional(&[0.0]).is_none());
            assert!(schur.recovery_failures() > 0);
            schur.reset_recovery_failures();
            let (ok_sym, _) = schur
                .try_enable_symbolic_diag_prec(vec![CompiledScalarExpr::from_expr(&Expr::c(h))]);
            assert!(
                !ok_sym,
                "h={h}, lin={lin}: symbolic verification must reject cancelled secant"
            );
            assert_eq!(
                schur.recovery_failures(),
                0,
                "setup probes must not increment recovery_failures"
            );
        }

        // Dense 2x2 block with extreme linear gradient on row 0 must also reject.
        struct HugeLinearDense {
            lin: f64,
        }
        impl Target for HugeLinearDense {
            fn dim(&self) -> usize {
                3
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                let r0 = x[1];
                let r1 = x[2];
                -0.5 * x[0] * x[0] - 0.5 * (2.0 * r0 * r0 - r0 * r1 + 2.0 * r1 * r1) + self.lin * r0
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                let r0 = x[1];
                let r1 = x[2];
                grad[0] = -x[0];
                grad[1] = self.lin - 2.0 * r0 + 0.5 * r1;
                grad[2] = 0.5 * r0 - 2.0 * r1;
                self.log_density(x)
            }
        }
        let dense = HugeLinearDense { lin: 1e14 };
        let dense_spec = SchurCollapseSpec::new(
            3,
            vec![1, 2],
            vec![0],
            vec![(0, 0), (0, 1), (1, 0), (1, 1)],
            vec![0, 1],
            2,
            vec![],
            1,
            0,
        )
        .unwrap();
        let dense_schur = SchurCollapsedTarget::new_exact_secant(&dense, dense_spec);
        let mut g = [0.0; 1];
        assert!(!dense_schur.log_density_grad(&[0.0], &mut g).is_finite());

        // Well-conditioned linear gradients (`|g0| / H << 1e8`) continue to pass accurately.
        let ok_t = HugeLinearQuad { h: 1.0, lin: 1e4 };
        let ok_spec =
            SchurCollapseSpec::new(2, vec![1], vec![0], vec![(0, 0)], vec![0], 1, vec![], 1, 0)
                .unwrap();
        let ok_schur = SchurCollapsedTarget::new_exact_secant(&ok_t, ok_spec);
        assert!(ok_schur.solve_conditional(&[0.0]).is_some());

        // Very flat precision with modest shift (`scale / h = 1e3`) also passes.
        let flat_t = HugeLinearQuad { h: 1e-8, lin: 1e-5 };
        let flat_spec =
            SchurCollapseSpec::new(2, vec![1], vec![0], vec![(0, 0)], vec![0], 1, vec![], 1, 0)
                .unwrap();
        let flat_schur = SchurCollapsedTarget::new_exact_secant(&flat_t, flat_spec);
        assert!(flat_schur.solve_conditional(&[0.0]).is_some());
    }

    #[test]
    fn adversarial_ill_conditioned_dense_two_color_block_is_rejected() {
        // Astra follow-up finding #2: H = [[1, 1 - 9*2^-29], [1 - 9*2^-29, 1]], g = (2^28, 2^28).
        // Row-wise checks and Cholesky pass, yet rounding error dominates the weak eigenvalue
        // 9*2^-29 and underestimates Var((w1 - w2)/sqrt(2)) by ~44%.
        struct IllCondDense2Color;
        impl IllCondDense2Color {
            const OFF: f64 = 1.0 - 9.0 / ((1_u64 << 29) as f64);
            const LIN: f64 = (1_u64 << 28) as f64;
        }
        impl Target for IllCondDense2Color {
            fn dim(&self) -> usize {
                3
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                let (u, w1, w2) = (x[0], x[1], x[2]);
                let q = w1 * w1 + 2.0 * Self::OFF * w1 * w2 + w2 * w2;
                -0.5 * u * u - 0.5 * q + Self::LIN * (w1 + w2)
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                let (u, w1, w2) = (x[0], x[1], x[2]);
                grad[0] = -u;
                grad[1] = Self::LIN - w1 - Self::OFF * w2;
                grad[2] = Self::LIN - Self::OFF * w1 - w2;
                self.log_density(x)
            }
        }

        let target = IllCondDense2Color;
        let spec = SchurCollapseSpec::new(
            3,
            vec![1, 2],
            vec![0],
            vec![(0, 0), (0, 1), (1, 0), (1, 1)],
            vec![0, 1],
            2,
            vec![],
            1,
            0,
        )
        .expect("valid 2-color spec");
        let schur = SchurCollapsedTarget::new_exact_secant(&target, spec);
        assert!(
            schur.conditional_full_moments(&[0.0]).is_none(),
            "ill-conditioned 2-color dense block must be rejected instead of underestimating variance"
        );
        assert!(schur.recovery_failures() > 0);
        let mut g = [0.0; 1];
        assert!(!schur.log_density_grad(&[0.0], &mut g).is_finite());
    }

    #[test]
    fn non_constant_probe_rejects_missing_graph_laplacian_coupling() {
        use numenomics_ir::graph::Expr;

        // Target has H = diag(h) + K where K is a ring graph Laplacian with K * 1 = 0.
        // A constant probe (+1, +1, ..., +1) sees exact diag(h) and passes!
        // The non-constant Rademacher probes MUST catch and reject the missing Laplacian K.
        struct LaplacianHiddenTarget {
            b: usize,
            h_diag: f64,
            kappa: f64,
        }
        impl Target for LaplacianHiddenTarget {
            fn dim(&self) -> usize {
                1 + self.b
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                let u = x[0];
                let mut lp = -0.5 * u * u;
                for i in 0..self.b {
                    let wi = x[1 + i];
                    let wn = x[1 + (i + 1) % self.b];
                    lp -= 0.5 * self.h_diag * wi * wi;
                    lp -= 0.5 * self.kappa * (wi - wn) * (wi - wn);
                }
                lp
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                grad[0] = -x[0];
                for i in 0..self.b {
                    let wi = x[1 + i];
                    let wp = x[1 + (i + self.b - 1) % self.b];
                    let wn = x[1 + (i + 1) % self.b];
                    grad[1 + i] = -self.h_diag * wi - self.kappa * (2.0 * wi - wp - wn);
                }
                self.log_density(x)
            }
        }

        let b = 6;
        let t = LaplacianHiddenTarget {
            b,
            h_diag: 2.0,
            kappa: 0.75,
        };
        let spec = SchurCollapseSpec::new(
            1 + b,
            (1..=b).collect(),
            vec![0],
            (0..b).map(|i| (i, i)).collect(),
            vec![0; b],
            1,
            vec![],
            1,
            0,
        )
        .unwrap();
        let mut schur = SchurCollapsedTarget::new_exact_secant(&t, spec);
        let claimed_diag: Vec<CompiledScalarExpr> = (0..b)
            .map(|_| CompiledScalarExpr::from_expr(&Expr::c(2.0)))
            .collect();
        let (ok, evals) = schur.try_enable_symbolic_diag_prec(claimed_diag);
        assert!(
            !ok,
            "missing graph-Laplacian coupling K (K*1=0) must be rejected by non-constant setup probes"
        );
        assert!(!schur.has_symbolic_diag_prec());
        assert!(evals >= 3);
    }

    #[test]
    fn woodbury_n80_p120_exact_marginal_grad_moments_and_lift() {
        use numenomics_ir::graph::Expr;

        // Synthetic horseshoe-like high-dimensional regression: N = 80, P = 120.
        // Core params u = [log_tau, log_sigma, log_lambda_shift] (c = 3)
        //   d_j(u) = exp(2 * u[0] + alpha_j * u[2])  for j = 0..P
        //   sigma^2(u) = exp(2 * u[1])
        //   y ~ N(X w, sigma^2 I_N), w_j ~ N(0, d_j(u))
        let n = 80usize;
        let p = 120usize;
        let c = 3usize;
        let mut state = 0x1234_5678_9abc_def0_u64;
        let mut next_f = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            ((z >> 11) as f64) / ((1_u64 << 53) as f64) * 2.0 - 1.0
        };
        let design_x: Vec<f64> = (0..n * p).map(|_| 0.25 * next_f()).collect();
        let y: Vec<f64> = (0..n).map(|_| next_f()).collect();
        let alpha: Vec<f64> = (0..p).map(|j| 0.3 + 0.01 * (j as f64)).collect();

        struct HorseshoeReg {
            n: usize,
            p: usize,
            x: Vec<f64>,
            y: Vec<f64>,
            alpha: Vec<f64>,
        }
        impl HorseshoeReg {
            fn d_vec(&self, u: &[f64]) -> Vec<f64> {
                self.alpha
                    .iter()
                    .map(|&a| (2.0 * u[0] + a * u[2]).exp())
                    .collect()
            }
            fn sigma2(u: &[f64]) -> f64 {
                (2.0 * u[1]).exp()
            }
            fn brute_marginal_lp(&self, u: &[f64]) -> f64 {
                // Exact P x P Cholesky reference for marginal log density.
                let (n, p) = (self.n, self.p);
                let d_vec = self.d_vec(u);
                let s2 = Self::sigma2(u);
                let mut prec = vec![0.0; p * p];
                let mut g0 = vec![0.0; p];
                for j in 0..p {
                    prec[j * p + j] = d_vec[j].recip();
                }
                for i in 0..n {
                    let row = &self.x[i * p..(i + 1) * p];
                    let inv_s2 = s2.recip();
                    let yi = self.y[i];
                    for j in 0..p {
                        g0[j] += row[j] * yi * inv_s2;
                        for k in j..p {
                            let v = row[j] * row[k] * inv_s2;
                            prec[j * p + k] += v;
                            if k != j {
                                prec[k * p + j] += v;
                            }
                        }
                    }
                }
                linalg::cholesky(&mut prec, p).unwrap();
                let log_det_p = linalg::chol_log_det(&prec, p);
                let w_star = linalg::chol_solve(&prec, p, &g0);
                let mut full = vec![0.0; 3 + p];
                full[..3].copy_from_slice(u);
                full[3..].copy_from_slice(&w_star);
                self.log_density(&full) + (p as f64) * HALF_LN_2PI - 0.5 * log_det_p
            }
        }
        impl Target for HorseshoeReg {
            fn dim(&self) -> usize {
                3 + self.p
            }
            fn log_density(&self, z: &[f64]) -> f64 {
                let mut g = vec![0.0; self.dim()];
                self.log_density_grad(z, &mut g)
            }
            fn log_density_grad(&self, z: &[f64], grad: &mut [f64]) -> f64 {
                let u = &z[..3];
                let w = &z[3..];
                let d_vec = self.d_vec(u);
                let s2 = Self::sigma2(u);
                let inv_s2 = s2.recip();
                let (n, p) = (self.n, self.p);
                let mut lp = -0.5 * (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
                grad.fill(0.0);
                grad[0] = -u[0];
                grad[1] = -u[1];
                grad[2] = -u[2];
                for j in 0..p {
                    let dj = d_vec[j];
                    let wj = w[j];
                    let q = wj * wj / dj;
                    lp += -0.5 * q - 0.5 * dj.ln() - HALF_LN_2PI;
                    grad[0] += q - 1.0;
                    grad[2] += 0.5 * self.alpha[j] * (q - 1.0);
                    grad[3 + j] = -wj / dj;
                }
                for i in 0..n {
                    let row = &self.x[i * p..(i + 1) * p];
                    let mut eta = 0.0;
                    for j in 0..p {
                        eta += row[j] * w[j];
                    }
                    let r = self.y[i] - eta;
                    let q = r * r * inv_s2;
                    lp += -0.5 * q - 0.5 * s2.ln() - HALF_LN_2PI;
                    grad[1] += q - 1.0;
                    let g_eta = r * inv_s2;
                    for j in 0..p {
                        grad[3 + j] += row[j] * g_eta;
                    }
                }
                lp
            }
        }

        let target = HorseshoeReg {
            n,
            p,
            x: design_x.clone(),
            y: y.clone(),
            alpha: alpha.clone(),
        };
        let prior_var_exprs: Vec<CompiledScalarExpr> = alpha
            .iter()
            .map(|&a| {
                CompiledScalarExpr::from_expr(
                    &(Expr::c(2.0) * Expr::Slot(0) + Expr::c(a) * Expr::Slot(2)).exp(),
                )
            })
            .collect();
        let obs_var_exprs = vec![CompiledScalarExpr::from_expr(
            &(Expr::c(2.0) * Expr::Slot(1)).exp(),
        )];
        let spec = WoodburyLinearSpec::new(
            c + p,
            (c..c + p).collect(),
            (0..c).collect(),
            n,
            p,
            design_x,
            prior_var_exprs,
            obs_var_exprs,
        )
        .expect("valid woodbury spec");
        let wb = WoodburyCollapsedTarget::new(&target, spec);

        // Multi-direction non-constant setup probes must pass.
        let (ok, probe_evals) = wb.try_verify_probes();
        assert!(ok, "Woodbury probes must pass on exact target");
        assert_eq!(probe_evals, 20);

        // Exact marginal log-density matches brute-force P x P Cholesky to < 1e-10.
        let u = [0.25, -0.35, 0.15];
        let mut grad = [0.0; 3];
        let lp_wb = wb.log_density_grad(&u, &mut grad);
        let lp_ref = target.brute_marginal_lp(&u);
        assert!(
            (lp_wb - lp_ref).abs() < 1e-10,
            "Woodbury lp={lp_wb} brute={lp_ref} diff={}",
            (lp_wb - lp_ref).abs()
        );

        // Exact gradient matches central finite differences to < 1e-8.
        let eps = 1e-5;
        for j in 0..c {
            let mut up = u;
            let mut um = u;
            up[j] += eps;
            um[j] -= eps;
            let fd = (wb.log_density(&up) - wb.log_density(&um)) / (2.0 * eps);
            assert!(
                (grad[j] - fd).abs() < 1e-8,
                "grad[{j}]={} fd={fd} diff={}",
                grad[j],
                (grad[j] - fd).abs()
            );
        }

        // Exact conditional mean & covariance match brute-force P^{-1} to < 1e-10.
        let (mean_full, cov_w) = wb.conditional_full_moments(&u).expect("moments ok");
        let d_vec = target.d_vec(&u);
        let s2 = HorseshoeReg::sigma2(&u);
        let mut prec = vec![0.0; p * p];
        let mut g0 = vec![0.0; p];
        for j in 0..p {
            prec[j * p + j] = d_vec[j].recip();
        }
        for i in 0..n {
            let row = &target.x[i * p..(i + 1) * p];
            let inv_s2 = s2.recip();
            for j in 0..p {
                g0[j] += row[j] * y[i] * inv_s2;
                for k in j..p {
                    let v = row[j] * row[k] * inv_s2;
                    prec[j * p + k] += v;
                    if k != j {
                        prec[k * p + j] += v;
                    }
                }
            }
        }
        linalg::cholesky(&mut prec, p).unwrap();
        let w_ref = linalg::chol_solve(&prec, p, &g0);
        let cov_ref = linalg::chol_inverse(&prec, p);
        for j in 0..p {
            assert!(
                (mean_full[c + j] - w_ref[j]).abs() < 1e-10,
                "mean[{j}] diff={}",
                (mean_full[c + j] - w_ref[j]).abs()
            );
            for k in 0..p {
                assert!(
                    (cov_w[j * p + k] - cov_ref[j * p + k]).abs() < 1e-10,
                    "cov[{j},{k}] diff={}",
                    (cov_w[j * p + k] - cov_ref[j * p + k]).abs()
                );
            }
        }

        // Matheron O(NP + N^2) lift_draw empirical mean & variance check.
        let n_draws = 1_500usize;
        let mut sum0 = 0.0;
        let mut sumsq0 = 0.0;
        for s in 0..n_draws {
            let mut rng = Substream::new(777, PhaseDomain::Production, s as u32, 0);
            let draw = wb.lift_draw(&u, &mut rng).expect("lift ok");
            let diff = draw[c] - mean_full[c];
            sum0 += diff;
            sumsq0 += diff * diff;
        }
        let emp_mean = sum0 / (n_draws as f64);
        let emp_var = sumsq0 / (n_draws as f64) - emp_mean * emp_mean;
        let true_var = cov_w[0];
        assert!(
            emp_mean.abs() < 0.1 * true_var.sqrt(),
            "emp_mean={emp_mean}"
        );
        assert!(
            (emp_var - true_var).abs() < 0.15 * true_var,
            "emp_var={emp_var} true_var={true_var}"
        );
    }

    #[test]
    fn bit_plane_probes_reject_d5_e1_minus_e3_laplacian_coupling() {
        use numenomics_ir::graph::Expr;

        // Astra P0-1 counterexample: d = 5 eliminated coordinates with hidden Laplacian coupling
        // K = (e_1 - e_3)(e_1 - e_3)^T (0-indexed coordinates 0 and 2).
        // Old [+++++, +-+-+, +-++-] probes agreed on indices 0 and 2 so K * v = 0 on every probe.
        struct CoupledD5;
        impl Target for CoupledD5 {
            fn dim(&self) -> usize {
                6
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                let mut g = [0.0; 6];
                self.log_density_grad(x, &mut g)
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                let u = x[0];
                let w = &x[1..6];
                let tau = (-2.0 * u).exp();
                let mut lp = -0.5 * u * u;
                let mut gu = -u;
                for i in 0..5 {
                    lp += -0.5 * tau * w[i] * w[i];
                    gu += tau * w[i] * w[i];
                    grad[1 + i] = -tau * w[i];
                }
                // Hidden coupling term: -0.5 * (w[0] - w[2])^2
                let d02 = w[0] - w[2];
                lp += -0.5 * d02 * d02;
                grad[1] -= d02;
                grad[3] += d02;
                grad[0] = gu;
                lp
            }
        }

        // Verify deterministic pairwise separation for all pairs up to b = 256.
        let dirs_5 = non_constant_probe_dirs(5);
        for i in 0..5 {
            for j in (i + 1)..5 {
                assert!(
                    dirs_5.iter().any(|v| v[i] != v[j]),
                    "bit-plane probes must separate ({i}, {j})"
                );
            }
        }
        let dirs_256 = non_constant_probe_dirs(256);
        assert_eq!(dirs_256.len(), 9);
        for i in 0..256 {
            for j in (i + 1)..256 {
                assert!(
                    dirs_256.iter().any(|v| v[i] != v[j]),
                    "bit-plane probes must separate ({i}, {j}) at b = 256"
                );
            }
        }

        let target = CoupledD5;
        let schur_spec = SchurCollapseSpec::new(
            6,
            vec![1, 2, 3, 4, 5],
            vec![0],
            (0..5).map(|i| (i, i)).collect(),
            vec![0; 5],
            1,
            vec![0],
            1,
            0,
        )
        .expect("valid diag spec");
        let mut collapsed = SchurCollapsedTarget::new_exact_secant(&target, schur_spec);
        let sym_exprs: Vec<CompiledScalarExpr> = (0..5)
            .map(|_| CompiledScalarExpr::from_expr(&(Expr::c(-2.0) * Expr::Slot(0)).exp()))
            .collect();
        let (ok_schur, evals_schur) = collapsed.try_enable_symbolic_diag_prec(sym_exprs);
        assert!(
            !ok_schur,
            "bit-plane probes MUST reject hidden K = (e_1 - e_3)(e_1 - e_3)^T coupling"
        );
        assert!(evals_schur > 0);
        assert!(!collapsed.has_symbolic_diag_prec());

        let wb_spec = WoodburyLinearSpec::new(
            6,
            vec![1, 2, 3, 4, 5],
            vec![0],
            1,
            5,
            vec![0.0; 5],
            (0..5)
                .map(|_| CompiledScalarExpr::from_expr(&(Expr::c(2.0) * Expr::Slot(0)).exp()))
                .collect(),
            vec![CompiledScalarExpr::from_expr(&Expr::c(1.0))],
        )
        .expect("valid woodbury spec");
        let wb = WoodburyCollapsedTarget::new(&target, wb_spec);
        let (ok_wb, _) = wb.try_verify_probes();
        assert!(
            !ok_wb,
            "Woodbury bit-plane probes MUST reject hidden K = (e_1 - e_3)(e_1 - e_3)^T coupling"
        );

        // Stationarity guard must still fail loudly at moderate h_max, while tolerating
        // roundoff scaled by extreme h_max ~ 1e13.
        assert!(!stationarity_ok(1e-2, 0.0, 10.0, 1.0, 1.0));
        assert!(stationarity_ok(1e-2, 0.0, 1e13, 30.0, 30.0));
        assert!(!stationarity_ok(f64::NAN, 0.0, 1e13, 30.0, 30.0));
    }
}
