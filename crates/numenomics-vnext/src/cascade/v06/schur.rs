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
use crate::linalg;
use crate::num::HALF_LN_2PI;
use crate::target::Target;

/// Maximum elimination block dimension accepted by [`SchurCollapseSpec::new`].
pub const MAX_SCHUR_BLOCK_DIM: u32 = 4096;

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

/// Verify that a recovered dense precision matrix `H` is well-conditioned relative to its
/// row-wise entrywise recovery uncertainty `row_delta`:
/// `||H^{-1}||_2 * ||ΔH||_2 <= ||H^{-1}||_inf * ||ΔH||_inf <= MAX_SECANT_REL_ROUND_ERR`.
/// Rejects blocks where small entry rounding errors dominate weak eigenvalues (and therefore
/// conditional variances in `H^{-1}`).
fn dense_cond_well_conditioned(
    h_inv: &[f64],
    b: usize,
    support_pairs: &[(usize, usize)],
    row_delta: &[f64],
) -> bool {
    if h_inv.len() < b * b || row_delta.len() < b || h_inv.iter().any(|v| !v.is_finite()) {
        return false;
    }
    let mut h_inv_inf = 0.0_f64;
    for r in 0..b {
        let mut row_sum = 0.0_f64;
        for c in 0..b {
            row_sum += h_inv[r * b + c].abs();
        }
        h_inv_inf = h_inv_inf.max(row_sum);
    }
    let mut dh_row_sums = vec![0.0_f64; b];
    for &(r, c) in support_pairs {
        let d = if r == c {
            row_delta[r]
        } else {
            row_delta[r].max(row_delta[c])
        };
        dh_row_sums[r] += d;
    }
    let dh_inf = dh_row_sums.into_iter().fold(0.0_f64, f64::max);
    if !h_inv_inf.is_finite() || !dh_inf.is_finite() {
        return false;
    }
    h_inv_inf * dh_inf <= MAX_SECANT_REL_ROUND_ERR
}

/// Verified specification for conditional-Gaussian Schur collapse.
#[derive(Clone, Debug, PartialEq, Eq)]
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
}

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
}

/// Factorization of the conditional precision `H_WW(u)`.
enum PrecisionFactor {
    Diagonal(Vec<f64>),
    Dense(Vec<f64>),
}

/// Conditional Gaussian solution `(w*, H_WW)` at a fixed core state `u`.
struct ConditionalSolution {
    w_star: Vec<f64>,
    g_w0_inf: f64,
    h_max: f64,
    factor: PrecisionFactor,
    log_det_h: f64,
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
    g_w0: Vec<f64>,
    w_star: Vec<f64>,
    diag: Vec<f64>,
    group_h: Vec<f64>,
    h_mat: Vec<f64>,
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
            g_w0: Vec::new(),
            w_star: Vec::new(),
            diag: Vec::new(),
            group_h: Vec::new(),
            h_mat: Vec::new(),
            g_u: Vec::new(),
            exprs: ExprBatchScratch::default(),
            group_seed: Vec::new(),
        }
    }

    #[inline]
    fn ensure_dims(&mut self, d: usize, b: usize, c: usize, n_groups: usize, need_dense: bool) {
        if self.x0.len() < d {
            self.x0.resize(d, 0.0);
            self.g0.resize(d, 0.0);
            self.x1.resize(d, 0.0);
            self.g1.resize(d, 0.0);
            self.x_star.resize(d, 0.0);
            self.g_star.resize(d, 0.0);
        }
        if self.g_w0.len() < b {
            self.g_w0.resize(b, 0.0);
            self.w_star.resize(b, 0.0);
            self.diag.resize(b, 0.0);
        }
        if self.g_u.len() < c {
            self.g_u.resize(c, 0.0);
        }
        if self.group_h.len() < n_groups {
            self.group_h.resize(n_groups, 0.0);
            self.group_seed.resize(n_groups, 0.0);
        }
        if need_dense && self.h_mat.len() < b * b {
            self.h_mat.resize(b * b, 0.0);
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
        let need_dense = !self.spec.is_diagonal;
        SCHUR_TLS.with(|cell| {
            if let Ok(mut sc) = cell.try_borrow_mut() {
                sc.ensure_dims(d, b, c, n_groups, need_dense);
                f(&mut sc)
            } else {
                let mut sc = SchurScratch::new();
                sc.ensure_dims(d, b, c, n_groups, need_dense);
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
    /// `H_{ii} = g_W(u, 0)_i - g_W(u, 1)_i` (1 metered `log_density_grad` call).
    fn recover_h_ww_diag_secant(&self, x0: &[f64], g_w0: &[f64], diag_out: &mut [f64]) -> bool {
        let d = self.spec.total_dim;
        let b = self.spec.elim_dim();
        let mut x1 = x0.to_vec();
        for &local_col in &self.spec.color_groups[0] {
            x1[self.spec.elim_coords[local_col]] += 1.0;
        }
        let mut g1 = vec![0.0; d];
        let lp1 = self.inner.log_density_grad(&x1, &mut g1);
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

    /// Recover `H_WW(x)` via `n_colors` exact unit-step gradient secant calls.
    ///
    /// On success, returns per-row entrywise rounding uncertainty bounds
    /// `f64::EPSILON * max(|g_W(u, 0)_r|, |g_W(u, v_c)_r|, |H_{rr}|)` for downstream dense
    /// conditioning checks.
    fn recover_h_ww_dense_secant(
        &self,
        x0: &[f64],
        g_w0: &[f64],
        h_out: &mut [f64],
    ) -> Option<Vec<f64>> {
        let d = self.spec.total_dim;
        let b = self.spec.elim_dim();
        h_out.fill(0.0);
        let mut row_max_g_scale: Vec<f64> = g_w0.iter().map(|v| v.abs()).collect();
        let mut x1 = vec![0.0; d];
        let mut g1 = vec![0.0; d];
        for (color, cols) in self.spec.color_groups.iter().enumerate() {
            x1.copy_from_slice(x0);
            for &local_col in cols {
                x1[self.spec.elim_coords[local_col]] += 1.0;
            }
            let lp1 = self.inner.log_density_grad(&x1, &mut g1);
            if !lp1.is_finite() {
                return None;
            }
            for &(row, col) in &self.spec.support_pairs {
                if self.spec.cpr_colors[col] == color {
                    let g0_r = g_w0[row];
                    let g1_r = g1[self.spec.elim_coords[row]];
                    let val = g0_r - g1_r;
                    if !g0_r.is_finite() || !g1_r.is_finite() || !val.is_finite() {
                        return None;
                    }
                    if row == col && !secant_diag_well_conditioned(g0_r, g1_r, val) {
                        return None;
                    }
                    row_max_g_scale[row] = row_max_g_scale[row].max(g1_r.abs());
                    h_out[row * b + col] = val;
                }
            }
        }
        // Guard every row (including off-diagonal entries, which may legitimately be 0.0)
        // against rounding noise from extreme linear gradients `|g_W| >> H_{rr}`.
        let mut row_delta = vec![0.0_f64; b];
        for r in 0..b {
            let h_diag = h_out[r * b + r];
            if !h_diag.is_finite()
                || !(h_diag > 0.0)
                || (row_max_g_scale[r] > 0.0
                    && f64::EPSILON * row_max_g_scale[r] > MAX_SECANT_REL_ROUND_ERR * h_diag)
            {
                return None;
            }
            row_delta[r] = f64::EPSILON * row_max_g_scale[r].max(h_diag.abs());
        }
        for &(row, col) in &self.spec.support_pairs {
            if row < col {
                let avg = 0.5 * (h_out[row * b + col] + h_out[col * b + row]);
                h_out[row * b + col] = avg;
                h_out[col * b + row] = avg;
            }
        }
        Some(row_delta)
    }

    /// Recover diagonal entries of `H_WW(x)` via a single metered HVP (`is_diagonal` fast path).
    fn recover_h_ww_diag(&self, x: &[f64], diag_out: &mut [f64]) -> bool {
        let d = self.spec.total_dim;
        let b = self.spec.elim_dim();
        let mut color_vec = vec![0.0; d];
        for &local_col in &self.spec.color_groups[0] {
            color_vec[self.spec.elim_coords[local_col]] = 1.0;
        }
        let mut hvp_out = vec![0.0; d];
        let Some(lp) = self.inner.log_density_hvp(x, &color_vec, &mut hvp_out) else {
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

    /// Recover `H_WW(x)` via `n_colors` metered HVPs with strict masked CPR decoding.
    ///
    /// Entries outside `spec.support_pairs` remain strictly `0.0`.
    fn recover_h_ww_dense(&self, x: &[f64], h_out: &mut [f64]) -> bool {
        let d = self.spec.total_dim;
        let b = self.spec.elim_dim();
        h_out.fill(0.0);
        let mut color_vec = vec![0.0; d];
        let mut hvp_out = vec![0.0; d];
        for (color, cols) in self.spec.color_groups.iter().enumerate() {
            color_vec.fill(0.0);
            for &local_col in cols {
                color_vec[self.spec.elim_coords[local_col]] = 1.0;
            }
            let Some(lp) = self.inner.log_density_hvp(x, &color_vec, &mut hvp_out) else {
                return false;
            };
            if !lp.is_finite() {
                return false;
            }
            for &(row, col) in &self.spec.support_pairs {
                if self.spec.cpr_colors[col] == color {
                    let val = -hvp_out[self.spec.elim_coords[row]];
                    if !val.is_finite() {
                        return false;
                    }
                    h_out[row * b + col] = val;
                }
            }
        }
        // Symmetrize decoded support entries to eliminate floating-point asymmetry.
        for &(row, col) in &self.spec.support_pairs {
            if row < col {
                let avg = 0.5 * (h_out[row * b + col] + h_out[col * b + row]);
                h_out[row * b + col] = avg;
                h_out[col * b + row] = avg;
            }
        }
        true
    }

    /// Evaluate conditional gradient at `(u, 0)`, recover and factorize `H_WW(u)`,
    /// and solve for the conditional mode `w* = H_WW(u)^{-1} g_W(u, 0)`.
    fn solve_conditional(&self, u: &[f64]) -> Option<ConditionalSolution> {
        let d = self.spec.total_dim;
        let b = self.spec.elim_dim();
        if u.len() != self.spec.core_dim() || u.iter().any(|v| !v.is_finite()) {
            return None;
        }

        let mut x0 = vec![0.0; d];
        self.assemble(u, None, &mut x0);

        let mut g0 = vec![0.0; d];
        let lp0 = self.inner.log_density_grad(&x0, &mut g0);
        if !lp0.is_finite() {
            return None;
        }

        let mut g_w0 = vec![0.0; b];
        let mut g_w0_inf = 0.0_f64;
        for (i, &idx) in self.spec.elim_coords.iter().enumerate() {
            let gv = g0[idx];
            if !gv.is_finite() {
                self.record_recovery_failure();
                return None;
            }
            g_w0[i] = gv;
            g_w0_inf = g_w0_inf.max(gv.abs());
        }

        if self.spec.is_diagonal {
            let mut diag = vec![0.0; b];
            if let Some(prec) = &self.symbolic_diag_prec {
                let mut group_h = vec![0.0; prec.members.len()];
                prec.exprs
                    .eval(u, &mut group_h, &mut ExprBatchScratch::default());
                for (members, h) in prec.members.iter().zip(group_h) {
                    for &i in members {
                        diag[i] = h;
                    }
                }
            } else {
                let ok = match self.hessian_mode {
                    SchurHessianMode::ExactSecant => {
                        self.recover_h_ww_diag_secant(&x0, &g_w0, &mut diag)
                    }
                    SchurHessianMode::MeteredHvp => self.recover_h_ww_diag(&x0, &mut diag),
                };
                if !ok {
                    self.record_recovery_failure();
                    return None;
                }
            }
            let mut w_star = vec![0.0; b];
            let mut log_det_h = 0.0;
            let mut h_max = 0.0_f64;
            for i in 0..b {
                let h = diag[i];
                if !(h > 0.0) || !h.is_finite() {
                    self.record_recovery_failure();
                    return None;
                }
                h_max = h_max.max(h);
                w_star[i] = g_w0[i] / h;
                if !w_star[i].is_finite() {
                    self.record_recovery_failure();
                    return None;
                }
                log_det_h += h.ln();
            }
            Some(ConditionalSolution {
                w_star,
                g_w0_inf,
                h_max,
                factor: PrecisionFactor::Diagonal(diag),
                log_det_h,
            })
        } else {
            let mut h_mat = vec![0.0; b * b];
            let row_delta = match self.hessian_mode {
                SchurHessianMode::ExactSecant => {
                    let Some(delta) = self.recover_h_ww_dense_secant(&x0, &g_w0, &mut h_mat) else {
                        self.record_recovery_failure();
                        return None;
                    };
                    delta
                }
                SchurHessianMode::MeteredHvp => {
                    if !self.recover_h_ww_dense(&x0, &mut h_mat) {
                        self.record_recovery_failure();
                        return None;
                    }
                    (0..b)
                        .map(|r| f64::EPSILON * h_mat[r * b + r].abs())
                        .collect()
                }
            };
            let h_max = inf_norm(&h_mat);
            if linalg::cholesky(&mut h_mat, b).is_err() {
                self.record_recovery_failure();
                return None;
            }
            // Control inverse conditioning relative to recovery uncertainty so small entry
            // rounding errors cannot dominate weak eigenvalues or conditional variances.
            let h_inv = linalg::chol_inverse(&h_mat, b);
            if !dense_cond_well_conditioned(&h_inv, b, &self.spec.support_pairs, &row_delta) {
                self.record_recovery_failure();
                return None;
            }
            let log_det_h = linalg::chol_log_det(&h_mat, b);
            if !log_det_h.is_finite() {
                self.record_recovery_failure();
                return None;
            }
            let w_star = linalg::chol_solve(&h_mat, b, &g_w0);
            if w_star.iter().any(|v| !v.is_finite()) {
                self.record_recovery_failure();
                return None;
            }
            Some(ConditionalSolution {
                w_star,
                g_w0_inf,
                h_max,
                factor: PrecisionFactor::Dense(h_mat),
                log_det_h,
            })
        }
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

    /// Core stabilized marginal evaluation returning `(lp_u, g_u_star, sol)`.
    fn eval_marginal_core(&self, u: &[f64]) -> Option<(f64, Vec<f64>, ConditionalSolution)> {
        let sol = self.solve_conditional(u)?;
        let d = self.spec.total_dim;
        let b = self.spec.elim_dim();
        let c = self.spec.core_dim();

        let mut x_star = vec![0.0; d];
        self.assemble(u, Some(&sol.w_star), &mut x_star);

        let mut g_star = vec![0.0; d];
        let lp_star = self.inner.log_density_grad(&x_star, &mut g_star);
        if !lp_star.is_finite() {
            self.record_recovery_failure();
            return None;
        }

        // Stationarity guard at the conditional mode `w*` (explicitly rejecting NaN/Inf on
        // every eliminated component so `f64::max` can never swallow a NaN).
        let mut g_w_star_inf = 0.0_f64;
        for &idx in &self.spec.elim_coords {
            let gv = g_star[idx];
            if !gv.is_finite() {
                self.stationarity_failures.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            g_w_star_inf = g_w_star_inf.max(gv.abs());
        }
        if !stationarity_ok(
            g_w_star_inf,
            sol.g_w0_inf,
            sol.h_max,
            inf_norm(u),
            inf_norm(&x_star),
        ) {
            self.stationarity_failures.fetch_add(1, Ordering::Relaxed);
            return None;
        }

        let mut g_u_star = vec![0.0; c];
        for (j, &idx) in self.spec.core_coords.iter().enumerate() {
            let gv = g_star[idx];
            if !gv.is_finite() {
                self.record_recovery_failure();
                return None;
            }
            g_u_star[j] = gv;
        }

        let lp_u = lp_star + (b as f64) * HALF_LN_2PI - 0.5 * sol.log_det_h;
        if !lp_u.is_finite() {
            self.record_recovery_failure();
            return None;
        }

        Some((lp_u, g_u_star, sol))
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
            PrecisionFactor::Dense(l) => linalg::chol_inverse(&l, b),
        };
        if !mean_full.iter().all(|v| v.is_finite()) || !cov_w.iter().all(|v| v.is_finite()) {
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
        let delta = Self::apply_sqrt_cov(&sol.factor, b, &xi);
        let w: Vec<f64> = sol
            .w_star
            .iter()
            .zip(delta.iter())
            .map(|(m, d)| m + d)
            .collect();
        let mut x = vec![0.0; self.spec.total_dim];
        self.assemble(u, Some(&w), &mut x);
        if !x.iter().all(|v| v.is_finite()) {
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
        let delta = Self::apply_sqrt_cov(&sol.factor, b, &xi);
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
        if !x_plus.iter().all(|v| v.is_finite()) || !x_minus.iter().all(|v| v.is_finite()) {
            return None;
        }
        Some((x_plus, x_minus))
    }

    fn apply_sqrt_cov(factor: &PrecisionFactor, b: usize, xi: &[f64]) -> Vec<f64> {
        match factor {
            PrecisionFactor::Diagonal(diag) => xi
                .iter()
                .zip(diag.iter())
                .map(|(&z, &h)| z / h.sqrt())
                .collect(),
            PrecisionFactor::Dense(l) => {
                let mut delta = xi.to_vec();
                linalg::solve_upper_t(l, b, &mut delta);
                delta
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
        self.eval_marginal_core(u)
            .map_or(f64::NEG_INFINITY, |(lp_u, _, _)| lp_u)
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
        let Some((lp_u, mut g_u, sol)) = self.eval_marginal_core(u) else {
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        };

        if !self.spec.prec_parent_core_indices.is_empty() {
            let d = self.spec.total_dim;
            let b = self.spec.elim_dim();
            let mut x_pert = vec![0.0; d];
            self.assemble(u, None, &mut x_pert);

            match &sol.factor {
                PrecisionFactor::Diagonal(diag) => {
                    let mut h_plus = vec![0.0; b];
                    let mut h_minus = vec![0.0; b];
                    let mut g_tmp = vec![0.0; d];
                    let mut gw_tmp = vec![0.0; b];
                    for &j in &self.spec.prec_parent_core_indices {
                        let uj = u[j];
                        let eps = 1e-5 * (1.0 + uj.abs());
                        let full_idx = self.spec.core_coords[j];

                        x_pert[full_idx] = uj + eps;
                        let ok_p = match self.hessian_mode {
                            SchurHessianMode::ExactSecant => {
                                let lp = self.inner.log_density_grad(&x_pert, &mut g_tmp);
                                if !lp.is_finite() {
                                    false
                                } else {
                                    for (i, &idx) in self.spec.elim_coords.iter().enumerate() {
                                        gw_tmp[i] = g_tmp[idx];
                                    }
                                    self.recover_h_ww_diag_secant(&x_pert, &gw_tmp, &mut h_plus)
                                }
                            }
                            SchurHessianMode::MeteredHvp => {
                                self.recover_h_ww_diag(&x_pert, &mut h_plus)
                            }
                        };
                        if !ok_p {
                            self.record_recovery_failure();
                            grad.fill(0.0);
                            return f64::NEG_INFINITY;
                        }
                        x_pert[full_idx] = uj - eps;
                        let ok_m = match self.hessian_mode {
                            SchurHessianMode::ExactSecant => {
                                let lp = self.inner.log_density_grad(&x_pert, &mut g_tmp);
                                if !lp.is_finite() {
                                    false
                                } else {
                                    for (i, &idx) in self.spec.elim_coords.iter().enumerate() {
                                        gw_tmp[i] = g_tmp[idx];
                                    }
                                    self.recover_h_ww_diag_secant(&x_pert, &gw_tmp, &mut h_minus)
                                }
                            }
                            SchurHessianMode::MeteredHvp => {
                                self.recover_h_ww_diag(&x_pert, &mut h_minus)
                            }
                        };
                        if !ok_m {
                            self.record_recovery_failure();
                            grad.fill(0.0);
                            return f64::NEG_INFINITY;
                        }
                        x_pert[full_idx] = uj;

                        let mut tr = 0.0;
                        for i in 0..b {
                            tr += (h_plus[i] - h_minus[i]) / (2.0 * eps * diag[i]);
                        }
                        g_u[j] -= 0.5 * tr;
                    }
                }
                PrecisionFactor::Dense(l) => {
                    let h_inv = linalg::chol_inverse(l, b);
                    let mut h_plus = vec![0.0; b * b];
                    let mut h_minus = vec![0.0; b * b];
                    let mut g_tmp = vec![0.0; d];
                    let mut gw_tmp = vec![0.0; b];
                    for &j in &self.spec.prec_parent_core_indices {
                        let uj = u[j];
                        let eps = 1e-5 * (1.0 + uj.abs());
                        let full_idx = self.spec.core_coords[j];

                        x_pert[full_idx] = uj + eps;
                        let ok_p = match self.hessian_mode {
                            SchurHessianMode::ExactSecant => {
                                let lp = self.inner.log_density_grad(&x_pert, &mut g_tmp);
                                if !lp.is_finite() {
                                    false
                                } else {
                                    for (i, &idx) in self.spec.elim_coords.iter().enumerate() {
                                        gw_tmp[i] = g_tmp[idx];
                                    }
                                    self.recover_h_ww_dense_secant(&x_pert, &gw_tmp, &mut h_plus)
                                        .is_some()
                                }
                            }
                            SchurHessianMode::MeteredHvp => {
                                self.recover_h_ww_dense(&x_pert, &mut h_plus)
                            }
                        };
                        if !ok_p {
                            self.record_recovery_failure();
                            grad.fill(0.0);
                            return f64::NEG_INFINITY;
                        }
                        x_pert[full_idx] = uj - eps;
                        let ok_m = match self.hessian_mode {
                            SchurHessianMode::ExactSecant => {
                                let lp = self.inner.log_density_grad(&x_pert, &mut g_tmp);
                                if !lp.is_finite() {
                                    false
                                } else {
                                    for (i, &idx) in self.spec.elim_coords.iter().enumerate() {
                                        gw_tmp[i] = g_tmp[idx];
                                    }
                                    self.recover_h_ww_dense_secant(&x_pert, &gw_tmp, &mut h_minus)
                                        .is_some()
                                }
                            }
                            SchurHessianMode::MeteredHvp => {
                                self.recover_h_ww_dense(&x_pert, &mut h_minus)
                            }
                        };
                        if !ok_m {
                            self.record_recovery_failure();
                            grad.fill(0.0);
                            return f64::NEG_INFINITY;
                        }
                        x_pert[full_idx] = uj;

                        let mut tr = 0.0;
                        let inv_2eps = 0.5 / eps;
                        for &(r, col) in &self.spec.support_pairs {
                            tr += h_inv[r * b + col]
                                * (h_plus[r * b + col] - h_minus[r * b + col])
                                * inv_2eps;
                        }
                        g_u[j] -= 0.5 * tr;
                    }
                }
            }
        }

        if g_u.iter().any(|v| !v.is_finite()) {
            self.record_recovery_failure();
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        }
        grad.copy_from_slice(&g_u);
        lp_u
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
        Some(Self {
            total_dim,
            elim_coords,
            core_coords,
            n_obs,
            p_dim,
            design_x,
            prior_var_exprs,
            obs_var_exprs,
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

struct WoodburySolution {
    d_vec: Vec<f64>,
    sigma2_vec: Vec<f64>,
    w_star: Vec<f64>,
    g_w0_inf: f64,
    h_max: f64,
    /// Cholesky factor `L_M` (`N x N`) of `M = Sigma + X D X^T`.
    chol_m: Vec<f64>,
    log_det_p: f64,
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
            let mut s = 0.0;
            for j in 0..p {
                s += row[j] * v[j];
            }
            xv[i] = s / sigma2_vec[i];
        }
        for j in 0..p {
            out[j] = v[j] / d_vec[j];
        }
        for i in 0..n {
            let row = &x[i * p..(i + 1) * p];
            let wi = xv[i];
            for j in 0..p {
                out[j] += row[j] * wi;
            }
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

    fn solve_woodbury(&self, u: &[f64], scratch: &mut TapeScratch) -> Option<WoodburySolution> {
        let d = self.spec.total_dim;
        let n = self.spec.n_obs;
        let p = self.spec.p_dim;
        if u.len() != self.spec.core_dim() || !simd::all_finite(u) {
            return None;
        }
        let (d_vec, sigma2_vec) = self.eval_variances(u, scratch)?;

        let mut x0 = vec![0.0; d];
        self.assemble(u, None, &mut x0);
        let mut g0 = vec![0.0; d];
        let lp0 = self.inner.log_density_grad(&x0, &mut g0);
        if !lp0.is_finite() {
            return None;
        }
        let mut g_w0 = vec![0.0; p];
        let mut g_w0_inf = 0.0_f64;
        for (j, &idx) in self.spec.elim_coords.iter().enumerate() {
            let gv = g0[idx];
            if !gv.is_finite() {
                self.recovery_failures.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            g_w0[j] = gv;
            g_w0_inf = g_w0_inf.max(gv.abs());
        }

        // Form M = Sigma + X D X^T (symmetric N x N).
        let x = &self.spec.design_x;
        let mut m_mat = vec![0.0; n * n];
        for i in 0..n {
            m_mat[i * n + i] = sigma2_vec[i];
        }
        for i in 0..n {
            let row_i = &x[i * p..(i + 1) * p];
            for k in i..n {
                let row_k = &x[k * p..(k + 1) * p];
                let mut acc = 0.0;
                for j in 0..p {
                    acc += row_i[j] * d_vec[j] * row_k[j];
                }
                m_mat[i * n + k] += acc;
                if k != i {
                    m_mat[k * n + i] += acc;
                }
            }
        }
        if linalg::cholesky(&mut m_mat, n).is_err() {
            self.recovery_failures.fetch_add(1, Ordering::Relaxed);
            return None;
        }

        // log|P| = log|M| - log|Sigma| - log|D| (matrix determinant lemma).
        let log_det_m = linalg::chol_log_det(&m_mat, n);
        let log_det_sigma: f64 = sigma2_vec.iter().map(|s2| s2.ln()).sum();
        let log_det_d: f64 = d_vec.iter().map(|dj| dj.ln()).sum();
        let log_det_p = log_det_m - log_det_sigma - log_det_d;
        if !log_det_p.is_finite() {
            self.recovery_failures.fetch_add(1, Ordering::Relaxed);
            return None;
        }

        // w* = D g_0 - D X^T M^{-1} (X D g_0).
        let mut dg0 = vec![0.0; p];
        for j in 0..p {
            dg0[j] = d_vec[j] * g_w0[j];
        }
        let mut rhs = vec![0.0; n];
        for i in 0..n {
            let row = &x[i * p..(i + 1) * p];
            let mut acc = 0.0;
            for j in 0..p {
                acc += row[j] * dg0[j];
            }
            rhs[i] = acc;
        }
        linalg::chol_solve_in_place(&m_mat, n, &mut rhs);

        let mut w_star = dg0;
        for i in 0..n {
            let row = &x[i * p..(i + 1) * p];
            let ri = rhs[i];
            for j in 0..p {
                w_star[j] -= d_vec[j] * row[j] * ri;
            }
        }
        if !simd::all_finite(&w_star) {
            self.recovery_failures.fetch_add(1, Ordering::Relaxed);
            return None;
        }

        let mut h_max = d_vec.iter().fold(0.0_f64, |m, &dj| m.max(dj.recip()));
        let mut xtx_row_inf = vec![0.0_f64; p];
        for i in 0..n {
            let row = &x[i * p..(i + 1) * p];
            let row_l1: f64 = row.iter().map(|v| v.abs()).sum();
            let scale = row_l1 * sigma2_vec[i].recip();
            for j in 0..p {
                xtx_row_inf[j] += row[j].abs() * scale;
            }
        }
        for j in 0..p {
            h_max = h_max.max(d_vec[j].recip() + xtx_row_inf[j]);
        }

        Some(WoodburySolution {
            d_vec,
            sigma2_vec,
            w_star,
            g_w0_inf,
            h_max,
            chol_m: m_mat,
            log_det_p,
        })
    }

    fn eval_marginal(&self, u: &[f64], grad_out: Option<&mut [f64]>) -> f64 {
        let d = self.spec.total_dim;
        let n = self.spec.n_obs;
        let p = self.spec.p_dim;
        let c = self.spec.core_dim();
        let mut scratch = TapeScratch::default();
        let Some(sol) = self.solve_woodbury(u, &mut scratch) else {
            if let Some(g) = grad_out {
                g.fill(0.0);
            }
            return f64::NEG_INFINITY;
        };

        let mut x_star = vec![0.0; d];
        self.assemble(u, Some(&sol.w_star), &mut x_star);
        let mut g_star = vec![0.0; d];
        let lp_star = self.inner.log_density_grad(&x_star, &mut g_star);
        if !lp_star.is_finite() {
            self.recovery_failures.fetch_add(1, Ordering::Relaxed);
            if let Some(g) = grad_out {
                g.fill(0.0);
            }
            return f64::NEG_INFINITY;
        }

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
        if !stationarity_ok(
            g_w_star_inf,
            sol.g_w0_inf,
            sol.h_max,
            inf_norm(u),
            inf_norm(&x_star),
        ) {
            self.stationarity_failures.fetch_add(1, Ordering::Relaxed);
            if let Some(g) = grad_out {
                g.fill(0.0);
            }
            return f64::NEG_INFINITY;
        }

        let lp_u = lp_star + (p as f64) * HALF_LN_2PI - 0.5 * sol.log_det_p;
        if !lp_u.is_finite() {
            self.recovery_failures.fetch_add(1, Ordering::Relaxed);
            if let Some(g) = grad_out {
                g.fill(0.0);
            }
            return f64::NEG_INFINITY;
        }

        if let Some(grad) = grad_out {
            if grad.len() != c {
                grad.fill(0.0);
                return f64::NEG_INFINITY;
            }
            for (j, &idx) in self.spec.core_coords.iter().enumerate() {
                let gv = g_star[idx];
                if !gv.is_finite() {
                    self.recovery_failures.fetch_add(1, Ordering::Relaxed);
                    grad.fill(0.0);
                    return f64::NEG_INFINITY;
                }
                grad[j] = gv;
            }

            // Compute L_M^{-1} X (N x P) to get x_j^T M^{-1} x_j = ||z_j||^2.
            let x = &self.spec.design_x;
            let mut col_buf = vec![0.0; n];
            for j in 0..p {
                for i in 0..n {
                    col_buf[i] = x[i * p + j];
                }
                linalg::solve_lower(&sol.chol_m, n, &mut col_buf);
                let quad: f64 = col_buf.iter().map(|v| v * v).sum();
                let d_log_det_dd = quad - sol.d_vec[j].recip();
                let mult = -0.5 * d_log_det_dd;
                let _ = self.spec.prior_var_exprs[j].eval_val_and_accum_grad(
                    u,
                    mult,
                    grad,
                    &mut scratch,
                );
            }

            // Compute diag(M^{-1}) = sum_k (L_M^{-1})_{ki}^2 via M^{-1} = chol_inverse.
            let m_inv = linalg::chol_inverse(&sol.chol_m, n);
            if self.spec.obs_var_exprs.len() == 1 {
                let mut mult_sum = 0.0;
                for i in 0..n {
                    mult_sum += -0.5 * (m_inv[i * n + i] - sol.sigma2_vec[i].recip());
                }
                let _ = self.spec.obs_var_exprs[0].eval_val_and_accum_grad(
                    u,
                    mult_sum,
                    grad,
                    &mut scratch,
                );
            } else {
                for i in 0..n {
                    let mult = -0.5 * (m_inv[i * n + i] - sol.sigma2_vec[i].recip());
                    let _ = self.spec.obs_var_exprs[i].eval_val_and_accum_grad(
                        u,
                        mult,
                        grad,
                        &mut scratch,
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
    }

    /// Compute exact conditional mean `E[x | u]` and covariance `Cov(w | u) = D - D X^T M^{-1} X D`.
    #[must_use]
    pub fn conditional_full_moments(&self, u: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> {
        let mut scratch = TapeScratch::default();
        let sol = self.solve_woodbury(u, &mut scratch)?;
        let d = self.spec.total_dim;
        let n = self.spec.n_obs;
        let p = self.spec.p_dim;
        let mut mean_full = vec![0.0; d];
        self.assemble(u, Some(&sol.w_star), &mut mean_full);

        // Compute ZD = L_M^{-1} X D (N x P), then Cov = D - (ZD)^T (ZD).
        let x = &self.spec.design_x;
        let mut zd = vec![0.0; n * p];
        let mut col_buf = vec![0.0; n];
        for j in 0..p {
            let dj = sol.d_vec[j];
            for i in 0..n {
                col_buf[i] = x[i * p + j] * dj;
            }
            linalg::solve_lower(&sol.chol_m, n, &mut col_buf);
            for i in 0..n {
                zd[i * p + j] = col_buf[i];
            }
        }
        let mut cov_w = vec![0.0; p * p];
        for j in 0..p {
            cov_w[j * p + j] = sol.d_vec[j];
        }
        for i in 0..n {
            let row = &zd[i * p..(i + 1) * p];
            for j in 0..p {
                let rj = row[j];
                for k in j..p {
                    cov_w[j * p + k] -= rj * row[k];
                }
            }
        }
        for j in 0..p {
            for k in (j + 1)..p {
                cov_w[k * p + j] = cov_w[j * p + k];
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
        let mut scratch = TapeScratch::default();
        let sol = self.solve_woodbury(u, &mut scratch)?;
        let n = self.spec.n_obs;
        let p = self.spec.p_dim;
        let x = &self.spec.design_x;

        let eps_w: Vec<f64> = (0..p)
            .map(|j| sol.d_vec[j].sqrt() * rng.normal_f64())
            .collect();
        let mut rhs: Vec<f64> = (0..n)
            .map(|i| {
                let row = &x[i * p..(i + 1) * p];
                let mut acc = sol.sigma2_vec[i].sqrt() * rng.normal_f64();
                for j in 0..p {
                    acc += row[j] * eps_w[j];
                }
                acc
            })
            .collect();
        linalg::chol_solve_in_place(&sol.chol_m, n, &mut rhs);

        let mut w = sol.w_star;
        for j in 0..p {
            w[j] += eps_w[j];
        }
        for i in 0..n {
            let row = &x[i * p..(i + 1) * p];
            let ri = rhs[i];
            for j in 0..p {
                w[j] -= sol.d_vec[j] * row[j] * ri;
            }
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
