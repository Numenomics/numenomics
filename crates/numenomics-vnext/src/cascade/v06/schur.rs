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
use numenomics_ir::{CompiledScalarExpr, TapeScratch};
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

#[inline]
fn secant_diag_well_conditioned(g0: f64, g1: f64, diff: f64) -> bool {
    if !g0.is_finite() || !g1.is_finite() || !diff.is_finite() || !(diff > 0.0) {
        return false;
    }
    let scale = g0.abs().max(g1.abs());
    if scale > 0.0 && f64::EPSILON * scale > MAX_SECANT_REL_ROUND_ERR * diff {
        return false;
    }
    true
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

/// Deduplicated symbolic diagonal precision group: one unique expression shared by
/// `members` eliminated coordinates in `0..b`.
struct SymDiagPrecGroup {
    expr: CompiledScalarExpr,
    members: Vec<usize>,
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
    tape: TapeScratch,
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
            tape: TapeScratch::default(),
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
    symbolic_diag_prec: Option<Vec<SymDiagPrecGroup>>,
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

    /// Verify candidate L2 symbolic diagonal precision expressions `H_{kk}(u_core)` against
    /// the real target's exact unit-step gradient secant at two distinct seeded spread probe
    /// points covering different signs and scales; activates the `O(b)` analytical
    /// `log det H_WW` + exact gradient fast path ONLY if every entry and `log det H_WW` match
    /// within strict relative tolerance `1e-7`. Returns `(verified, probe_evals_used)`.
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
        let d = self.spec.total_dim;
        let mut x0 = vec![0.0; d];
        let mut g0 = vec![0.0; d];
        let mut g_w0 = vec![0.0; b];
        let mut h_secant = vec![0.0; b];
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
        }
        let mut groups: Vec<SymDiagPrecGroup> = Vec::new();
        for (i, expr) in exprs.into_iter().enumerate() {
            if let Some(g) = groups.iter_mut().find(|g| g.expr == expr) {
                g.members.push(i);
            } else {
                groups.push(SymDiagPrecGroup {
                    expr,
                    members: vec![i],
                });
            }
        }
        self.symbolic_diag_prec = Some(groups);
        (true, evals)
    }

    #[inline]
    fn with_scratch<R>(&self, f: impl FnOnce(&mut SchurScratch) -> R) -> R {
        let d = self.spec.total_dim;
        let b = self.spec.elim_dim();
        let c = self.spec.core_dim();
        let n_groups = self.symbolic_diag_prec.as_ref().map_or(0, Vec::len);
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
            if let Some(groups) = &self.symbolic_diag_prec {
                let mut scratch = TapeScratch::default();
                for g in groups {
                    let h = g.expr.eval_val(u, &mut scratch);
                    for &i in &g.members {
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
            for i in 0..b {
                let h = diag[i];
                if !(h > 0.0) || !h.is_finite() {
                    self.record_recovery_failure();
                    return None;
                }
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
                factor: PrecisionFactor::Dense(h_mat),
                log_det_h,
            })
        }
    }

    /// Zero-allocation fast path for diagonal symbolic precision evaluation (log-density and
    /// optional exact gradient), evaluating each deduplicated precision tape ONCE.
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
        let Some(groups) = &self.symbolic_diag_prec else {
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
            for (gi, grp) in groups.iter().enumerate() {
                let h = grp.expr.eval_val(u, &mut sc.tape);
                if !(h > 0.0) || !h.is_finite() {
                    self.record_recovery_failure();
                    if let Some(g) = grad_out {
                        g.fill(0.0);
                    }
                    return f64::NEG_INFINITY;
                }
                sc.group_h[gi] = h;
                let inv_h = h.recip();
                log_det_h += (grp.members.len() as f64) * h.ln();
                for &i in &grp.members {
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
            if !g_w_star_inf.is_finite() || g_w_star_inf > 1e-3 * (1.0 + g_w0_inf) {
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
                // Differentiate each deduplicated symbolic precision group ONCE.
                for (gi, grp) in groups.iter().enumerate() {
                    let mult = -0.5 * (grp.members.len() as f64) / sc.group_h[gi];
                    let _ = grp.expr.eval_val_and_accum_grad(u, mult, g_u, &mut sc.tape);
                }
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
        if !g_w_star_inf.is_finite() || g_w_star_inf > 1e-3 * (1.0 + sol.g_w0_inf) {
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
        assert_eq!(probe_evals, 4);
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
}
