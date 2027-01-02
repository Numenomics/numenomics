//! Native log-density and gradient of a fully lifted [`FactorGraph`].
//!
//! [`FactorGraph::eval_log_density_grad`] runs one forward-mode pass per coordinate, which is
//! exact but far too slow to sample with. [`CompiledDensity`] is the sampling path. Compilation
//! happens once and does two things:
//!
//! 1. **Exact likelihood reduction.** Gaussian factors that share a scale are rows of one
//!    residual sum of squares `sum_i (c_i + a_i' z)^2`, where `z` are the nonlinear
//!    subexpressions ("atoms") the residuals are linear in. Rows with equal `a_i` merge into a
//!    mean and a within-cell sum of squares, and any set of rows over few atoms is replaced by
//!    the triangular factor of its QR decomposition. `N` observations therefore cost as much as
//!    the number of distinct cells or atoms, not `N`. The factor is applied as `|R z + q|^2`, so
//!    the reduction does not square the condition number the way a Gram matrix would.
//! 2. **Batched reverse mode.** Everything else becomes one hash-consed program over all factors,
//!    grouped into batches of equal operations that run as array loops (`program.rs`).
//!
//! The result equals [`FactorGraph::eval_log_density`] up to rounding, additive constants
//! included. Graphs with parts the compiler does not cover are refused as a whole, never
//! approximated.

use std::collections::{BTreeMap, HashMap, HashSet};

use numenomics_core::simd;
use numenomics_core::vmath::{self, Operand};

use crate::array_map::{ArrayMap, CmpOp, CondBranch, ConstMatrix};
use crate::fused_mlp::{DenseHead, FusedDenseMlp};
use crate::graph::{
    BinOp, CondBranchFactorSpec, Expr, FactorGraph, FactorKind, LinearGaussianSpec, LocalTape,
    NoiseKind, OffsetKind, SlotSource, TNode, UnOp,
};
use crate::planner::gaussian::FastEval;
use crate::program::{
    HvpScratch, Index, Program, ProgramBuilder, ProgramScratch, Row, arrange, node_id,
};
use crate::schema::{SupportConstraint, VarType};
use numenomics_core::special::{self, HALF_LN_2PI};

#[path = "compiled_density_4wide.rs"]
mod lockstep4;
pub use lockstep4::DensityScratch4Wide;

/// Largest number of atoms for which rows are reduced by a dense QR decomposition.
const MAX_QR_ATOMS: usize = 512;
/// Largest number of atoms per row for which rows of equal width run side by side.
const MAX_COLUMN_WIDTH: usize = 4;
/// Scale bounds `[FAST_PATH_SIGMA_MIN, FAST_PATH_SIGMA_MAX]` within which `sigma^2` and
/// `1 / sigma^2` are strictly normal (`[1e-200, 1e200]`) and unscaled residual squares `res^2`
/// cannot suffer subnormal loss or underflow for any `|z| >= 1e-50`. Outside this range (or if
/// unscaled `rss` overflows), Gaussian accumulation switches to standardized `z = res / sigma`.
const FAST_PATH_SIGMA_MIN: f64 = 1e-100;
const FAST_PATH_SIGMA_MAX: f64 = 1e100;

/// Zero-allocation slice-backed [`SlotSource`] over constrained slots in [`ProgramScratch::vals`].
struct SliceSlotSource<'a> {
    slots: &'a [f64],
}

impl SlotSource<f64> for SliceSlotSource<'_> {
    #[inline]
    fn slot(&self, s: usize) -> f64 {
        self.slots[s]
    }

    #[inline]
    fn disc(&self, _s: usize) -> i64 {
        0
    }
}

/// Domain of scales, rates, shapes and positive outcomes.
const POSITIVE: (f64, f64) = (0.0, f64::INFINITY);

/// Elementwise map from an unconstrained coordinate to its constrained slot.
#[derive(Clone, Copy, Debug)]
enum Transform {
    Lower(f64),
    Upper(f64),
    Bounded { lo: f64, width: f64 },
}

impl Transform {
    /// Closed interval of the constrained values.
    fn range(self) -> (f64, f64) {
        match self {
            Self::Lower(lo) => (lo, f64::INFINITY),
            Self::Upper(hi) => (f64::NEG_INFINITY, hi),
            Self::Bounded { lo, width } => (lo, lo + width),
        }
    }

    /// `(x, dx/dy, d^2x/dy^2, ln|dx/dy|, d ln|dx/dy| / dy, d^2 ln|dx/dy| / dy^2)`.
    #[inline]
    fn apply_hvp(self, y: f64) -> (f64, f64, f64, f64, f64, f64) {
        match self {
            Self::Lower(lo) => {
                let e = y.exp();
                (e + lo, e, e, y, 1.0, 0.0)
            }
            Self::Upper(hi) => {
                let e = y.exp();
                (hi - e, -e, -e, y, 1.0, 0.0)
            }
            Self::Bounded { lo, width } => {
                let (s, sm) = (special::sigmoid(y), special::sigmoid(-y));
                let s_sm = s * sm;
                let lj = width.ln() - special::softplus(-y) - special::softplus(y);
                let dx = width * s_sm;
                let d2x = dx * (sm - s);
                (s * width + lo, dx, d2x, lj, sm - s, -2.0 * s_sm)
            }
        }
    }

    /// `(x, dx/dy, ln|dx/dy|, d ln|dx/dy| / dy)`.
    #[inline]
    fn apply(self, y: f64) -> (f64, f64, f64, f64) {
        match self {
            Self::Lower(lo) => {
                let e = y.exp();
                (e + lo, e, y, 1.0)
            }
            Self::Upper(hi) => {
                let e = y.exp();
                (hi - e, -e, y, 1.0)
            }
            Self::Bounded { lo, width } => {
                let (s, sm) = (special::sigmoid(y), special::sigmoid(-y));
                let lj = width.ln() - special::softplus(-y) - special::softplus(y);
                (s * width + lo, width * s * sm, lj, sm - s)
            }
        }
    }
}

/// `n` coefficients, stored once if they are all equal.
#[derive(Clone, Debug)]
enum Coefs {
    Same(f64),
    Each(Vec<f64>),
}

impl Coefs {
    #[allow(clippy::float_cmp)] // Only exactly equal coefficients share storage.
    fn new(k: Vec<f64>) -> Self {
        if k.windows(2).all(|w| w[0] == w[1]) {
            Self::Same(k.first().copied().unwrap_or(0.0))
        } else {
            Self::Each(k)
        }
    }

    fn operand(&self) -> Operand<'_> {
        match self {
            Self::Same(k) => Operand::Same(*k),
            Self::Each(k) => Operand::Slice(k),
        }
    }
}

/// `sum_i coef_i z_i` over `n` atoms.
#[derive(Clone, Debug)]
struct LinearTerms {
    n: usize,
    atoms: Index,
    coefs: Coefs,
}

/// `n` residuals `c_i + sum_j coef_ij z_ij` with the same few atoms each, stored by column.
#[derive(Clone, Debug)]
struct ColumnRows {
    c: Vec<f64>,
    columns: Vec<(Index, Coefs)>,
}

/// One residual `c + sum_j coef_j z_j` over many atoms.
#[derive(Clone, Debug)]
struct WideRow {
    c: f64,
    atoms: Index,
    coefs: Vec<f64>,
}

/// Residuals `q + R z` over a dense set of atoms, `R` upper triangular (row-major `p x p`).
#[derive(Clone, Debug)]
struct DenseRows {
    atoms: Index,
    r: Vec<f64>,
    q: Vec<f64>,
}

/// `-n ln sigma - (res_0^2 + |residuals|^2) / (2 sigma^2)`; `sigma = 1` without a scale node.
#[derive(Clone, Debug)]
struct Gaussian {
    sigma: Option<u32>,
    /// `ln(sigma)` lowered through `ProgramBuilder` (folding `ln(exp(z)) -> z` so scale
    /// adjoints accumulate directly as `z_sq - n` without dividing by subnormal `sigma`).
    log_sigma: Option<u32>,
    n: f64,
    /// Pre-squared constant residual norm (`res_0^2`) for the normal-scale hot path.
    rss_0: f64,
    /// Un-squared constant residual Euclidean norm `||r_0||_2` preserved without underflow.
    res_0: f64,
    narrow: Vec<ColumnRows>,
    wide: Vec<WideRow>,
    dense: Vec<DenseRows>,
}

/// Size of a compiled program next to its source graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompiledDensityStats {
    /// Factors in the source graph.
    pub factors: usize,
    /// Scalar operations evaluated per call.
    pub operations: usize,
    /// Gaussian residual rows before reduction.
    pub gaussian_rows: usize,
    /// Gaussian residual rows evaluated per call.
    pub reduced_rows: usize,
}

/// Summary of conditional-branch compilation (`CondBranch` / `CondBranchBatch` /
/// `SelectBatch`) inside a [`CompiledDensity`], including capture counts and sub-program
/// operation counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CondBranchSummary {
    /// Number of fused `CondBranchBatch` operations.
    pub batch_count: usize,
    /// Maximum lane count across all `CondBranchBatch` operations.
    pub max_batch_lanes: usize,
    /// Number of unfused scalar `CondBranch` operations.
    pub scalar_count: usize,
    /// Maximum number of captured values across all `CondBranch` and `CondBranchBatch` ops.
    pub max_captured: usize,
    /// Total scalar operations inside all `then` and `else` branch sub-programs.
    pub total_branch_operations: usize,
    /// Number of lane-vectorized straight-line `SelectBatch` operations.
    pub select_batch_count: usize,
    /// Maximum lane count across all `SelectBatch` operations.
    pub max_select_lanes: usize,
}

/// Reusable buffers of [`CompiledDensity`]; one per thread. A buffer fits any density.
#[derive(Clone, Debug, Default)]
pub struct DensityScratch {
    program: ProgramScratch,
    /// Cached `(dx/dy, d ln|dx/dy| / dy)` for each entry of `CompiledDensity::transforms`.
    transform_derivs: Vec<(f64, f64)>,
    /// Lazily allocated forward-over-reverse HVP buffers.
    hvp: HvpScratch,
    /// Cached `(dx/dy, d^2x/dy^2, d^2 ln|dx/dy| / dy^2)` for HVP transform chain rule.
    hvp_transform_derivs: Vec<(f64, f64, f64)>,
}

/// Failure mode of [`CompiledDensity::objective_hvp`].
enum HvpObjectiveErr {
    /// Point lies genuinely outside support (`sigma <= 0` or non-finite).
    OutsideSupport,
    /// Primal log-density may be finite via scaled evaluation, but exact HVP overflowed/underflowed.
    Unavailable,
}

/// Classification of [`CompiledDensity::objective_checked`].
enum ObjectiveResult {
    /// Finite objective value.
    Finite(f64),
    /// Point lies genuinely outside support (e.g. Gaussian scale `sigma <= 0` or non-finite).
    OutsideSupport,
    /// All inputs and Gaussian scales were valid positive-finite, yet the compiled objective
    /// produced a non-finite result (e.g. intermediate numerical overflow).
    NonFinite,
}

/// Internal step outcome of [`CompiledDensity::objective_inner`].
enum ObjectiveOutcome {
    Done(ObjectiveResult),
    /// Fast unscaled Gaussian path overflowed `rss` with a finite positive `sigma`; caller must
    /// clear adjoints (when `GRAD`) and re-run with `FORCE_SCALED = true`.
    RetryScaled,
}

/// Compiled log-density over unconstrained coordinates. See the [module docs](self).
#[derive(Clone, Debug)]
pub struct CompiledDensity {
    dim: usize,
    /// Slots in coordinate order (`slot == coordinate`), overwritten for constrained ones.
    transforms: Vec<(u32, Transform)>,
    program: Program,
    linear: Vec<LinearTerms>,
    gaussians: Vec<Gaussian>,
    offset: f64,
    stats: CompiledDensityStats,
}

impl CompiledDensity {
    /// Compile `graph`.
    ///
    /// # Errors
    /// Returns the reason if some variable type or factor kind is not covered. The graph must
    /// then be evaluated by other means.
    pub fn compile(graph: &FactorGraph) -> Result<Self, String> {
        let mut b = DensityBuilder::new(graph)?;
        for f in graph.factors() {
            // Slots equal coordinates here, checked by `elementwise_transforms`.
            let map = b.program.import(&f.tape)?;
            let args: Vec<u32> = f.args.iter().map(|&a| map[a as usize]).collect();
            b.factor(&f.kind, &args)
                .map_err(|e| format!("factor `{}`: {e}", f.label))?;
        }
        b.finish()
    }

    /// Compile all non-[`FactorKind::GaussianMarginal`] factors (together with all elementwise
    /// parameter transforms and log-Jacobians) into a [`CompiledDensity`].
    ///
    /// Used by Stage-0 reduced-graph evaluation to execute every non-marginal factor in batched
    /// SIMD while dispatching each [`FactorKind::GaussianMarginal`] directly to its precompiled
    /// fast path with zero per-call heap allocation.
    ///
    /// # Errors
    /// Returns the reason if any variable transform or non-marginal factor kind is not covered.
    pub fn compile_non_gaussian_marginals(graph: &FactorGraph) -> Result<Self, String> {
        let mut b = DensityBuilder::new(graph)?;
        for f in graph.factors() {
            if matches!(f.kind, FactorKind::GaussianMarginal(_)) {
                continue;
            }
            let map = b.program.import(&f.tape)?;
            let args: Vec<u32> = f.args.iter().map(|&a| map[a as usize]).collect();
            b.factor(&f.kind, &args)
                .map_err(|e| format!("factor `{}`: {e}", f.label))?;
        }
        b.finish()
    }

    /// Number of unconstrained coordinates.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Program size.
    #[must_use]
    pub const fn stats(&self) -> CompiledDensityStats {
        self.stats
    }

    /// Total value slots in the compiled straight-line program.
    #[must_use]
    pub const fn program_n_vals(&self) -> usize {
        self.program.n_vals()
    }

    /// Summary of conditional branch fusion, captures, and branch sub-program sizes.
    #[must_use]
    pub fn cond_branch_summary(&self) -> CondBranchSummary {
        self.program.cond_branch_summary()
    }

    /// Deterministic 64-bit content-only structural fingerprint of this [`CompiledDensity`]
    /// (zero pointer-address hashing, independent of runtime [`Program`] IDs).
    ///
    /// Uses exhaustive destructuring so adding any future semantic field fails compilation
    /// until accounted for here.
    #[must_use]
    pub fn structural_fingerprint(&self) -> u64 {
        use crate::program::fnv_mix_u64;
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        let Self {
            dim,
            transforms,
            program,
            linear,
            gaussians,
            offset,
            stats,
        } = self;
        fnv_mix_u64(&mut h, *dim as u64);
        fnv_mix_u64(&mut h, transforms.len() as u64);
        for &(slot, tr) in transforms {
            fnv_mix_u64(&mut h, u64::from(slot));
            match tr {
                Transform::Lower(lo) => {
                    fnv_mix_u64(&mut h, 1);
                    fnv_mix_u64(&mut h, lo.to_bits());
                }
                Transform::Upper(hi) => {
                    fnv_mix_u64(&mut h, 2);
                    fnv_mix_u64(&mut h, hi.to_bits());
                }
                Transform::Bounded { lo, width } => {
                    fnv_mix_u64(&mut h, 3);
                    fnv_mix_u64(&mut h, lo.to_bits());
                    fnv_mix_u64(&mut h, width.to_bits());
                }
            }
        }
        program.mix_fingerprint(&mut h);
        let mix_coefs = |h: &mut u64, coefs: &Coefs| match coefs {
            Coefs::Same(k) => {
                fnv_mix_u64(h, 1);
                fnv_mix_u64(h, k.to_bits());
            }
            Coefs::Each(ks) => {
                fnv_mix_u64(h, 2);
                fnv_mix_u64(h, ks.len() as u64);
                for &k in ks {
                    fnv_mix_u64(h, k.to_bits());
                }
            }
        };
        fnv_mix_u64(&mut h, linear.len() as u64);
        for lin in linear {
            let LinearTerms { n, atoms, coefs } = lin;
            fnv_mix_u64(&mut h, *n as u64);
            atoms.mix_fingerprint(&mut h);
            mix_coefs(&mut h, coefs);
        }
        fnv_mix_u64(&mut h, gaussians.len() as u64);
        for g in gaussians {
            let Gaussian {
                sigma,
                log_sigma,
                n,
                rss_0,
                res_0,
                narrow,
                wide,
                dense,
            } = g;
            fnv_mix_u64(&mut h, sigma.map_or(u64::MAX, u64::from));
            fnv_mix_u64(&mut h, log_sigma.map_or(u64::MAX, u64::from));
            fnv_mix_u64(&mut h, n.to_bits());
            fnv_mix_u64(&mut h, rss_0.to_bits());
            fnv_mix_u64(&mut h, res_0.to_bits());
            fnv_mix_u64(&mut h, narrow.len() as u64);
            for cr in narrow {
                let ColumnRows { c, columns } = cr;
                fnv_mix_u64(&mut h, c.len() as u64);
                for &v in c {
                    fnv_mix_u64(&mut h, v.to_bits());
                }
                fnv_mix_u64(&mut h, columns.len() as u64);
                for (idx, coefs) in columns {
                    idx.mix_fingerprint(&mut h);
                    mix_coefs(&mut h, coefs);
                }
            }
            fnv_mix_u64(&mut h, wide.len() as u64);
            for wr in wide {
                let WideRow { c, atoms, coefs } = wr;
                fnv_mix_u64(&mut h, c.to_bits());
                atoms.mix_fingerprint(&mut h);
                fnv_mix_u64(&mut h, coefs.len() as u64);
                for &k in coefs {
                    fnv_mix_u64(&mut h, k.to_bits());
                }
            }
            fnv_mix_u64(&mut h, dense.len() as u64);
            for dr in dense {
                let DenseRows { atoms, r, q } = dr;
                atoms.mix_fingerprint(&mut h);
                fnv_mix_u64(&mut h, r.len() as u64);
                for &v in r {
                    fnv_mix_u64(&mut h, v.to_bits());
                }
                fnv_mix_u64(&mut h, q.len() as u64);
                for &v in q {
                    fnv_mix_u64(&mut h, v.to_bits());
                }
            }
        }
        fnv_mix_u64(&mut h, offset.to_bits());
        let CompiledDensityStats {
            factors,
            operations,
            gaussian_rows,
            reduced_rows,
        } = *stats;
        fnv_mix_u64(&mut h, factors as u64);
        fnv_mix_u64(&mut h, operations as u64);
        fnv_mix_u64(&mut h, gaussian_rows as u64);
        fnv_mix_u64(&mut h, reduced_rows as u64);
        h
    }

    /// Returns any fail-closed circulant GP fault recorded during the last evaluation:
    /// - `Some(NonPsdEmbedding)` (flag `1`) when fixed `M` loses strict PSD at sampled `(alpha, rho)`;
    /// - `Some(InvalidHyperparams)` (flag `2`) on finite hyperparameter kernel overflow (e.g. `alpha^2`
    ///   overflowing `f64::MAX`, mapped to `FaultKind::DomainError`);
    /// - `None` when `alpha <= 0`, `rho <= 0`, or non-finite inputs record flag `3` (`OutsideSupport`)
    ///   or when evaluation succeeded cleanly (flag `0`).
    #[must_use]
    pub fn circulant_fault(
        &self,
        scratch: &DensityScratch,
    ) -> Option<crate::array_map::CirculantFaultKind> {
        self.program.circulant_fault(&scratch.program.aux)
    }

    /// Log-density at `theta`; `-inf` outside the support or where it is not finite.
    ///
    /// # Panics
    /// Panics if `theta.len() != dim()`.
    #[must_use]
    pub fn log_density(&self, theta: &[f64], scratch: &mut DensityScratch) -> f64 {
        assert_eq!(theta.len(), self.dim);
        if !simd::all_finite(theta) {
            return f64::NEG_INFINITY;
        }
        let lj = self.forward::<false>(theta, scratch);
        match self.objective_checked::<false>(lj, scratch) {
            ObjectiveResult::Finite(lp) => lp,
            ObjectiveResult::OutsideSupport | ObjectiveResult::NonFinite => f64::NEG_INFINITY,
        }
    }

    /// Log-density and gradient at `theta`. Where the value or the gradient is not finite the
    /// result is `-inf` with a zero gradient.
    ///
    /// # Panics
    /// Panics if `theta` or `grad` do not have length `dim()`.
    pub fn log_density_grad(
        &self,
        theta: &[f64],
        grad: &mut [f64],
        scratch: &mut DensityScratch,
    ) -> f64 {
        assert_eq!(theta.len(), self.dim);
        assert_eq!(grad.len(), self.dim);
        if !simd::all_finite(theta) {
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        }
        let lj = self.forward::<true>(theta, scratch);
        self.program.clear_adjoints(&mut scratch.program);
        let value = match self.objective_checked::<true>(lj, scratch) {
            ObjectiveResult::Finite(lp) => lp,
            ObjectiveResult::OutsideSupport | ObjectiveResult::NonFinite => {
                grad.fill(0.0);
                return f64::NEG_INFINITY;
            }
        };
        self.program.reverse(&mut scratch.program);
        grad.copy_from_slice(&scratch.program.adj[..self.dim]);
        for (&(c, _), &(dx, dlj)) in self.transforms.iter().zip(&scratch.transform_derivs) {
            let c = c as usize;
            grad[c] = grad[c] * dx + dlj;
        }
        if simd::all_finite(grad) {
            value
        } else {
            grad.fill(0.0);
            f64::NEG_INFINITY
        }
    }

    /// Evaluate the combined log-density of this compiled non-marginal density plus the
    /// [`FactorKind::GaussianMarginal`] factors at `gm_indices` in `red`.
    ///
    /// Returns `None` if any marginal factor has no compiled fast path, requests a fail-closed
    /// fallback (e.g., `#391` Schur SPD cancellation), or raises an evaluation error, or if the
    /// compiled non-marginal part overflows while all inputs and scales are valid positive-finite;
    /// the caller must then fall back to [`FactorGraph::eval_log_density`].
    #[must_use]
    pub fn eval_log_density_with_gaussian_marginals(
        &self,
        red: &FactorGraph,
        gm_indices: &[usize],
        theta: &[f64],
        scratch: &mut DensityScratch,
    ) -> Option<f64> {
        if theta.len() != self.dim
            || red.dim() != self.dim
            || red.n_discrete() != 0
            || red.n_slots() != self.dim
        {
            return None;
        }
        if !simd::all_finite(theta) {
            return Some(f64::NEG_INFINITY);
        }
        let lj = self.forward::<false>(theta, scratch);
        let mut lp = match self.objective_checked::<false>(lj, scratch) {
            ObjectiveResult::Finite(v) => v,
            ObjectiveResult::OutsideSupport => return Some(f64::NEG_INFINITY),
            ObjectiveResult::NonFinite => return None,
        };
        let src = SliceSlotSource {
            slots: &scratch.program.vals[..self.dim],
        };
        for &fi in gm_indices {
            let fp = red.gaussian_fast_path(fi)?;
            match fp.eval_val_f64(&src).ok()? {
                FastEval::Ok(v) => {
                    if !v.is_finite() {
                        return Some(f64::NEG_INFINITY);
                    }
                    lp += v;
                }
                FastEval::Fallback => return None,
            }
        }
        lp.is_finite().then_some(lp)
    }

    /// Evaluate the combined log-density and exact gradient of this compiled non-marginal density
    /// plus the [`FactorKind::GaussianMarginal`] factors at `gm_indices` in `red`, with zero
    /// per-evaluation heap allocation.
    ///
    /// Returns `None` if any marginal factor has no compiled fast path, requests a fail-closed
    /// fallback (e.g., `#391` Schur SPD cancellation), or raises an evaluation error, or if the
    /// compiled non-marginal part overflows while all inputs and scales are valid positive-finite;
    /// the caller must then fall back to [`FactorGraph::eval_log_density_grad`].
    pub fn eval_log_density_grad_with_gaussian_marginals(
        &self,
        red: &FactorGraph,
        gm_indices: &[usize],
        theta: &[f64],
        grad: &mut [f64],
        scratch: &mut DensityScratch,
    ) -> Option<f64> {
        if theta.len() != self.dim
            || grad.len() != self.dim
            || red.dim() != self.dim
            || red.n_discrete() != 0
            || red.n_slots() != self.dim
        {
            return None;
        }
        if !simd::all_finite(theta) {
            grad.fill(0.0);
            return Some(f64::NEG_INFINITY);
        }
        let lj = self.forward::<true>(theta, scratch);
        self.program.clear_adjoints(&mut scratch.program);
        let mut lp = match self.objective_checked::<true>(lj, scratch) {
            ObjectiveResult::Finite(v) => v,
            ObjectiveResult::OutsideSupport => {
                grad.fill(0.0);
                return Some(f64::NEG_INFINITY);
            }
            ObjectiveResult::NonFinite => {
                grad.fill(0.0);
                return None;
            }
        };
        self.program.reverse(&mut scratch.program);
        {
            let ProgramScratch { vals, adj, .. } = &mut scratch.program;
            let src = SliceSlotSource {
                slots: &vals[..self.dim],
            };
            let slot_adj = &mut adj[..self.dim];
            for &fi in gm_indices {
                let fp = red.gaussian_fast_path(fi)?;
                match fp.eval_val_grad_into(&src, slot_adj).ok()? {
                    FastEval::Ok(v) => {
                        if !v.is_finite() {
                            grad.fill(0.0);
                            return Some(f64::NEG_INFINITY);
                        }
                        lp += v;
                    }
                    FastEval::Fallback => {
                        grad.fill(0.0);
                        return None;
                    }
                }
            }
        }
        grad.copy_from_slice(&scratch.program.adj[..self.dim]);
        for (&(c, _), &(dx, dlj)) in self.transforms.iter().zip(&scratch.transform_derivs) {
            let c = c as usize;
            grad[c] = grad[c] * dx + dlj;
        }
        if lp.is_finite() && simd::all_finite(grad) {
            Some(lp)
        } else {
            grad.fill(0.0);
            None
        }
    }

    /// Returns `true` iff [`Self::log_density_hvp`] is supported for this compiled density.
    #[must_use]
    pub fn supports_hvp(&self) -> bool {
        self.program.supports_hvp()
    }

    /// Exact forward-over-reverse log-density and Hessian-vector product `(log p(theta), H(theta) v)`.
    ///
    /// Returns `None` when the program contains an array kernel without second-order AD support
    /// (such as `Cholesky`, `Eigen`, or `Rk45`). Where the value or HVP is not finite, fills `hvp`
    /// with zeros and returns `Some(f64::NEG_INFINITY)`.
    ///
    /// # Panics
    /// Panics if `theta`, `v`, or `hvp` do not have length `dim()`.
    pub fn log_density_hvp(
        &self,
        theta: &[f64],
        v: &[f64],
        hvp: &mut [f64],
        scratch: &mut DensityScratch,
    ) -> Option<f64> {
        assert_eq!(theta.len(), self.dim);
        assert_eq!(v.len(), self.dim);
        assert_eq!(hvp.len(), self.dim);
        if !self.program.supports_hvp() {
            return None;
        }
        if !simd::all_finite(theta) || !simd::all_finite(v) {
            hvp.fill(0.0);
            return Some(f64::NEG_INFINITY);
        }
        let lj = self.forward_hvp(theta, v, scratch);
        self.program.clear_hvp_adjoints(&mut scratch.hvp);
        let value = match self.objective_hvp(lj, scratch) {
            Ok(lp) => finite_or_rejected(lp),
            Err(HvpObjectiveErr::OutsideSupport) => {
                hvp.fill(0.0);
                return Some(f64::NEG_INFINITY);
            }
            Err(HvpObjectiveErr::Unavailable) => {
                hvp.fill(0.0);
                return None;
            }
        };
        if value == f64::NEG_INFINITY {
            hvp.fill(0.0);
            return Some(f64::NEG_INFINITY);
        }
        self.program.reverse_hvp(&mut scratch.hvp);
        hvp.copy_from_slice(&scratch.hvp.d_adj[..self.dim]);
        for (&(c, _), &(dx, d2x, d2lj)) in self.transforms.iter().zip(&scratch.hvp_transform_derivs)
        {
            let c = c as usize;
            hvp[c] = scratch.hvp.d_adj[c] * dx + scratch.hvp.adj[c] * d2x * v[c] + d2lj * v[c];
        }
        if simd::all_finite(hvp) {
            Some(value)
        } else {
            // Primal log-density is finite, so never falsely report `OutsideSupport`;
            // return `None` so callers fall back cleanly to finite-difference HVPs.
            hvp.fill(0.0);
            None
        }
    }

    fn forward_hvp(&self, theta: &[f64], v: &[f64], scratch: &mut DensityScratch) -> f64 {
        let mut lj = 0.0;
        let derivs = &mut scratch.hvp_transform_derivs;
        derivs.clear();
        derivs.reserve(self.transforms.len());
        self.program
            .forward_hvp(&mut scratch.hvp, |slots, d_slots| {
                slots.copy_from_slice(theta);
                d_slots.copy_from_slice(v);
                for &(c, t) in &self.transforms {
                    let ci = c as usize;
                    let (x, dx, d2x, l, _, d2lj) = t.apply_hvp(theta[ci]);
                    slots[ci] = x;
                    d_slots[ci] = dx * v[ci];
                    lj += l;
                    derivs.push((dx, d2x, d2lj));
                }
            });
        lj
    }

    fn objective_hvp(&self, lj: f64, scratch: &mut DensityScratch) -> Result<f64, HvpObjectiveErr> {
        let HvpScratch {
            vals,
            d_vals,
            adj,
            d_adj,
            ..
        } = &mut scratch.hvp;
        let mut lp = self.offset + lj;
        let mut ta = Vec::new();
        let mut tb = Vec::new();
        let mut tc = Vec::new();
        let mut td = Vec::new();
        for t in &self.linear {
            let k = t.coefs.operand();
            lp += vmath::sum_product(t.atoms.slice(vals, t.n, &mut ta), k);
            ta.clear();
            ta.resize(t.n, 1.0);
            t.atoms.scatter_add(adj, &ta, k);
        }
        for g in &self.gaussians {
            let (sigma, d_sigma) = g
                .sigma
                .map_or((1.0, 0.0), |s| (vals[s as usize], d_vals[s as usize]));
            if !(sigma > 0.0 && sigma.is_finite()) {
                return Err(HvpObjectiveErr::OutsideSupport);
            }
            let sigma_in_fast_range =
                g.sigma.is_none() || (FAST_PATH_SIGMA_MIN..=FAST_PATH_SIGMA_MAX).contains(&sigma);
            let rss_0_ok = g.res_0 == 0.0 || (g.rss_0 >= f64::MIN_POSITIVE && g.rss_0.is_finite());
            if !(sigma_in_fast_range && rss_0_ok) {
                return Err(HvpObjectiveErr::Unavailable);
            }
            let prec = 1.0 / (sigma * sigma);
            let d_prec = -2.0 * prec * d_sigma / sigma;
            if !d_prec.is_finite() {
                return Err(HvpObjectiveErr::Unavailable);
            }
            let mut rss = g.rss_0;
            let mut d_rss = 0.0;
            for rows in &g.narrow {
                let (r, dr) = rows.accumulate_hvp(
                    prec, d_prec, vals, d_vals, adj, d_adj, &mut ta, &mut tb, &mut tc, &mut td,
                );
                rss += r;
                d_rss += dr;
            }
            for row in &g.wide {
                let z = row.atoms.slice(vals, row.coefs.len(), &mut ta);
                let dz = row.atoms.slice(d_vals, row.coefs.len(), &mut tb);
                let res = row.c + simd::dot(&row.coefs, z);
                let d_res = simd::dot(&row.coefs, dz);
                rss += res * res;
                d_rss += 2.0 * res * d_res;
                row.atoms
                    .scatter_add(adj, &row.coefs, Operand::Same(-prec * res));
                row.atoms.scatter_add(
                    d_adj,
                    &row.coefs,
                    Operand::Same(-(d_prec * res + prec * d_res)),
                );
            }
            for d in &g.dense {
                let (r, dr) = d.accumulate_hvp(
                    prec, d_prec, vals, d_vals, adj, d_adj, &mut ta, &mut tb, &mut tc, &mut td,
                );
                rss += r;
                d_rss += dr;
            }
            if g.sigma.is_some() && (!rss.is_finite() || !d_rss.is_finite()) {
                return Err(HvpObjectiveErr::Unavailable);
            }
            lp -= 0.5 * prec * rss;
            if let Some(s) = g.sigma {
                lp -= g.n * sigma.ln();
                let num = prec * rss - g.n;
                let d_num = d_prec * rss + prec * d_rss;
                let g_sig = num / sigma;
                let dg_sig = (d_num * sigma - num * d_sigma) / (sigma * sigma);
                if !g_sig.is_finite() || !dg_sig.is_finite() {
                    return Err(HvpObjectiveErr::Unavailable);
                }
                adj[s as usize] += g_sig;
                d_adj[s as usize] += dg_sig;
            }
        }
        Ok(lp)
    }

    /// Run the program at `theta`; returns the log-Jacobian.
    ///
    /// When `GRAD` is `true`, caches `(dx/dy, d ln|dx/dy| / dy)` for every constrained
    /// coordinate so the reverse pass reuses them without re-evaluating the transforms.
    fn forward<const GRAD: bool>(&self, theta: &[f64], scratch: &mut DensityScratch) -> f64 {
        assert_eq!(theta.len(), self.dim);
        let mut lj = 0.0;
        let derivs = &mut scratch.transform_derivs;
        if GRAD {
            derivs.clear();
            derivs.reserve(self.transforms.len());
        }
        self.program
            .forward_mode::<GRAD>(&mut scratch.program, |slots| {
                slots.copy_from_slice(theta);
                for &(c, t) in &self.transforms {
                    let (x, dx, l, dlj) = t.apply(theta[c as usize]);
                    slots[c as usize] = x;
                    lj += l;
                    if GRAD {
                        derivs.push((dx, dlj));
                    }
                }
            });
        lj
    }

    /// Sum the objective from the forward values; with `GRAD`, seed the adjoints.
    ///
    /// Runs the zero-overhead unscaled Gaussian hot path when `sigma` lies in
    /// `[FAST_PATH_SIGMA_MIN, FAST_PATH_SIGMA_MAX]` and `rss_0` is normal, automatically
    /// retrying on the standardized `z = res / sigma` path if intermediate `rss` overflows.
    fn objective_checked<const GRAD: bool>(
        &self,
        lj: f64,
        scratch: &mut DensityScratch,
    ) -> ObjectiveResult {
        match self.objective_inner::<GRAD, false>(lj, scratch) {
            ObjectiveOutcome::Done(res) => res,
            ObjectiveOutcome::RetryScaled => {
                if GRAD {
                    self.program.clear_adjoints(&mut scratch.program);
                }
                match self.objective_inner::<GRAD, true>(lj, scratch) {
                    ObjectiveOutcome::Done(res) => res,
                    ObjectiveOutcome::RetryScaled => ObjectiveResult::NonFinite,
                }
            }
        }
    }

    fn objective_inner<const GRAD: bool, const FORCE_SCALED: bool>(
        &self,
        lj: f64,
        scratch: &mut DensityScratch,
    ) -> ObjectiveOutcome {
        let ProgramScratch {
            vals,
            aux,
            adj,
            ta,
            tb,
            ..
        } = &mut scratch.program;
        let mut lp = self.offset + lj;
        for t in &self.linear {
            let k = t.coefs.operand();
            lp += vmath::sum_product(t.atoms.slice(vals, t.n, ta), k);
            if GRAD {
                ta.clear();
                ta.resize(t.n, 1.0);
                t.atoms.scatter_add(adj, ta, k);
            }
        }
        if !lp.is_finite() && self.program.has_failed_pos_finite_guard(vals, aux) {
            return ObjectiveOutcome::Done(ObjectiveResult::OutsideSupport);
        }
        for g in &self.gaussians {
            let sigma = g.sigma.map_or(1.0, |s| vals[s as usize]);
            if !(sigma > 0.0 && sigma.is_finite()) {
                return ObjectiveOutcome::Done(ObjectiveResult::OutsideSupport);
            }
            let rss_0_ok = g.res_0 == 0.0 || (g.rss_0 >= f64::MIN_POSITIVE && g.rss_0.is_finite());
            let use_fast = if g.sigma.is_some() {
                !FORCE_SCALED
                    && (FAST_PATH_SIGMA_MIN..=FAST_PATH_SIGMA_MAX).contains(&sigma)
                    && rss_0_ok
            } else {
                rss_0_ok
            };
            if use_fast {
                let prec = 1.0 / (sigma * sigma);
                let mut rss = g.rss_0;
                for rows in &g.narrow {
                    rss += rows.accumulate::<GRAD>(prec, vals, adj, ta, tb);
                }
                for row in &g.wide {
                    match &row.atoms {
                        Index::List(ids) => {
                            let mut dot = 0.0_f64;
                            for (&id, &coef) in ids.iter().zip(&row.coefs) {
                                dot += coef * vals[id as usize];
                            }
                            let res = row.c + dot;
                            rss += res * res;
                            if GRAD {
                                let scale = -prec * res;
                                for (&id, &coef) in ids.iter().zip(&row.coefs) {
                                    adj[id as usize] += coef * scale;
                                }
                            }
                        }
                        Index::Run(s) => {
                            let len = row.coefs.len();
                            let z = &vals[*s..*s + len];
                            let res = row.c + simd::dot(&row.coefs, z);
                            rss += res * res;
                            if GRAD {
                                simd::axpy(&mut adj[*s..*s + len], -prec * res, &row.coefs);
                            }
                        }
                        Index::Same(i) => {
                            let sum_c: f64 = row.coefs.iter().sum();
                            let res = row.c + sum_c * vals[*i];
                            rss += res * res;
                            if GRAD {
                                adj[*i] += sum_c * (-prec * res);
                            }
                        }
                    }
                }
                for d in &g.dense {
                    rss += d.accumulate::<GRAD>(prec, vals, adj, ta, tb);
                }
                if g.sigma.is_some() && !rss.is_finite() {
                    return ObjectiveOutcome::RetryScaled;
                }
                lp -= 0.5 * prec * rss;
                if let Some(s) = g.sigma {
                    lp -= g.n * sigma.ln();
                    if GRAD {
                        let d_sigma = (prec * rss - g.n) / sigma;
                        if d_sigma.is_finite() {
                            adj[s as usize] += d_sigma;
                        } else if let Some(ls) = g.log_sigma {
                            adj[ls as usize] += prec * rss - g.n;
                        }
                    }
                }
            } else {
                // Standardized path (`z = res / sigma` before squaring): prevents intermediate
                // `res^2` / `sigma^2` overflow and underflow while `sigma` is finite and positive,
                // and accumulates `z_sq - n` directly onto `log_sigma` (`ln(exp(z)) -> z`) so
                // subnormal `1/sigma` never overflows the adjoint.
                let mut z_sq = if g.res_0 == 0.0 {
                    0.0
                } else {
                    let z0 = g.res_0 / sigma;
                    z0 * z0
                };
                for rows in &g.narrow {
                    z_sq += rows.accumulate_scaled::<GRAD>(sigma, vals, adj, ta, tb);
                }
                for row in &g.wide {
                    let z = row.atoms.slice(vals, row.coefs.len(), ta);
                    let res = (row.c + simd::dot(&row.coefs, z)) / sigma;
                    z_sq += res * res;
                    if GRAD {
                        let g_res = if res == 0.0 { 0.0 } else { -res / sigma };
                        row.atoms.scatter_add(adj, &row.coefs, Operand::Same(g_res));
                    }
                }
                for d in &g.dense {
                    z_sq += d.accumulate_scaled::<GRAD>(sigma, vals, adj, ta, tb);
                }
                lp -= 0.5 * z_sq;
                if let Some(ls) = g.log_sigma {
                    lp -= g.n * vals[ls as usize];
                    if GRAD {
                        adj[ls as usize] += z_sq - g.n;
                    }
                }
            }
        }
        ObjectiveOutcome::Done(if lp.is_finite() {
            ObjectiveResult::Finite(lp)
        } else if self.program.has_failed_pos_finite_guard(vals, aux) {
            ObjectiveResult::OutsideSupport
        } else {
            ObjectiveResult::NonFinite
        })
    }
}

impl ColumnRows {
    /// Returns the residual sum of squares; with `GRAD`, adds `-prec` times half its gradient
    /// to the atom adjoints.
    fn accumulate<const GRAD: bool>(
        &self,
        prec: f64,
        vals: &[f64],
        adj: &mut [f64],
        buf: &mut Vec<f64>,
        res: &mut Vec<f64>,
    ) -> f64 {
        let n = self.c.len();
        res.clear();
        res.extend_from_slice(&self.c);
        for (atoms, k) in &self.columns {
            vmath::add_product(res, atoms.slice(vals, n, buf), k.operand());
        }
        let rss = simd::norm_sq(res);
        if GRAD {
            for r in res.iter_mut() {
                *r *= -prec;
            }
            for (atoms, k) in &self.columns {
                atoms.scatter_add(adj, res, k.operand());
            }
        }
        rss
    }
    /// Scaled fallback when `sigma^2` underflows/overflows: accumulates `sum (r_i / sigma)^2`.
    fn accumulate_scaled<const GRAD: bool>(
        &self,
        sigma: f64,
        vals: &[f64],
        adj: &mut [f64],
        buf: &mut Vec<f64>,
        res: &mut Vec<f64>,
    ) -> f64 {
        let n = self.c.len();
        res.clear();
        res.extend_from_slice(&self.c);
        for (atoms, k) in &self.columns {
            vmath::add_product(res, atoms.slice(vals, n, buf), k.operand());
        }
        for r in res.iter_mut() {
            *r /= sigma;
        }
        let z_sq = simd::norm_sq(res);
        if GRAD {
            for r in res.iter_mut() {
                *r = if *r == 0.0 { 0.0 } else { -*r / sigma };
            }
            for (atoms, k) in &self.columns {
                atoms.scatter_add(adj, res, k.operand());
            }
        }
        z_sq
    }

    #[allow(clippy::too_many_arguments)]
    fn accumulate_hvp(
        &self,
        prec: f64,
        d_prec: f64,
        vals: &[f64],
        d_vals: &[f64],
        adj: &mut [f64],
        d_adj: &mut [f64],
        buf: &mut Vec<f64>,
        res: &mut Vec<f64>,
        d_buf: &mut Vec<f64>,
        d_res: &mut Vec<f64>,
    ) -> (f64, f64) {
        let n = self.c.len();
        res.clear();
        res.extend_from_slice(&self.c);
        d_res.clear();
        d_res.resize(n, 0.0);
        for (atoms, k) in &self.columns {
            vmath::add_product(res, atoms.slice(vals, n, buf), k.operand());
            vmath::add_product(d_res, atoms.slice(d_vals, n, d_buf), k.operand());
        }
        let rss = simd::norm_sq(res);
        let d_rss = 2.0 * simd::dot(res, d_res);
        for (r, dr) in res.iter_mut().zip(d_res.iter_mut()) {
            let rv = *r;
            let drv = *dr;
            *r = -prec * rv;
            *dr = -(d_prec * rv + prec * drv);
        }
        for (atoms, k) in &self.columns {
            atoms.scatter_add(adj, res, k.operand());
            atoms.scatter_add(d_adj, d_res, k.operand());
        }
        (rss, d_rss)
    }
}

impl DenseRows {
    #[allow(clippy::too_many_arguments)]
    fn accumulate_hvp(
        &self,
        prec: f64,
        d_prec: f64,
        vals: &[f64],
        d_vals: &[f64],
        adj: &mut [f64],
        d_adj: &mut [f64],
        z: &mut Vec<f64>,
        back: &mut Vec<f64>,
        dz: &mut Vec<f64>,
        d_back: &mut Vec<f64>,
    ) -> (f64, f64) {
        let p = self.q.len();
        let z = self.atoms.slice(vals, p, z);
        let dz = self.atoms.slice(d_vals, p, dz);
        back.clear();
        back.resize(p, 0.0);
        d_back.clear();
        d_back.resize(p, 0.0);
        let mut rss = 0.0;
        let mut d_rss = 0.0;
        for (i, &q) in self.q.iter().enumerate() {
            let row = &self.r[i * p + i..(i + 1) * p];
            let res = q + simd::dot(row, &z[i..]);
            let d_res = simd::dot(row, &dz[i..]);
            rss += res * res;
            d_rss += 2.0 * res * d_res;
            simd::axpy(&mut back[i..], -prec * res, row);
            simd::axpy(&mut d_back[i..], -(d_prec * res + prec * d_res), row);
        }
        self.atoms.scatter_add(adj, back, Operand::Same(1.0));
        self.atoms.scatter_add(d_adj, d_back, Operand::Same(1.0));
        (rss, d_rss)
    }

    /// Returns `|q + R z|^2`; with `GRAD`, adds `-prec R' (q + R z)` to the atom adjoints.
    fn accumulate<const GRAD: bool>(
        &self,
        prec: f64,
        vals: &[f64],
        adj: &mut [f64],
        z: &mut Vec<f64>,
        back: &mut Vec<f64>,
    ) -> f64 {
        let p = self.q.len();
        let z = self.atoms.slice(vals, p, z);
        if GRAD {
            back.clear();
            back.resize(p, 0.0);
        }
        let rss = simd::upper_tri_residual_rss_grad::<GRAD>(&self.r, &self.q, z, prec, back);
        if GRAD {
            self.atoms.scatter_add(adj, back, Operand::Same(1.0));
        }
        rss
    }

    /// Scaled fallback when `sigma^2` underflows/overflows: accumulates `|(q + R z) / sigma|^2`.
    fn accumulate_scaled<const GRAD: bool>(
        &self,
        sigma: f64,
        vals: &[f64],
        adj: &mut [f64],
        z: &mut Vec<f64>,
        back: &mut Vec<f64>,
    ) -> f64 {
        let p = self.q.len();
        let z = self.atoms.slice(vals, p, z);
        if GRAD {
            back.clear();
            back.resize(p, 0.0);
        }
        let mut z_sq = 0.0;
        for (i, &q) in self.q.iter().enumerate() {
            let row = &self.r[i * p + i..(i + 1) * p];
            let res = (q + simd::dot(row, &z[i..])) / sigma;
            z_sq += res * res;
            if GRAD {
                let g_res = if res == 0.0 { 0.0 } else { -res / sigma };
                simd::axpy(&mut back[i..], g_res, row);
            }
        }
        if GRAD {
            self.atoms.scatter_add(adj, back, Operand::Same(1.0));
        }
        z_sq
    }
}

/// `ln C(n, y)`.
fn ln_choose(n: f64, y: f64) -> f64 {
    special::lgamma(n + 1.0) - special::lgamma(y + 1.0) - special::lgamma(n - y + 1.0)
}

fn finite_or_rejected(lp: f64) -> f64 {
    if lp.is_finite() {
        lp
    } else {
        f64::NEG_INFINITY
    }
}

/// Transforms of the constrained coordinates. Requires every slot to be a function of the
/// coordinate with the same index.
fn elementwise_transforms(graph: &FactorGraph) -> Result<Vec<(u32, Transform)>, String> {
    let mut out = Vec::new();
    for b in graph.blocks() {
        let transform = match &b.ty {
            VarType::Continuous => None,
            VarType::Constrained(SupportConstraint::LowerBound(lo)) => Some(Transform::Lower(*lo)),
            VarType::Constrained(SupportConstraint::UpperBound(hi)) => Some(Transform::Upper(*hi)),
            VarType::Constrained(SupportConstraint::Bounded { lo, hi }) => {
                Some(Transform::Bounded {
                    lo: *lo,
                    width: hi - lo,
                })
            }
            ty => return Err(format!("variable `{}` has type {ty:?}", b.name)),
        };
        if b.con_offset != b.unc_offset || b.con_dim != b.unc_dim {
            return Err(format!("variable `{}` is not elementwise", b.name));
        }
        if let Some(t) = transform {
            out.extend((b.unc_offset..b.unc_offset + b.unc_dim).map(|c| (node_id(c), t)));
        }
    }
    Ok(out)
}

/// Flip comparison direction under negating both operands (`-x <cmp> c` <=> `x <flip(cmp)> -c`).
const fn flip_branch_cmp_neg(
    cmp: crate::density_builder::BranchCmp,
) -> crate::density_builder::BranchCmp {
    use crate::density_builder::BranchCmp;
    match cmp {
        BranchCmp::Lt => BranchCmp::Gt,
        BranchCmp::Le => BranchCmp::Ge,
        BranchCmp::Gt => BranchCmp::Lt,
        BranchCmp::Ge => BranchCmp::Le,
        BranchCmp::Eq => BranchCmp::Eq,
        BranchCmp::Ne => BranchCmp::Ne,
    }
}

/// Rewrite a [`LocalTape`] replacing each `TNode::Slot(s)` where `neg_slots[s]` is `true`
/// with `UnOp::Neg(Slot(s))`.
fn negate_local_tape_slots(tape: &LocalTape, root: u32, neg_slots: &[bool]) -> (LocalTape, u32) {
    let mut out = LocalTape::new();
    let mut push = |node: TNode| -> u32 {
        let id = node_id(out.nodes.len());
        out.nodes.push(node);
        id
    };
    let mut remap: Vec<u32> = Vec::with_capacity(tape.nodes.len());
    for node in &tape.nodes {
        let id = match *node {
            TNode::Const(c) => push(TNode::Const(c)),
            TNode::Slot(s) => {
                let raw = push(TNode::Slot(s));
                if neg_slots.get(s).copied().unwrap_or(false) {
                    push(TNode::Un(UnOp::Neg, raw))
                } else {
                    raw
                }
            }
            TNode::Hole => push(TNode::Hole),
            TNode::Un(op, a) => push(TNode::Un(op, remap[a as usize])),
            TNode::Bin(op, a, b) => push(TNode::Bin(op, remap[a as usize], remap[b as usize])),
        };
        remap.push(id);
    }
    (out, remap[root as usize])
}

/// Content-only template hash for grouping identical [`CondBranchFactorSpec`] sub-tapes
/// (ignoring `scale`, which is applied outside the branch).
fn cond_branch_spec_template_hash(spec: &CondBranchFactorSpec) -> u64 {
    use crate::program::{fnv_mix_hash, fnv_mix_u64};
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    fnv_mix_u64(&mut h, spec.cmp as u64);
    fnv_mix_u64(&mut h, spec.n_captured as u64);
    fnv_mix_u64(&mut h, u64::from(spec.then_root));
    fnv_mix_u64(&mut h, u64::from(spec.else_root));
    for tape in [&spec.then_tape, &spec.else_tape] {
        fnv_mix_u64(&mut h, tape.nodes.len() as u64);
        for node in &tape.nodes {
            match *node {
                TNode::Const(c) => {
                    fnv_mix_u64(&mut h, 1);
                    fnv_mix_u64(&mut h, c.to_bits());
                }
                TNode::Slot(s) => {
                    fnv_mix_u64(&mut h, 2);
                    fnv_mix_u64(&mut h, s as u64);
                }
                TNode::Hole => fnv_mix_u64(&mut h, 3),
                TNode::Un(op, a) => {
                    fnv_mix_u64(&mut h, 4);
                    fnv_mix_hash(&mut h, &op);
                    fnv_mix_u64(&mut h, u64::from(a));
                }
                TNode::Bin(op, a, b) => {
                    fnv_mix_u64(&mut h, 5);
                    fnv_mix_hash(&mut h, &op);
                    fnv_mix_u64(&mut h, u64::from(a));
                    fnv_mix_u64(&mut h, u64::from(b));
                }
            }
        }
    }
    h
}

fn tnode_bit_eq(a: &TNode, b: &TNode) -> bool {
    match (*a, *b) {
        (TNode::Const(x), TNode::Const(y)) => x.to_bits() == y.to_bits(),
        (TNode::Slot(x), TNode::Slot(y)) => x == y,
        (TNode::Hole, TNode::Hole) => true,
        (TNode::Un(op1, a1), TNode::Un(op2, a2)) => op1 == op2 && a1 == a2,
        (TNode::Bin(op1, a1, b1), TNode::Bin(op2, a2, b2)) => op1 == op2 && a1 == a2 && b1 == b2,
        _ => false,
    }
}

fn cond_branch_spec_template_eq(a: &CondBranchFactorSpec, b: &CondBranchFactorSpec) -> bool {
    a.cmp == b.cmp
        && a.n_captured == b.n_captured
        && a.then_root == b.then_root
        && a.else_root == b.else_root
        && a.then_tape.nodes.len() == b.then_tape.nodes.len()
        && a.else_tape.nodes.len() == b.else_tape.nodes.len()
        && a.then_tape
            .nodes
            .iter()
            .zip(&b.then_tape.nodes)
            .all(|(x, y)| tnode_bit_eq(x, y))
        && a.else_tape
            .nodes
            .iter()
            .zip(&b.else_tape.nodes)
            .all(|(x, y)| tnode_bit_eq(x, y))
}

/// Rows sharing one scale.
#[derive(Clone, Debug, Default)]
struct RowGroup {
    n: f64,
    rows: Vec<Row>,
}

/// Lowers factors into one shared program plus Gaussian rows.
///
/// Values are nodes of the program; [`Self::bind`] turns an expression into one and returns an
/// expression that stands for it.
#[derive(Clone, Debug)]
pub(crate) struct DensityBuilder {
    dim: usize,
    transforms: Vec<(u32, Transform)>,
    program: ProgramBuilder,
    /// Objective terms `coef * node`.
    linear: BTreeMap<u32, f64>,
    /// Gaussian rows by scale node.
    groups: BTreeMap<u32, RowGroup>,
    /// Gaussian rows already divided by their constant scale.
    unit_rows: Vec<Row>,
    /// Deferred `binomial_logit` / `bernoulli_logit` terms `(eta, y, n)` so shared-predictor
    /// GLM rows fuse into one [`ArrayMap::ConstMatMul`].
    logit_rows: Vec<(u32, f64, f64)>,
    /// Deferred `select_expression` rows grouped by comparison operator so plated dynamic
    /// selects lower into one [`ArrayMap::SelectBatch`] per operator.
    select_rows: BTreeMap<CmpOp, Vec<(u32, u32, u32, u32)>>,
    /// Deferred `cond_branch_expression` rows `(spec, args)` so shared-design linear predictors
    /// fuse into one [`ArrayMap::ConstMatMul`] and identical branch templates compile once into
    /// a single [`ArrayMap::CondBranchBatch`].
    cond_branch_rows: Vec<(CondBranchFactorSpec, Vec<u32>)>,
    offset: f64,
    factors: usize,
}

impl DensityBuilder {
    /// Start a density over the variables of `graph`; its factors are not read.
    ///
    /// # Errors
    /// Returns the reason if some variable is not an elementwise function of its coordinate.
    pub(crate) fn new(graph: &FactorGraph) -> Result<Self, String> {
        let transforms = elementwise_transforms(graph)?;
        let mut slot_ranges = vec![(f64::NEG_INFINITY, f64::INFINITY); graph.dim()];
        for &(c, t) in &transforms {
            slot_ranges[c as usize] = t.range();
        }
        Ok(Self {
            transforms,
            program: ProgramBuilder::new(graph.dim(), slot_ranges),
            ..Self::over_reals(graph.dim())
        })
    }

    /// A builder of values over `n` unbounded inputs.
    pub(crate) fn over_reals(n: usize) -> Self {
        Self {
            dim: n,
            transforms: Vec::new(),
            program: ProgramBuilder::new(n, Vec::new()),
            linear: BTreeMap::new(),
            groups: BTreeMap::new(),
            unit_rows: Vec::new(),
            logit_rows: Vec::new(),
            select_rows: BTreeMap::new(),
            cond_branch_rows: Vec::new(),
            offset: 0.0,
            factors: 0,
        }
    }

    pub(crate) fn set_opt_flags(&mut self, flags: crate::program::ProgramOptFlags) {
        self.program.set_opt_flags(flags);
    }

    pub(crate) const fn opt_flags(&self) -> crate::program::ProgramOptFlags {
        self.program.opt_flags()
    }

    /// The values computed so far, if no factor was added.
    pub(crate) fn into_program(self) -> Result<ProgramBuilder, String> {
        if self.factors == 0 {
            Ok(self.program)
        } else {
            Err("a factor where only values are expected".into())
        }
    }

    /// Compute `e` once and return an expression that refers to the result.
    pub(crate) fn bind(&mut self, e: &Expr) -> Result<Expr, String> {
        let id = self.program.expr(e)?;
        Ok(self.program.handle(id))
    }

    /// Apply an array operation.
    pub(crate) fn call(&mut self, map: ArrayMap, args: &[Expr]) -> Result<Vec<Expr>, String> {
        let args = self.nodes(args)?;
        let out = self.program.call(map, args);
        Ok(out.into_iter().map(|id| self.program.handle(id)).collect())
    }

    /// Add one factor.
    pub(crate) fn add_factor(&mut self, kind: &FactorKind, args: &[Expr]) -> Result<(), String> {
        let args = self.nodes(args)?;
        self.factor(kind, &args)
    }

    /// Returns `true` iff `expr`'s statically propagated IR interval lies in `[0, +inf]`,
    /// matching `FactorKind::Normal`'s structural scale check.
    pub(crate) fn is_known_nonneg(&mut self, expr: &Expr) -> Result<bool, String> {
        let id = self.program.expr(expr)?;
        let (lo, hi) = self.program.range(id);
        Ok(lo >= 0.0 && hi <= f64::INFINITY)
    }

    /// Matches `{a, b} = {c * p, c * (1 - p)}` on the hash-consed program DAG (exact same node
    /// IDs for `c` and `p`), returning `Some(handle(c))` for `Beta` concentration hoisting.
    pub(crate) fn complement_mul_sum(
        &mut self,
        a: &Expr,
        b: &Expr,
    ) -> Result<Option<Expr>, String> {
        let ida = self.program.expr(a)?;
        let idb = self.program.expr(b)?;
        Ok(self
            .program
            .match_complement_mul_sum(ida, idb)
            .map(|c| self.program.handle(c)))
    }

    fn nodes(&mut self, exprs: &[Expr]) -> Result<Vec<u32>, String> {
        exprs.iter().map(|e| self.program.expr(e)).collect()
    }

    fn un(&mut self, op: UnOp, a: u32) -> u32 {
        self.program.un(op, a)
    }

    fn bin(&mut self, op: BinOp, a: u32, b: u32) -> u32 {
        self.program.bin(op, a, b)
    }

    /// Add `coef * node` to the objective.
    fn term(&mut self, node: u32, coef: f64) {
        let row = self.program.linearize(&[(node, coef)]);
        self.offset += row.c;
        for (id, k) in row.terms {
            match self.program.node(id) {
                // `k x^2 = -(sqrt(-2k) x)^2 / 2`: one more unit-scale residual.
                TNode::Un(UnOp::Square, x) if k < 0.0 => {
                    let r = self.program.linearize(&[(x, (-2.0 * k).sqrt())]);
                    self.unit_rows.push(r);
                }
                _ => *self.linear.entry(id).or_default() += k,
            }
        }
    }

    /// Add `ln N(r | 0, sigma)` for the residual `row`.
    fn gaussian(&mut self, mut row: Row, sigma: u32) -> Result<(), String> {
        self.offset -= HALF_LN_2PI;
        if let Some(s) = self.program.as_const(sigma) {
            if !(s > 0.0 && s.is_finite()) {
                return Err(format!("constant scale {s}"));
            }
            self.offset -= s.ln();
            row.c /= s;
            for t in &mut row.terms {
                t.1 /= s;
            }
            self.unit_rows.push(row);
        } else {
            let g = self.groups.entry(sigma).or_default();
            g.n += 1.0;
            g.rows.push(row);
        }
        Ok(())
    }

    fn linear_gaussian(&mut self, spec: &LinearGaussianSpec, a: &[u32]) -> Result<(), String> {
        let p = spec.p;
        let n = spec.n;
        if matches!(spec.noise, NoiseKind::PerRowLogVariance) {
            let offset_len = match spec.offset {
                OffsetKind::None => 0,
                OffsetKind::Scalar => 1,
                OffsetKind::PerRow => n,
            };
            let noise_start = p + offset_len;
            let mut x_col_major = vec![0.0; n * p];
            for r in 0..n {
                for j in 0..p {
                    x_col_major[r + n * j] = spec.design[r * p + j];
                }
            }
            let xb = self.program.call(
                ArrayMap::ConstMatMul {
                    m: ConstMatrix::new(n, p, x_col_major),
                    c: 1,
                },
                a[..p].to_vec(),
            );
            for (r, &y) in spec.y.iter().enumerate() {
                let mut mean = xb[r];
                match spec.offset {
                    OffsetKind::None => {}
                    OffsetKind::Scalar => mean = self.bin(BinOp::Add, mean, a[p]),
                    OffsetKind::PerRow => mean = self.bin(BinOp::Add, mean, a[p + r]),
                }
                let yc = self.program.constant(y);
                let res = self.bin(BinOp::Sub, yc, mean);
                let r2 = self.un(UnOp::Square, res);
                let lv = a[noise_start + r];
                let neg_lv = self.un(UnOp::Neg, lv);
                let inv_var = self.un(UnOp::Exp, neg_lv);
                let quad = self.bin(BinOp::Mul, r2, inv_var);
                self.term(quad, -0.5);
                self.term(lv, -0.5);
                self.offset -= HALF_LN_2PI;
            }
            return Ok(());
        }
        let sigma = a[a.len() - 1];
        let mut seeds: Vec<(u32, f64)> = Vec::with_capacity(p + 1);
        for (r, &y) in spec.y.iter().enumerate() {
            seeds.clear();
            seeds.extend((0..p).map(|j| (a[j], -spec.design[r * p + j])));
            match spec.offset {
                OffsetKind::None => {}
                OffsetKind::Scalar => seeds.push((a[p], -1.0)),
                OffsetKind::PerRow => seeds.push((a[p + r], -1.0)),
            }
            let mut row = self.program.linearize(&seeds);
            row.c += y;
            self.gaussian(row, sigma)?;
        }
        Ok(())
    }

    /// Lower one factor. Mirrors `graph::factor::log_density`.
    #[allow(clippy::many_single_char_names)]
    fn factor(&mut self, kind: &FactorKind, a: &[u32]) -> Result<(), String> {
        self.factors += 1;
        match kind {
            FactorKind::Expression => self.term(a[0], 1.0),
            FactorKind::SelectExpression { cmp } => {
                self.select_rows
                    .entry((*cmp).into())
                    .or_default()
                    .push((a[0], a[1], a[2], a[3]));
            }
            FactorKind::CondBranchExpression(spec) => {
                spec.validate("cond_branch_expression")
                    .map_err(|e| e.to_string())?;
                if 2usize.checked_add(spec.n_captured) != Some(a.len()) {
                    return Err(format!(
                        "cond_branch_expression arity mismatch: n_captured={} vs args={}",
                        spec.n_captured,
                        a.len()
                    ));
                }
                self.cond_branch_rows.push(((**spec).clone(), a.to_vec()));
            }
            FactorKind::Normal => {
                let row = self.program.linearize(&[(a[0], 1.0), (a[1], -1.0)]);
                self.gaussian(row, a[2])?;
            }
            FactorKind::StdNormal => {
                let one = self.program.constant(1.0);
                let row = self.program.linearize(&[(a[0], 1.0)]);
                self.gaussian(row, one)?;
            }
            FactorKind::LogNormal => {
                self.require(a[0], POSITIVE, "outcome")?;
                // Guard against dynamic underflow/overflow (`y == 0.0` or `+inf`) even when
                // `ln(exp(u)) -> u` folds away the `ln(y)` pole (folds to 0.0 for positive consts).
                let chk_x = self.un(UnOp::AssertPosFinite, a[0]);
                self.term(chk_x, 1.0);
                let lx = self.un(UnOp::Ln, a[0]);
                self.term(lx, -1.0);
                let row = self.program.linearize(&[(lx, 1.0), (a[1], -1.0)]);
                self.gaussian(row, a[2])?;
            }
            FactorKind::LinearGaussian(spec) => self.linear_gaussian(spec, a)?,
            FactorKind::StudentT => {
                // ln G((v+1)/2) - ln G(v/2) - ln(v pi)/2 - ln s - (v+1)/2 ln(1 + z^2/v)
                let (nu, sigma) = (a[1], a[3]);
                self.require(nu, POSITIVE, "degrees of freedom")?;
                self.require(sigma, POSITIVE, "scale")?;
                let one = self.program.constant(1.0);
                let half = self.program.constant(0.5);
                let nu1 = self.bin(BinOp::Add, nu, one);
                let half_nu1 = self.bin(BinOp::Mul, half, nu1);
                let half_nu = self.bin(BinOp::Mul, half, nu);
                // Subtract `lgamma((nu + 1) / 2) - lgamma(nu / 2)` before entering the flat linear
                // accumulator so large-`nu` Stirling values (`~1e252` at `nu = 1e250`) cancel
                // immediately instead of absorbing `-0.5 * ln(nu) - ln(sigma)`.
                let lg_half_nu1 = self.un(UnOp::Lgamma, half_nu1);
                let lg_half_nu = self.un(UnOp::Lgamma, half_nu);
                let lg_diff = self.bin(BinOp::Sub, lg_half_nu1, lg_half_nu);
                *self.linear.entry(lg_diff).or_default() += 1.0;
                for (x, op, k) in [(nu, UnOp::Ln, -0.5), (sigma, UnOp::Ln, -1.0)] {
                    let t = self.un(op, x);
                    self.term(t, k);
                }
                self.offset -= 0.5 * special::LN_PI;
                let r = self.bin(BinOp::Sub, a[0], a[2]);
                let z = self.bin(BinOp::Div, r, sigma);
                let tail = self.bin(BinOp::Log1pSqDiv, z, nu);
                let t = self.bin(BinOp::Mul, half_nu1, tail);
                self.term(t, -1.0);
            }
            FactorKind::Cauchy => {
                self.require(a[2], POSITIVE, "scale")?;
                self.offset -= special::LN_PI;
                let ls = self.un(UnOp::Ln, a[2]);
                self.term(ls, -1.0);
                let r = self.bin(BinOp::Sub, a[0], a[1]);
                let z = self.bin(BinOp::Div, r, a[2]);
                let tail = self.un(UnOp::Log1pSq, z);
                self.term(tail, -1.0);
            }
            FactorKind::Gamma => {
                for (x, what) in a.iter().zip(["outcome", "shape", "scale"]) {
                    self.require(*x, POSITIVE, what)?;
                }
                self.shape_scale(a[0], a[1], a[2], 1.0);
                let bx = self.bin(BinOp::Mul, a[2], a[0]);
                self.term(bx, -1.0);
            }
            FactorKind::InvGamma => {
                for (x, what) in a.iter().zip(["outcome", "shape", "scale"]) {
                    self.require(*x, POSITIVE, what)?;
                }
                self.shape_scale(a[0], a[1], a[2], -1.0);
                let bx = self.bin(BinOp::Div, a[2], a[0]);
                self.term(bx, -1.0);
            }
            FactorKind::Beta => {
                let (x, p, q) = (a[0], a[1], a[2]);
                self.require(x, (0.0, 1.0), "outcome")?;
                self.require(p, POSITIVE, "shape")?;
                self.require(q, POSITIVE, "shape")?;
                let one = self.program.constant(1.0);
                let lx = self.un(UnOp::Ln, x);
                let nx = self.un(UnOp::Neg, x);
                let l1x = self.un(UnOp::Ln1p, nx);
                for (shape, l) in [(p, lx), (q, l1x)] {
                    let m1 = self.bin(BinOp::Sub, shape, one);
                    let t = self.bin(BinOp::Mul, m1, l);
                    self.term(t, 1.0);
                }
                let pq = self
                    .program
                    .match_complement_mul_sum(p, q)
                    .unwrap_or_else(|| self.bin(BinOp::Add, p, q));
                for (s, k) in [(pq, 1.0), (p, -1.0), (q, -1.0)] {
                    let t = self.un(UnOp::Lgamma, s);
                    self.term(t, k);
                }
            }
            FactorKind::Exponential => {
                self.require(a[0], POSITIVE, "outcome")?;
                self.require(a[1], POSITIVE, "rate")?;
                let ll = self.un(UnOp::Ln, a[1]);
                self.term(ll, 1.0);
                let lx = self.bin(BinOp::Mul, a[1], a[0]);
                self.term(lx, -1.0);
            }
            FactorKind::Poisson { k } => {
                let kf = *k as f64;
                self.require(a[0], POSITIVE, "rate")?;
                self.offset -= special::lgamma(kf + 1.0);
                self.term(a[0], -1.0);
                if *k > 0 {
                    let ll = self.un(UnOp::Ln, a[0]);
                    self.term(ll, kf);
                }
            }
            FactorKind::PoissonLog { k } => {
                let kf = *k as f64;
                self.offset -= special::lgamma(kf + 1.0);
                if *k > 0 {
                    self.term(a[0], kf);
                }
                let lam = self.un(UnOp::Exp, a[0]);
                self.term(lam, -1.0);
            }
            FactorKind::BernoulliLogit { y } => self.binomial_logit(a[0], f64::from(*y), 1.0),
            FactorKind::BinomialLogit { y, n } => {
                let (yf, nf) = (*y as f64, *n as f64);
                self.offset += ln_choose(nf, yf);
                self.binomial_logit(a[0], yf, nf);
            }
            FactorKind::Binomial { y, n } => {
                let (yf, nf) = (*y as f64, *n as f64);
                self.require(a[0], (0.0, 1.0), "probability")?;
                self.offset += ln_choose(nf, yf);
                if yf > 0.0 {
                    let lp = self.un(UnOp::Ln, a[0]);
                    self.term(lp, yf);
                }
                if yf < nf {
                    let q = self.un(UnOp::Neg, a[0]);
                    let lq = self.un(UnOp::Ln1p, q);
                    self.term(lq, nf - yf);
                }
            }
            FactorKind::CategoricalLogit { k, n_cat } => {
                if *n_cat == 0 || a.len() != *n_cat || *k == 0 || *k > *n_cat {
                    return Err("invalid categorical_logit arguments".into());
                }
                self.term(a[*k - 1], 1.0);
                let lse = a
                    .iter()
                    .copied()
                    .reduce(|acc, x| self.bin(BinOp::LogAddExp, acc, x))
                    .expect("n_cat > 0");
                self.term(lse, -1.0);
            }
            FactorKind::Categorical { k, n_cat } => {
                if *n_cat == 0 || a.len() != *n_cat || *k == 0 || *k > *n_cat {
                    return Err("invalid categorical arguments".into());
                }
                self.require(a[*k - 1], POSITIVE, "probability")?;
                let lp = self.un(UnOp::Ln, a[*k - 1]);
                self.term(lp, 1.0);
            }
            FactorKind::MultinomialLogit { counts } => {
                if counts.is_empty() || a.len() != counts.len() {
                    return Err("invalid multinomial_logit arguments".into());
                }
                let total: u64 = counts.iter().sum();
                #[allow(clippy::cast_precision_loss)]
                let mut offset = special::lgamma(total as f64 + 1.0);
                for (&c, &eta) in counts.iter().zip(a) {
                    if c > 0 {
                        #[allow(clippy::cast_precision_loss)]
                        let cf = c as f64;
                        offset -= special::lgamma(cf + 1.0);
                        self.term(eta, cf);
                    }
                }
                self.offset += offset;
                if total > 0 {
                    let lse = a
                        .iter()
                        .copied()
                        .reduce(|acc, x| self.bin(BinOp::LogAddExp, acc, x))
                        .expect("non-empty counts");
                    #[allow(clippy::cast_precision_loss)]
                    self.term(lse, -(total as f64));
                }
            }
            FactorKind::Multinomial { counts } => {
                if counts.is_empty() || a.len() != counts.len() {
                    return Err("invalid multinomial arguments".into());
                }
                let total: u64 = counts.iter().sum();
                #[allow(clippy::cast_precision_loss)]
                let mut offset = special::lgamma(total as f64 + 1.0);
                for (&c, &p) in counts.iter().zip(a) {
                    if c > 0 {
                        #[allow(clippy::cast_precision_loss)]
                        let cf = c as f64;
                        self.require(p, POSITIVE, "probability")?;
                        offset -= special::lgamma(cf + 1.0);
                        let lp = self.un(UnOp::Ln, p);
                        self.term(lp, cf);
                    }
                }
                self.offset += offset;
            }
            FactorKind::LogBarrier { n } => {
                let l = self.un(UnOp::Ln, a[0]);
                self.term(l, *n);
            }
            kind => return Err(format!("kind `{}` is not compiled", kind.name())),
        }
        Ok(())
    }

    fn lower_select_rows(&mut self) {
        for (cmp, rows) in core::mem::take(&mut self.select_rows) {
            if rows.is_empty() {
                continue;
            }
            let n_lanes = rows.len();
            let mut args = Vec::with_capacity(4 * n_lanes);
            for &(lhs, _, _, _) in &rows {
                args.push(lhs);
            }
            for &(_, rhs, _, _) in &rows {
                args.push(rhs);
            }
            for &(_, _, then_v, _) in &rows {
                args.push(then_v);
            }
            for &(_, _, _, else_v) in &rows {
                args.push(else_v);
            }
            let outs = self
                .program
                .call(ArrayMap::SelectBatch { cmp, n_lanes }, args);
            for out in outs {
                self.term(out, 1.0);
            }
        }
    }

    /// Recognize `AssertPosFinite(|x| + 1.0) + x` (or `x + AssertPosFinite(|x| + 1.0)`),
    /// returning `Some(x)` so shared-design linear predictors behind finite-guarded comparison
    /// operands still fuse into a single [`ArrayMap::ConstMatMul`].
    fn unwrap_assert_finite_guard(&self, id: u32) -> Option<u32> {
        let TNode::Bin(BinOp::Add, a, b) = self.program.node(id) else {
            return None;
        };
        let is_guard_for = |guard: u32, inner: u32| -> bool {
            let TNode::Un(UnOp::AssertPosFinite, mag) = self.program.node(guard) else {
                return false;
            };
            let TNode::Bin(BinOp::Add, p, q) = self.program.node(mag) else {
                return false;
            };
            let is_abs_inner =
                |x: u32| matches!(self.program.node(x), TNode::Un(UnOp::Abs, y) if y == inner);
            let is_one = |x: u32| {
                self.program
                    .as_const(x)
                    .is_some_and(|c| c.to_bits() == 1.0_f64.to_bits())
            };
            (is_abs_inner(p) && is_one(q)) || (is_abs_inner(q) && is_one(p))
        };
        if is_guard_for(a, b) {
            Some(b)
        } else if is_guard_for(b, a) {
            Some(a)
        } else {
            None
        }
    }

    /// Lower deferred [`FactorKind::CondBranchExpression`] rows:
    /// 1. Fuse shared-support affine predictors (e.g. `eta = X @ weights` and `-eta`) across
    ///    branch arguments into [`ArrayMap::ConstMatMul`].
    /// 2. Deduplicate identical branch templates `(cmp, n_captured, then_tape, else_tape)` so
    ///    each unique sub-program compiles once and lowers directly to one
    ///    [`ArrayMap::CondBranchBatch`] (or [`ArrayMap::CondBranch`] for a single lane).
    /// 3. Apply `spec.scale` cleanly, preserving IEEE `0.0 * (non-finite) = NaN` rejection for
    ///    zero-weighted rows via `AssertPosFinite(|out| + 1.0)`.
    fn lower_cond_branch_rows(&mut self) -> Result<(), String> {
        let mut rows = core::mem::take(&mut self.cond_branch_rows);
        if rows.is_empty() {
            return Ok(());
        }

        // 1. Fuse shared-support affine linear predictors used by branch arguments into
        //    `ArrayMap::ConstMatMul`, visiting non-zero-scaled rows first and keeping their
        //    preferred sign so active `CondBranchBatch` lanes read contiguous `Index::Run` slices.
        let mut seen_bases: HashMap<u32, usize> = HashMap::new();
        let mut ordered_cores: Vec<(u32, bool, Row)> = Vec::new();
        for pass_nonzero in [true, false] {
            for (spec, args) in &rows {
                if (spec.scale != 0.0) != pass_nonzero {
                    continue;
                }
                for &arg in args {
                    let unguarded = self.unwrap_assert_finite_guard(arg).unwrap_or(arg);
                    let (negated, base_id) = match self.program.node(unguarded) {
                        TNode::Un(UnOp::Neg, inner) => (true, inner),
                        _ => (false, unguarded),
                    };
                    if seen_bases.contains_key(&base_id) {
                        continue;
                    }
                    let lin = self
                        .program
                        .linearize(&[(base_id, if negated { -1.0 } else { 1.0 })]);
                    let pure_affine = lin.terms.len() >= 2
                        && !lin.terms.iter().any(|&(id, _)| {
                            matches!(self.program.node(id), TNode::Un(UnOp::AssertPosFinite, _))
                        });
                    if pure_affine {
                        seen_bases.insert(base_id, ordered_cores.len());
                        ordered_cores.push((base_id, negated, lin));
                    }
                }
            }
        }
        let mut by_support: BTreeMap<Vec<u32>, Vec<(u32, bool, Row)>> = BTreeMap::new();
        for (base_id, negated, lin) in ordered_cores {
            let support: Vec<u32> = lin.terms.iter().map(|&(a, _)| a).collect();
            by_support
                .entry(support)
                .or_default()
                .push((base_id, negated, lin));
        }
        let mut core_replacements: HashMap<u32, (u32, bool)> = HashMap::new();
        for (atoms, group) in by_support {
            let k = atoms.len();
            let nr = group.len();
            if k >= 2 && nr * k >= 64 {
                let mut x_col_major = vec![0.0; nr * k];
                for (r, (_, _, lin)) in group.iter().enumerate() {
                    for (j, &(_, coef)) in lin.terms.iter().enumerate() {
                        x_col_major[r + nr * j] = coef;
                    }
                }
                let m = ConstMatrix::new(nr, k, x_col_major);
                let out = self.program.call(ArrayMap::ConstMatMul { m, c: 1 }, atoms);
                for ((base_id, negated, lin), node) in group.into_iter().zip(out) {
                    let repl = if lin.c == 0.0 {
                        node
                    } else {
                        let c = self.program.constant(lin.c);
                        self.bin(BinOp::Add, node, c)
                    };
                    core_replacements.insert(base_id, (repl, negated));
                }
            }
        }
        if !core_replacements.is_empty() {
            let one = self.program.constant(1.0);
            let mut guarded_repls: HashSet<u32> = HashSet::new();
            for (_, args) in &mut rows {
                for arg in args.iter_mut() {
                    let guarded = self.unwrap_assert_finite_guard(*arg);
                    let unguarded = guarded.unwrap_or(*arg);
                    let (negated, base_id) = match self.program.node(unguarded) {
                        TNode::Un(UnOp::Neg, inner) => (true, inner),
                        _ => (false, unguarded),
                    };
                    if let Some(&(repl_node, repl_negated)) = core_replacements.get(&base_id) {
                        let val = if negated == repl_negated {
                            repl_node
                        } else {
                            self.un(UnOp::Neg, repl_node)
                        };
                        if guarded.is_some() && guarded_repls.insert(repl_node) {
                            // `|-x| == |x|` and `is_finite(-x) == is_finite(x)`: emit one
                            // zero-derivative finiteness witness per unique `repl_node` into
                            // the density sum instead of wrapping every branch argument in
                            // `Add(chk, val)`, preserving contiguous `Index::Run` branch inputs.
                            let abs_v = self.un(UnOp::Abs, repl_node);
                            let mag = self.bin(BinOp::Add, abs_v, one);
                            let chk = self.un(UnOp::AssertPosFinite, mag);
                            self.term(chk, 1.0);
                        }
                        *arg = val;
                    }
                }
            }
        }

        // 1b. For zero-scaled rows whose `then` arm is a pure constant (e.g. inactive
        //     `y == 0` / `y == 1` probit complement lanes `-z >= -20 ? 0 : tail(-z)`), flip
        //     `-x <cmp> c` to `x <flip(cmp)> -c` and push any `Neg(x)` capture into `else_tape`
        //     so the hot all-`then` path executes zero `Neg` ops and reads `x` contiguously.
        for (spec, args) in &mut rows {
            if spec.scale != 0.0 {
                continue;
            }
            if !matches!(
                spec.then_tape.nodes.get(spec.then_root as usize),
                Some(TNode::Const(_))
            ) {
                continue;
            }
            let TNode::Un(UnOp::Neg, lhs_inner) = self.program.node(args[0]) else {
                continue;
            };
            let Some(rhs_c) = self.program.as_const(args[1]) else {
                continue;
            };
            if !rhs_c.is_finite() {
                continue;
            }
            spec.cmp = flip_branch_cmp_neg(spec.cmp);
            args[0] = lhs_inner;
            args[1] = self.program.constant(-rhs_c);
            let mut neg_slots: Vec<bool> = vec![false; spec.n_captured];
            let mut any_neg = false;
            for (j, cap_arg) in args[2..].iter_mut().enumerate() {
                if let TNode::Un(UnOp::Neg, cap_inner) = self.program.node(*cap_arg) {
                    *cap_arg = cap_inner;
                    neg_slots[j] = true;
                    any_neg = true;
                }
            }
            if any_neg {
                let (rewritten, new_root) =
                    negate_local_tape_slots(&spec.else_tape, spec.else_root, &neg_slots);
                spec.else_tape = rewritten;
                spec.else_root = new_root;
            }
        }

        // 2. Group structurally identical `(cmp, n_captured, then_tape, then_root, else_tape, else_root, zero_scale)`
        //    templates (exact float bit equality) so each unique branch compiles once.
        //    Zero-scaled rows push `AssertPosFinite(|arm| + 1.0)` inside non-constant arms so
        //    the output is already `0.0` (finite) or `NaN` (non-finite) with zero post-branch ops.
        let mut buckets: HashMap<(u64, bool), Vec<usize>> = HashMap::new();
        let mut groups: Vec<(CondBranchFactorSpec, bool, Vec<(f64, Vec<u32>)>)> = Vec::new();
        for (spec, args) in rows {
            let zero_scale = spec.scale == 0.0;
            let h = cond_branch_spec_template_hash(&spec);
            let scale = spec.scale;
            let entry = buckets.entry((h, zero_scale)).or_default();
            if let Some(&g_idx) = entry
                .iter()
                .find(|&&gi| cond_branch_spec_template_eq(&groups[gi].0, &spec))
            {
                groups[g_idx].2.push((scale, args));
            } else {
                let g_idx = groups.len();
                entry.push(g_idx);
                groups.push((spec, zero_scale, vec![(scale, args)]));
            }
        }

        // 3. Compile each unique template once and emit one `CondBranchBatch` (or `CondBranch`).
        let opt_flags = self.program.opt_flags();
        let compile_sub_tape = |n_captured: usize,
                                tape: &LocalTape,
                                root: u32,
                                wrap_zero_scale_finite: bool|
         -> Result<(Program, Vec<u32>), String> {
            let mut pb = ProgramBuilder::new(n_captured, Vec::new());
            pb.set_opt_flags(opt_flags);
            let map = pb.import(tape)?;
            let mut root_id = *map
                .get(root as usize)
                .ok_or_else(|| format!("cond_branch root {root} out of bounds"))?;
            if wrap_zero_scale_finite {
                if let Some(c) = pb.as_const(root_id) {
                    root_id = pb.constant(if c.is_finite() { 0.0 } else { f64::NAN });
                } else {
                    let abs_r = pb.un(UnOp::Abs, root_id);
                    let one = pb.constant(1.0);
                    let mag = pb.bin(BinOp::Add, abs_r, one);
                    root_id = pb.un(UnOp::AssertPosFinite, mag);
                }
            }
            let (prog, pos) = pb.finish(&[root_id]);
            Ok((prog, vec![pos[root_id as usize]]))
        };

        for (template, zero_scale, lanes) in groups {
            let cmp = CmpOp::from(template.cmp);
            let n_captured = template.n_captured;
            let (then_prog, then_out) = compile_sub_tape(
                n_captured,
                &template.then_tape,
                template.then_root,
                zero_scale,
            )?;
            let (else_prog, else_out) = compile_sub_tape(
                n_captured,
                &template.else_tape,
                template.else_root,
                zero_scale,
            )?;
            let branch = CondBranch {
                cmp,
                n_captured,
                n_out: 1,
                then_prog,
                then_out,
                else_prog,
                else_out,
            };
            let n_lanes = lanes.len();
            let outs = if n_lanes == 1 {
                self.program
                    .call(ArrayMap::CondBranch(Box::new(branch)), lanes[0].1.clone())
            } else {
                let n_cols = 2 + n_captured;
                let mut packed_args = Vec::with_capacity(n_cols * n_lanes);
                for col in 0..n_cols {
                    for (_, row_args) in &lanes {
                        packed_args.push(row_args[col]);
                    }
                }
                self.program.call(
                    ArrayMap::CondBranchBatch {
                        branch: Box::new(branch),
                        n_lanes,
                    },
                    packed_args,
                )
            };
            for ((scale, _), out) in lanes.into_iter().zip(outs) {
                if zero_scale {
                    self.term(out, 1.0);
                } else {
                    self.term(out, scale);
                }
            }
        }
        Ok(())
    }

    /// `y eta - n softplus(eta)`. Deferred to [`Self::lower_logit_rows`] so shared-predictor
    /// GLM rows fuse into one [`ArrayMap::ConstMatMul`] while identical `eta` still share one
    /// softplus.
    fn binomial_logit(&mut self, eta: u32, y: f64, n: f64) {
        self.logit_rows.push((eta, y, n));
    }

    /// Exact cancellation-free `y eta - n softplus(eta) = -y softplus(-eta) - (n - y) softplus(eta)`,
    /// omitting any zero-coefficient arm so boundary outcomes (`y = 0` or `y = n`) never form
    /// `inf - inf = NaN` at extreme logits (`|eta| = 1e308`).
    fn emit_binomial_logit_terms(&mut self, eta: u32, y: f64, n: f64) {
        if y != 0.0 {
            let neg_eta = self.un(UnOp::Neg, eta);
            let sp_neg = self.un(UnOp::Softplus, neg_eta);
            self.term(sp_neg, -y);
        }
        let failures = n - y;
        if failures != 0.0 {
            let sp_pos = self.un(UnOp::Softplus, eta);
            self.term(sp_pos, -failures);
        }
    }

    fn lower_logit_rows(&mut self) {
        let rows = core::mem::take(&mut self.logit_rows);
        if rows.is_empty() {
            return;
        }
        // Group linearized rows by their atom support so shared-design GLM predictors
        // (`alpha + X * beta`) become a single `ConstMatMul` call.
        let mut by_support: BTreeMap<Vec<u32>, Vec<(usize, Row)>> = BTreeMap::new();
        for (idx, &(eta, _, _)) in rows.iter().enumerate() {
            let lin = self.program.linearize(&[(eta, 1.0)]);
            let support: Vec<u32> = lin.terms.iter().map(|&(a, _)| a).collect();
            by_support.entry(support).or_default().push((idx, lin));
        }
        for (atoms, group) in by_support {
            let k = atoms.len();
            let nr = group.len();
            if k >= 2 && nr * k >= 64 {
                let mut x_col_major = vec![0.0; nr * k];
                for (r, (_, lin)) in group.iter().enumerate() {
                    for (j, &(_, coef)) in lin.terms.iter().enumerate() {
                        x_col_major[r + nr * j] = coef;
                    }
                }
                let m = ConstMatrix::new(nr, k, x_col_major);
                let out = self.program.call(ArrayMap::ConstMatMul { m, c: 1 }, atoms);
                for ((idx, lin), node) in group.into_iter().zip(out) {
                    let (_, y, n) = rows[idx];
                    let eta = if lin.c == 0.0 {
                        node
                    } else {
                        let c = self.program.constant(lin.c);
                        self.bin(BinOp::Add, node, c)
                    };
                    self.emit_binomial_logit_terms(eta, y, n);
                }
            } else {
                for (idx, _) in group {
                    let (eta, y, n) = rows[idx];
                    self.emit_binomial_logit_terms(eta, y, n);
                }
            }
        }
    }

    /// `alpha ln beta - ln G(alpha) + (sign alpha - 1) ln x`, shared by the gamma families.
    fn shape_scale(&mut self, x: u32, alpha: u32, beta: u32, sign: f64) {
        let lb = self.un(UnOp::Ln, beta);
        let lx = self.un(UnOp::Ln, x);
        let g = self.un(UnOp::Lgamma, alpha);
        let ab = self.bin(BinOp::Mul, alpha, lb);
        let ax = self.bin(BinOp::Mul, alpha, lx);
        self.term(ab, 1.0);
        self.term(g, -1.0);
        self.term(ax, sign);
        self.term(lx, -1.0);
    }

    /// Require `lo <= node <= hi` to follow from the structure. The density formulas alone do
    /// not reject every point outside the support (`ln x` drops out of `gamma(x | 1, b)`).
    fn require(&mut self, id: u32, (lo, hi): (f64, f64), what: &str) -> Result<(), String> {
        let (l, h) = self.program.range(id);
        if l >= lo && h <= hi {
            Ok(())
        } else {
            Err(format!("{what} is not known to lie in [{lo}, {hi}]"))
        }
    }

    /// Recognize `ConstMatMul(X, W1) [+ b1] -> tanh -> MatMul(., W2) [+ b2] -> softmax/logit`
    /// 2-layer MLP likelihoods whose intermediate activations have no external users and fuse
    /// them into a single tiled [`ArrayMap::FusedDenseMlp`] call.
    #[allow(clippy::float_cmp)]
    fn fuse_dense_mlp_layers(&mut self) {
        let n_calls = self.program.calls_len();
        for c2 in 0..n_calls {
            let (n, h, c) = match self.program.call_info(c2).0 {
                ArrayMap::MatMul {
                    r,
                    k,
                    c,
                    active: [true, true],
                } if *r >= 1 && *k >= 1 && *c >= 1 => (*r, *k, *c),
                _ => continue,
            };
            let (_, args2, z2_first) = self.program.call_info(c2);
            let act_nodes: Vec<u32> = args2[..n * h].to_vec();
            let w2_nodes: Vec<u32> = args2[n * h..].to_vec();

            // Match `act[i + n * j] == tanh(z1[i + n * j] [+ b1[j]])` for one `ConstMatMul` `c1`.
            let Some((c1, b1_raw)) = self.match_tanh_const_matmul(n, h, &act_nodes) else {
                continue;
            };
            let (d_in, x_col_major, w1_nodes, z1_first) = {
                let (map1, args1, first1) = self.program.call_info(c1);
                let ArrayMap::ConstMatMul { m, c: hc } = map1 else {
                    continue;
                };
                if m.rows != n || *hc != h || m.cols == 0 {
                    continue;
                }
                (m.cols, m.data().to_vec(), args1.to_vec(), first1)
            };
            let z1_slots = z1_first..z1_first + n * h;
            let z2_slots = z2_first..z2_first + n * c;

            if c == 1 {
                // Head A: `BinomialLogit` / `BernoulliLogit`, either from `self.logit_rows`
                // (`FactorGraph` path) or `y * eta - n * softplus(eta)` in `self.linear`
                // (`stan_mir` `bernoulli_logit_lpmf` / `binomial_logit_lpmf` path).
                let Some((b2_node, y_acc, trials_acc)) =
                    self.take_binomial_logit_head(n, c2, &z1_slots, &z2_slots)
                else {
                    continue;
                };
                let has_b1 = b1_raw.iter().any(Option::is_some);
                let has_b2 = b2_node.is_some();
                let mut params = w1_nodes;
                if has_b1 {
                    let zero = self.program.constant(0.0);
                    params.extend(b1_raw.into_iter().map(|b| b.unwrap_or(zero)));
                }
                params.extend(w2_nodes);
                if let Some(b2) = b2_node {
                    params.push(b2);
                }
                let mlp = FusedDenseMlp::new(
                    n,
                    d_in,
                    h,
                    1,
                    has_b1,
                    has_b2,
                    &x_col_major,
                    DenseHead::BinomialLogit {
                        y: y_acc,
                        trials: trials_acc,
                    },
                );
                let loss = self
                    .program
                    .call(ArrayMap::FusedDenseMlp(Box::new(mlp)), params)[0];
                self.term(loss, 1.0);
            } else {
                // Head B: `SoftmaxCrossEntropy` (`sum_i (logits[i, y[i]] - log_sum_exp(logits[i]))`).
                let mut lse_for_row: Vec<Option<u32>> = vec![None; n];
                let mut b2_opt: Vec<Option<Option<u32>>> = vec![None; c];
                let mut ok = true;
                for (&node, &coef) in &self.linear {
                    if coef != -1.0
                        || !matches!(self.program.node(node), TNode::Bin(BinOp::LogAddExp, _, _))
                    {
                        continue;
                    }
                    let leaves = self.collect_log_add_exp_leaves(node);
                    if leaves.len() != c {
                        continue;
                    }
                    let mut row_i: Option<usize> = None;
                    let mut col_seen = vec![false; c];
                    let mut row_biases = vec![None; c];
                    let mut row_ok = true;
                    for &leaf in &leaves {
                        let Some((flat_idx, b2_node)) = self.match_call_slot_plus_bias(leaf, c2)
                        else {
                            row_ok = false;
                            break;
                        };
                        let r = flat_idx % n;
                        let l = flat_idx / n;
                        if l >= c || col_seen[l] {
                            row_ok = false;
                            break;
                        }
                        if let Some(prev_r) = row_i {
                            if prev_r != r {
                                row_ok = false;
                                break;
                            }
                        } else {
                            row_i = Some(r);
                        }
                        col_seen[l] = true;
                        row_biases[l] = b2_node;
                    }
                    if !row_ok {
                        continue;
                    }
                    let r = row_i.expect("c >= 2");
                    if lse_for_row[r].is_some() {
                        ok = false;
                        break;
                    }
                    for l in 0..c {
                        if let Some(prev_b) = b2_opt[l] {
                            if prev_b != row_biases[l] {
                                ok = false;
                                break;
                            }
                        } else {
                            b2_opt[l] = Some(row_biases[l]);
                        }
                    }
                    if !ok {
                        break;
                    }
                    lse_for_row[r] = Some(node);
                }
                if !ok || !lse_for_row.iter().all(Option::is_some) {
                    continue;
                }
                let lse_nodes: Vec<u32> = lse_for_row.into_iter().map(Option::unwrap).collect();
                let b2_raw: Vec<Option<u32>> = b2_opt.into_iter().map(Option::flatten).collect();
                // Ensure `self.term(b2_node, -1.0)` will strictly undo `self.term(b2_node, +1.0)`.
                if b2_raw.iter().flatten().any(|&bn| {
                    self.program
                        .linearize(&[(bn, 1.0)])
                        .terms
                        .iter()
                        .any(|&(id, _)| matches!(self.program.node(id), TNode::Un(UnOp::Square, _)))
                }) {
                    continue;
                }
                // Match `z2[i, y[i]]` linear terms (exactly one `+1.0` class per row).
                let mut y_classes: Vec<u32> = vec![u32::MAX; n];
                let mut z2_lin_nodes: Vec<u32> = vec![u32::MAX; n];
                for (&node, &coef) in &self.linear {
                    if coef == 0.0 {
                        continue;
                    }
                    if let Some((call_i, flat_idx)) = self.program.call_index_of(node)
                        && call_i == c2
                    {
                        let r = flat_idx % n;
                        let l = flat_idx / n;
                        if coef != 1.0 || y_classes[r] != u32::MAX {
                            ok = false;
                            break;
                        }
                        y_classes[r] = node_id(l);
                        z2_lin_nodes[r] = node;
                    }
                }
                if !ok || y_classes.contains(&u32::MAX) {
                    continue;
                }
                let mut skip_linear = Vec::with_capacity(2 * n);
                skip_linear.extend_from_slice(&lse_nodes);
                skip_linear.extend_from_slice(&z2_lin_nodes);
                skip_linear.sort_unstable();
                if self.has_external_use(&z1_slots, &z2_slots, &skip_linear, &[]) {
                    continue;
                }

                // Replace matched linear terms with one `FusedDenseMlp` call.
                for i in 0..n {
                    self.linear.remove(&lse_nodes[i]);
                    self.linear.remove(&z2_lin_nodes[i]);
                    if let Some(b2_node) = b2_raw[y_classes[i] as usize] {
                        self.term(b2_node, -1.0);
                    }
                }
                let has_b1 = b1_raw.iter().any(Option::is_some);
                let has_b2 = b2_raw.iter().any(Option::is_some);
                let mut params = w1_nodes;
                if has_b1 {
                    let zero = self.program.constant(0.0);
                    params.extend(b1_raw.into_iter().map(|b| b.unwrap_or(zero)));
                }
                params.extend(w2_nodes);
                if has_b2 {
                    let zero = self.program.constant(0.0);
                    params.extend(b2_raw.into_iter().map(|b| b.unwrap_or(zero)));
                }
                let mlp = FusedDenseMlp::new(
                    n,
                    d_in,
                    h,
                    c,
                    has_b1,
                    has_b2,
                    &x_col_major,
                    DenseHead::SoftmaxCrossEntropy { y: y_classes },
                );
                let loss = self
                    .program
                    .call(ArrayMap::FusedDenseMlp(Box::new(mlp)), params)[0];
                self.term(loss, 1.0);
            }
        }
    }

    /// Match and remove a `BinomialLogit` / `BernoulliLogit` head for a `c == 1` `MatMul` `c2`,
    /// checking `self.logit_rows` first and falling back to `-n_i * softplus(eta_i)` terms in
    /// `self.linear` (emitted by `stan_mir` `bernoulli_logit_lpmf` / `binomial_logit_lpmf`).
    fn take_binomial_logit_head(
        &mut self,
        n: usize,
        c2: usize,
        z1_slots: &core::ops::Range<usize>,
        z2_slots: &core::ops::Range<usize>,
    ) -> Option<(Option<u32>, Vec<f64>, Vec<f64>)> {
        // 1. Deferred `FactorKind::BernoulliLogit` / `BinomialLogit` rows.
        let mut matched_idx = Vec::new();
        let mut y_acc = vec![0.0_f64; n];
        let mut trials_acc = vec![0.0_f64; n];
        let mut seen = vec![false; n];
        let mut b2_opt: Option<Option<u32>> = None;
        let mut ok = true;
        for (idx, &(eta, y_i, n_i)) in self.logit_rows.iter().enumerate() {
            if let Some((row_i, b2_node)) = self.match_call_slot_plus_bias(eta, c2) {
                if let Some(prev) = b2_opt {
                    if prev != b2_node {
                        ok = false;
                        break;
                    }
                } else {
                    b2_opt = Some(b2_node);
                }
                matched_idx.push(idx);
                y_acc[row_i] += y_i;
                trials_acc[row_i] += n_i;
                seen[row_i] = true;
            }
        }
        if ok && !matched_idx.is_empty() && seen.iter().all(|&s| s) {
            let mut skip_logit = vec![false; self.logit_rows.len()];
            for &idx in &matched_idx {
                skip_logit[idx] = true;
            }
            if !self.has_external_use(z1_slots, z2_slots, &[], &skip_logit) {
                let mut keep = Vec::with_capacity(self.logit_rows.len() - matched_idx.len());
                for (idx, row) in core::mem::take(&mut self.logit_rows)
                    .into_iter()
                    .enumerate()
                {
                    if !skip_logit[idx] {
                        keep.push(row);
                    }
                }
                self.logit_rows = keep;
                return Some((b2_opt.flatten(), y_acc, trials_acc));
            }
            return None;
        }

        // 2. Linearized `y_i * (z2[i] + b2) - n_i * softplus(z2[i] + b2)` in `self.linear`.
        let mut sp_nodes = Vec::new();
        let mut y_lin = vec![0.0_f64; n];
        let mut trials_lin = vec![0.0_f64; n];
        let mut seen_lin = vec![false; n];
        let mut b2_lin: Option<Option<u32>> = None;
        for (&node, &coef) in &self.linear {
            if !(coef < 0.0) {
                continue;
            }
            let TNode::Un(UnOp::Softplus, eta) = self.program.node(node) else {
                continue;
            };
            let Some((row_i, b2_node)) = self.match_call_slot_plus_bias(eta, c2) else {
                continue;
            };
            if row_i >= n {
                return None;
            }
            if let Some(prev) = b2_lin {
                if prev != b2_node {
                    return None;
                }
            } else {
                b2_lin = Some(b2_node);
            }
            sp_nodes.push(node);
            trials_lin[row_i] += -coef;
            seen_lin[row_i] = true;
        }
        if sp_nodes.is_empty() || !seen_lin.iter().all(|&s| s) {
            return None;
        }
        let b2_node = b2_lin.flatten();
        if let Some(bn) = b2_node
            && self
                .program
                .linearize(&[(bn, 1.0)])
                .terms
                .iter()
                .any(|&(id, _)| matches!(self.program.node(id), TNode::Un(UnOp::Square, _)))
        {
            return None;
        }
        let mut skip_linear = sp_nodes;
        for (&node, &coef) in &self.linear {
            if coef == 0.0 {
                continue;
            }
            if let Some((call_i, row_i)) = self.program.call_index_of(node)
                && call_i == c2
            {
                if row_i >= n {
                    return None;
                }
                y_lin[row_i] += coef;
                skip_linear.push(node);
            }
        }
        skip_linear.sort_unstable();
        if self.has_external_use(z1_slots, z2_slots, &skip_linear, &[]) {
            return None;
        }
        for id in &skip_linear {
            self.linear.remove(id);
        }
        if let Some(bn) = b2_node {
            let sum_y: f64 = y_lin.iter().sum();
            if sum_y != 0.0 {
                self.term(bn, -sum_y);
            }
        }
        Some((b2_node, y_lin, trials_lin))
    }

    /// Match `act_nodes[i + n * j] == tanh(z1[i + n * j] [+ b1[j]])` for a single
    /// `ArrayMap::ConstMatMul` call `c1` of shape `(n, d_in) @ (d_in, h)`.
    fn match_tanh_const_matmul(
        &self,
        n: usize,
        h: usize,
        act_nodes: &[u32],
    ) -> Option<(usize, Vec<Option<u32>>)> {
        let mut c1_opt: Option<usize> = None;
        let mut b1: Vec<Option<Option<u32>>> = vec![None; h];
        for j in 0..h {
            for i in 0..n {
                let flat = i + n * j;
                let pre = self.program.match_tanh(act_nodes[flat])?;
                let (c1, bias_node) = self.match_const_matmul_slot_plus_bias(pre, flat)?;
                if let Some(prev) = c1_opt {
                    if prev != c1 {
                        return None;
                    }
                } else {
                    c1_opt = Some(c1);
                }
                if let Some(prev_b) = b1[j] {
                    if prev_b != bias_node {
                        return None;
                    }
                } else {
                    b1[j] = Some(bias_node);
                }
            }
        }
        Some((c1_opt?, b1.into_iter().map(Option::flatten).collect()))
    }

    fn match_const_matmul_slot_plus_bias(
        &self,
        node: u32,
        expected_flat: usize,
    ) -> Option<(usize, Option<u32>)> {
        let is_cmm = |id: u32| -> Option<usize> {
            let (ci, flat) = self.program.call_index_of(id)?;
            if flat == expected_flat
                && matches!(self.program.call_info(ci).0, ArrayMap::ConstMatMul { .. })
            {
                Some(ci)
            } else {
                None
            }
        };
        if let Some(ci) = is_cmm(node) {
            return Some((ci, None));
        }
        if let TNode::Bin(BinOp::Add, a, b) = self.program.node(node) {
            if let Some(ci) = is_cmm(a) {
                return Some((ci, Some(b)));
            }
            if let Some(ci) = is_cmm(b) {
                return Some((ci, Some(a)));
            }
        }
        None
    }

    fn match_call_slot_plus_bias(
        &self,
        node: u32,
        target_call: usize,
    ) -> Option<(usize, Option<u32>)> {
        let is_target = |id: u32| -> Option<usize> {
            let (ci, flat) = self.program.call_index_of(id)?;
            (ci == target_call).then_some(flat)
        };
        if let Some(flat) = is_target(node) {
            return Some((flat, None));
        }
        if let TNode::Bin(BinOp::Add, a, b) = self.program.node(node) {
            if let Some(flat) = is_target(a) {
                return Some((flat, Some(b)));
            }
            if let Some(flat) = is_target(b) {
                return Some((flat, Some(a)));
            }
        }
        None
    }

    fn collect_log_add_exp_leaves(&self, root: u32) -> Vec<u32> {
        let mut leaves = Vec::new();
        let mut stack = vec![root];
        while let Some(cur) = stack.pop() {
            if let TNode::Bin(BinOp::LogAddExp, a, b) = self.program.node(cur) {
                stack.push(b);
                stack.push(a);
            } else {
                leaves.push(cur);
            }
        }
        leaves
    }

    /// Returns `true` if any remaining root outside the fused MLP reaches any slot in `z1_slots`
    /// or `z2_slots`.
    fn has_external_use(
        &self,
        z1_slots: &core::ops::Range<usize>,
        z2_slots: &core::ops::Range<usize>,
        skip_linear_sorted: &[u32],
        skip_logit: &[bool],
    ) -> bool {
        let n_nodes = self.program.n_nodes();
        let mut visited = vec![false; n_nodes];
        let mut stack: Vec<u32> = Vec::new();
        for (&id, &k) in &self.linear {
            if k != 0.0 && skip_linear_sorted.binary_search(&id).is_err() {
                stack.push(id);
            }
        }
        for (idx, &(eta, _, _)) in self.logit_rows.iter().enumerate() {
            if !skip_logit.get(idx).copied().unwrap_or(false) {
                stack.push(eta);
            }
        }
        for rows in self.select_rows.values() {
            for &(a, b, c, d) in rows {
                stack.extend([a, b, c, d]);
            }
        }
        for (_, args) in &self.cond_branch_rows {
            stack.extend_from_slice(args);
        }
        for (&sigma, g) in &self.groups {
            stack.push(sigma);
            for r in &g.rows {
                stack.extend(r.terms.iter().map(|&(a, _)| a));
            }
        }
        for r in &self.unit_rows {
            stack.extend(r.terms.iter().map(|&(a, _)| a));
        }
        while let Some(id) = stack.pop() {
            let idx = id as usize;
            if idx >= n_nodes || visited[idx] {
                continue;
            }
            visited[idx] = true;
            match self.program.node(id) {
                TNode::Slot(s) => {
                    if z1_slots.contains(&s) || z2_slots.contains(&s) {
                        return true;
                    }
                    if let Some((ci, _)) = self.program.call_index_of(id) {
                        stack.extend_from_slice(self.program.call_info(ci).1);
                    }
                }
                TNode::Un(_, a) => stack.push(a),
                TNode::Bin(_, a, b) => {
                    stack.push(a);
                    stack.push(b);
                }
                TNode::Const(_) | TNode::Hole => {}
            }
        }
        false
    }

    /// Reduce the rows and lay out the program.
    pub(crate) fn finish(mut self) -> Result<CompiledDensity, String> {
        self.fuse_dense_mlp_layers();
        self.lower_logit_rows();
        self.lower_select_rows();
        self.lower_cond_branch_rows()?;
        let mut gaussian_rows = self.unit_rows.len();
        let mut reduced: Vec<(Option<u32>, Option<u32>, f64, ReducedRows)> = Vec::new();
        for (sigma, g) in core::mem::take(&mut self.groups) {
            gaussian_rows += g.rows.len();
            if g.rows.len() == 1 {
                // A scale used once (per-observation noise) is cheaper in batched form.
                // Always divide by `sigma` before squaring so large/tiny residuals never
                // overflow or underflow `r^2` while `z = r / sigma` is ordinary.
                self.require(sigma, POSITIVE, "scale")?;
                let r = self.program.materialize(&g.rows[0]);
                let z = self.bin(BinOp::Div, r, sigma);
                let z2 = self.un(UnOp::Square, z);
                *self.linear.entry(z2).or_default() -= 0.5;
                let ls = self.un(UnOp::Ln, sigma);
                self.term(ls, -1.0);
                // Guard against underflow/overflow (`sigma == 0.0` or `+inf`) even when
                // `ln(exp(u)) -> u` folds away the `ln(sigma)` pole.
                let chk = self.un(UnOp::AssertPosFinite, sigma);
                self.term(chk, 1.0);
            } else {
                let rows = self.expand_products(g.rows);
                let log_sigma = self.un(UnOp::Ln, sigma);
                reduced.push((Some(sigma), Some(log_sigma), g.n, reduce_rows(rows)));
            }
        }
        let unit = core::mem::take(&mut self.unit_rows);
        if !unit.is_empty() {
            reduced.push((None, None, 0.0, reduce_rows(self.expand_products(unit))));
        }

        // Pair equal-weight opposite-sign `lgamma` terms (`+k * lgamma(a)` and `-k * lgamma(b)`)
        // into `k * (lgamma(a) - lgamma(b))` so large Stirling values (e.g. Student-t at
        // `nu = 1e250`) cancel before entering the flat linear dot-product accumulator.
        let mut pos_lg: Vec<(u32, f64)> = Vec::new();
        let mut neg_lg: Vec<(u32, f64)> = Vec::new();
        for (&id, &k) in &self.linear {
            if matches!(self.program.node(id), TNode::Un(UnOp::Lgamma, _)) {
                if k > 0.0 {
                    pos_lg.push((id, k));
                } else if k < 0.0 {
                    neg_lg.push((id, -k));
                }
            }
        }
        let mut used_neg = vec![false; neg_lg.len()];
        for (pid, pk) in pos_lg {
            if let Some(j) = neg_lg
                .iter()
                .enumerate()
                .position(|(j, &(_, nk))| !used_neg[j] && nk.to_bits() == pk.to_bits())
            {
                let nid = neg_lg[j].0;
                used_neg[j] = true;
                self.linear.remove(&pid);
                self.linear.remove(&nid);
                let diff = self.bin(BinOp::Sub, pid, nid);
                *self.linear.entry(diff).or_default() += pk;
            }
        }
        self.linear.retain(|_, k| *k != 0.0);
        if !self.offset.is_finite() {
            return Err("constant term is not finite".into());
        }

        let mut roots: Vec<u32> = self.linear.keys().copied().collect();
        for (sigma, log_sigma, _, r) in &reduced {
            roots.extend(sigma);
            roots.extend(log_sigma);
            roots.extend(r.sparse.iter().flat_map(|r| r.terms.iter().map(|t| t.0)));
            roots.extend(r.dense.iter().flat_map(|d| &d.atoms));
        }
        let (program, position) = self.program.finish(&roots);
        let stats = CompiledDensityStats {
            factors: self.factors,
            operations: program.operations(),
            gaussian_rows,
            reduced_rows: reduced
                .iter()
                .map(|(_, _, _, r)| {
                    r.sparse.len() + r.dense.iter().map(|d| d.q.len()).sum::<usize>()
                })
                .sum(),
        };
        let gaussians = reduced
            .into_iter()
            .map(|(sigma, log_sigma, n, r)| Gaussian::new(sigma, log_sigma, n, r, &position))
            .collect();
        let mut terms: Vec<(u32, f64)> = self
            .linear
            .iter()
            .map(|(&i, &k)| (position[i as usize], k))
            .collect();
        terms.sort_unstable_by_key(|t| t.0);
        let atoms = [terms.iter().map(|t| t.0).collect()];
        let (order, segments) = arrange(&atoms);
        let linear = segments
            .into_iter()
            .map(|mut s| LinearTerms {
                n: s.range.len(),
                atoms: s.columns.remove(0),
                coefs: Coefs::new(order[s.range].iter().map(|&i| terms[i].1).collect()),
            })
            .collect();
        Ok(CompiledDensity {
            dim: self.dim,
            transforms: self.transforms,
            program,
            linear,
            gaussians,
            offset: self.offset,
            stats,
        })
    }

    /// Replace entries of products `X v` by their terms in `v` where the rows outnumber the
    /// columns of `X`, so that the reduction can act on them.
    fn expand_products(&self, rows: Vec<Row>) -> Vec<Row> {
        let n = rows.len();
        let expand = |row: Row| {
            let mut seeds: Vec<(u32, f64)> = Vec::new();
            let mut expanded = false;
            for &(id, k) in &row.terms {
                match self.program.output_of(id) {
                    Some((ArrayMap::ConstMatMul { m, c: 1 }, args, i)) if m.cols < n => {
                        seeds.extend(args.iter().zip(m.row(i)).map(|(&a, x)| (a, k * x)));
                        expanded = true;
                    }
                    _ => seeds.push((id, k)),
                }
            }
            if !expanded {
                return row;
            }
            let mut out = self.program.linearize(&seeds);
            out.c += row.c;
            out
        };
        rows.into_iter().map(expand).collect()
    }
}

impl Gaussian {
    fn new(
        sigma: Option<u32>,
        log_sigma: Option<u32>,
        n: f64,
        rows: ReducedRows,
        position: &[u32],
    ) -> Self {
        let at = |id: u32| position[id as usize];
        let mut wide = Vec::new();
        let mut by_width: BTreeMap<usize, Vec<Row>> = BTreeMap::new();
        for mut row in rows.sparse {
            for t in &mut row.terms {
                t.0 = at(t.0);
            }
            row.terms.sort_unstable_by_key(|t| t.0);
            if row.terms.len() <= MAX_COLUMN_WIDTH {
                by_width.entry(row.terms.len()).or_default().push(row);
            } else {
                let atoms: Vec<u32> = row.terms.iter().map(|t| t.0).collect();
                wide.push(WideRow {
                    c: row.c,
                    atoms: Index::new(&atoms),
                    coefs: row.terms.iter().map(|t| t.1).collect(),
                });
            }
        }
        let mut narrow = Vec::new();
        for (w, rows) in by_width {
            let columns: Vec<Vec<u32>> = (0..w)
                .map(|j| rows.iter().map(|r| r.terms[j].0).collect())
                .collect();
            let (order, segments) = arrange(&columns);
            for s in segments {
                let members = &order[s.range];
                let coefs =
                    |j: usize| Coefs::new(members.iter().map(|&i| rows[i].terms[j].1).collect());
                narrow.push(ColumnRows {
                    c: members.iter().map(|&i| rows[i].c).collect(),
                    columns: s
                        .columns
                        .into_iter()
                        .enumerate()
                        .map(|(j, atoms)| (atoms, coefs(j)))
                        .collect(),
                });
            }
        }
        let dense = rows
            .dense
            .into_iter()
            .map(|d| DenseRows {
                atoms: Index::new(&d.atoms.iter().map(|&a| at(a)).collect::<Vec<u32>>()),
                r: d.r,
                q: d.q,
            })
            .collect();
        Self {
            sigma: sigma.map(at),
            log_sigma: log_sigma.map(at),
            n,
            rss_0: rows.rss_0,
            res_0: rows.res_0,
            narrow,
            wide,
            dense,
        }
    }
}

/// Triangular rows over the nodes `atoms`.
struct Triangle {
    atoms: Vec<u32>,
    r: Vec<f64>,
    q: Vec<f64>,
}

/// Rows equivalent to the input: `sum_in r^2 = rss_0 + sum_sparse r^2 + sum_dense |q + R z|^2`
/// for every value of the atoms. `res_0` preserves the un-squared Euclidean norm `||r_0||_2`
/// when tiny `y` underflows `rss_0 = ||r_0||_2^2` to `0.0`.
struct ReducedRows {
    rss_0: f64,
    res_0: f64,
    sparse: Vec<Row>,
    dense: Vec<Triangle>,
}

fn reduce_rows(rows: Vec<Row>) -> ReducedRows {
    let (mut rss_0, mut res_0, cells) = merge_equal_slopes(rows);
    let mut by_support: BTreeMap<Vec<u32>, Vec<Row>> = BTreeMap::new();
    for row in cells {
        let support = row.terms.iter().map(|t| t.0).collect();
        by_support.entry(support).or_default().push(row);
    }
    let (mut sparse, mut dense) = (Vec::new(), Vec::new());
    for (atoms, rows) in by_support {
        if atoms.len() <= MAX_QR_ATOMS && rows.len() > atoms.len() + 1 {
            let (d, rest) = triangularize(atoms, &rows);
            dense.push(d);
            rss_0 += rest * rest;
            res_0 = res_0.hypot(rest);
        } else {
            sparse.extend(rows);
        }
    }
    // Rows over differing supports (dummy-coded designs) can still share few atoms overall.
    let mut union: Vec<u32> = dense
        .iter()
        .flat_map(|d| d.atoms.iter().copied())
        .chain(sparse.iter().flat_map(|r| r.terms.iter().map(|t| t.0)))
        .collect();
    union.sort_unstable();
    union.dedup();
    let p = union.len();
    let cost = sparse.iter().map(|r| r.terms.len()).sum::<usize>()
        + dense
            .iter()
            .map(|d| d.atoms.len() * (d.atoms.len() + 1) / 2)
            .sum::<usize>();
    if dense.len() + sparse.len() > 1 && p > 0 && p <= MAX_QR_ATOMS && p * (p + 1) / 2 < cost {
        for d in dense.drain(..) {
            let w = d.atoms.len();
            sparse.extend(d.q.iter().enumerate().map(|(i, &c)| Row {
                c,
                terms: (i..w).map(|j| (d.atoms[j], d.r[i * w + j])).collect(),
            }));
        }
        let (d, rest) = triangularize(union, &sparse);
        rss_0 += rest * rest;
        res_0 = res_0.hypot(rest);
        sparse.clear();
        dense.push(d);
    }
    ReducedRows {
        rss_0,
        res_0,
        sparse,
        dense,
    }
}

/// `n` rows `c_i + m` with a common `m` satisfy
/// `sum (c_i + m)^2 = n (mean(c) + m)^2 + sum (c_i - mean(c))^2`.
/// Returns `(rss_0, res_0, cells)` where `rss_0` is the Welford sum of squares (bit-exact on
/// normal scales) and `res_0` is the scale-invariant un-squared Euclidean norm `||r_0||_2`
/// (preserving tiny residuals when `rss_0` underflows to `0.0`).
fn merge_equal_slopes(rows: Vec<Row>) -> (f64, f64, Vec<Row>) {
    struct Cell {
        row: Row,
        n: f64,
        within: f64,
        cs: Vec<f64>,
    }
    let mut index: HashMap<Vec<(u32, u64)>, usize> = HashMap::with_capacity(rows.len());
    let mut cells: Vec<Cell> = Vec::new();
    for row in rows {
        let key = row.terms.iter().map(|&(a, k)| (a, k.to_bits())).collect();
        if let Some(&i) = index.get(&key) {
            let cell = &mut cells[i];
            cell.cs.push(row.c);
            cell.n += 1.0;
            let delta = row.c - cell.row.c;
            cell.row.c += delta / cell.n;
            cell.within += delta * (row.c - cell.row.c);
        } else {
            let c0 = row.c;
            index.insert(key, cells.len());
            cells.push(Cell {
                row,
                n: 1.0,
                within: 0.0,
                cs: vec![c0],
            });
        }
    }
    let mut rss_0 = 0.0_f64;
    let mut res_0 = 0.0_f64;
    let mut out = Vec::with_capacity(cells.len());
    for Cell {
        mut row,
        n,
        within,
        cs,
    } in cells
    {
        rss_0 += within;
        let mean = row.c;
        let scale = cs.iter().fold(0.0_f64, |s, &c| s.max((c - mean).abs()));
        let within_norm = if scale == 0.0 {
            0.0
        } else {
            scale
                * cs.iter()
                    .map(|&c| ((c - mean) / scale).powi(2))
                    .sum::<f64>()
                    .sqrt()
        };
        res_0 = res_0.hypot(within_norm);
        if row.terms.is_empty() {
            rss_0 += n * mean * mean;
            res_0 = res_0.hypot(n.sqrt() * mean.abs());
            continue;
        }
        let w = n.sqrt();
        row.c *= w;
        for t in &mut row.terms {
            t.1 *= w;
        }
        out.push(row);
    }
    (rss_0, res_0, out)
}

/// Householder QR of the rows `[A | c]`. Returns `(R, q)` and the un-squared residual norm
/// `|rest|` with `sum_i (c_i + a_i' z)^2 = |q + R z|^2 + rest^2`.
fn triangularize(atoms: Vec<u32>, rows: &[Row]) -> (Triangle, f64) {
    let p = atoms.len();
    let w = p + 1;
    // Work in chunks appended below the running factor, so memory stays `O(p^2)`.
    let chunk = (4 * w).max(64);
    let mut m: Vec<f64> = Vec::with_capacity((w + chunk) * w);
    for part in rows.chunks(chunk) {
        for row in part {
            let start = m.len();
            m.resize(start + w, 0.0);
            for &(a, k) in &row.terms {
                let j = atoms.binary_search(&a).expect("atom outside the support");
                m[start + j] = k;
            }
            m[start + p] = row.c;
        }
        householder_in_place(&mut m, w);
    }
    let n = m.len() / w;
    let mut r = vec![0.0; p * p];
    let mut q = vec![0.0; p];
    for i in 0..p.min(n) {
        r[i * p + i..(i + 1) * p].copy_from_slice(&m[i * w + i..i * w + p]);
        q[i] = m[i * w + p];
    }
    let rest = if n > p { m[p * w + p].abs() } else { 0.0 };
    (Triangle { atoms, r, q }, rest)
}

/// Replace the row-major matrix `m` with `w` columns by its upper triangular QR factor
/// (at most `w` rows are kept). Reflector vectors are normalized by column `scale` so
/// tiny (`1e-200`) or huge (`1e200`) columns never underflow/overflow `half_sq`.
fn householder_in_place(m: &mut Vec<f64>, w: usize) {
    let n = m.len() / w;
    let mut dots = vec![0.0; w];
    for k in 0..w.min(n) {
        let scale = (k..n).fold(0.0_f64, |s, i| s.max(m[i * w + k].abs()));
        if scale == 0.0 {
            continue;
        }
        let norm_s = (k..n)
            .map(|i| (m[i * w + k] / scale).powi(2))
            .sum::<f64>()
            .sqrt();
        let head_s = m[k * w + k] / scale;
        let alpha_s = if head_s > 0.0 { -norm_s } else { norm_s };
        // Scaled reflector `v_s = x / scale - alpha_s e_1`; `|v_s|^2 / 2 = alpha_s (alpha_s - head_s)`.
        let half_sq_s = alpha_s * (alpha_s - head_s);
        for i in (k + 1)..n {
            m[i * w + k] /= scale;
        }
        m[k * w + k] = head_s - alpha_s;
        dots[k + 1..].fill(0.0);
        for i in k..n {
            let row = &m[i * w..(i + 1) * w];
            let v = row[k];
            for (d, &x) in dots[k + 1..].iter_mut().zip(&row[k + 1..]) {
                *d += v * x;
            }
        }
        for i in k..n {
            let row = &mut m[i * w..(i + 1) * w];
            let f = row[k] / half_sq_s;
            for (x, &d) in row[k + 1..].iter_mut().zip(&dots[k + 1..]) {
                *x -= f * d;
            }
            row[k] = 0.0;
        }
        m[k * w + k] = scale * alpha_s;
    }
    m.truncate(w.min(n) * w);
}

#[cfg(test)]
mod tests {
    use numenomics_core::rng::{PhaseDomain, Substream};

    use super::*;

    fn normals(n: usize, seed: u64, scale: f64) -> Vec<f64> {
        let mut r = Substream::new(seed, PhaseDomain::Production, 0, 0);
        (0..n).map(|_| scale * r.normal_f64()).collect()
    }

    impl DensityBuilder {
        /// Compile without `fuse_dense_mlp_layers` for exact unfused-vs-fused parity testing.
        fn finish_unfused(mut self) -> CompiledDensity {
            self.lower_logit_rows();
            let mut gaussian_rows = self.unit_rows.len();
            let mut reduced: Vec<(Option<u32>, Option<u32>, f64, ReducedRows)> = Vec::new();
            for (sigma, g) in core::mem::take(&mut self.groups) {
                gaussian_rows += g.rows.len();
                let rows = self.expand_products(g.rows);
                let log_sigma = self.un(UnOp::Ln, sigma);
                reduced.push((Some(sigma), Some(log_sigma), g.n, reduce_rows(rows)));
            }
            let unit = core::mem::take(&mut self.unit_rows);
            if !unit.is_empty() {
                reduced.push((None, None, 0.0, reduce_rows(self.expand_products(unit))));
            }
            self.linear.retain(|_, k| *k != 0.0);
            let mut roots: Vec<u32> = self.linear.keys().copied().collect();
            for (sigma, log_sigma, _, r) in &reduced {
                roots.extend(sigma);
                roots.extend(log_sigma);
                roots.extend(r.sparse.iter().flat_map(|r| r.terms.iter().map(|t| t.0)));
                roots.extend(r.dense.iter().flat_map(|d| &d.atoms));
            }
            let (program, position) = self.program.finish(&roots);
            let stats = CompiledDensityStats {
                factors: self.factors,
                operations: program.operations(),
                gaussian_rows,
                reduced_rows: reduced
                    .iter()
                    .map(|(_, _, _, r)| {
                        r.sparse.len() + r.dense.iter().map(|d| d.q.len()).sum::<usize>()
                    })
                    .sum(),
            };
            let gaussians = reduced
                .into_iter()
                .map(|(sigma, log_sigma, n, r)| Gaussian::new(sigma, log_sigma, n, r, &position))
                .collect();
            let mut terms: Vec<(u32, f64)> = self
                .linear
                .iter()
                .map(|(&i, &k)| (position[i as usize], k))
                .collect();
            terms.sort_unstable_by_key(|t| t.0);
            let atoms = [terms.iter().map(|t| t.0).collect()];
            let (order, segments) = arrange(&atoms);
            let linear = segments
                .into_iter()
                .map(|mut s| LinearTerms {
                    n: s.range.len(),
                    atoms: s.columns.remove(0),
                    coefs: Coefs::new(order[s.range].iter().map(|&i| terms[i].1).collect()),
                })
                .collect();
            CompiledDensity {
                dim: self.dim,
                transforms: self.transforms,
                program,
                linear,
                gaussians,
                offset: self.offset,
                stats,
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_softmax_bnn(
        n: usize,
        d_in: usize,
        h: usize,
        c: usize,
        has_b1: bool,
        has_b2: bool,
        x_col: Vec<f64>,
        y: &[usize],
        extra_logit_use: bool,
    ) -> DensityBuilder {
        let n_w1 = d_in * h;
        let n_b1 = if has_b1 { h } else { 0 };
        let n_w2 = h * c;
        let n_b2 = if has_b2 { c } else { 0 };
        let dim = n_w1 + n_b1 + n_w2 + n_b2;
        let mut b = DensityBuilder::over_reals(dim);

        // Standard normal prior on all parameters.
        for s in 0..dim {
            b.add_factor(&FactorKind::StdNormal, &[Expr::Slot(s)])
                .unwrap();
        }
        let w1: Vec<Expr> = (0..n_w1).map(Expr::Slot).collect();
        let b1: Vec<Expr> = (n_w1..n_w1 + n_b1).map(Expr::Slot).collect();
        let w2: Vec<Expr> = (n_w1 + n_b1..n_w1 + n_b1 + n_w2).map(Expr::Slot).collect();
        let b2: Vec<Expr> = (n_w1 + n_b1 + n_w2..dim).map(Expr::Slot).collect();

        let z1 = b
            .call(
                ArrayMap::ConstMatMul {
                    m: ConstMatrix::new(n, d_in, x_col),
                    c: h,
                },
                &w1,
            )
            .unwrap();
        let mut act = Vec::with_capacity(n * h);
        for j in 0..h {
            for i in 0..n {
                let pre = if has_b1 {
                    z1[i + n * j].clone() + b1[j].clone()
                } else {
                    z1[i + n * j].clone()
                };
                let t = Expr::c(2.0) * (Expr::c(2.0) * pre).sigmoid() - Expr::c(1.0);
                act.push(b.bind(&t).unwrap());
            }
        }
        let mut mm_args = act;
        mm_args.extend(w2);
        let z2 = b
            .call(
                ArrayMap::MatMul {
                    r: n,
                    k: h,
                    c,
                    active: [true, true],
                },
                &mm_args,
            )
            .unwrap();
        let mut logits = Vec::with_capacity(n * c);
        for l in 0..c {
            for i in 0..n {
                let lg = if has_b2 {
                    z2[i + n * l].clone() + b2[l].clone()
                } else {
                    z2[i + n * l].clone()
                };
                logits.push(b.bind(&lg).unwrap());
            }
        }
        for i in 0..n {
            let mut lse = logits[i].clone();
            for l in 1..c {
                lse = lse.log_add_exp(logits[i + n * l].clone());
            }
            let term = logits[i + n * y[i]].clone() - lse;
            b.add_factor(&FactorKind::Expression, &[term]).unwrap();
        }
        if extra_logit_use {
            let penalty = Expr::c(-0.1) * logits[0].clone().square();
            b.add_factor(&FactorKind::Expression, &[penalty]).unwrap();
        }
        b
    }

    fn build_logit_bnn(
        n: usize,
        d_in: usize,
        h: usize,
        has_b1: bool,
        has_b2: bool,
        x_col: Vec<f64>,
        y: &[bool],
    ) -> DensityBuilder {
        let n_w1 = d_in * h;
        let n_b1 = if has_b1 { h } else { 0 };
        let n_w2 = h;
        let n_b2 = usize::from(has_b2);
        let dim = n_w1 + n_b1 + n_w2 + n_b2;
        let mut b = DensityBuilder::over_reals(dim);

        for s in 0..dim {
            b.add_factor(&FactorKind::StdNormal, &[Expr::Slot(s)])
                .unwrap();
        }
        let w1: Vec<Expr> = (0..n_w1).map(Expr::Slot).collect();
        let b1: Vec<Expr> = (n_w1..n_w1 + n_b1).map(Expr::Slot).collect();
        let w2: Vec<Expr> = (n_w1 + n_b1..n_w1 + n_b1 + n_w2).map(Expr::Slot).collect();

        let z1 = b
            .call(
                ArrayMap::ConstMatMul {
                    m: ConstMatrix::new(n, d_in, x_col),
                    c: h,
                },
                &w1,
            )
            .unwrap();
        let mut act = Vec::with_capacity(n * h);
        for j in 0..h {
            for i in 0..n {
                let pre = if has_b1 {
                    z1[i + n * j].clone() + b1[j].clone()
                } else {
                    z1[i + n * j].clone()
                };
                let t = Expr::c(2.0) * (Expr::c(2.0) * pre).sigmoid() - Expr::c(1.0);
                act.push(b.bind(&t).unwrap());
            }
        }
        let mut mm_args = act;
        mm_args.extend(w2);
        let z2 = b
            .call(
                ArrayMap::MatMul {
                    r: n,
                    k: h,
                    c: 1,
                    active: [true, true],
                },
                &mm_args,
            )
            .unwrap();
        for i in 0..n {
            let eta = if has_b2 {
                z2[i].clone() + Expr::Slot(dim - 1)
            } else {
                z2[i].clone()
            };
            b.add_factor(&FactorKind::BernoulliLogit { y: y[i] }, &[eta])
                .unwrap();
        }
        b
    }

    #[test]
    fn compiled_density_fuses_softmax_bnn_and_matches_unfused_and_fd() {
        for (case_idx, &(n, d_in, h, c, has_b1, has_b2)) in [
            (1, 4, 1, 2, true, true),
            (23, 7, 8, 3, true, true),
            (25, 6, 16, 5, false, true),
            (50, 12, 8, 10, true, true),
            (17, 5, 8, 4, true, false),
        ]
        .iter()
        .enumerate()
        {
            let x = normals(n * d_in, 800 + case_idx as u64, 0.5);
            let y: Vec<usize> = (0..n).map(|i| (i * 5 + 1) % c).collect();
            let b_fused = build_softmax_bnn(n, d_in, h, c, has_b1, has_b2, x.clone(), &y, false);
            let b_unfused = b_fused.clone();

            let fused = b_fused.finish().unwrap();
            let unfused = b_unfused.finish_unfused();

            assert!(
                fused
                    .program
                    .has_map(|m| matches!(m, ArrayMap::FusedDenseMlp(_))),
                "expected FusedDenseMlp for ({n},{d_in},{h},{c})"
            );
            assert!(
                !fused.program.has_map(|m| matches!(
                    m,
                    ArrayMap::ConstMatMul { .. }
                        | ArrayMap::MatMul { .. }
                        | ArrayMap::LogSumExpRows { .. }
                )),
                "unfused intermediates should be eliminated"
            );

            let theta = normals(fused.dim(), 900 + case_idx as u64, 0.35);
            let (mut sc_f, mut sc_u) = (DensityScratch::default(), DensityScratch::default());
            let (mut gf, mut gu) = (vec![0.0; fused.dim()], vec![0.0; unfused.dim()]);
            let lp_f = fused.log_density_grad(&theta, &mut gf, &mut sc_f);
            let lp_u = unfused.log_density_grad(&theta, &mut gu, &mut sc_u);
            let lp_f_val = fused.log_density(&theta, &mut sc_f);

            assert!(
                (lp_f - lp_u).abs() <= 1e-12 * lp_u.abs().max(1.0),
                "({n},{d_in},{h},{c}) lp: {lp_f} vs {lp_u}"
            );
            assert!(
                (lp_f - lp_f_val).abs() <= 1e-14 * lp_u.abs().max(1.0),
                "log_density vs log_density_grad mismatch"
            );
            let top = gu.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
            for (k, (&a, &b)) in gf.iter().zip(&gu).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-12 * top,
                    "({n},{d_in},{h},{c}) grad[{k}]: {a} vs {b}"
                );
            }
            if fused.dim() <= 120 {
                let step = 1e-3;
                for p in 0..fused.dim() {
                    let mut at = |delta: f64| {
                        let mut pt = theta.clone();
                        pt[p] += delta;
                        fused.log_density(&pt, &mut sc_f)
                    };
                    let fd = (8.0 * (at(step) - at(-step)) - (at(2.0 * step) - at(-2.0 * step)))
                        / (12.0 * step);
                    assert!(
                        (gf[p] - fd).abs() <= 1e-10 * top,
                        "({n},{d_in},{h},{c}) FD[{p}]: {} vs {fd}",
                        gf[p]
                    );
                }
            }
        }
    }

    #[test]
    fn compiled_density_fuses_binomial_logit_bnn_and_matches_unfused_and_fd() {
        for (case_idx, &(n, d_in, h, has_b1, has_b2)) in [
            (1, 4, 1, true, true),
            (23, 30, 8, true, true),
            (25, 9, 16, false, true),
            (49, 10, 8, true, false),
        ]
        .iter()
        .enumerate()
        {
            let x = normals(n * d_in, 1000 + case_idx as u64, 0.45);
            let y: Vec<bool> = (0..n).map(|i| i % 2 == 1).collect();
            let b_fused = build_logit_bnn(n, d_in, h, has_b1, has_b2, x, &y);
            let b_unfused = b_fused.clone();

            let fused = b_fused.finish().unwrap();
            let unfused = b_unfused.finish_unfused();

            assert!(
                fused
                    .program
                    .has_map(|m| matches!(m, ArrayMap::FusedDenseMlp(_))),
                "expected FusedDenseMlp for logit ({n},{d_in},{h})"
            );

            let theta = normals(fused.dim(), 1100 + case_idx as u64, 0.35);
            let (mut sc_f, mut sc_u) = (DensityScratch::default(), DensityScratch::default());
            let (mut gf, mut gu) = (vec![0.0; fused.dim()], vec![0.0; unfused.dim()]);
            let lp_f = fused.log_density_grad(&theta, &mut gf, &mut sc_f);
            let lp_u = unfused.log_density_grad(&theta, &mut gu, &mut sc_u);
            let lp_f_val = fused.log_density(&theta, &mut sc_f);

            assert!(
                (lp_f - lp_u).abs() <= 1e-12 * lp_u.abs().max(1.0),
                "logit ({n},{d_in},{h}) lp: {lp_f} vs {lp_u}"
            );
            assert!((lp_f - lp_f_val).abs() <= 1e-14 * lp_u.abs().max(1.0));
            let top = gu.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
            for (k, (&a, &b)) in gf.iter().zip(&gu).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-12 * top,
                    "logit ({n},{d_in},{h}) grad[{k}]: {a} vs {b}"
                );
            }
            if fused.dim() <= 120 {
                let step = 1e-3;
                for p in 0..fused.dim() {
                    let mut at = |delta: f64| {
                        let mut pt = theta.clone();
                        pt[p] += delta;
                        fused.log_density(&pt, &mut sc_f)
                    };
                    let fd = (8.0 * (at(step) - at(-step)) - (at(2.0 * step) - at(-2.0 * step)))
                        / (12.0 * step);
                    assert!(
                        (gf[p] - fd).abs() <= 1e-10 * top,
                        "logit ({n},{d_in},{h}) FD[{p}]: {} vs {fd}",
                        gf[p]
                    );
                }
            }
        }
    }

    #[test]
    fn external_logit_use_declines_mlp_fusion_and_uses_col_major_lse_run() {
        let (n, d_in, h, c) = (32, 8, 8, 6);
        let x = normals(n * d_in, 1200, 0.5);
        let y: Vec<usize> = (0..n).map(|i| i % c).collect();
        let b = build_softmax_bnn(n, d_in, h, c, true, true, x, &y, true);
        let b_ref = b.clone();
        let compiled = b.finish().unwrap();
        let reference = b_ref.finish_unfused();

        assert!(
            !compiled
                .program
                .has_map(|m| matches!(m, ArrayMap::FusedDenseMlp(_))),
            "external use of logits[0] must decline FusedDenseMlp"
        );
        assert!(
            compiled.program.has_col_major_lse_run(n, c),
            "column-major logits should emit zero-copy col_major LogSumExpRows with Index::Run"
        );

        let theta = normals(compiled.dim(), 1201, 0.3);
        let (mut sc1, mut sc2) = (DensityScratch::default(), DensityScratch::default());
        let (mut g1, mut g2) = (vec![0.0; compiled.dim()], vec![0.0; compiled.dim()]);
        let lp1 = compiled.log_density_grad(&theta, &mut g1, &mut sc1);
        let lp2 = reference.log_density_grad(&theta, &mut g2, &mut sc2);
        assert!((lp1 - lp2).abs() <= 1e-13 * lp2.abs().max(1.0));
        let top = g2.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
        for (&a, &b) in g1.iter().zip(&g2) {
            assert!((a - b).abs() <= 1e-13 * top);
        }
    }

    #[test]
    fn compiled_density_fuses_linearized_bernoulli_logit_bnn_and_matches_unfused() {
        // Exercises the `stan_mir` `bernoulli_logit_lpmf` lowering (`y * eta - softplus(eta)`
        // emitted through `DensityBuilder::term` into `self.linear`, with affine-shifted biases).
        let (n, d_in, h) = (35, 10, 8);
        let x = normals(n * d_in, 1300, 0.45);
        let y: Vec<f64> = (0..n).map(|i| f64::from(u8::from(i % 3 != 0))).collect();
        let dim = d_in * h + h + h + 1;
        let mut b = DensityBuilder::over_reals(dim);
        let w1: Vec<Expr> = (0..d_in * h).map(Expr::Slot).collect();
        let w2: Vec<Expr> = (0..h).map(|j| Expr::Slot(d_in * h + h + j)).collect();
        let z1 = b
            .call(
                ArrayMap::ConstMatMul {
                    m: ConstMatrix::new(n, d_in, x),
                    c: h,
                },
                &w1,
            )
            .unwrap();
        let mut act = Vec::with_capacity(n * h);
        for j in 0..h {
            let b1_shifted = Expr::Slot(d_in * h + j) + Expr::c(0.15 * (j as f64 + 1.0));
            let b1_ref = b.bind(&b1_shifted).unwrap();
            for i in 0..n {
                let pre = z1[i + n * j].clone() + b1_ref.clone();
                let t = Expr::c(2.0) * (Expr::c(2.0) * pre).sigmoid() - Expr::c(1.0);
                act.push(b.bind(&t).unwrap());
            }
        }
        let mut mm_args = act;
        mm_args.extend(w2);
        let z2 = b
            .call(
                ArrayMap::MatMul {
                    r: n,
                    k: h,
                    c: 1,
                    active: [true, true],
                },
                &mm_args,
            )
            .unwrap();
        let b2_shifted = Expr::Slot(dim - 1) + Expr::c(-0.37);
        let b2_ref = b.bind(&b2_shifted).unwrap();
        let mut lp = Expr::c(0.0);
        for i in 0..n {
            let eta = z2[i].clone() + b2_ref.clone();
            lp = lp + Expr::c(y[i]) * eta.clone() - eta.softplus();
        }
        let lp_node = b.program.expr(&lp).unwrap();
        b.term(lp_node, 1.0);
        // Add a Gaussian prior on b2 to ensure `b2`'s other linear/quadratic terms survive intact.
        b.add_factor(&FactorKind::Normal, &[b2_ref, Expr::c(0.0), Expr::c(2.0)])
            .unwrap();

        let b_unfused = b.clone();
        let fused = b.finish().unwrap();
        let unfused = b_unfused.finish_unfused();
        assert!(
            fused
                .program
                .has_map(|m| matches!(m, ArrayMap::FusedDenseMlp(_))),
            "expected FusedDenseMlp on linearized stan_mir bernoulli_logit_lpmf"
        );

        let theta = normals(dim, 1301, 0.35);
        let (mut sc_f, mut sc_u) = (DensityScratch::default(), DensityScratch::default());
        let (mut gf, mut gu) = (vec![0.0; dim], vec![0.0; dim]);
        let lp_f = fused.log_density_grad(&theta, &mut gf, &mut sc_f);
        let lp_u = unfused.log_density_grad(&theta, &mut gu, &mut sc_u);
        assert!(
            (lp_f - lp_u).abs() <= 1e-12 * lp_u.abs().max(1.0),
            "lp mismatch: {lp_f} vs {lp_u}"
        );
        let top = gu.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
        for (k, (&a, &b)) in gf.iter().zip(&gu).enumerate() {
            assert!(
                (a - b).abs() <= 1e-12 * top,
                "grad[{k}] mismatch: {a} vs {b}"
            );
        }
    }

    fn assert_compiled_hvp_matches_fd(
        density: &CompiledDensity,
        theta: &[f64],
        v: &[f64],
        eps: f64,
        tol: f64,
        label: &str,
    ) {
        let d = density.dim();
        let mut sc = DensityScratch::default();
        let mut hvp = vec![0.0; d];
        let lp_hvp = density
            .log_density_hvp(theta, v, &mut hvp, &mut sc)
            .unwrap_or_else(|| panic!("{label}: expected Some from log_density_hvp"));
        let mut g = vec![0.0; d];
        let lp_g = density.log_density_grad(theta, &mut g, &mut sc);
        assert!(
            (lp_hvp - lp_g).abs() <= 1e-10 * (1.0 + lp_g.abs()),
            "{label}: lp mismatch {lp_hvp} vs {lp_g}"
        );
        let tp: Vec<f64> = theta.iter().zip(v).map(|(&x, &vi)| x + eps * vi).collect();
        let tm: Vec<f64> = theta.iter().zip(v).map(|(&x, &vi)| x - eps * vi).collect();
        let (mut gp, mut gm) = (vec![0.0; d], vec![0.0; d]);
        let _ = density.log_density_grad(&tp, &mut gp, &mut sc);
        let _ = density.log_density_grad(&tm, &mut gm, &mut sc);
        for i in 0..d {
            let fd = (gp[i] - gm[i]) / (2.0 * eps);
            let scale = 1.0 + fd.abs().max(hvp[i].abs());
            let err = (hvp[i] - fd).abs() / scale;
            assert!(
                err < tol,
                "{label} coord {i}: ad={} fd={} rel_err={err:e}",
                hvp[i],
                fd
            );
        }
    }

    #[test]
    fn hvp_matches_central_fd_across_every_unop_and_tail_asymptotics() {
        // Test every smooth UnOp (including NormalLcdf, NormalLccdf, and AssertPosFinite).
        let unops: [(&str, fn(Expr) -> Expr, f64); 21] = [
            ("Neg", |x| -x, 0.7),
            ("Abs_pos", Expr::abs, 0.7),
            ("Abs_neg", Expr::abs, -0.7),
            ("Exp", Expr::exp, 0.4),
            ("Ln", Expr::ln, 1.3),
            ("Sqrt", Expr::sqrt, 1.7),
            ("Square", Expr::square, -0.8),
            ("Recip", Expr::recip, 1.4),
            ("Sin", |x| x.apply(UnOp::Sin), 0.6),
            ("Cos", |x| x.apply(UnOp::Cos), 0.6),
            ("Atan", |x| x.apply(UnOp::Atan), 0.9),
            ("Ln1p", |x| x.apply(UnOp::Ln1p), 0.8),
            ("Expm1", |x| x.apply(UnOp::Expm1), 0.5),
            ("Softplus", Expr::softplus, -0.6),
            ("Sigmoid", Expr::sigmoid, 0.5),
            ("LogSigmoid", Expr::log_sigmoid, -0.4),
            ("Erf", |x| x.apply(UnOp::Erf), 0.7),
            ("NormalLcdf", Expr::normal_lcdf, 0.0),
            ("NormalLccdf", Expr::normal_lccdf, 0.0),
            ("Lgamma", |x| x.apply(UnOp::Lgamma), 2.3),
            ("PowI3", |x| x.powi(3), -0.9),
        ];
        for (name, build, x0) in unops {
            let mut b = DensityBuilder::over_reals(2);
            // Nonlinear composition so both f'(x) and f''(x) are exercised across 2 coords.
            let arg = Expr::slot(0) + Expr::c(0.3) * Expr::slot(1).square();
            let lp = build(arg) + Expr::slot(0).square() * Expr::c(-0.1);
            b.add_factor(&FactorKind::Expression, &[lp]).unwrap();
            let density = b.finish().unwrap();
            assert_compiled_hvp_matches_fd(&density, &[x0, 0.4], &[0.8, -0.5], 1e-6, 1e-6, name);
        }

        // AssertPosFinite: 0.0 derivative for x > 0, OutsideSupport (-inf) for x <= 0.
        let mut b = DensityBuilder::over_reals(1);
        let lp = Expr::slot(0).apply(UnOp::AssertPosFinite) - Expr::c(0.5) * Expr::slot(0).square();
        b.add_factor(&FactorKind::Expression, &[lp]).unwrap();
        let d_apf = b.finish().unwrap();
        assert_compiled_hvp_matches_fd(&d_apf, &[1.5], &[0.7], 1e-6, 1e-6, "AssertPosFinite");
        let mut sc = DensityScratch::default();
        let mut hvp = [1.0];
        assert_eq!(
            d_apf.log_density_hvp(&[-0.5], &[1.0], &mut hvp, &mut sc),
            Some(f64::NEG_INFINITY)
        );
        assert_eq!(hvp[0], 0.0);

        // NormalLcdf and NormalLccdf across origin, moderate tails, and extreme tails (+/-9000)
        // where naive `-r * (x + r)` suffers catastrophic cancellation.
        for (name, op, pts) in [
            (
                "NormalLcdf",
                UnOp::NormalLcdf,
                [-9000.0_f64, -50.0, -30.5, -29.5, -2.0, 0.0, 2.0],
            ),
            (
                "NormalLccdf",
                UnOp::NormalLccdf,
                [-2.0_f64, 0.0, 2.0, 29.5, 30.5, 50.0, 9000.0],
            ),
        ] {
            let mut b = DensityBuilder::over_reals(1);
            b.add_factor(&FactorKind::Expression, &[Expr::slot(0).apply(op)])
                .unwrap();
            let density = b.finish().unwrap();
            for x in pts {
                let mut hvp = [0.0];
                let lp = density
                    .log_density_hvp(&[x], &[1.0], &mut hvp, &mut sc)
                    .expect("expected Some");
                assert!(lp.is_finite(), "{name}({x}) lp not finite: {lp}");
                if x.abs() >= 100.0 {
                    // Exact asymptotic d^2/dx^2 = -1 + 1/x^2 - 6/x^4 + ...
                    let expected = -1.0 + 1.0 / (x * x);
                    assert!(
                        (hvp[0] - expected).abs() < 1e-7,
                        "{name}({x}) extreme tail hvp={} expected={expected}",
                        hvp[0]
                    );
                } else {
                    assert_compiled_hvp_matches_fd(
                        &density,
                        &[x],
                        &[1.0],
                        1e-5,
                        1e-5,
                        &format!("{name}({x})"),
                    );
                }
            }
        }
    }

    #[test]
    fn hvp_small_scale_sigma_underflow_returns_none_not_outside_support() {
        // Regression for P1-3: at sigma = exp(-400), sigma^2 underflows to 0.0 while
        // `log_density_grad` stays finite via the scaled path from #275. `log_density_hvp`
        // must return `None` (fallback to FD HVP), never `Some(NEG_INFINITY)`.
        let mut g = FactorGraph::new();
        g.add_block("mu", VarType::Continuous, &[], false).unwrap();
        g.add_block("log_sigma", VarType::Continuous, &[], false)
            .unwrap();
        g.add_factor(
            "obs",
            FactorKind::Normal,
            &[Expr::c(0.0), Expr::slot(0), Expr::slot(1).exp()],
        )
        .unwrap();
        let density = CompiledDensity::compile(&g).unwrap();
        let theta = [0.0, -400.0];
        let v = [1.0, 0.5];
        let mut sc = DensityScratch::default();
        let mut grad = [0.0; 2];
        let lp_grad = density.log_density_grad(&theta, &mut grad, &mut sc);
        assert!(
            lp_grad.is_finite(),
            "expected finite log_density_grad at sigma = exp(-400), got {lp_grad}"
        );

        let mut hvp = [123.0; 2];
        let res = density.log_density_hvp(&theta, &v, &mut hvp, &mut sc);
        assert!(
            res.is_none(),
            "expected None (not Some(-inf)) when sigma^2 underflows while logp is finite, got {res:?}"
        );
        assert_eq!(hvp, [0.0, 0.0]);
    }

    #[test]
    fn log1p_sq_extreme_derivatives_dual_jet2_vjp_symbolic_and_hvp() {
        use crate::program::{ProgramBuilder, ProgramScratch};
        use crate::scalar::{Dual, Jet2, Real};

        // P1.1 regression: `x = 1e100`, `x = 1e200`, `x = -1e200`, `x = +-0.0` across
        // `f64`, `Dual`, `Jet2`, reverse-AD VJP, symbolic `ProgramBuilder::gradient`, and HVP.
        let mut b = DensityBuilder::over_reals(1);
        b.add_factor(
            &FactorKind::Expression,
            &[Expr::slot(0).apply(UnOp::Log1pSq)],
        )
        .unwrap();
        let density = b.finish().unwrap();

        let mut pb = ProgramBuilder::new(1, Vec::new());
        let s0 = pb.slot(0);
        let root = pb.un(UnOp::Log1pSq, s0);
        let sym_d = pb.gradient(root, &[s0]).unwrap()[0].expect("non-zero symbolic deriv");
        let (sym_prog, sym_pos) = pb.finish(&[sym_d]);
        let mut sym_sc = ProgramScratch::default();

        let mut sc = DensityScratch::default();
        for (x, want_d1, want_d2) in [
            (1e100_f64, 2e-100_f64, -2e-200_f64),
            (-1e100, -2e-100, -2e-200),
            (1e200, 2e-200, 0.0),
            (-1e200, -2e-200, 0.0),
            (0.0, 0.0, 2.0),
            (-0.0, -0.0, 2.0),
        ] {
            let f_val = x.log1p_sq();
            assert!(f_val.is_finite(), "f64 log1p_sq({x:e}) not finite");

            let dual = Dual::seed(x, 1.0).log1p_sq();
            assert_eq!(dual.v, f_val);
            assert!(
                (dual.d - want_d1).abs() <= 4.0 * f64::EPSILON * want_d1.abs(),
                "Dual({x:e}): got {:e} want {:e}",
                dual.d,
                want_d1
            );

            let jet = Jet2::seed(x, 1.0).log1p_sq();
            assert_eq!(jet.v, f_val);
            assert!(
                (jet.d - want_d1).abs() <= 4.0 * f64::EPSILON * want_d1.abs(),
                "Jet2 d1({x:e}): got {:e} want {:e}",
                jet.d,
                want_d1
            );
            assert!(
                !jet.dd.is_nan()
                    && (jet.dd - want_d2).abs() <= 8.0 * f64::EPSILON * want_d2.abs().max(1e-300),
                "Jet2 d2({x:e}): got {:e} want {:e}",
                jet.dd,
                want_d2
            );

            let mut grad = [0.0];
            let lp = density.log_density_grad(&[x], &mut grad, &mut sc);
            assert!((lp - f_val).abs() <= 8.0 * f64::EPSILON * f_val.abs().max(1.0));
            assert!(
                (grad[0] - want_d1).abs() <= 4.0 * f64::EPSILON * want_d1.abs(),
                "VJP({x:e}): got {:e} want {:e}",
                grad[0],
                want_d1
            );

            sym_prog.forward(&mut sym_sc, |s| s[0] = x);
            let sym_val = sym_sc.vals[sym_pos[sym_d as usize] as usize];
            assert!(
                (sym_val - want_d1).abs() <= 4.0 * f64::EPSILON * want_d1.abs(),
                "symbolic gradient({x:e}): got {sym_val:e} want {want_d1:e}"
            );

            let mut hvp = [0.0];
            let hlp = density
                .log_density_hvp(&[x], &[1.0], &mut hvp, &mut sc)
                .expect("finite HVP");
            assert!((hlp - f_val).abs() <= 8.0 * f64::EPSILON * f_val.abs().max(1.0));
            assert!(
                !hvp[0].is_nan()
                    && (hvp[0] - want_d2).abs() <= 8.0 * f64::EPSILON * want_d2.abs().max(1e-300),
                "HVP({x:e}): got {:e} want {:e}",
                hvp[0],
                want_d2
            );
        }
    }

    #[test]
    fn student_t_and_binomial_logit_extreme_factor_parity() {
        use crate::scalar::{Dual, Jet2, Real};

        // P1.2: `FactorKind::StudentT` at `z = 1e300, nu = 1e-20` AND `sigma = 1e200, nu = 1e250`
        // (where `sigma * sqrt(nu)` previously overflowed to `+inf`).
        let mut g = FactorGraph::new();
        g.add_block("log_nu", VarType::Continuous, &[], false)
            .unwrap();
        g.add_block("mu", VarType::Continuous, &[], false).unwrap();
        g.add_block("log_sigma", VarType::Continuous, &[], false)
            .unwrap();
        g.add_factor(
            "t_obs",
            FactorKind::StudentT,
            &[
                Expr::c(1e300),
                Expr::slot(0).exp(),
                Expr::slot(1),
                Expr::slot(2).exp(),
            ],
        )
        .unwrap();
        let d_tail = CompiledDensity::compile(&g).unwrap();
        let mut sc = DensityScratch::default();
        let mut grad = [0.0; 3];
        let lp = d_tail.log_density_grad(&[1e-20_f64.ln(), 0.0, 0.0], &mut grad, &mut sc);
        let want_tail = numenomics_core::special::log1p_sq_div(1e300, 1e-20);
        assert!((want_tail - 620.0 * 10.0_f64.ln()).abs() < 1e-9);
        assert!(lp.is_finite(), "StudentT z=1e300, nu=1e-20 lp={lp}");
        assert!(grad.iter().all(|v| v.is_finite()), "grad={grad:?}");

        // Large `sigma = 1e200, nu = 1e250`, `x = 1e200, mu = 0` -> `z = 1.0`, exact Gaussian
        // limit `-0.5 * (nu + 1) * ln(1 + z^2 / nu) = -0.5` and `d/dmu = +1e-200`.
        let mut g2 = FactorGraph::new();
        g2.add_block("log_nu", VarType::Continuous, &[], false)
            .unwrap();
        g2.add_block("mu", VarType::Continuous, &[], false).unwrap();
        g2.add_block("log_sigma", VarType::Continuous, &[], false)
            .unwrap();
        g2.add_factor(
            "t_big",
            FactorKind::StudentT,
            &[
                Expr::c(1e200),
                Expr::slot(0).exp(),
                Expr::slot(1),
                Expr::slot(2).exp(),
            ],
        )
        .unwrap();
        let d_big = CompiledDensity::compile(&g2).unwrap();
        let lp_big =
            d_big.log_density_grad(&[1e250_f64.ln(), 0.0, 1e200_f64.ln()], &mut grad, &mut sc);
        let half_p1 = f64::midpoint(1e250, 1.0);
        let want_big = special::lgamma(half_p1)
            - special::lgamma(0.5 * 1e250)
            - 0.5 * 1e250_f64.ln()
            - 0.5 * special::LN_PI
            - 1e200_f64.ln()
            - half_p1 * special::log1p_sq_div(1.0, 1e250);
        assert!(
            (lp_big - want_big).abs() <= 1e-11 * want_big.abs().max(1.0),
            "StudentT sigma=1e200, nu=1e250: got {lp_big} want {want_big}"
        );
        assert!(
            (grad[1] - 1e-200).abs() <= 1e-212,
            "d/dmu expected +1e-200, got {:e}",
            grad[1]
        );

        // `Dual` and `Jet2` for `log1p_sq_div` at `(1e300, 1e-20)` and `(1.0, 1e250)`.
        let d_a = Dual::log1p_sq_div(&Dual::seed(1e300, 1.0), &Dual::cst(1e-20));
        assert!((d_a.d - 2e-300).abs() <= 4.0 * f64::EPSILON * 2e-300);
        let d_b = Dual::log1p_sq_div(&Dual::cst(1e300), &Dual::seed(1e-20, 1.0));
        assert!((d_b.d + 1e20).abs() <= 4.0 * f64::EPSILON * 1e20);
        let j_a = Jet2::log1p_sq_div(&Jet2::seed(1e100, 1.0), &Jet2::cst(1.0));
        assert!((j_a.d - 2e-100).abs() <= 4.0 * f64::EPSILON * 2e-100);
        assert!((j_a.dd + 2e-200).abs() <= 8.0 * f64::EPSILON * 2e-200);

        // P1.3: `FactorKind::LogNormal` with dynamic `y = exp(u)` MUST return `-inf`
        // (`OutsideSupport`) at `u = -1000` (`y = 0.0`) and `u = 1000` (`y = +inf`) on BOTH
        // single-row and multi-row QR-reduced paths, even though `ln(exp(u))` folds to `u`!
        for n_rows in [1_usize, 4] {
            let mut gln = FactorGraph::new();
            gln.add_block("u", VarType::Continuous, &[], false).unwrap();
            gln.add_block("mu", VarType::Continuous, &[], false)
                .unwrap();
            gln.add_block("log_sigma", VarType::Continuous, &[], false)
                .unwrap();
            for r in 0..n_rows {
                gln.add_factor(
                    format!("ln_{r}"),
                    FactorKind::LogNormal,
                    &[
                        Expr::slot(0).exp(),
                        Expr::slot(1) + Expr::c(0.25 * (r as f64)),
                        Expr::slot(2).exp(),
                    ],
                )
                .unwrap();
            }
            let dln = CompiledDensity::compile(&gln).unwrap();
            let mut gln_g = [1.0; 3];
            assert!(
                dln.log_density_grad(&[0.3, 0.1, -0.2], &mut gln_g, &mut sc)
                    .is_finite(),
                "LogNormal interior must be finite (n_rows={n_rows})"
            );
            for bad_u in [-1000.0_f64, 1000.0] {
                let lp_bad = dln.log_density_grad(&[bad_u, 0.1, -0.2], &mut gln_g, &mut sc);
                assert_eq!(
                    lp_bad,
                    f64::NEG_INFINITY,
                    "LogNormal y=exp({bad_u}) must reject as -inf (n_rows={n_rows}), got {lp_bad}"
                );
            }
        }

        // P1.4: `FactorKind::BinomialLogit` boundary cancellation at `y = n = 2, eta = 1e308`
        // and `y = 0, n = 2, eta = -1e308` -> exact `0.0` with zero `NaN`!
        for (y, n, eta) in [(2_u64, 2_u64, 1e308_f64), (0, 2, -1e308)] {
            let mut gb = FactorGraph::new();
            gb.add_block("eta", VarType::Continuous, &[], false)
                .unwrap();
            gb.add_factor("bin", FactorKind::BinomialLogit { y, n }, &[Expr::slot(0)])
                .unwrap();
            let db = CompiledDensity::compile(&gb).unwrap();
            let mut g_eta = [1.0];
            let lp_b = db.log_density_grad(&[eta], &mut g_eta, &mut sc);
            assert_eq!(lp_b, 0.0, "BinomialLogit y={y} n={n} eta={eta:e}");
            assert_eq!(g_eta[0], 0.0, "BinomialLogit grad y={y} n={n} eta={eta:e}");
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn log1p_sq_div_astra_r2_invalid_domain_large_comparable_and_tiny_underflow_parity() {
        use crate::graph::expr::bin_derivatives;
        use crate::program::{ProgramBuilder, ProgramScratch};
        use crate::scalar::{Dual, Jet2, Real};

        let mut b = DensityBuilder::over_reals(2);
        b.add_factor(
            &FactorKind::Expression,
            &[Expr::slot(0).log1p_sq_div(Expr::slot(1))],
        )
        .unwrap();
        let density = b.finish().unwrap();

        let mut pb = ProgramBuilder::new(2, Vec::new());
        let (s0, s1) = (pb.slot(0), pb.slot(1));
        let root = pb.bin(BinOp::Log1pSqDiv, s0, s1);
        let sym_g = pb.gradient(root, &[s0, s1]).unwrap();
        let sym_da = sym_g[0].expect("sym da");
        let sym_db = sym_g[1].expect("sym db");
        let (sym_prog, sym_pos) = pb.finish(&[sym_da, sym_db]);
        let mut sym_sc = ProgramScratch::default();
        let mut sc = DensityScratch::default();

        // 1. Invalid domain (`nu <= 0.0`, `z = 2.0`): `NaN` value AND `NaN` derivatives across
        //    `Dual`, `Jet2`, `bin_derivatives`, VJP, and HVP!
        for bad_nu in [-1.0_f64, 0.0] {
            let da_d = Dual::log1p_sq_div(&Dual::seed(2.0, 1.0), &Dual::cst(bad_nu));
            let db_d = Dual::log1p_sq_div(&Dual::cst(2.0), &Dual::seed(bad_nu, 1.0));
            assert!(da_d.v.is_nan() && da_d.d.is_nan(), "Dual da nu={bad_nu}");
            assert!(db_d.v.is_nan() && db_d.d.is_nan(), "Dual db nu={bad_nu}");

            let da_j = Jet2::log1p_sq_div(&Jet2::seed(2.0, 1.0), &Jet2::cst(bad_nu));
            let db_j = Jet2::log1p_sq_div(&Jet2::cst(2.0), &Jet2::seed(bad_nu, 1.0));
            assert!(
                da_j.v.is_nan() && da_j.d.is_nan() && da_j.dd.is_nan(),
                "Jet2 da nu={bad_nu}"
            );
            assert!(
                db_j.v.is_nan() && db_j.d.is_nan() && db_j.dd.is_nan(),
                "Jet2 db nu={bad_nu}"
            );

            let (ba, bb) = bin_derivatives(BinOp::Log1pSqDiv, 2.0, bad_nu);
            assert!(ba.is_nan() && bb.is_nan());

            let mut grad = [1.0; 2];
            assert_eq!(
                density.log_density_grad(&[2.0, bad_nu], &mut grad, &mut sc),
                f64::NEG_INFINITY
            );
            let mut hvp = [1.0; 2];
            assert_eq!(
                density.log_density_hvp(&[2.0, bad_nu], &[1.0, 0.0], &mut hvp, &mut sc),
                Some(f64::NEG_INFINITY)
            );

            // Astra R3 #1: symbolic `ProgramBuilder::gradient` MUST also return `(NaN, NaN)`
            // for invalid `nu <= 0.0` (including `z = 2.0, nu = 0.0` and `z = 2.0, nu = -1.0`).
            sym_prog.forward(&mut sym_sc, |s| {
                s[0] = 2.0;
                s[1] = bad_nu;
            });
            assert!(
                sym_sc.vals[sym_pos[sym_da as usize] as usize].is_nan(),
                "sym da at nu={bad_nu} must be NaN"
            );
            assert!(
                sym_sc.vals[sym_pos[sym_db as usize] as usize].is_nan(),
                "sym db at nu={bad_nu} must be NaN"
            );
        }

        // 2. Large comparable operands (`z = 2e150, nu = 1e300` -> `r = 0.5, q = 1.25`):
        //    exact `dzz = -2.4e-301` (not `-5e-301`!), `dz = 8e-151`, `dnu = -8e-301`, plus
        //    `z = 2e50, nu = 1e100` where `dznu = -1.6e-151` and `dnunu = 9.6e-201` are normal.
        // 3. Tiny `z = 1e-250, nu = 1e-100`: exact `dz = 2e-150`, `dnu = -1e-300`, `dzz = 2e100`,
        //    `dznu = -2e-50`, `dnunu = 2e-200` (zero premature underflow!).
        let exact_cases = [
            (
                "large_comparable_1e300",
                2e150_f64,
                1e300_f64,
                5.0_f64.ln(),
                8e-151_f64,
                -8e-301_f64,
                -2.4e-301_f64,
                0.0_f64,
                0.0_f64,
            ),
            (
                "large_comparable_1e100",
                2e50_f64,
                1e100_f64,
                5.0_f64.ln(),
                8e-51_f64,
                -8e-101_f64,
                -2.4e-101_f64,
                -1.6e-151_f64,
                9.6e-201_f64,
            ),
            (
                "tiny_no_premature_underflow",
                1e-250_f64,
                1e-100_f64,
                0.0_f64,
                2e-150_f64,
                -1e-300_f64,
                2e100_f64,
                -2e-50_f64,
                2e-200_f64,
            ),
        ];

        for (label, z, nu, want_v, want_dz, want_dnu, want_dzz, want_dznu, want_dnunu) in
            exact_cases
        {
            let check = |got: f64, want: f64, what: &str| {
                assert!(
                    !got.is_nan()
                        && (got - want).abs() <= 16.0 * f64::EPSILON * want.abs().max(1e-320),
                    "{label} {what}: got {got:e} want {want:e}"
                );
            };

            let d_z = Dual::log1p_sq_div(&Dual::seed(z, 1.0), &Dual::cst(nu));
            let d_nu = Dual::log1p_sq_div(&Dual::cst(z), &Dual::seed(nu, 1.0));
            check(d_z.v, want_v, "Dual v");
            check(d_z.d, want_dz, "Dual dz");
            check(d_nu.d, want_dnu, "Dual dnu");

            let j_z = Jet2::log1p_sq_div(&Jet2::seed(z, 1.0), &Jet2::cst(nu));
            let j_nu = Jet2::log1p_sq_div(&Jet2::cst(z), &Jet2::seed(nu, 1.0));
            check(j_z.d, want_dz, "Jet2 dz");
            check(j_z.dd, want_dzz, "Jet2 dzz");
            check(j_nu.d, want_dnu, "Jet2 dnu");
            check(j_nu.dd, want_dnunu, "Jet2 dnunu");

            let mut grad = [0.0; 2];
            let lp = density.log_density_grad(&[z, nu], &mut grad, &mut sc);
            check(lp, want_v, "VJP lp");
            check(grad[0], want_dz, "VJP dz");
            check(grad[1], want_dnu, "VJP dnu");

            sym_prog.forward(&mut sym_sc, |s| {
                s[0] = z;
                s[1] = nu;
            });
            check(
                sym_sc.vals[sym_pos[sym_da as usize] as usize],
                want_dz,
                "sym dz",
            );
            check(
                sym_sc.vals[sym_pos[sym_db as usize] as usize],
                want_dnu,
                "sym dnu",
            );

            let mut hvp_z = [0.0; 2];
            let hlp_z = density
                .log_density_hvp(&[z, nu], &[1.0, 0.0], &mut hvp_z, &mut sc)
                .expect("finite HVP along z");
            check(hlp_z, want_v, "HVP z lp");
            check(hvp_z[0], want_dzz, "HVP dzz");
            check(hvp_z[1], want_dznu, "HVP dznu");

            let mut hvp_nu = [0.0; 2];
            let hlp_nu = density
                .log_density_hvp(&[z, nu], &[0.0, 1.0], &mut hvp_nu, &mut sc)
                .expect("finite HVP along nu");
            check(hlp_nu, want_v, "HVP nu lp");
            check(hvp_nu[0], want_dznu, "HVP dnuz");
            check(hvp_nu[1], want_dnunu, "HVP dnunu");
        }

        // Astra R3 #2: `dzz` boundary cancellation near `|z| == sqrt(nu)` (exact power-of-2
        // scaling + FMA `mul_add` recovers exact binary64 curvature with zero cancellation).
        for (label, z, nu, want_dzz) in [
            (
                "boundary_1e-75",
                1e-75_f64,
                1e-150_f64,
                4.549_766_541_512_271e133_f64,
            ),
            (
                "boundary_1e75",
                1e75_f64,
                1e150_f64,
                6.387_801_690_973_749e-167_f64,
            ),
            ("boundary_1e150", 1e150_f64, 1e300_f64, 4.541_678e-317_f64),
            ("boundary_unit", 1.0_f64, 1.0_f64, 0.0_f64),
        ] {
            let j_z = Jet2::log1p_sq_div(&Jet2::seed(z, 1.0), &Jet2::cst(nu));
            let mut hvp_z = [0.0; 2];
            density
                .log_density_hvp(&[z, nu], &[1.0, 0.0], &mut hvp_z, &mut sc)
                .expect("finite boundary HVP");
            let tol = 8.0 * f64::EPSILON * want_dzz.abs().max(1e-320);
            assert!(
                (j_z.dd - want_dzz).abs() <= tol,
                "{label} Jet2 dzz: got {:e} want {want_dzz:e}",
                j_z.dd
            );
            assert!(
                (hvp_z[0] - want_dzz).abs() <= tol,
                "{label} HVP dzz: got {:e} want {want_dzz:e}",
                hvp_z[0]
            );
        }
    }

    #[test]
    fn dense_rows_accumulate_matches_hvp_under_cancellation() {
        for (p, cancel_col) in [(4_usize, 1_usize), (8, 4)] {
            let mut r = vec![0.0_f64; p * p];
            r[0] = 1e16;
            r[cancel_col] = -1e16;
            let mut q = vec![0.0_f64; p];
            q[0] = 1.0;
            let dense = DenseRows {
                atoms: Index::Run(0),
                r,
                q,
            };
            let vals = vec![1.0_f64; p];
            let d_vals = vec![0.0_f64; p];
            let prec = 1.0;

            let mut adj_grad = vec![0.0_f64; p];
            let mut z = Vec::new();
            let mut back = Vec::new();
            let rss_grad = dense.accumulate::<true>(prec, &vals, &mut adj_grad, &mut z, &mut back);

            let mut adj_nograd = vec![0.0_f64; p];
            let rss_nograd =
                dense.accumulate::<false>(prec, &vals, &mut adj_nograd, &mut z, &mut back);

            let mut adj_hvp = vec![0.0_f64; p];
            let mut d_adj_hvp = vec![0.0_f64; p];
            let mut dz = Vec::new();
            let mut d_back = Vec::new();
            let (rss_hvp, d_rss_hvp) = dense.accumulate_hvp(
                prec,
                0.0,
                &vals,
                &d_vals,
                &mut adj_hvp,
                &mut d_adj_hvp,
                &mut z,
                &mut back,
                &mut dz,
                &mut d_back,
            );

            assert_eq!(rss_grad.to_bits(), 1.0_f64.to_bits(), "p={p}");
            assert_eq!(rss_nograd.to_bits(), rss_hvp.to_bits(), "p={p}");
            assert_eq!(rss_grad.to_bits(), rss_hvp.to_bits(), "p={p}");
            assert_eq!(d_rss_hvp.to_bits(), 0.0_f64.to_bits(), "p={p}");
            for j in 0..p {
                assert_eq!(
                    adj_grad[j].to_bits(),
                    adj_hvp[j].to_bits(),
                    "p={p}, j={j}: grad={} hvp={}",
                    adj_grad[j],
                    adj_hvp[j]
                );
            }
        }
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn cond_branch_expression_spec_validation_fingerprint_and_parity() {
        use crate::density_builder::BranchCmp;
        use crate::interval::Interval;
        use crate::model_graph::ModelGraph;

        let make_probit_spec = |cmp: BranchCmp, scale: f64, then_zero: bool| {
            let mut then_tape = LocalTape::new();
            let then_root = if then_zero {
                then_tape.push_expr(&Expr::c(0.0))
            } else {
                then_tape.push_expr(&Expr::slot(0).apply(UnOp::NormalLcdf))
            };
            let z = Expr::slot(0);
            let iz2 = Expr::c(1.0) / (z.clone() * z.clone());
            let tail = Expr::c(-0.5) * z.clone() * z.clone()
                - (-z).ln()
                - Expr::c(0.918_938_533_204_672_7)
                + (Expr::c(-1.0) * iz2.clone() + Expr::c(2.5) * iz2.clone() * iz2.clone())
                    .apply(UnOp::Ln1p);
            let mut else_tape = LocalTape::new();
            let else_root = else_tape.push_expr(&tail);
            CondBranchFactorSpec {
                cmp,
                scale,
                n_captured: 1,
                then_tape,
                then_root,
                else_tape,
                else_root,
            }
        };

        // 1. Validation accepts well-formed spec and rejects malformed specs.
        let valid = make_probit_spec(BranchCmp::Ge, 1.0, false);
        assert!(valid.validate("valid").is_ok());

        let mut bad_scale = valid.clone();
        bad_scale.scale = f64::NAN;
        assert!(bad_scale.validate("bad_scale").is_err());

        let mut bad_root = valid.clone();
        bad_root.then_root = 999;
        assert!(bad_root.validate("bad_root").is_err());

        let mut bad_slot = valid.clone();
        bad_slot.then_tape.nodes.push(TNode::Slot(1));
        bad_slot.then_root = node_id(bad_slot.then_tape.nodes.len() - 1);
        assert!(bad_slot.validate("bad_slot").is_err());

        let mut bad_hole = valid.clone();
        bad_hole.then_tape.nodes.push(TNode::Hole);
        bad_hole.then_root = node_id(bad_hole.then_tape.nodes.len() - 1);
        assert!(bad_hole.validate("bad_hole").is_err());

        let mut bad_cycle = valid.clone();
        let next_idx = node_id(bad_cycle.then_tape.nodes.len());
        bad_cycle
            .then_tape
            .nodes
            .push(TNode::Un(UnOp::Neg, next_idx));
        bad_cycle.then_root = next_idx;
        assert!(bad_cycle.validate("bad_cycle").is_err());

        // P2 #5: capture-count overflow (`usize::MAX`, `usize::MAX - 1`) must fail cleanly
        // without panicking in `validate()`, `expected_args()`, `FactorNode::new()`, or
        // `CompiledDensity::compile()`.
        for bad_n in [usize::MAX, usize::MAX - 1] {
            let mut ovf = valid.clone();
            ovf.n_captured = bad_n;
            assert!(ovf.validate("ovf").is_err());
            let kind = FactorKind::CondBranchExpression(Box::new(ovf.clone()));
            assert_eq!(kind.expected_args(), None);
            assert!(crate::graph::FactorNode::new("ovf", kind, &[]).is_err());

            // Simulate a malformed deserialized graph bypassing `FactorNode::new`.
            let mut raw_fg = FactorGraph::new();
            raw_fg
                .add_block("x", VarType::Continuous, &[1], false)
                .unwrap();
            raw_fg
                .add_factor(
                    "ok_cb",
                    FactorKind::CondBranchExpression(Box::new(valid.clone())),
                    &[Expr::slot(0), Expr::c(0.0), Expr::slot(0)],
                )
                .unwrap();
            let raw_json = serde_json::to_string(&raw_fg).unwrap();
            let mut deser_fg: FactorGraph = serde_json::from_str(&raw_json).unwrap();
            if let FactorKind::CondBranchExpression(spec) = &mut deser_fg.factors_mut()[0].kind {
                spec.n_captured = bad_n;
            }
            assert!(CompiledDensity::compile(&deser_fg).is_err());
            assert!(deser_fg.eval_log_density(&[0.5]).is_err());
        }

        // 2. Build a 4-param, 20-row graph with both active (`scale=1`) and zero-scaled
        //    complement lanes to exercise `ConstMatMul`, `CondBranchBatch`, all-`then` AVX2
        //    fast paths, mixed `then`/`else` lanes, and `Neg` rewrite in `else_tape`.
        let build_graph = |spec_mod: Option<(BranchCmp, f64)>| {
            let mut fg = FactorGraph::new();
            let bid = fg
                .add_block("beta", VarType::Continuous, &[4], false)
                .unwrap();
            let con_off = fg.blocks()[bid.0].con_offset;
            let slots: Vec<Expr> = (0..4).map(|j| Expr::slot(con_off + j)).collect();
            for (j, s) in slots.iter().enumerate() {
                fg.add_factor(
                    format!("prior_{j}"),
                    FactorKind::Normal,
                    &[s.clone(), Expr::c(0.0), Expr::c(2.0)],
                )
                .unwrap();
            }
            let (cmp, active_scale) = spec_mod.unwrap_or((BranchCmp::Ge, 1.0));
            for i in 0..20usize {
                let mut eta = Expr::c(0.0);
                for (j, s) in slots.iter().enumerate() {
                    let xij = ((i as f64) * 0.31 + (j as f64) * 0.73).sin();
                    eta = eta + Expr::c(xij) * s.clone();
                }
                let y_one = i % 2 == 0;
                let (s_pos, s_neg) = if y_one {
                    (active_scale, 0.0)
                } else {
                    (0.0, active_scale)
                };
                let guard =
                    |e: Expr| (e.clone().abs() + Expr::c(1.0)).apply(UnOp::AssertPosFinite) + e;
                fg.add_factor(
                    format!("cb_pos_{i}"),
                    FactorKind::CondBranchExpression(Box::new(make_probit_spec(
                        cmp,
                        s_pos,
                        s_pos == 0.0,
                    ))),
                    &[guard(eta.clone()), Expr::c(-20.0), eta.clone()],
                )
                .unwrap();
                let neg_eta = -eta;
                fg.add_factor(
                    format!("cb_neg_{i}"),
                    FactorKind::CondBranchExpression(Box::new(make_probit_spec(
                        cmp,
                        s_neg,
                        s_neg == 0.0,
                    ))),
                    &[guard(neg_eta.clone()), Expr::c(-20.0), neg_eta],
                )
                .unwrap();
            }
            fg
        };

        let fg1 = build_graph(None);
        let fg2 = build_graph(None);
        let fg_diff_cmp = build_graph(Some((BranchCmp::Gt, 1.0)));
        let fg_diff_scale = build_graph(Some((BranchCmp::Ge, 1.5)));
        let mg1 = ModelGraph::from_factor_graph("test", fg1);
        let mg2 = ModelGraph::from_factor_graph("test", fg2);
        let mg_cmp = ModelGraph::from_factor_graph("test", fg_diff_cmp);
        let mg_scale = ModelGraph::from_factor_graph("test", fg_diff_scale);

        assert!(!mg1.graph.has_opaque());
        assert_eq!(mg1.structural_fingerprint(), mg2.structural_fingerprint());
        assert_ne!(
            mg1.structural_fingerprint(),
            mg_cmp.structural_fingerprint()
        );
        assert_ne!(
            mg1.structural_fingerprint(),
            mg_scale.structural_fingerprint()
        );

        let cd = mg1.compile_density().expect("compile_density");
        let cb = cd.cond_branch_summary();
        assert_eq!(cb.batch_count, 2);
        assert_eq!(cb.max_batch_lanes, 20);
        assert_eq!(cb.select_batch_count, 0);

        let mut sc = DensityScratch::default();
        for (label, u) in [
            ("all_then", [0.3, -0.4, 0.2, -0.1]),
            ("mixed_then_else", [18.0, -16.0, 12.0, -14.0]),
            ("extreme_mixed", [40.0, -35.0, 30.0, -25.0]),
        ] {
            let mut g_cd = [0.0; 4];
            let lp_cd = cd.log_density_grad(&u, &mut g_cd, &mut sc);
            let mut g_fg = [0.0; 4];
            let lp_fg = mg1
                .graph
                .eval_log_density_grad(&u, &mut g_fg)
                .expect("fg eval_log_density_grad");
            assert!(lp_cd.is_finite(), "{label}: non-finite lp_cd");
            assert!(
                (lp_cd - lp_fg).abs() < 1e-11,
                "{label}: lp_cd={lp_cd} vs lp_fg={lp_fg}"
            );
            for j in 0..4 {
                assert!(
                    (g_cd[j] - g_fg[j]).abs() < 1e-11,
                    "{label}[{j}]: g_cd={} vs g_fg={}",
                    g_cd[j],
                    g_fg[j]
                );
            }
            // HVP parity vs central finite differences.
            let v = [0.5, -0.3, 0.7, -0.2];
            let mut hvp = [0.0; 4];
            cd.log_density_hvp(&u, &v, &mut hvp, &mut sc).expect("hvp");
            let eps = 1e-6;
            let u_p: Vec<f64> = u.iter().zip(&v).map(|(x, d)| x + eps * d).collect();
            let u_m: Vec<f64> = u.iter().zip(&v).map(|(x, d)| x - eps * d).collect();
            let (mut gp, mut gm) = ([0.0; 4], [0.0; 4]);
            cd.log_density_grad(&u_p, &mut gp, &mut sc);
            cd.log_density_grad(&u_m, &mut gm, &mut sc);
            for j in 0..4 {
                let fd = (gp[j] - gm[j]) / (2.0 * eps);
                let scale = fd.abs().max(1.0);
                assert!(
                    (hvp[j] - fd).abs() < 1e-5 * scale,
                    "{label} HVP[{j}]: got={} fd={fd}",
                    hvp[j]
                );
            }
        }

        // 3. Interval enclosure soundness over a box straddling the threshold.
        let boxes = [
            Interval::new(12.0, 14.0).unwrap(),
            Interval::new(-14.0, -12.0).unwrap(),
            Interval::new(8.0, 10.0).unwrap(),
            Interval::new(-10.0, -8.0).unwrap(),
        ];
        let enc = mg1
            .graph
            .eval_interval_enclosure(&boxes)
            .expect("interval enclosure");
        let mid = [13.0, -13.0, 9.0, -9.0];
        let lp_mid = mg1.graph.eval_log_density(&mid).expect("mid eval");
        assert!(
            enc.lo <= lp_mid + 1e-9 && lp_mid <= enc.hi + 1e-9,
            "interval [{}, {}] must enclose {lp_mid}",
            enc.lo,
            enc.hi
        );

        // 4. Non-finite & extreme-overflow (`0.0 * non-finite`) rejection.
        let mut g_bad = [0.0; 4];
        let lp_nan = cd.log_density_grad(&[f64::NAN, 0.0, 0.0, 0.0], &mut g_bad, &mut sc);
        assert!(!lp_nan.is_finite());
        let lp_ovf = cd.log_density_grad(&[1e200, 1e200, 1e200, 1e200], &mut g_bad, &mut sc);
        assert!(!lp_ovf.is_finite());
    }

    #[test]
    fn cond_branch_unused_capture_overflow_does_not_poison_reverse_grad() {
        use crate::density_builder::BranchCmp;

        // Astra R1 P1 #3: an unused capture (`exp(x)` at `x = 800`, so `exp(800) = +inf`) must
        // NOT poison reverse-mode gradients with `0.0 * inf = NaN`, for both 1-lane `CondBranch`
        // and 8-lane `CondBranchBatch`.
        let make_spec = || {
            let mut then_tape = LocalTape::new();
            let then_root = then_tape.push_expr(&Expr::c(3.0));
            let mut else_tape = LocalTape::new();
            let else_root = else_tape.push_expr(&Expr::slot(0));
            CondBranchFactorSpec {
                cmp: BranchCmp::Ge,
                scale: 1.0,
                n_captured: 1,
                then_tape,
                then_root,
                else_tape,
                else_root,
            }
        };

        for n_lanes in [1usize, 8usize] {
            let mut fg = FactorGraph::new();
            fg.add_block("x", VarType::Continuous, &[n_lanes], false)
                .unwrap();
            for i in 0..n_lanes {
                let cap = Expr::slot(i).exp();
                fg.add_factor(
                    format!("cb_{i}"),
                    FactorKind::CondBranchExpression(Box::new(make_spec())),
                    &[Expr::slot(i), Expr::c(0.0), cap],
                )
                .unwrap();
            }
            let cd = CompiledDensity::compile(&fg).expect("compile_density");
            let mut sc = DensityScratch::default();
            let u = vec![800.0_f64; n_lanes];
            #[allow(clippy::cast_precision_loss)]
            let want_lp = 3.0 * n_lanes as f64;
            let lp_val = cd.log_density(&u, &mut sc);
            assert!(
                (lp_val - want_lp).abs() < 1e-12,
                "n_lanes={n_lanes}: log_density={lp_val} vs {want_lp}"
            );
            let mut g = vec![f64::NAN; n_lanes];
            let lp_grad = cd.log_density_grad(&u, &mut g, &mut sc);
            assert!(
                (lp_grad - want_lp).abs() < 1e-12,
                "n_lanes={n_lanes}: log_density_grad={lp_grad} vs {want_lp}"
            );
            for (i, &gi) in g.iter().enumerate() {
                assert!(
                    gi.is_finite() && gi == 0.0,
                    "n_lanes={n_lanes} grad[{i}]={gi} expected 0.0"
                );
            }
        }
    }

    #[test]
    fn recurrence_parent_not_reconstructed_via_catastrophic_cancellation() {
        // Astra R1 P1 #4: 30 iterations of `h[t] = a + b * d[t-1]`, `d[t] = h[t] - s`, `d[0] = 0`,
        // objective `1e-32 * s^2 + h[30]^2 + d[30] * b` at `(s, b, a) = (1e16, 0, 1)`.
        // Reconstructing `h[30]` as `d[30] + s = (-1e16) + 1e16 = 0` would drop `h[30] = 1`.
        let mut fg = FactorGraph::new();
        fg.add_block("p", VarType::Continuous, &[3], false).unwrap();
        let s = Expr::slot(0);
        let b = Expr::slot(1);
        let a = Expr::slot(2);
        let mut d = Expr::c(0.0);
        let mut h = Expr::c(0.0);
        for _ in 0..30 {
            h = a.clone() + b.clone() * d;
            d = h.clone() - s.clone();
        }
        let obj = Expr::c(1e-32) * s.square() + h.square() + d * b;
        fg.add_factor("obj", FactorKind::Expression, &[obj])
            .unwrap();

        let cd = CompiledDensity::compile(&fg).expect("compile_density");
        let u = [1e16_f64, 0.0, 1.0];
        let mut g_fg = [0.0; 3];
        let lp_fg = fg.eval_log_density_grad(&u, &mut g_fg).expect("fg eval");
        let mut g_cd = [0.0; 3];
        let mut sc = DensityScratch::default();
        let lp_cd = cd.log_density_grad(&u, &mut g_cd, &mut sc);

        assert!((lp_fg - 2.0).abs() < 1e-12, "lp_fg={lp_fg}");
        assert!(
            (lp_cd - lp_fg).abs() < 1e-12,
            "lp_cd={lp_cd} vs lp_fg={lp_fg}"
        );
        for j in 0..3 {
            let scale = g_fg[j].abs().max(1.0);
            assert!(
                (g_cd[j] - g_fg[j]).abs() <= 1e-12 * scale,
                "grad[{j}]: cd={} vs fg={}",
                g_cd[j],
                g_fg[j]
            );
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn stage0_gwide_standardized_residual_extreme_scales_parity() {
        use crate::planner::{PlannerConfig, compile as plan_compile};

        // Astra Medium Final Gate Shard 1 P1 reproduction:
        // 5 StdNormal b[0..5], 5 positive BernoulliLogit obs on b[0..5],
        // log_sigma ~ Normal(ln(sigma0), 1), z ~ Normal(0, 1), and 3 Normal obs sharing
        // sigma = exp(log_sigma):
        //   y_wide ~ Normal(sum(b), sigma)  (5 atoms -> `g.wide`)
        //   0      ~ Normal(b[0], sigma)    (1 atom  -> `g.narrow`)
        //   0      ~ Normal(z, sigma)       (eliminated with `z` into a `GaussianMarginal`)
        let build_model = |y_wide: f64, sigma0: f64| {
            let mut fg = FactorGraph::new();
            fg.add_block("b", VarType::Continuous, &[5], false).unwrap();
            fg.add_block("log_sigma", VarType::Continuous, &[], false)
                .unwrap();
            fg.add_block("z", VarType::Continuous, &[], false).unwrap();
            for i in 0..5 {
                fg.add_factor(
                    format!("b_prior_{i}"),
                    FactorKind::StdNormal,
                    &[Expr::slot(i)],
                )
                .unwrap();
                fg.add_factor(
                    format!("bern_{i}"),
                    FactorKind::BernoulliLogit { y: true },
                    &[Expr::slot(i)],
                )
                .unwrap();
            }
            fg.add_factor(
                "log_sigma_prior",
                FactorKind::Normal,
                &[Expr::slot(5), Expr::c(sigma0.ln()), Expr::c(1.0)],
            )
            .unwrap();
            fg.add_factor("z_prior", FactorKind::StdNormal, &[Expr::slot(6)])
                .unwrap();
            let sigma = Expr::slot(5).exp();
            let sum_b =
                Expr::slot(0) + Expr::slot(1) + Expr::slot(2) + Expr::slot(3) + Expr::slot(4);
            fg.add_factor(
                "obs_wide",
                FactorKind::Normal,
                &[Expr::c(y_wide), sum_b, sigma.clone()],
            )
            .unwrap();
            fg.add_factor(
                "obs_b0",
                FactorKind::Normal,
                &[Expr::c(0.0), Expr::slot(0), sigma.clone()],
            )
            .unwrap();
            fg.add_factor(
                "obs_z",
                FactorKind::Normal,
                &[Expr::c(0.0), Expr::slot(6), sigma],
            )
            .unwrap();
            fg
        };

        let mut sc = DensityScratch::default();

        // Test Astra's exact counterexample (1e154), overflow boundaries (1.4e154, 1e200),
        // deep underflow (1e-200 where unscaled r^2 = 0 but z = 2.0 must contribute -2.0),
        // and moderate-scale `RetryScaled` overflow (sigma = 10.0 and 1e100 with y = 2e154).
        let cases: &[(f64, f64, &str)] = &[
            (2e154, 1e154, "astra_1e154"),
            (2.8e154, 1.4e154, "overflow_1_4e154"),
            (2e200, 1e200, "overflow_1e200"),
            (2e-200, 1e-200, "underflow_1e_200"),
            (2e-154, 1e-154, "subnormal_sq_1e_154"),
            (2e154, 10.0, "retry_scaled_sigma_10"),
            (2e154, 1e100, "retry_scaled_sigma_1e100"),
        ];

        for &(y_wide, sigma0, label) in cases {
            let fg = build_model(y_wide, sigma0);
            let theta_full = [0.0, 0.0, 0.0, 0.0, 0.0, sigma0.ln(), 0.0];

            // 1. Direct `CompiledDensity` on full graph vs reference `FactorGraph`.
            let cd_full = CompiledDensity::compile(&fg).expect("compile full graph");
            assert!(
                cd_full.gaussians.iter().any(|g| !g.wide.is_empty()),
                "{label}: expected wide Gaussian row"
            );
            let mut g_ref_full = [0.0; 7];
            let lp_ref_full = fg
                .eval_log_density_grad(&theta_full, &mut g_ref_full)
                .expect("ref full eval");
            let lp_cd_val = cd_full.log_density(&theta_full, &mut sc);
            let mut g_cd_full = [f64::NAN; 7];
            let lp_cd_grad = cd_full.log_density_grad(&theta_full, &mut g_cd_full, &mut sc);
            assert!(
                lp_cd_val.is_finite() && lp_cd_grad.is_finite(),
                "{label}: full compiled returned non-finite ({lp_cd_val}, {lp_cd_grad})"
            );
            assert!(
                (lp_cd_val - lp_ref_full).abs() <= 1e-11 * lp_ref_full.abs().max(1.0),
                "{label}: full val mismatch cd={lp_cd_val} vs ref={lp_ref_full}"
            );
            assert!(
                (lp_cd_grad - lp_ref_full).abs() <= 1e-11 * lp_ref_full.abs().max(1.0),
                "{label}: full grad-lp mismatch cd={lp_cd_grad} vs ref={lp_ref_full}"
            );
            for j in 0..7 {
                let scale = g_ref_full[j].abs().max(1e-300);
                let tol = if g_ref_full[j] == 0.0 {
                    1e-12
                } else {
                    1e-11 * scale
                };
                assert!(
                    (g_cd_full[j] - g_ref_full[j]).abs() <= tol,
                    "{label}: full grad[{j}] mismatch cd={:e} vs ref={:e}",
                    g_cd_full[j],
                    g_ref_full[j]
                );
            }

            // 2. Stage-0 default planner elimination (`z` eliminated -> 6 coords + 1 GM).
            let plan = plan_compile(&fg, &PlannerConfig::default()).expect("stage0 plan");
            let red = plan.reduced();
            assert_eq!(red.dim(), 6, "{label}: expected 6 reduced coords");
            let gm_indices: Vec<usize> = red
                .factors()
                .iter()
                .enumerate()
                .filter_map(|(fi, f)| {
                    matches!(f.kind, FactorKind::GaussianMarginal(_)).then_some(fi)
                })
                .collect();
            assert_eq!(gm_indices.len(), 1, "{label}: expected 1 GaussianMarginal");

            let cd_non_gm = CompiledDensity::compile_non_gaussian_marginals(red)
                .expect("compile_non_gaussian_marginals");
            assert!(
                cd_non_gm.gaussians.iter().any(|g| !g.wide.is_empty()),
                "{label}: expected wide Gaussian row in reduced non-GM density"
            );

            let theta_red = [0.0, 0.0, 0.0, 0.0, 0.0, sigma0.ln()];
            let mut g_ref_red = [0.0; 6];
            let lp_ref_red = red
                .eval_log_density_grad(&theta_red, &mut g_ref_red)
                .expect("ref reduced eval");
            assert!(lp_ref_red.is_finite(), "{label}: ref reduced lp non-finite");

            if label == "astra_1e154" {
                assert!(
                    (lp_ref_red - (-1_077.530_495_664_890_9)).abs() < 1e-9,
                    "astra_1e154 expected ref lp ~ -1077.5304956648909, got {lp_ref_red}"
                );
            }

            // Non-marginal compiled density alone must always be finite and exact, including at
            // `sigma = 1e-200` where `z = 2.0` contributes `-2.0` (not `0.0`).
            let mut g_non_gm = [f64::NAN; 6];
            let lp_non_gm = cd_non_gm.log_density_grad(&theta_red, &mut g_non_gm, &mut sc);
            assert!(
                lp_non_gm.is_finite() && g_non_gm.iter().all(|v| v.is_finite()),
                "{label}: non-GM compiled density non-finite lp={lp_non_gm} grad={g_non_gm:?}"
            );
            if label == "underflow_1e_200" {
                // `z = 2.0` contributes `-2.0` to `lp` and `z_sq - 2 = +2.0` to `d/d(log_sigma)`
                // (vs `0.0` and `-2.0` if `r^2` had underflowed to `0`).
                assert!(
                    (g_non_gm[5] - 2.0).abs() < 1e-12,
                    "underflow_1e_200: expected d/d(log_sigma) = +2.0 from non-GM, got {}",
                    g_non_gm[5]
                );
            }

            // Combined `eval_log_density[_grad]_with_gaussian_marginals`: must NEVER falsely
            // return `Some(-inf)`; must either return exact `Some(lp)` matching `red` or `None`
            // (clean fallback when the GM fast path defers to scale-invariant QR).
            let fast_val = cd_non_gm.eval_log_density_with_gaussian_marginals(
                red,
                &gm_indices,
                &theta_red,
                &mut sc,
            );
            let mut g_fast = [f64::NAN; 6];
            let fast_grad = cd_non_gm.eval_log_density_grad_with_gaussian_marginals(
                red,
                &gm_indices,
                &theta_red,
                &mut g_fast,
                &mut sc,
            );
            assert_ne!(
                fast_val,
                Some(f64::NEG_INFINITY),
                "{label}: eval_log_density_with_gaussian_marginals falsely returned Some(-inf)"
            );
            assert_ne!(
                fast_grad,
                Some(f64::NEG_INFINITY),
                "{label}: eval_log_density_grad_with_gaussian_marginals falsely returned Some(-inf)"
            );
            if let Some(lp) = fast_val {
                assert!(
                    (lp - lp_ref_red).abs() <= 1e-11 * lp_ref_red.abs().max(1.0),
                    "{label}: fast_val mismatch {lp} vs {lp_ref_red}"
                );
            }
            if let Some(lp) = fast_grad {
                assert!(
                    (lp - lp_ref_red).abs() <= 1e-11 * lp_ref_red.abs().max(1.0),
                    "{label}: fast_grad lp mismatch {lp} vs {lp_ref_red}"
                );
                for j in 0..6 {
                    let scale = g_ref_red[j].abs().max(1.0);
                    assert!(
                        (g_fast[j] - g_ref_red[j]).abs() <= 1e-10 * scale,
                        "{label}: fast_grad[{j}] mismatch {:e} vs {:e}",
                        g_fast[j],
                        g_ref_red[j]
                    );
                }
            }
        }
    }

    #[test]
    fn gaussian_dense_narrow_retry_scaled_and_invalid_sigma_fail_closed() {
        use crate::planner::{PlannerConfig, compile as plan_compile};

        // 1. Dense QR-reduced rows under `RetryScaled` (`sigma = 10.0, y = 2e154`) and underflow
        //    (`sigma = 1e-200, y = 2e-200`).
        for (y0, sigma0, label) in [
            (2e154_f64, 10.0_f64, "dense_retry_scaled"),
            (2e-200_f64, 1e-200_f64, "dense_underflow"),
        ] {
            let mut fg = FactorGraph::new();
            fg.add_block("x", VarType::Continuous, &[2], false).unwrap();
            fg.add_block("log_sigma", VarType::Continuous, &[], false)
                .unwrap();
            let sigma = Expr::slot(2).exp();
            // 5 rows over 2 atoms -> triggers QR dense reduction (`rows.len() > atoms.len() + 1`).
            let design = [
                (1.0, 0.5, y0),
                (0.5, -1.0, 0.0),
                (-0.5, 1.0, 0.0),
                (1.0, 1.0, 0.0),
                (0.25, -0.75, 0.0),
            ];
            for (i, &(a0, a1, y)) in design.iter().enumerate() {
                let mu = Expr::c(a0) * Expr::slot(0) + Expr::c(a1) * Expr::slot(1);
                fg.add_factor(
                    format!("obs_{i}"),
                    FactorKind::Normal,
                    &[Expr::c(y), mu, sigma.clone()],
                )
                .unwrap();
            }
            let cd = CompiledDensity::compile(&fg).expect("compile dense");
            assert!(
                cd.gaussians.iter().any(|g| !g.dense.is_empty()),
                "{label}: expected dense QR Gaussian group"
            );
            let theta = [0.0, 0.0, sigma0.ln()];
            let mut g_ref = [0.0; 3];
            let lp_ref = fg.eval_log_density_grad(&theta, &mut g_ref).expect("ref");
            let mut sc = DensityScratch::default();
            let mut g_cd = [f64::NAN; 3];
            let lp_cd = cd.log_density_grad(&theta, &mut g_cd, &mut sc);
            assert!(
                (lp_cd - lp_ref).abs() <= 1e-11 * lp_ref.abs().max(1.0),
                "{label}: lp mismatch cd={lp_cd} vs ref={lp_ref}"
            );
            for j in 0..3 {
                let scale = g_ref[j].abs().max(1.0);
                assert!(
                    (g_cd[j] - g_ref[j]).abs() <= 1e-10 * scale,
                    "{label}: grad[{j}] mismatch cd={:e} vs ref={:e}",
                    g_cd[j],
                    g_ref[j]
                );
            }
        }

        // 2. Invalid `sigma` (`<= 0`, `NaN`, `+inf`, `-inf`) MUST fail closed with
        //    `Some(NEG_INFINITY)` and zero grad across all evaluation entry points.
        let mut fg = FactorGraph::new();
        fg.add_block("b", VarType::Continuous, &[5], false).unwrap();
        fg.add_block("sigma", VarType::Continuous, &[], false)
            .unwrap();
        fg.add_block("z", VarType::Continuous, &[], false).unwrap();
        for i in 0..5 {
            fg.add_factor(format!("bp_{i}"), FactorKind::StdNormal, &[Expr::slot(i)])
                .unwrap();
            fg.add_factor(
                format!("bern_{i}"),
                FactorKind::BernoulliLogit { y: true },
                &[Expr::slot(i)],
            )
            .unwrap();
        }
        fg.add_factor("zp", FactorKind::StdNormal, &[Expr::slot(6)])
            .unwrap();
        let sum_b = Expr::slot(0) + Expr::slot(1) + Expr::slot(2) + Expr::slot(3) + Expr::slot(4);
        fg.add_factor(
            "wide",
            FactorKind::Normal,
            &[Expr::c(1.0), sum_b, Expr::slot(5)],
        )
        .unwrap();
        fg.add_factor(
            "obs_b0",
            FactorKind::Normal,
            &[Expr::c(0.0), Expr::slot(0), Expr::slot(5)],
        )
        .unwrap();
        fg.add_factor(
            "obs_z",
            FactorKind::Normal,
            &[Expr::c(0.0), Expr::slot(6), Expr::slot(5)],
        )
        .unwrap();

        let plan = plan_compile(&fg, &PlannerConfig::default()).expect("plan");
        let red = plan.reduced();
        let gm_indices: Vec<usize> = red
            .factors()
            .iter()
            .enumerate()
            .filter_map(|(fi, f)| matches!(f.kind, FactorKind::GaussianMarginal(_)).then_some(fi))
            .collect();
        let cd_non_gm = CompiledDensity::compile_non_gaussian_marginals(red).expect("compile");
        let mut sc = DensityScratch::default();

        for bad_sigma in [
            0.0_f64,
            -0.0,
            -1.0,
            -1e154,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            let theta = [0.0, 0.0, 0.0, 0.0, 0.0, bad_sigma];
            assert_eq!(
                cd_non_gm.log_density(&theta, &mut sc),
                f64::NEG_INFINITY,
                "log_density must reject sigma={bad_sigma}"
            );
            let mut g = [99.0; 6];
            assert_eq!(
                cd_non_gm.log_density_grad(&theta, &mut g, &mut sc),
                f64::NEG_INFINITY,
                "log_density_grad must reject sigma={bad_sigma}"
            );
            assert_eq!(
                g, [0.0; 6],
                "log_density_grad grad must be zeroed for sigma={bad_sigma}"
            );

            let mut hvp = [99.0; 6];
            assert_eq!(
                cd_non_gm.log_density_hvp(&theta, &[1.0; 6], &mut hvp, &mut sc),
                Some(f64::NEG_INFINITY),
                "log_density_hvp must reject sigma={bad_sigma}"
            );
            assert_eq!(hvp, [0.0; 6]);

            assert_eq!(
                cd_non_gm.eval_log_density_with_gaussian_marginals(
                    red,
                    &gm_indices,
                    &theta,
                    &mut sc
                ),
                Some(f64::NEG_INFINITY),
                "eval_log_density_with_gaussian_marginals must return Some(-inf) for sigma={bad_sigma}"
            );
            let mut g_gm = [99.0; 6];
            assert_eq!(
                cd_non_gm.eval_log_density_grad_with_gaussian_marginals(
                    red,
                    &gm_indices,
                    &theta,
                    &mut g_gm,
                    &mut sc
                ),
                Some(f64::NEG_INFINITY),
                "eval_log_density_grad_with_gaussian_marginals must return Some(-inf) for sigma={bad_sigma}"
            );
            assert_eq!(
                g_gm, [0.0; 6],
                "eval_log_density_grad_with_gaussian_marginals must zero grad for sigma={bad_sigma}"
            );
        }

        // 3. Valid finite inputs and positive-finite Gaussian scale where a non-Gaussian term
        //    overflows: `eval_log_density[_grad]_with_gaussian_marginals` must return `None`
        //    (clean graph fallback), NOT `Some(-inf)`.
        let mut fg_ov = FactorGraph::new();
        fg_ov
            .add_block("x", VarType::Continuous, &[], false)
            .unwrap();
        fg_ov
            .add_block("z", VarType::Continuous, &[], false)
            .unwrap();
        fg_ov
            .add_factor("xp", FactorKind::Expression, &[-Expr::slot(0).exp()])
            .unwrap();
        fg_ov
            .add_factor("zp", FactorKind::StdNormal, &[Expr::slot(1)])
            .unwrap();
        fg_ov
            .add_factor(
                "obs_z",
                FactorKind::Normal,
                &[Expr::c(0.0), Expr::slot(1), Expr::c(1.0)],
            )
            .unwrap();
        let plan_ov = plan_compile(&fg_ov, &PlannerConfig::default()).expect("plan ov");
        let red_ov = plan_ov.reduced();
        let gm_ov: Vec<usize> = red_ov
            .factors()
            .iter()
            .enumerate()
            .filter_map(|(fi, f)| matches!(f.kind, FactorKind::GaussianMarginal(_)).then_some(fi))
            .collect();
        let cd_ov = CompiledDensity::compile_non_gaussian_marginals(red_ov).expect("compile ov");
        let mut g_ov = [7.0];
        assert_eq!(
            cd_ov.eval_log_density_with_gaussian_marginals(red_ov, &gm_ov, &[1000.0], &mut sc),
            None,
            "non-Gaussian overflow with valid finite inputs must return None for graph fallback"
        );
        assert_eq!(
            cd_ov.eval_log_density_grad_with_gaussian_marginals(
                red_ov,
                &gm_ov,
                &[1000.0],
                &mut g_ov,
                &mut sc
            ),
            None,
            "non-Gaussian overflow grad with valid finite inputs must return None for graph fallback"
        );
        assert_eq!(g_ov, [0.0]);
    }

    #[test]
    fn single_row_gaussian_sigma_underflow_assert_pos_finite_returns_some_neginf() {
        use crate::planner::{PlannerConfig, compile as plan_compile};

        // Astra R2: a single-row Gaussian scale (`g.rows.len() == 1`) lowers its domain guard
        // via `UnOp::AssertPosFinite` in `self.linear`. When `sigma = exp(-1000)` underflows to
        // `0.0` (or `exp(1000)` overflows to `+inf`), `eval_log_density[_grad]_with_gaussian_marginals`
        // must classify it as `OutsideSupport` and return `Some(-inf)` (with zero grad), NOT `None`;
        // while genuine arithmetic overflow on a valid positive-finite `sigma` still returns `None`.
        let mut fg = FactorGraph::new();
        fg.add_block("b", VarType::Continuous, &[], false).unwrap();
        fg.add_block("log_sigma", VarType::Continuous, &[], false)
            .unwrap();
        fg.add_block("z", VarType::Continuous, &[], false).unwrap();
        fg.add_factor("b_prior", FactorKind::StdNormal, &[Expr::slot(0)])
            .unwrap();
        fg.add_factor(
            "b_bern",
            FactorKind::BernoulliLogit { y: true },
            &[Expr::slot(0)],
        )
        .unwrap();
        fg.add_factor("ls_prior", FactorKind::StdNormal, &[Expr::slot(1)])
            .unwrap();
        fg.add_factor("z_prior", FactorKind::StdNormal, &[Expr::slot(2)])
            .unwrap();
        let sigma = Expr::slot(1).exp();
        // Single non-marginal Gaussian row sharing `sigma` (exercises `g.rows.len() == 1`
        // `AssertPosFinite` lowering), plus one eliminated `z` row (`GaussianMarginal`).
        fg.add_factor(
            "obs_single",
            FactorKind::Normal,
            &[Expr::c(1.0), Expr::slot(0), sigma.clone()],
        )
        .unwrap();
        fg.add_factor(
            "obs_z",
            FactorKind::Normal,
            &[Expr::c(0.0), Expr::slot(2), sigma],
        )
        .unwrap();

        let plan = plan_compile(&fg, &PlannerConfig::default()).expect("plan");
        let red = plan.reduced();
        assert_eq!(red.dim(), 2);
        let gm_indices: Vec<usize> = red
            .factors()
            .iter()
            .enumerate()
            .filter_map(|(fi, f)| matches!(f.kind, FactorKind::GaussianMarginal(_)).then_some(fi))
            .collect();
        assert_eq!(gm_indices.len(), 1);

        let cd_non_gm = CompiledDensity::compile_non_gaussian_marginals(red).expect("compile");
        assert!(
            cd_non_gm.gaussians.iter().all(|g| g.sigma.is_none()),
            "single-row Gaussian should lower via self.linear + AssertPosFinite, not self.gaussians"
        );

        let mut sc = DensityScratch::default();

        // Interior point: exact parity with reference reduced graph.
        let interior = [0.25, 0.0];
        let mut g_ref = [0.0; 2];
        let lp_ref = red
            .eval_log_density_grad(&interior, &mut g_ref)
            .expect("ref interior");
        let mut g_int = [f64::NAN; 2];
        let lp_int = cd_non_gm
            .eval_log_density_grad_with_gaussian_marginals(
                red,
                &gm_indices,
                &interior,
                &mut g_int,
                &mut sc,
            )
            .expect("interior Some");
        assert!((lp_int - lp_ref).abs() <= 1e-12 * lp_ref.abs().max(1.0));
        for j in 0..2 {
            assert!((g_int[j] - g_ref[j]).abs() <= 1e-12 * g_ref[j].abs().max(1.0));
        }

        // Underflowed `sigma = exp(-1000) == 0.0` and overflowed `sigma = exp(1000) == +inf`:
        // MUST return `Some(-inf)` with zero grad (NOT `None`).
        for bad_log_sigma in [-1_000.0_f64, 1_000.0_f64] {
            let theta = [0.0, bad_log_sigma];
            assert_eq!(
                cd_non_gm.eval_log_density_with_gaussian_marginals(
                    red,
                    &gm_indices,
                    &theta,
                    &mut sc
                ),
                Some(f64::NEG_INFINITY),
                "single-row sigma=exp({bad_log_sigma}) must return Some(-inf)"
            );
            let mut g_bad = [99.0; 2];
            assert_eq!(
                cd_non_gm.eval_log_density_grad_with_gaussian_marginals(
                    red,
                    &gm_indices,
                    &theta,
                    &mut g_bad,
                    &mut sc
                ),
                Some(f64::NEG_INFINITY),
                "single-row grad sigma=exp({bad_log_sigma}) must return Some(-inf)"
            );
            assert_eq!(g_bad, [0.0; 2]);
        }

        // Genuine arithmetic overflow on a valid positive-finite scale (`sigma = 1e-200`,
        // `y - b = 1.0` -> `z = 1e200`, `z^2 = +inf`, `AssertPosFinite(1e-200) == 0.0`):
        // MUST still return `None` for clean fallback, NOT `Some(-inf)`.
        let valid_overflow = [0.0, 1e-200_f64.ln()];
        assert_eq!(
            cd_non_gm.eval_log_density_with_gaussian_marginals(
                red,
                &gm_indices,
                &valid_overflow,
                &mut sc
            ),
            None,
            "arithmetic overflow with valid positive-finite sigma must return None"
        );
        let mut g_ov_sig = [7.0; 2];
        assert_eq!(
            cd_non_gm.eval_log_density_grad_with_gaussian_marginals(
                red,
                &gm_indices,
                &valid_overflow,
                &mut g_ov_sig,
                &mut sc
            ),
            None,
            "arithmetic overflow grad with valid positive-finite sigma must return None"
        );
        assert_eq!(g_ov_sig, [0.0; 2]);
    }

    #[test]
    fn cond_branch_assert_pos_finite_taken_vs_untaken_classification() {
        use crate::density_builder::BranchCmp;
        use crate::planner::{PlannerConfig, compile as plan_compile};

        // Astra R3: `UnOp::AssertPosFinite` inside `CondBranch` (1-lane `Op::Map`) and
        // `CondBranchBatch` (8-lane `Op::CondBranchBatch`):
        //  (a) taken branch failing `AssertPosFinite` -> `Some(-inf)` with zero grad
        //  (b) untaken branch failing `AssertPosFinite` while taken branch is finite -> exact `Some(lp)`
        //  (c) untaken branch failing `AssertPosFinite` while taken branch hits arithmetic overflow
        //      (`-exp(1000)`) -> `None` (clean fallback, NEVER false `OutsideSupport` from untaken arm!)
        let make_spec = || {
            let mut then_tape = LocalTape::new();
            // `AssertPosFinite(cap[0]) + cap[0]` (fails when `cap[0] <= 0` or non-finite).
            let then_root =
                then_tape.push_expr(&(Expr::slot(0).apply(UnOp::AssertPosFinite) + Expr::slot(0)));
            let mut else_tape = LocalTape::new();
            // `-exp(cap[1])` (no `AssertPosFinite`; finite at `cap[1] = 0`, overflows to `-inf` at `1000`).
            let else_root = else_tape.push_expr(&(-Expr::slot(1).exp()));
            CondBranchFactorSpec {
                cmp: BranchCmp::Ge,
                scale: 1.0,
                n_captured: 2,
                then_tape,
                then_root,
                else_tape,
                else_root,
            }
        };

        let mut sc = DensityScratch::default();
        for n_lanes in [1_usize, 8_usize] {
            let mut fg = FactorGraph::new();
            // Slots: `cond[0..n_lanes]`, `guard_arg` (`n_lanes`), `ov_arg` (`n_lanes + 1`), `z` (`n_lanes + 2`).
            fg.add_block("cond", VarType::Continuous, &[n_lanes], false)
                .unwrap();
            fg.add_block("guard_arg", VarType::Continuous, &[], false)
                .unwrap();
            fg.add_block("ov_arg", VarType::Continuous, &[], false)
                .unwrap();
            fg.add_block("z", VarType::Continuous, &[], false).unwrap();

            let guard_slot = n_lanes;
            let ov_slot = n_lanes + 1;
            let z_slot = n_lanes + 2;
            for i in 0..n_lanes {
                fg.add_factor(
                    format!("cb_{i}"),
                    FactorKind::CondBranchExpression(Box::new(make_spec())),
                    &[
                        Expr::slot(i),
                        Expr::c(0.0),
                        Expr::slot(guard_slot),
                        Expr::slot(ov_slot),
                    ],
                )
                .unwrap();
            }
            fg.add_factor("z_prior", FactorKind::StdNormal, &[Expr::slot(z_slot)])
                .unwrap();
            fg.add_factor(
                "obs_z",
                FactorKind::Normal,
                &[Expr::c(0.0), Expr::slot(z_slot), Expr::c(1.0)],
            )
            .unwrap();

            let plan = plan_compile(&fg, &PlannerConfig::default()).expect("plan");
            let red = plan.reduced();
            let dim = n_lanes + 2;
            assert_eq!(red.dim(), dim);
            let gm_indices: Vec<usize> = red
                .factors()
                .iter()
                .enumerate()
                .filter_map(|(fi, f)| {
                    matches!(f.kind, FactorKind::GaussianMarginal(_)).then_some(fi)
                })
                .collect();
            assert_eq!(gm_indices.len(), 1);
            let cd = CompiledDensity::compile_non_gaussian_marginals(red).expect("compile");
            let summary = cd.cond_branch_summary();
            if n_lanes == 1 {
                assert_eq!(summary.scalar_count, 1, "expected 1-lane CondBranch");
            } else {
                assert_eq!(summary.batch_count, 1, "expected 8-lane CondBranchBatch");
            }

            // (a) Taken branch (`cond >= 0`) fails `AssertPosFinite` (`guard_arg = -1.0`):
            //     MUST return `Some(-inf)` with zero gradient!
            let mut theta_taken_fail = vec![1.0_f64; dim];
            theta_taken_fail[guard_slot] = -1.0;
            theta_taken_fail[ov_slot] = 0.0;
            assert_eq!(
                cd.eval_log_density_with_gaussian_marginals(
                    red,
                    &gm_indices,
                    &theta_taken_fail,
                    &mut sc
                ),
                Some(f64::NEG_INFINITY),
                "n_lanes={n_lanes}: taken AssertPosFinite failure must return Some(-inf)"
            );
            let mut g_fail = vec![42.0; dim];
            assert_eq!(
                cd.eval_log_density_grad_with_gaussian_marginals(
                    red,
                    &gm_indices,
                    &theta_taken_fail,
                    &mut g_fail,
                    &mut sc
                ),
                Some(f64::NEG_INFINITY),
                "n_lanes={n_lanes}: taken AssertPosFinite grad failure must return Some(-inf)"
            );
            assert_eq!(g_fail, vec![0.0; dim]);

            // (b) Untaken branch has failing `AssertPosFinite` (`guard_arg = -1.0`), taken
            //     branch (`cond = -1.0 < 0`) is finite (`ov_arg = 0.0`): MUST return exact `Some(lp)`!
            let mut theta_untaken_ok = vec![-1.0_f64; dim];
            theta_untaken_ok[guard_slot] = -1.0;
            theta_untaken_ok[ov_slot] = 0.0;
            let mut g_ref = vec![0.0; dim];
            let lp_ref = red
                .eval_log_density_grad(&theta_untaken_ok, &mut g_ref)
                .expect("ref untaken ok");
            let mut g_ok = vec![f64::NAN; dim];
            let lp_ok = cd
                .eval_log_density_grad_with_gaussian_marginals(
                    red,
                    &gm_indices,
                    &theta_untaken_ok,
                    &mut g_ok,
                    &mut sc,
                )
                .expect("untaken AssertPosFinite must not poison taken finite branch");
            assert!((lp_ok - lp_ref).abs() <= 1e-12 * lp_ref.abs().max(1.0));
            for j in 0..dim {
                assert!((g_ok[j] - g_ref[j]).abs() <= 1e-12 * g_ref[j].abs().max(1.0));
            }

            // (c) Untaken branch has failing `AssertPosFinite` (`guard_arg = -1.0`), while the
            //     TAKEN branch (`cond = -1.0 < 0`) hits arithmetic overflow (`-exp(1000)`):
            //     MUST return `None` (clean fallback), NEVER false `Some(-inf)` from untaken arm!
            let mut theta_untaken_ov = vec![-1.0_f64; dim];
            theta_untaken_ov[guard_slot] = -1.0;
            theta_untaken_ov[ov_slot] = 1_000.0;
            assert_eq!(
                cd.eval_log_density_with_gaussian_marginals(
                    red,
                    &gm_indices,
                    &theta_untaken_ov,
                    &mut sc
                ),
                None,
                "n_lanes={n_lanes}: untaken AssertPosFinite must NOT trigger OutsideSupport on taken overflow"
            );
            let mut g_ov = vec![7.0; dim];
            assert_eq!(
                cd.eval_log_density_grad_with_gaussian_marginals(
                    red,
                    &gm_indices,
                    &theta_untaken_ov,
                    &mut g_ov,
                    &mut sc
                ),
                None,
                "n_lanes={n_lanes}: untaken AssertPosFinite grad must NOT trigger OutsideSupport on taken overflow"
            );
            assert_eq!(g_ov, vec![0.0; dim]);
        }
    }
}
