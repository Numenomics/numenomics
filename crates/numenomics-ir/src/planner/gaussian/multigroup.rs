//! Fast Path C: Pre-Hoisted Multi-Group with Shared CSE Tape, Packed Rank-1 Batches,
//! Vectorized Affine Log-Scale Evaluation, and Diagonal-Inverse Trace Identity.

use std::collections::{BTreeMap, HashMap};

use numenomics_core::rng::Substream;
use numenomics_core::simd;
use numenomics_core::special::HALF_LN_2PI;
use numenomics_core::vmath;

use crate::error::{IrError, IrResult};
use crate::graph::{LocalTape, SlotSource, TNode, UnOp};
use crate::linalg;
use crate::scalar::Real;

use super::assemble::{REST_CANCEL_TOL, log_z_from_factor};
use super::hoist::{
    EmptySlotSource, FastEval, FastScratch, FastSlotGrads, GroupHeader, GroupMat, GroupPrec,
    GroupPrecEval, GroupPrecF64, HoistedForm, MAX_FAST_PATH_BYTES, MAX_GROUP_OFFSETS, ScalarExpr,
    SlotGradSink, decompose_offset, with_fast_scratch,
};

// ---------------------------------------------------------------------------------------
// Physics-based complexity gate thresholds
// ---------------------------------------------------------------------------------------

/// L2-cache memory budget for multiple unfactored `GroupMat::Dense` groups.
const MAX_MULTIGROUP_DENSE_BYTES: usize = 2 << 20;
/// Dimension ceiling below which packed `Rank1Batch` heteroscedastic blocks are always enabled.
const MAX_HIGH_D_RANK1_DIM: usize = 64;
/// Maximum rank-1 dynamic rows allowed when `d > MAX_HIGH_D_RANK1_DIM`.
const MAX_HIGH_D_RANK1_ROWS: usize = 128;
/// Maximum per-eval `R * d^2` work units allowed when `d > MAX_HIGH_D_RANK1_DIM`.
const MAX_HIGH_D_RANK1_WORK: usize = 4_000_000;
/// Maximum distinct basis terms for hoisting `sigma_i = exp(eta_i)` into `BatchPrec::ExpAffine`.
const MAX_EXP_AFFINE_BASIS: usize = 64;
/// Maximum memory (bytes) for one `BatchPrec::ExpAffine` or `BatchOffset::Affine` weight matrix.
const MAX_EXP_AFFINE_BYTES: usize = 1 << 20;

// ---------------------------------------------------------------------------------------
// Compact compiled scalar expressions backed by one shared CSE'd LocalTape
// ---------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
enum CompiledScalar {
    Const(f64),
    Slot(usize),
    ScaledSlot { slot: usize, scale: f64 },
    TapeNode(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum CompiledScalarKey {
    Const(u64),
    Slot(usize),
    ScaledSlot(usize, u64),
    TapeNode(u32),
}

impl CompiledScalar {
    fn compile(expr: &ScalarExpr, tape: &mut LocalTape) -> Self {
        match expr {
            ScalarExpr::Slot(s) => Self::Slot(*s),
            ScalarExpr::ScaledSlot { slot, scale } => Self::ScaledSlot {
                slot: *slot,
                scale: *scale,
            },
            ScalarExpr::Tape { tape: sub, root } => {
                let id = tape.push_subtape(sub, *root);
                match tape.nodes[id as usize] {
                    TNode::Const(x) => Self::Const(x),
                    TNode::Slot(s) => Self::Slot(s),
                    _ => Self::TapeNode(id),
                }
            }
        }
    }

    #[inline]
    fn key(self) -> CompiledScalarKey {
        match self {
            Self::Const(x) => CompiledScalarKey::Const(x.to_bits()),
            Self::Slot(s) => CompiledScalarKey::Slot(s),
            Self::ScaledSlot { slot, scale } => {
                CompiledScalarKey::ScaledSlot(slot, scale.to_bits())
            }
            Self::TapeNode(id) => CompiledScalarKey::TapeNode(id),
        }
    }

    #[inline]
    fn is_unit_const(self) -> bool {
        matches!(self, Self::Const(x) if x.to_bits() == 1.0_f64.to_bits())
    }

    #[inline]
    fn eval_f64(self, src: &dyn SlotSource<f64>, tape_vals: &[f64]) -> f64 {
        match self {
            Self::Const(x) => x,
            Self::Slot(s) => src.slot(s),
            Self::ScaledSlot { slot, scale } => src.slot(slot) * scale,
            Self::TapeNode(id) => tape_vals[id as usize],
        }
    }

    #[inline]
    fn eval_generic<T: Real>(self, src: &dyn SlotSource<T>, tape_vals: &[T]) -> T {
        match self {
            Self::Const(x) => T::cst(x),
            Self::Slot(s) => src.slot(s),
            Self::ScaledSlot { slot, scale } => src.slot(slot).scale(scale),
            Self::TapeNode(id) => tape_vals[id as usize].clone(),
        }
    }

    #[inline]
    fn accum_adj<S: SlotGradSink + ?Sized>(self, seed: f64, tape_adj: &mut [f64], grads: &mut S) {
        if seed == 0.0 {
            return;
        }
        match self {
            Self::Const(_) => {}
            Self::Slot(s) => grads.add_grad(s, seed),
            Self::ScaledSlot { slot, scale } => grads.add_grad(slot, seed * scale),
            Self::TapeNode(id) => tape_adj[id as usize] += seed,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum CompiledPrec {
    Const {
        tau: f64,
    },
    /// General positive normal scale `sigma > 0`: `tau = 1 / sigma^2`, `ln_norm = -rank * ln(sigma)`.
    InvSqSigma {
        expr: CompiledScalar,
        rank: f64,
    },
    /// Unwrapped log-scale `sigma = exp(eta)`: `tau = exp(-2 * eta)`, `ln_norm = -rank * eta`
    /// (avoids `exp` in the tape and `libm::log` on every evaluation).
    ExpLogSigma {
        expr: CompiledScalar,
        rank: f64,
    },
    /// Direct precision `s > 0`: `tau = s`, `ln_norm = 0.5 * rank * ln(s)`.
    DirectPrec {
        expr: CompiledScalar,
        rank: f64,
    },
}

impl CompiledPrec {
    fn compile(prec: &GroupPrec, tape: &mut LocalTape) -> Self {
        match prec {
            GroupPrec::Const { tau } => Self::Const { tau: *tau },
            GroupPrec::InvSqSigma { expr, rank } => {
                if let ScalarExpr::Tape { tape: sub, root } = expr
                    && let TNode::Un(UnOp::Exp, eta_node) = sub.nodes[*root as usize]
                {
                    let (_, eta_expr) = ScalarExpr::from_tape_node(sub, eta_node);
                    return Self::ExpLogSigma {
                        expr: CompiledScalar::compile(&eta_expr, tape),
                        rank: *rank,
                    };
                }
                Self::InvSqSigma {
                    expr: CompiledScalar::compile(expr, tape),
                    rank: *rank,
                }
            }
            GroupPrec::DirectPrec { expr, rank } => Self::DirectPrec {
                expr: CompiledScalar::compile(expr, tape),
                rank: *rank,
            },
        }
    }

    #[inline]
    const fn is_const(self) -> bool {
        matches!(self, Self::Const { .. })
    }

    #[inline]
    fn eval_generic<T: Real>(self, src: &dyn SlotSource<T>, tape_vals: &[T]) -> GroupPrecEval<T> {
        match self {
            Self::Const { tau } => GroupPrecEval::Valid {
                tau: T::cst(tau),
                ln_norm: T::cst(0.0),
            },
            Self::InvSqSigma { expr, rank } => {
                let sigma = expr.eval_generic(src, tape_vals);
                let raw = sigma.value();
                if !T::is_enclosure() && (!raw.is_finite() || raw <= 0.0) {
                    return GroupPrecEval::Invalid;
                }
                let tau = sigma.sq().recip();
                let tv = tau.value();
                if !T::is_enclosure() && (!tv.is_finite() || tv <= 0.0) {
                    return GroupPrecEval::OverflowOrUnderflow;
                }
                let ln_norm = -sigma.ln().scale(rank);
                GroupPrecEval::Valid { tau, ln_norm }
            }
            Self::ExpLogSigma { expr, rank } => {
                let eta = expr.eval_generic(src, tape_vals);
                let ev = eta.value();
                if !T::is_enclosure() && !ev.is_finite() {
                    return GroupPrecEval::Invalid;
                }
                let inv_s = (-eta.clone()).exp();
                let tau = inv_s.sq();
                let tv = tau.value();
                if !T::is_enclosure() && (!tv.is_finite() || tv <= 0.0) {
                    return GroupPrecEval::OverflowOrUnderflow;
                }
                let ln_norm = -eta.scale(rank);
                GroupPrecEval::Valid { tau, ln_norm }
            }
            Self::DirectPrec { expr, rank } => {
                let s = expr.eval_generic(src, tape_vals);
                let raw = s.value();
                if !T::is_enclosure() && (!raw.is_finite() || raw <= 0.0) {
                    return GroupPrecEval::Invalid;
                }
                let ln_norm = s.ln().scale(0.5 * rank);
                GroupPrecEval::Valid { tau: s, ln_norm }
            }
        }
    }

    #[inline]
    fn eval_f64(self, src: &dyn SlotSource<f64>, tape_vals: &[f64]) -> GroupPrecF64 {
        match self {
            Self::Const { tau } => GroupPrecF64::Valid {
                tau,
                ln_norm: 0.0,
                raw: tau,
            },
            Self::InvSqSigma { expr, rank } => {
                let sigma = expr.eval_f64(src, tape_vals);
                if !sigma.is_finite() || sigma <= 0.0 {
                    return GroupPrecF64::Invalid;
                }
                let tau = (sigma * sigma).recip();
                if !tau.is_finite() || tau <= 0.0 {
                    return GroupPrecF64::OverflowOrUnderflow;
                }
                let ln_norm = -sigma.ln() * rank;
                GroupPrecF64::Valid {
                    tau,
                    ln_norm,
                    raw: sigma,
                }
            }
            Self::ExpLogSigma { expr, rank } => {
                let eta = expr.eval_f64(src, tape_vals);
                if !eta.is_finite() {
                    return GroupPrecF64::Invalid;
                }
                let inv_s = (-eta).exp();
                let tau = inv_s * inv_s;
                if !tau.is_finite() || tau <= 0.0 {
                    return GroupPrecF64::OverflowOrUnderflow;
                }
                let ln_norm = -eta * rank;
                GroupPrecF64::Valid {
                    tau,
                    ln_norm,
                    raw: eta,
                }
            }
            Self::DirectPrec { expr, rank } => {
                let s = expr.eval_f64(src, tape_vals);
                if !s.is_finite() || s <= 0.0 {
                    return GroupPrecF64::Invalid;
                }
                let ln_norm = s.ln() * (0.5 * rank);
                GroupPrecF64::Valid {
                    tau: s,
                    ln_norm,
                    raw: s,
                }
            }
        }
    }

    #[inline]
    fn backprop_tau<S: SlotGradSink + ?Sized>(
        self,
        raw_val: f64,
        tau: f64,
        d_tau: f64,
        tape_adj: &mut [f64],
        grads: &mut S,
    ) {
        match self {
            Self::Const { .. } => {}
            Self::InvSqSigma { expr, rank } => {
                let d_sigma = (-rank - 2.0 * tau * d_tau) / raw_val;
                expr.accum_adj(d_sigma, tape_adj, grads);
            }
            Self::ExpLogSigma { expr, rank } => {
                let d_eta = -rank - 2.0 * tau * d_tau;
                expr.accum_adj(d_eta, tape_adj, grads);
            }
            Self::DirectPrec { expr, rank } => {
                let d_s = 0.5 * rank / raw_val + d_tau;
                expr.accum_adj(d_s, tape_adj, grads);
            }
        }
    }
}

#[derive(Clone, Debug)]
struct CompiledHeader {
    prec: CompiledPrec,
    const_alpha: f64,
    offsets: Vec<CompiledScalar>,
    offset_shifts: Vec<f64>,
    q_res: Vec<f64>,
}

impl CompiledHeader {
    fn compile(hdr: &GroupHeader, tape: &mut LocalTape) -> Self {
        Self {
            prec: CompiledPrec::compile(&hdr.prec, tape),
            const_alpha: hdr.const_alpha,
            offsets: hdr
                .offsets
                .iter()
                .map(|e| CompiledScalar::compile(e, tape))
                .collect(),
            offset_shifts: hdr.offset_shifts.clone(),
            q_res: hdr.q_res.clone(),
        }
    }

    #[inline]
    fn n_u(&self) -> usize {
        1 + self.offsets.len()
    }

    fn eval_u_generic<T: Real>(&self, src: &dyn SlotSource<T>, tape_vals: &[T]) -> Vec<T> {
        let mut u = Vec::with_capacity(self.n_u());
        u.push(T::cst(1.0));
        for (&expr, &shift) in self.offsets.iter().zip(&self.offset_shifts) {
            let v = expr.eval_generic(src, tape_vals);
            u.push(if shift == 0.0 { v } else { v - T::cst(shift) });
        }
        u
    }

    fn eval_rest_checked<T: Real>(&self, tau: &T, u: &[T]) -> Option<T> {
        let m = u.len();
        if m == 1 {
            return Some(T::cst(self.q_res[0]));
        }
        let tau_v = tau.value().abs();
        let mut rest = T::cst(0.0);
        let mut abs_rest = 0.0_f64;
        for i in 0..m {
            let ui_abs = u[i].value().abs();
            let mut row_dot = T::cst(0.0);
            let mut abs_row = 0.0_f64;
            for j in 0..m {
                let qij = self.q_res[i * m + j];
                if qij != 0.0 {
                    row_dot = row_dot + u[j].scale(qij);
                    abs_row += qij.abs() * u[j].value().abs();
                }
            }
            if i >= 1 {
                let qu_v = row_dot.value();
                if !qu_v.is_finite()
                    || tau_v * f64::EPSILON * abs_row
                        > REST_CANCEL_TOL * (1.0 + (tau_v * qu_v).abs())
                {
                    return None;
                }
            }
            abs_rest += ui_abs * abs_row;
            rest = rest + u[i].clone() * row_dot;
        }
        let rest_v = rest.value();
        if !rest_v.is_finite()
            || rest_v < 0.0
            || tau_v * f64::EPSILON * abs_rest > REST_CANCEL_TOL * (1.0 + (tau_v * rest_v).abs())
        {
            return None;
        }
        Some(rest)
    }

    #[inline]
    fn eval_u_f64_buf(
        &self,
        src: &dyn SlotSource<f64>,
        tape_vals: &[f64],
        out: &mut [f64; MAX_GROUP_OFFSETS + 1],
    ) -> usize {
        out[0] = 1.0;
        for (i, (&expr, &shift)) in self.offsets.iter().zip(&self.offset_shifts).enumerate() {
            out[1 + i] = expr.eval_f64(src, tape_vals) - shift;
        }
        1 + self.offsets.len()
    }

    #[inline]
    fn eval_rest_and_qu_checked_f64_buf(
        &self,
        tau: f64,
        u: &[f64],
        qu_out: &mut [f64; MAX_GROUP_OFFSETS + 1],
    ) -> Option<f64> {
        let m = u.len();
        if m == 1 {
            let q00 = self.q_res[0];
            qu_out[0] = q00;
            return Some(q00);
        }
        let tau_v = tau.abs();
        let mut rest = 0.0;
        let mut abs_rest = 0.0;
        for i in 0..m {
            let mut s = 0.0;
            let mut abs_row = 0.0;
            for j in 0..m {
                let qij = self.q_res[i * m + j];
                if qij != 0.0 {
                    s += qij * u[j];
                    abs_row += qij.abs() * u[j].abs();
                }
            }
            if i >= 1
                && (!s.is_finite()
                    || tau_v * f64::EPSILON * abs_row > REST_CANCEL_TOL * (1.0 + (tau_v * s).abs()))
            {
                return None;
            }
            qu_out[i] = s;
            rest += u[i] * s;
            abs_rest += u[i].abs() * abs_row;
        }
        if !rest.is_finite()
            || rest < 0.0
            || tau_v * f64::EPSILON * abs_rest > REST_CANCEL_TOL * (1.0 + (tau_v * rest).abs())
        {
            return None;
        }
        Some(rest)
    }
}

// ---------------------------------------------------------------------------------------
// Fast Path C: Pre-Hoisted Multi-Group + Packed Rank1Batch
// ---------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct MultiGroupEntry {
    header: CompiledHeader,
    mat: GroupMat,
    /// `(1 + m_g) x d` row-major linear basis (empty if identically zero).
    lin_basis: Vec<f64>,
    /// Optional per-coordinate dynamic scaling `s_{g,k}(θ)`.
    coord_scales: Vec<(usize, CompiledScalar)>,
}

/// Vectorized batch precision representation for a [`Rank1Batch`].
#[derive(Clone, Debug)]
enum BatchPrec {
    /// Every row has `sigma_i = exp(eta_i)` where `eta = eta_c0 + eta_w * basis` (`R x K`).
    /// Eliminates `O(R * K)` tape nodes, scalar `exp`/`ln`/`sqrt` calls, and per-row tape
    /// backprop via ONE `gemv` + ONE `vmath::exp` + ONE `gemv_t`!
    ExpAffine {
        /// Deduplicated kept basis expressions `z_0, ..., z_{K-1}`.
        basis: Vec<CompiledScalar>,
        /// Constant intercept `c_{0,i}` for each row (length `R`).
        eta_c0: Vec<f64>,
        /// Row-major `R x K` weight matrix `W`.
        eta_w: Vec<f64>,
        /// Normal log-normalizer rank per row (length `R`, typically `1.0`).
        ranks: Vec<f64>,
        /// Precomputed `sqrt(w_i)` per row (length `R`).
        sqrt_weights: Vec<f64>,
    },
    /// General per-row compiled precision expressions (length `R`).
    PerRow(Vec<CompiledPrec>),
}

/// Vectorized batch offset representation for `r_{0,i}` across a [`Rank1Batch`].
#[derive(Clone, Debug)]
enum BatchOffset {
    /// Constant per-row `r_{0,i}` (zero dynamic offset dependencies).
    Const(Vec<f64>),
    /// Affine `r_0 = c0 + W * basis` (`R x K`), evaluated/backpropagated in one pass without
    /// per-row CSR pointer chasing or enum branching.
    Affine {
        basis: Vec<CompiledScalar>,
        shifts: Vec<f64>,
        c0: Vec<f64>,
        w: Vec<f64>,
    },
    /// General CSR dynamic offset terms per row.
    Sparse {
        c0: Vec<f64>,
        ptr: Vec<u32>,
        terms: Vec<(CompiledScalar, f64, f64)>,
    },
}

/// Contiguous packed batch of rank-1 observations sharing compatible per-coordinate dynamic
/// scales `S = diag(s_0(θ), ..., s_{d-1}(θ))` (including `S = I` when `coord_scales` is empty).
#[derive(Clone, Debug)]
struct Rank1Batch {
    /// Number of rank-1 rows `R >= 1`.
    rows: usize,
    /// Contiguous row-major `R x d` design matrix `A`.
    rows_a: Vec<f64>,
    /// Positive per-row weights `w_i > 0` (length `R`).
    weights: Vec<f64>,
    /// Batch precision model (vectorized `ExpAffine` or general `PerRow`).
    prec: BatchPrec,
    /// Pre-summed constant log-normalizer across all `R` rows in this batch.
    const_alpha_sum: f64,
    /// Per-row residual offset model `r_{0,i}(θ)`.
    offset: BatchOffset,
    /// Shared per-coordinate dynamic scaling `(coord_idx, expr)` factored across all `R` rows.
    coord_scales: Vec<(usize, CompiledScalar)>,
}

#[derive(Clone, Debug)]
pub(super) struct HoistedMultiGroup {
    dim: usize,
    /// Single CSE'd tape compiling all `ScalarExpr::Tape` nodes across every group and batch.
    shared_tape: LocalTape,
    /// Regular (non-rank1) hoisted precision groups.
    groups: Vec<MultiGroupEntry>,
    /// Packed rank-1 observation batches grouped by compatible `coord_scales` signatures.
    rank1_batches: Vec<Rank1Batch>,
    /// Total rank-1 rows across all batches.
    total_rank1_rows: usize,
    /// Maximum `rows` across all `rank1_batches`.
    max_rank1_batch_rows: usize,
    /// Maximum `basis.len()` across all `BatchPrec::ExpAffine` batches.
    max_exp_affine_k: usize,
    /// Number of `rank1_batches` with non-empty `coord_scales`.
    num_scaled_rank1_batches: usize,
    /// Index of the unique dense group when `rank1_batches` is empty and all other groups are
    /// `Diagonal` or `Sparse`.
    unique_dense_group: Option<usize>,
    /// True if all non-dense regular groups are strictly `Diagonal`.
    only_diag_others: bool,
    /// True if every regular group has `GroupMat::Diagonal`.
    groups_only_diag: bool,
    /// True if any regular group or rank-1 batch carries non-trivial `coord_scales`.
    any_coord_scales: bool,
    /// Pre-evaluated exact constant `ln Z` when every group and batch is compile-time constant
    /// (zero kept dependencies -> zero gradient and O(1) return).
    const_log_z: Option<f64>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CoordReq {
    DontCare,
    Unit,
    Scaled(CompiledScalarKey),
}

struct Rank1BatchBuilder {
    reqs: Vec<CoordReq>,
    scales: Vec<Option<CompiledScalar>>,
    rows: usize,
    rows_a: Vec<f64>,
    weights: Vec<f64>,
    raw_precs: Vec<GroupPrec>,
    const_alpha_sum: f64,
    r0_const: Vec<f64>,
    r0_dyn_ptr: Vec<u32>,
    r0_dyn_terms: Vec<(CompiledScalar, f64, f64)>,
}

impl Rank1BatchBuilder {
    fn new(dim: usize) -> Self {
        Self {
            reqs: vec![CoordReq::DontCare; dim],
            scales: vec![None; dim],
            rows: 0,
            rows_a: Vec::new(),
            weights: Vec::new(),
            raw_precs: Vec::new(),
            const_alpha_sum: 0.0,
            r0_const: Vec::new(),
            r0_dyn_ptr: vec![0],
            r0_dyn_terms: Vec::new(),
        }
    }

    fn compatible_with(&self, row_reqs: &[CoordReq]) -> bool {
        self.reqs.iter().zip(row_reqs).all(|(&a, &b)| match (a, b) {
            (CoordReq::DontCare, _) | (_, CoordReq::DontCare) => true,
            (x, y) => x == y,
        })
    }

    fn merge_reqs(&mut self, row_reqs: &[CoordReq], row_scales: &[Option<CompiledScalar>]) {
        for k in 0..self.reqs.len() {
            if self.reqs[k] == CoordReq::DontCare && row_reqs[k] != CoordReq::DontCare {
                self.reqs[k] = row_reqs[k];
                self.scales[k] = row_scales[k];
            }
        }
    }

    /// Try to hoist `raw_precs` into vectorized `BatchPrec::ExpAffine` when every row is
    /// `InvSqSigma { expr: Tape(Exp(eta_i)), rank }` with affine `eta_i = c_{0,i} + W_i z`.
    fn try_compile_exp_affine(
        raw_precs: &[GroupPrec],
        weights: &[f64],
        shared_tape: &mut LocalTape,
    ) -> Option<BatchPrec> {
        let r = raw_precs.len();
        if r < 4 {
            return None;
        }
        // First pass: verify every row is `InvSqSigma(Tape(Exp(eta)))` and decompose `eta_i`
        // BEFORE touching `shared_tape` (so failed attempts never bloat `shared_tape`!).
        let mut decomp_rows: Vec<(f64, Vec<(String, ScalarExpr, f64)>, f64)> =
            Vec::with_capacity(r);
        let mut key_to_idx: HashMap<String, usize> = HashMap::new();
        let mut basis_raw: Vec<ScalarExpr> = Vec::new();
        for p in raw_precs {
            let GroupPrec::InvSqSigma {
                expr: ScalarExpr::Tape { tape: sub, root },
                rank,
            } = p
            else {
                return None;
            };
            let TNode::Un(UnOp::Exp, eta_node) = sub.nodes[*root as usize] else {
                return None;
            };
            let mut c0 = 0.0_f64;
            let mut tmap: BTreeMap<String, (ScalarExpr, f64)> = BTreeMap::new();
            decompose_offset(sub, eta_node, 1.0, &mut c0, &mut tmap)?;
            let mut row_terms = Vec::with_capacity(tmap.len());
            for (k, (e, coef)) in tmap {
                if coef == 0.0 {
                    continue;
                }
                if !key_to_idx.contains_key(&k) {
                    if basis_raw.len() >= MAX_EXP_AFFINE_BASIS {
                        return None;
                    }
                    let idx = basis_raw.len();
                    key_to_idx.insert(k.clone(), idx);
                    basis_raw.push(e.clone());
                }
                row_terms.push((k, e, coef));
            }
            decomp_rows.push((c0, row_terms, *rank));
        }

        // Compile deduplicated basis expressions into `shared_tape` and merge CSE-equal keys.
        let mut compiled_basis: Vec<CompiledScalar> = Vec::new();
        let mut compiled_key_map: HashMap<CompiledScalarKey, usize> = HashMap::new();
        let mut raw_to_compiled: Vec<usize> = Vec::with_capacity(basis_raw.len());
        for expr in &basis_raw {
            let cs = CompiledScalar::compile(expr, shared_tape);
            let ck = cs.key();
            let cidx = if let Some(&existing) = compiled_key_map.get(&ck) {
                existing
            } else {
                let idx = compiled_basis.len();
                compiled_key_map.insert(ck, idx);
                compiled_basis.push(cs);
                idx
            };
            raw_to_compiled.push(cidx);
        }

        let k = compiled_basis.len();
        let w_bytes = r.checked_mul(k)?.checked_mul(size_of::<f64>())?;
        if w_bytes > MAX_EXP_AFFINE_BYTES {
            return None;
        }
        let mut eta_c0 = Vec::with_capacity(r);
        let mut eta_w = vec![0.0_f64; r * k];
        let mut ranks = Vec::with_capacity(r);
        for (i, (c0, terms, rank)) in decomp_rows.into_iter().enumerate() {
            eta_c0.push(c0);
            ranks.push(rank);
            for (key, _, coef) in terms {
                let raw_idx = key_to_idx[&key];
                let col = raw_to_compiled[raw_idx];
                eta_w[i * k + col] += coef;
            }
        }
        let sqrt_weights: Vec<f64> = weights.iter().map(|&w| w.sqrt()).collect();
        Some(BatchPrec::ExpAffine {
            basis: compiled_basis,
            eta_c0,
            eta_w,
            ranks,
            sqrt_weights,
        })
    }

    fn finish(self, shared_tape: &mut LocalTape) -> Rank1Batch {
        let coord_scales: Vec<(usize, CompiledScalar)> = self
            .scales
            .into_iter()
            .enumerate()
            .filter_map(|(k, opt)| opt.map(|cs| (k, cs)))
            .collect();
        let offset = if self.r0_dyn_terms.is_empty() {
            BatchOffset::Const(self.r0_const)
        } else {
            // Try to hoist dynamic offsets into dense `BatchOffset::Affine` when distinct
            // `(expr, shift)` basis terms `K <= MAX_EXP_AFFINE_BASIS`.
            let mut basis: Vec<CompiledScalar> = Vec::new();
            let mut shifts: Vec<f64> = Vec::new();
            let mut key_map: HashMap<(CompiledScalarKey, u64), usize> = HashMap::new();
            let mut can_dense = true;
            for &(cs, _, shift) in &self.r0_dyn_terms {
                let k = (cs.key(), shift.to_bits());
                if let std::collections::hash_map::Entry::Vacant(e) = key_map.entry(k) {
                    if basis.len() >= MAX_EXP_AFFINE_BASIS {
                        can_dense = false;
                        break;
                    }
                    let idx = basis.len();
                    e.insert(idx);
                    basis.push(cs);
                    shifts.push(shift);
                }
            }
            let k_off = basis.len();
            let w_bytes = self
                .rows
                .checked_mul(k_off)
                .and_then(|v| v.checked_mul(size_of::<f64>()));
            if can_dense && w_bytes.is_some_and(|b| b <= MAX_EXP_AFFINE_BYTES) {
                let mut w = vec![0.0_f64; self.rows * k_off];
                for i in 0..self.rows {
                    let start = self.r0_dyn_ptr[i] as usize;
                    let end = self.r0_dyn_ptr[i + 1] as usize;
                    for &(cs, coeff, shift) in &self.r0_dyn_terms[start..end] {
                        let col = key_map[&(cs.key(), shift.to_bits())];
                        w[i * k_off + col] += coeff;
                    }
                }
                BatchOffset::Affine {
                    basis,
                    shifts,
                    c0: self.r0_const,
                    w,
                }
            } else {
                BatchOffset::Sparse {
                    c0: self.r0_const,
                    ptr: self.r0_dyn_ptr,
                    terms: self.r0_dyn_terms,
                }
            }
        };
        let prec = Self::try_compile_exp_affine(&self.raw_precs, &self.weights, shared_tape)
            .unwrap_or_else(|| {
                BatchPrec::PerRow(
                    self.raw_precs
                        .iter()
                        .map(|p| CompiledPrec::compile(p, shared_tape))
                        .collect(),
                )
            });
        Rank1Batch {
            rows: self.rows,
            rows_a: self.rows_a,
            weights: self.weights,
            prec,
            const_alpha_sum: self.const_alpha_sum,
            offset,
            coord_scales,
        }
    }
}

#[allow(clippy::too_many_lines)]
pub(super) fn build_multigroup(form: HoistedForm) -> Option<HoistedMultiGroup> {
    let d = form.dim;
    // Bound thread-local dense scratch (`mg_p` + `mg_li` + `mg_sigma` = 3 * d^2 * 8 bytes).
    let scratch_bytes = d.checked_mul(d)?.checked_mul(3 * size_of::<f64>())?;
    if scratch_bytes > MAX_FAST_PATH_BYTES {
        return None;
    }

    let mut shared_tape = LocalTape::new();
    let mut groups = Vec::new();
    let mut batch_builders: Vec<Rank1BatchBuilder> = Vec::new();
    let mut dense_indices = Vec::new();
    let mut any_sparse = false;
    let mut groups_only_diag = true;
    let mut any_coord_scales = false;
    let mut row_reqs = vec![CoordReq::DontCare; d];
    let mut row_scales = vec![None; d];

    for g in form.groups {
        if let Some(r1) = g.rank1 {
            // Pack rank-1 observation into a compatible `Rank1Batch`.
            row_reqs.fill(CoordReq::DontCare);
            row_scales.fill(None);
            for &(k, _) in &r1.coefs {
                row_reqs[k] = CoordReq::Unit;
            }
            for (k, expr) in &g.coord_scales {
                if row_reqs[*k] != CoordReq::DontCare {
                    let cs = CompiledScalar::compile(expr, &mut shared_tape);
                    if !cs.is_unit_const() {
                        row_reqs[*k] = CoordReq::Scaled(cs.key());
                        row_scales[*k] = Some(cs);
                    }
                }
            }
            let bi = if let Some(pos) = batch_builders
                .iter()
                .position(|b| b.compatible_with(&row_reqs))
            {
                pos
            } else {
                batch_builders.push(Rank1BatchBuilder::new(d));
                batch_builders.len() - 1
            };
            let bb = &mut batch_builders[bi];
            bb.merge_reqs(&row_reqs, &row_scales);
            let base = bb.rows_a.len();
            bb.rows_a.resize(base + d, 0.0);
            for &(k, ak) in &r1.coefs {
                bb.rows_a[base + k] = ak;
            }
            bb.weights.push(r1.weight);
            bb.raw_precs.push(g.header.prec);
            bb.const_alpha_sum += g.header.const_alpha;
            bb.r0_const.push(r1.r0_const);
            for &(oidx, coeff) in &r1.r0_dyn {
                if coeff != 0.0 {
                    let cs = CompiledScalar::compile(&g.header.offsets[oidx], &mut shared_tape);
                    let shift = g.header.offset_shifts[oidx];
                    bb.r0_dyn_terms.push((cs, coeff, shift));
                }
            }
            let ptr_end = u32::try_from(bb.r0_dyn_terms.len()).ok()?;
            bb.r0_dyn_ptr.push(ptr_end);
            bb.rows += 1;
        } else {
            let gi = groups.len();
            match &g.mat {
                GroupMat::Dense(_) => {
                    dense_indices.push(gi);
                    groups_only_diag = false;
                }
                GroupMat::Sparse { .. } => {
                    any_sparse = true;
                    groups_only_diag = false;
                }
                GroupMat::Diagonal(_) => {}
            }
            let header = CompiledHeader::compile(&g.header, &mut shared_tape);
            let mut coord_scales = Vec::with_capacity(g.coord_scales.len());
            for (k, expr) in &g.coord_scales {
                let cs = CompiledScalar::compile(expr, &mut shared_tape);
                if !cs.is_unit_const() {
                    coord_scales.push((*k, cs));
                }
            }
            any_coord_scales |= !coord_scales.is_empty();
            groups.push(MultiGroupEntry {
                header,
                mat: g.mat,
                lin_basis: g.lin_basis,
                coord_scales,
            });
        }
    }

    let rank1_batches: Vec<Rank1Batch> = batch_builders
        .into_iter()
        .map(|bb| bb.finish(&mut shared_tape))
        .collect();
    let total_rank1_rows: usize = rank1_batches.iter().map(|b| b.rows).sum();
    let max_rank1_batch_rows: usize = rank1_batches.iter().map(|b| b.rows).max().unwrap_or(0);
    let max_exp_affine_k: usize = rank1_batches
        .iter()
        .map(|b| {
            let kp = match &b.prec {
                BatchPrec::ExpAffine { basis, .. } => basis.len(),
                BatchPrec::PerRow(_) => 0,
            };
            let ko = match &b.offset {
                BatchOffset::Affine { basis, .. } => basis.len(),
                BatchOffset::Const(_) | BatchOffset::Sparse { .. } => 0,
            };
            kp.max(ko)
        })
        .max()
        .unwrap_or(0);
    let num_scaled_rank1_batches = rank1_batches
        .iter()
        .filter(|b| !b.coord_scales.is_empty())
        .count();
    if num_scaled_rank1_batches > 0 {
        any_coord_scales = true;
    }

    // Physics-based complexity gate:
    // 1. Multiple unfactored `GroupMat::Dense` groups must fit inside L2 budget (`2 MiB`).
    if dense_indices.len() > 1 {
        let dense_bytes = dense_indices
            .len()
            .checked_mul(d)?
            .checked_mul(d)?
            .checked_mul(size_of::<f64>())?;
        if dense_bytes > MAX_MULTIGROUP_DENSE_BYTES {
            return None;
        }
    }
    // 2. Bound packed `Rank1Batch` storage + work on adversarial high-d heteroscedastic blocks
    //    while keeping `d <= 64` heteroscedastic GPs (e.g. d = 25, R = 200..500) enabled.
    if total_rank1_rows > 0 {
        let r1_buf_bytes = max_rank1_batch_rows
            .checked_mul(d)?
            .checked_mul(2 * size_of::<f64>())?;
        let r1_p0_bytes = (num_scaled_rank1_batches + 1)
            .checked_mul(d)?
            .checked_mul(d)?
            .checked_mul(size_of::<f64>())?;
        if r1_buf_bytes.checked_add(r1_p0_bytes)? > MAX_FAST_PATH_BYTES {
            return None;
        }
        if d > MAX_HIGH_D_RANK1_DIM {
            let work = total_rank1_rows.saturating_mul(d).saturating_mul(d);
            if total_rank1_rows > MAX_HIGH_D_RANK1_ROWS || work > MAX_HIGH_D_RANK1_WORK {
                return None;
            }
        }
    }

    let unique_dense_group = if rank1_batches.is_empty() && dense_indices.len() == 1 {
        Some(dense_indices[0])
    } else {
        None
    };
    let only_diag_others = rank1_batches.is_empty() && dense_indices.len() <= 1 && !any_sparse;
    let all_const = groups.iter().all(|g| {
        g.header.prec.is_const() && g.header.offsets.is_empty() && g.coord_scales.is_empty()
    }) && rank1_batches.iter().all(|b| {
        b.coord_scales.is_empty()
            && matches!(b.offset, BatchOffset::Const(_))
            && match &b.prec {
                BatchPrec::ExpAffine { basis, .. } => basis.is_empty(),
                BatchPrec::PerRow(precs) => precs.iter().all(|p| p.is_const()),
            }
    });

    let mut mg = HoistedMultiGroup {
        dim: d,
        shared_tape,
        groups,
        rank1_batches,
        total_rank1_rows,
        max_rank1_batch_rows,
        max_exp_affine_k,
        num_scaled_rank1_batches,
        unique_dense_group,
        only_diag_others,
        groups_only_diag,
        any_coord_scales,
        const_log_z: None,
    };
    if all_const
        && let Ok(FastEval::Ok(v)) = mg.eval_val_f64(&EmptySlotSource)
        && v.is_finite()
    {
        mg.const_log_z = Some(v);
    }
    Some(mg)
}

// ---------------------------------------------------------------------------------------
// Physics-limit numerical kernels (zero-alloc, zero unsafe)
// ---------------------------------------------------------------------------------------

/// Lower-triangle `f64` Cholesky (`A = L L^T`), delegating directly to [`linalg::cholesky_f64`].
#[inline]
fn fast_cholesky_f64(a: &mut [f64], n: usize) -> IrResult<()> {
    linalg::cholesky_f64(a, n)
}

/// Exact `f64` evaluation of `c + 0.5 * ||y||^2 + (d/2) ln(2pi) - sum_i ln(L_ii)`
/// (bit-identical between `eval_val_f64` and `eval_val_grad_with_scratch`).
#[inline]
fn log_z_from_factor_f64(c: f64, y: &[f64], l: &[f64], d: usize) -> f64 {
    let quad = simd::norm_sq(&y[..d]);
    let mut ln_sum = 0.0_f64;
    for i in 0..d {
        ln_sum += l[i * d + i].ln();
    }
    #[allow(clippy::cast_precision_loss)]
    let df = d as f64;
    c + 0.5 * quad + df * HALF_LN_2PI - ln_sum
}

/// Compute lower-triangular inverse `L^{-1}` stored column-major (`li[j * d + i] = (L^{-1})_{ij}`
/// for `i >= j`) into `li` (`d * d`) and optionally `diag(P^{-1})_j = sum_{i >= j} (L^{-1})_{ij}^2`
/// into `diag` (`d`), zero heap allocations once buffers are warm.
fn compute_lower_inv_and_diag(
    l: &[f64],
    d: usize,
    li: &mut [f64],
    li_row_scratch: &mut Vec<f64>,
    diag: &mut [f64],
    compute_diag: bool,
) {
    #[cfg(feature = "faer")]
    if d >= 16 {
        use faer::{MatMut, MatRef, Par};
        if d < 48 {
            // Solve `L * X = I` in column-major directly into `li` (`li[j * d + i] = (L^{-1})_{i, j}`)
            // via ONE BLAS-3 `solve_lower_triangular_in_place` call (zero transpose, zero alloc!).
            let dd = d * d;
            li[..dd].fill(0.0);
            for j in 0..d {
                li[j * d + j] = 1.0;
            }
            faer::linalg::triangular_solve::solve_lower_triangular_in_place(
                MatRef::from_row_major_slice(l, d, d),
                MatMut::from_column_major_slice_mut(&mut li[..dd], d, d),
                Par::Seq,
            );
            simd::vzeroupper();
            if compute_diag {
                for j in 0..d {
                    let mut s = 0.0_f64;
                    for &v in &li[j * d + j..(j + 1) * d] {
                        s += v * v;
                    }
                    diag[j] = s;
                }
            }
            return;
        }
        use faer::linalg::triangular_inverse::invert_lower_triangular;
        let dd = d * d;
        if li_row_scratch.len() < dd {
            li_row_scratch.resize(dd, 0.0);
        }
        let li_row = &mut li_row_scratch[..dd];
        invert_lower_triangular(
            MatMut::from_row_major_slice_mut(li_row, d, d),
            MatRef::from_row_major_slice(l, d, d),
            Par::Seq,
        );
        simd::vzeroupper();
        for i in 0..d {
            for j in 0..=i {
                li[j * d + i] = li_row[i * d + j];
            }
        }
        if compute_diag {
            for j in 0..d {
                let mut s = 0.0_f64;
                for &v in &li[j * d + j..(j + 1) * d] {
                    s += v * v;
                }
                diag[j] = s;
            }
        }
        return;
    }
    let _ = li_row_scratch;
    // Precompute `inv_diag[i] = 1 / L_{ii}` so inner loop multiplies instead of dividing.
    for i in 0..d {
        diag[i] = 1.0 / l[i * d + i];
    }
    for j in 0..d {
        let base = j * d;
        li[base + j] = diag[j];
        for i in (j + 1)..d {
            let l_row = &l[i * d + j..i * d + i];
            let li_col = &li[base + j..base + i];
            let mut s = 0.0_f64;
            for (&a, &b) in l_row.iter().zip(li_col) {
                s += a * b;
            }
            li[base + i] = -s * diag[i];
        }
    }
    if compute_diag {
        for j in 0..d {
            let mut s = 0.0_f64;
            for &v in &li[j * d + j..(j + 1) * d] {
                s += v * v;
            }
            diag[j] = s;
        }
    }
}

/// Compute symmetric `Sigma = P^{-1} = L^{-T} L^{-1}` (row-major, both triangles) directly from
/// already-computed column-major `li` (`li[j * d + k] = (L^{-1})_{k, j}` for `k >= j`),
/// avoiding a second `L^{-1}` inversion (zero heap allocations).
fn compute_sigma_from_li(li: &mut [f64], d: usize, sigma: &mut [f64]) {
    #[cfg(feature = "faer")]
    if d >= 16 {
        use faer::{Accum, MatMut, MatRef, Par};
        if d < 48 {
            // Zero strict lower triangle of `li` (stored as row-major upper triangular `(L^{-1})^T`)
            // and invoke a single non-recursive `faer::matmul` microkernel call.
            for i in 1..d {
                li[i * d..i * d + i].fill(0.0);
            }
            let li_ref = MatRef::from_row_major_slice(li, d, d);
            let sig_mut = MatMut::from_row_major_slice_mut(sigma, d, d);
            faer::linalg::matmul::matmul(
                sig_mut,
                Accum::Replace,
                li_ref,
                li_ref.transpose(),
                1.0,
                Par::Seq,
            );
            simd::vzeroupper();
            return;
        }
        use faer::linalg::matmul::triangular::{BlockStructure, matmul as tri_matmul};
        let li_ref = MatRef::from_row_major_slice(li, d, d);
        let sig_mut = MatMut::from_row_major_slice_mut(sigma, d, d);
        tri_matmul(
            sig_mut,
            BlockStructure::TriangularLower,
            Accum::Replace,
            li_ref,
            BlockStructure::TriangularUpper,
            li_ref.transpose(),
            BlockStructure::TriangularLower,
            1.0,
            Par::Seq,
        );
        simd::vzeroupper();
        for i in 0..d {
            for j in 0..i {
                sigma[j * d + i] = sigma[i * d + j];
            }
        }
        return;
    }
    for i in 0..d {
        let ci = &li[i * d + i..i * d + d];
        for j in 0..=i {
            let cj = &li[j * d + i..j * d + d];
            let (ac, ar) = ci.as_chunks::<4>();
            let (bc, br) = cj.as_chunks::<4>();
            let (mut s0, mut s1, mut s2, mut s3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            for (a, b) in ac.iter().zip(bc) {
                s0 += a[0] * b[0];
                s1 += a[1] * b[1];
                s2 += a[2] * b[2];
                s3 += a[3] * b[3];
            }
            let mut tail = 0.0_f64;
            for (&a, &b) in ar.iter().zip(br) {
                tail += a * b;
            }
            let s = ((s0 + s1) + (s2 + s3)) + tail;
            sigma[i * d + j] = s;
            sigma[j * d + i] = s;
        }
    }
}

/// Entry `(P^{-1})_{ij} = sum_{k >= max(i,j)} (L^{-1})_{ki} (L^{-1})_{kj}` from column-major `L^{-1}`.
#[inline]
fn pinv_entry_from_li(li: &[f64], d: usize, i: usize, j: usize) -> f64 {
    let start = i.max(j);
    let mut s = 0.0_f64;
    for (&a, &b) in li[i * d + start..(i + 1) * d]
        .iter()
        .zip(&li[j * d + start..(j + 1) * d])
    {
        s += a * b;
    }
    s
}

/// Compute lower triangle of `P_0 = A_tilde^T A_tilde` (`d x d` row-major) from contiguous
/// row-major `A_tilde` (`r x d`), zero heap allocations.
fn rank1_syrk_lower(a_tilde: &[f64], r: usize, d: usize, p0: &mut [f64]) {
    #[cfg(feature = "faer")]
    if r >= 4 && d >= 8 {
        use faer::{Accum, MatMut, MatRef, Par};
        let a_col = MatRef::from_column_major_slice(a_tilde, d, r);
        let mut p0_col = MatMut::from_column_major_slice_mut(p0, d, d);
        if d <= 48 {
            // 1-level 2-call block split into column-major upper triangle (= row-major lower
            // triangle): 25% fewer flops than full GEMM with zero recursive splitting!
            let m = d / 2;
            let n2 = d - m;
            // Block 1: rows 0..m, cols 0..m  (top-left triangle + above) -> actually in col-major
            // upper triangle we need `row <= col`:
            //   - cols 0..m: rows 0..m (`m x m` via `a_col[0..m, :] * a_col[0..m, :]^T`)
            //   - cols m..d: rows 0..d (`d x n2` via `a_col[0..d, :] * a_col[m..d, :]^T`)
            faer::linalg::matmul::matmul(
                p0_col.as_mut().submatrix_mut(0, 0, m, m),
                Accum::Replace,
                a_col.subrows(0, m),
                a_col.subrows(0, m).transpose(),
                1.0,
                Par::Seq,
            );
            faer::linalg::matmul::matmul(
                p0_col.submatrix_mut(0, m, d, n2),
                Accum::Replace,
                a_col,
                a_col.subrows(m, n2).transpose(),
                1.0,
                Par::Seq,
            );
        } else {
            use faer::linalg::matmul::triangular::{BlockStructure, matmul as tri_matmul};
            tri_matmul(
                p0_col,
                BlockStructure::TriangularUpper,
                Accum::Replace,
                a_col,
                BlockStructure::Rectangular,
                a_col.transpose(),
                BlockStructure::Rectangular,
                1.0,
                Par::Seq,
            );
        }
        simd::vzeroupper();
        return;
    }
    p0[..d * d].fill(0.0);
    let mut i = 0usize;
    while i + 4 <= r {
        let r0 = &a_tilde[i * d..(i + 1) * d];
        let r1 = &a_tilde[(i + 1) * d..(i + 2) * d];
        let r2 = &a_tilde[(i + 2) * d..(i + 3) * d];
        let r3 = &a_tilde[(i + 3) * d..(i + 4) * d];
        for a in 0..d {
            let v0 = r0[a];
            let v1 = r1[a];
            let v2 = r2[a];
            let v3 = r3[a];
            let prow = &mut p0[(a * d)..=(a * d + a)];
            for b in 0..=a {
                prow[b] += v0 * r0[b] + v1 * r1[b] + v2 * r2[b] + v3 * r3[b];
            }
        }
        i += 4;
    }
    while i < r {
        let row = &a_tilde[i * d..(i + 1) * d];
        for a in 0..d {
            let va = row[a];
            if va != 0.0 {
                let prow = &mut p0[(a * d)..=(a * d + a)];
                for b in 0..=a {
                    prow[b] += va * row[b];
                }
            }
        }
        i += 1;
    }
}

/// Fused computation of BOTH `tr_out[i] = ||Z_{i,:}||_2^2` AND `yhat_out[i] = Z_{i,:} . y`
/// (`= a_i^T S mu`, since `Z_{i,:} = L^{-1} S a_i` and `y = L^{-1} b`, so
/// `(L^{-1} S a_i)^T y = a_i^T S L^{-T} y = a_i^T S mu`), reading `Z` only once and eliminating
/// a separate `yhat = A * mu_eff` pass over `A` (zero heap allocations).
#[allow(clippy::too_many_arguments)]
fn rank1_trace_norms_and_yhat(
    a: &[f64],
    v_col: &mut [f64],
    y: &[f64],
    r: usize,
    d: usize,
    z_buf: &mut [f64],
    tr_out: &mut [f64],
    yhat_out: &mut [f64],
) {
    #[cfg(feature = "faer")]
    if r >= 4 && d >= 8 {
        use faer::{Accum, MatMut, MatRef, Par};
        let a_col = MatRef::from_column_major_slice(a, d, r);
        let mut z_col = MatMut::from_column_major_slice_mut(z_buf, d, r);
        if d <= 48 {
            // 1-level 2-call block lower-triangular multiply `Z^T = V * A^T`:
            //   - `Z^T[0..m, :] = V[0..m, 0..m] * A^T[0..m, :]` (m x m x r)
            //   - `Z^T[m..d, :] = V[m..d, 0..d] * A^T[0..d, :]` ((d-m) x d x r)
            // 25% fewer flops than full GEMM with zero recursive splitting!
            let m = d / 2;
            let n2 = d - m;
            for j in 1..m {
                v_col[j * d..j * d + j].fill(0.0);
            }
            for j in (m + 1)..d {
                v_col[j * d + m..j * d + j].fill(0.0);
            }
            let v_ref = MatRef::from_column_major_slice(v_col, d, d);
            faer::linalg::matmul::matmul(
                z_col.as_mut().subrows_mut(0, m),
                Accum::Replace,
                v_ref.submatrix(0, 0, m, m),
                a_col.subrows(0, m),
                1.0,
                Par::Seq,
            );
            faer::linalg::matmul::matmul(
                z_col.subrows_mut(m, n2),
                Accum::Replace,
                v_ref.subrows(m, n2),
                a_col,
                1.0,
                Par::Seq,
            );
        } else {
            use faer::linalg::matmul::triangular::{BlockStructure, matmul as tri_matmul};
            let v_ref = MatRef::from_column_major_slice(v_col, d, d);
            tri_matmul(
                z_col,
                BlockStructure::Rectangular,
                Accum::Replace,
                v_ref,
                BlockStructure::TriangularLower,
                a_col,
                BlockStructure::Rectangular,
                1.0,
                Par::Seq,
            );
        }
        simd::vzeroupper();
        for i in 0..r {
            let row = &z_buf[i * d..(i + 1) * d];
            let (rc, rr) = row.as_chunks::<4>();
            let (mut s0, mut s1, mut s2, mut s3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            for z4 in rc {
                s0 += z4[0] * z4[0];
                s1 += z4[1] * z4[1];
                s2 += z4[2] * z4[2];
                s3 += z4[3] * z4[3];
            }
            let mut tail = 0.0_f64;
            for &zv in rr {
                tail += zv * zv;
            }
            tr_out[i] = ((s0 + s1) + (s2 + s3)) + tail;
        }
        // Single AVX2 GEMV over L1/L2-hot `Z` for `yhat = Z * y = A * S * mu`.
        simd::gemv_row_major(&z_buf[..r * d], r, d, &y[..d], &mut yhat_out[..r]);
        return;
    }
    // Contiguous column-saxpy fallback (WASM / non-faer / tiny matrices).
    for i in 0..r {
        let a_row = &a[i * d..(i + 1) * d];
        let z_row = &mut z_buf[..d];
        z_row.fill(0.0);
        for k in 0..d {
            let ak = a_row[k];
            if ak == 0.0 {
                continue;
            }
            let v_c = &v_col[k * d + k..k * d + d];
            let z_s = &mut z_row[k..d];
            for (zv, &vc) in z_s.iter_mut().zip(v_c) {
                *zv += ak * vc;
            }
        }
        let mut ns = 0.0_f64;
        let mut dp = 0.0_f64;
        for (&zv, &yv) in z_buf[..d].iter().zip(&y[..d]) {
            ns += zv * zv;
            dp += zv * yv;
        }
        tr_out[i] = ns;
        yhat_out[i] = dp;
    }
}

/// Evaluate `eta = eta_c0 + eta_w * z` (`r x k` row-major) into `eta_out[..r]`.
#[inline]
fn eval_affine_vec(
    eta_c0: &[f64],
    eta_w: &[f64],
    r: usize,
    k: usize,
    z: &[f64],
    eta_out: &mut [f64],
) {
    match k {
        0 => eta_out[..r].copy_from_slice(&eta_c0[..r]),
        1 => {
            let z0 = z[0];
            for i in 0..r {
                eta_out[i] = eta_c0[i] + eta_w[i] * z0;
            }
        }
        2 => {
            let (z0, z1) = (z[0], z[1]);
            for i in 0..r {
                let off = i * 2;
                eta_out[i] = eta_c0[i] + eta_w[off] * z0 + eta_w[off + 1] * z1;
            }
        }
        3 => {
            let (z0, z1, z2) = (z[0], z[1], z[2]);
            for i in 0..r {
                let off = i * 3;
                eta_out[i] =
                    eta_c0[i] + eta_w[off] * z0 + eta_w[off + 1] * z1 + eta_w[off + 2] * z2;
            }
        }
        4 => {
            let (z0, z1, z2, z3) = (z[0], z[1], z[2], z[3]);
            for i in 0..r {
                let off = i * 4;
                eta_out[i] = eta_c0[i]
                    + eta_w[off] * z0
                    + eta_w[off + 1] * z1
                    + eta_w[off + 2] * z2
                    + eta_w[off + 3] * z3;
            }
        }
        _ => {
            simd::gemv_row_major(eta_w, r, k, z, &mut eta_out[..r]);
            for i in 0..r {
                eta_out[i] += eta_c0[i];
            }
        }
    }
}

/// Accumulate `d_z = eta_w^T * d_eta` (`r x k` row-major) into `dz_out[..k]`.
#[inline]
fn accum_affine_t(eta_w: &[f64], r: usize, k: usize, d_eta: &[f64], dz_out: &mut [f64]) {
    dz_out[..k].fill(0.0);
    match k {
        0 => {}
        1 => {
            let mut s0 = 0.0_f64;
            for i in 0..r {
                s0 += eta_w[i] * d_eta[i];
            }
            dz_out[0] = s0;
        }
        2 => {
            let (mut s0, mut s1) = (0.0_f64, 0.0_f64);
            for i in 0..r {
                let de = d_eta[i];
                let off = i * 2;
                s0 += eta_w[off] * de;
                s1 += eta_w[off + 1] * de;
            }
            dz_out[0] = s0;
            dz_out[1] = s1;
        }
        3 => {
            let (mut s0, mut s1, mut s2) = (0.0_f64, 0.0_f64, 0.0_f64);
            for i in 0..r {
                let de = d_eta[i];
                let off = i * 3;
                s0 += eta_w[off] * de;
                s1 += eta_w[off + 1] * de;
                s2 += eta_w[off + 2] * de;
            }
            dz_out[0] = s0;
            dz_out[1] = s1;
            dz_out[2] = s2;
        }
        4 => {
            let (mut s0, mut s1, mut s2, mut s3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            for i in 0..r {
                let de = d_eta[i];
                let off = i * 4;
                s0 += eta_w[off] * de;
                s1 += eta_w[off + 1] * de;
                s2 += eta_w[off + 2] * de;
                s3 += eta_w[off + 3] * de;
            }
            dz_out[0] = s0;
            dz_out[1] = s1;
            dz_out[2] = s2;
            dz_out[3] = s3;
        }
        _ => {
            simd::gemv_t_accum_strided(eta_w, r, k, k, &d_eta[..r], &mut dz_out[..k]);
        }
    }
}

enum ForwardOutcome {
    Ok { c: f64 },
    NonFinite(f64),
    Invalid,
    Fallback,
}

impl HoistedMultiGroup {
    /// Shared zero-alloc forward assembly of `(c, P, b)` into `scratch.mg_p[..d*d]` and
    /// `scratch.mg_b[..d]`. Both [`Self::eval_val_f64`] and [`Self::eval_val_grad_with_scratch`]
    /// run this exact routine, guaranteeing bit-identical primal values.
    #[allow(clippy::too_many_lines)]
    fn assemble_forward_f64(
        &self,
        src: &dyn SlotSource<f64>,
        scratch: &mut FastScratch,
        save_grad_state: bool,
    ) -> IrResult<ForwardOutcome> {
        let d = self.dim;
        let dd = d * d;
        let k_groups = self.groups.len();

        // 1. Evaluate the single shared CSE'd tape ONCE into `scratch.tape_vals` (0 allocs).
        if !self.shared_tape.is_empty() {
            self.shared_tape
                .eval_f64_into(src, &mut scratch.tape_vals)?;
        }

        if scratch.mg_p.len() < dd {
            scratch.mg_p.resize(dd, 0.0);
        }
        if scratch.mg_b.len() < d {
            scratch.mg_b.resize(d, 0.0);
        }
        scratch.mg_p[..dd].fill(0.0);
        scratch.mg_b[..d].fill(0.0);
        let mut c = 0.0_f64;

        if save_grad_state {
            scratch.taus.clear();
            scratch.raws.clear();
            scratch.us.clear();
            scratch.d_tau.clear();
            scratch.d_tau.resize(k_groups, 0.0);
            scratch.d_u.clear();
            scratch.traces.clear();
            scratch.traces.resize(k_groups, 0.0);
        }

        if self.any_coord_scales && k_groups > 0 {
            let need = if save_grad_state { k_groups * d } else { d };
            if scratch.mg_scales.len() < need {
                scratch.mg_scales.resize(need, 1.0);
            }
        }

        // 2. Assemble regular (non-rank1) precision groups.
        for (gi, g) in self.groups.iter().enumerate() {
            let tape_vals = &scratch.tape_vals;
            let (tau, ln_norm, raw) = match g.header.prec.eval_f64(src, tape_vals) {
                GroupPrecF64::Valid { tau, ln_norm, raw } => (tau, ln_norm, raw),
                GroupPrecF64::OverflowOrUnderflow => return Ok(ForwardOutcome::Fallback),
                GroupPrecF64::Invalid => return Ok(ForwardOutcome::Invalid),
            };
            let mut u_buf = [0.0_f64; MAX_GROUP_OFFSETS + 1];
            let nu = g.header.eval_u_f64_buf(src, tape_vals, &mut u_buf);
            let mut qu = [0.0_f64; MAX_GROUP_OFFSETS + 1];
            let Some(rest) = g
                .header
                .eval_rest_and_qu_checked_f64_buf(tau, &u_buf[..nu], &mut qu)
            else {
                return Ok(ForwardOutcome::Fallback);
            };
            c = c + ln_norm + g.header.const_alpha - (tau * rest) * 0.5;
            if save_grad_state {
                scratch.d_tau[gi] -= 0.5 * rest;
                let mut du = [0.0_f64; MAX_GROUP_OFFSETS + 1];
                for t in 1..nu {
                    du[t] -= tau * qu[t];
                }
                scratch.taus.push(tau);
                scratch.raws.push(raw);
                scratch.us.push((u_buf, nu));
                scratch.d_u.push(du);
            }

            let p = &mut scratch.mg_p[..dd];
            let b = &mut scratch.mg_b[..d];
            if g.coord_scales.is_empty() {
                match &g.mat {
                    GroupMat::Diagonal(diag) => {
                        for &(i, v) in diag {
                            p[i * d + i] += tau * v;
                        }
                    }
                    GroupMat::Sparse { diag, lower } => {
                        for &(i, v) in diag {
                            p[i * d + i] += tau * v;
                        }
                        for &(i, j, v) in lower {
                            p[i * d + j] += tau * v;
                        }
                    }
                    GroupMat::Dense(gram) => {
                        for i in 0..d {
                            let row_off = i * d;
                            for j in 0..=i {
                                p[row_off + j] += tau * gram[row_off + j];
                            }
                        }
                    }
                }
                if !g.lin_basis.is_empty() {
                    for t in 0..nu {
                        let ct = tau * u_buf[t];
                        if ct == 0.0 {
                            continue;
                        }
                        simd::axpy(b, ct, &g.lin_basis[t * d..(t + 1) * d]);
                    }
                }
            } else {
                let s_off = if save_grad_state { gi * d } else { 0 };
                let s = &mut scratch.mg_scales[s_off..s_off + d];
                s.fill(1.0);
                for &(k, expr) in &g.coord_scales {
                    let sv = expr.eval_f64(src, &scratch.tape_vals);
                    if !sv.is_finite() {
                        return Ok(ForwardOutcome::Fallback);
                    }
                    s[k] = sv;
                }
                match &g.mat {
                    GroupMat::Diagonal(diag) => {
                        for &(i, v) in diag {
                            p[i * d + i] += tau * s[i] * s[i] * v;
                        }
                    }
                    GroupMat::Sparse { diag, lower } => {
                        for &(i, v) in diag {
                            p[i * d + i] += tau * s[i] * s[i] * v;
                        }
                        for &(i, j, v) in lower {
                            p[i * d + j] += tau * s[i] * s[j] * v;
                        }
                    }
                    GroupMat::Dense(gram) => {
                        for i in 0..d {
                            let row_off = i * d;
                            let tsi = tau * s[i];
                            for j in 0..=i {
                                p[row_off + j] += tsi * s[j] * gram[row_off + j];
                            }
                        }
                    }
                }
                if !g.lin_basis.is_empty() {
                    for t in 0..nu {
                        let ct = tau * u_buf[t];
                        if ct == 0.0 {
                            continue;
                        }
                        let row = &g.lin_basis[t * d..(t + 1) * d];
                        for k in 0..d {
                            b[k] += ct * s[k] * row[k];
                        }
                    }
                }
            }
        }

        // 3. Assemble packed `Rank1Batch`es via vectorized `ExpAffine` + contiguous SYRK
        //    (`P_0 = A_tilde^T A_tilde`), ONE `gemv_t` (`b_0 = A^T q`), and single-pass `S` scaling.
        if !self.rank1_batches.is_empty() {
            let max_r = self.max_rank1_batch_rows;
            let max_rd = max_r * d;
            if scratch.rank1_scaled.len() < max_rd {
                scratch.rank1_scaled.resize(max_rd, 0.0);
            }
            if scratch.rank1_q.len() < max_r {
                scratch.rank1_q.resize(max_r, 0.0);
            }
            if self.max_exp_affine_k > 0 || scratch.rank1_eta.len() < max_r {
                if scratch.rank1_eta.len() < max_r {
                    scratch.rank1_eta.resize(max_r, 0.0);
                }
                if scratch.rank1_inv_s.len() < max_r {
                    scratch.rank1_inv_s.resize(max_r, 0.0);
                }
                if scratch.rank1_z_basis.len() < self.max_exp_affine_k {
                    scratch.rank1_z_basis.resize(self.max_exp_affine_k, 0.0);
                }
            }
            let p0_slots = if save_grad_state {
                // Slots `0..num_scaled_rank1_batches` preserve `(P_0, b_0)` for each scaled batch;
                // slot `num_scaled_rank1_batches` is dedicated scratch for unscaled batches so they
                // never overwrite a scaled batch's saved `(P_0, b_0)`.
                self.num_scaled_rank1_batches + 1
            } else {
                1
            };
            if scratch.rank1_p0.len() < p0_slots * dd {
                scratch.rank1_p0.resize(p0_slots * dd, 0.0);
            }
            if scratch.rank1_b0.len() < p0_slots * d {
                scratch.rank1_b0.resize(p0_slots * d, 0.0);
            }
            if self.num_scaled_rank1_batches > 0 {
                let s_slots = if save_grad_state {
                    self.num_scaled_rank1_batches
                } else {
                    1
                };
                if scratch.rank1_scales.len() < s_slots * d {
                    scratch.rank1_scales.resize(s_slots * d, 1.0);
                }
            }
            if save_grad_state {
                if scratch.rank1_taus.len() < self.total_rank1_rows {
                    scratch.rank1_taus.resize(self.total_rank1_rows, 0.0);
                }
                if scratch.rank1_raws.len() < self.total_rank1_rows {
                    scratch.rank1_raws.resize(self.total_rank1_rows, 0.0);
                }
                if scratch.rank1_r0.len() < self.total_rank1_rows {
                    scratch.rank1_r0.resize(self.total_rank1_rows, 0.0);
                }
            } else if scratch.rank1_r0.len() < max_r {
                scratch.rank1_r0.resize(max_r, 0.0);
            }

            let mut row_base = 0usize;
            let mut scaled_bi = 0usize;
            for batch in &self.rank1_batches {
                let r = batch.rows;
                let has_scales = !batch.coord_scales.is_empty();
                let slot_idx = if save_grad_state {
                    if has_scales {
                        scaled_bi
                    } else {
                        self.num_scaled_rank1_batches
                    }
                } else {
                    0
                };
                if has_scales {
                    let s = &mut scratch.rank1_scales[slot_idx * d..(slot_idx + 1) * d];
                    s.fill(1.0);
                    for &(k, expr) in &batch.coord_scales {
                        let sv = expr.eval_f64(src, &scratch.tape_vals);
                        if !sv.is_finite() {
                            return Ok(ForwardOutcome::Fallback);
                        }
                        s[k] = sv;
                    }
                }

                let tape_vals = &scratch.tape_vals;
                // Evaluate per-row `r0[0..r]` in one vectorized pass (no CSR branches!).
                let r0_off = if save_grad_state { row_base } else { 0 };
                let r0_slice = &mut scratch.rank1_r0[r0_off..r0_off + r];
                match &batch.offset {
                    BatchOffset::Const(c0) => r0_slice.copy_from_slice(&c0[..r]),
                    BatchOffset::Affine {
                        basis,
                        shifts,
                        c0,
                        w,
                    } => {
                        let kb = basis.len();
                        let zb = &mut scratch.rank1_z_basis[..kb];
                        for (m, (&expr, &sh)) in basis.iter().zip(shifts).enumerate() {
                            zb[m] = expr.eval_f64(src, tape_vals) - sh;
                        }
                        eval_affine_vec(c0, w, r, kb, zb, r0_slice);
                    }
                    BatchOffset::Sparse { c0, ptr, terms } => {
                        for i in 0..r {
                            let mut v = c0[i];
                            let start = ptr[i] as usize;
                            let end = ptr[i + 1] as usize;
                            for &(expr, coeff, shift) in &terms[start..end] {
                                v += coeff * (expr.eval_f64(src, tape_vals) - shift);
                            }
                            r0_slice[i] = v;
                        }
                    }
                }

                let a_tilde = &mut scratch.rank1_scaled[..r * d];
                let q_buf = &mut scratch.rank1_q[..r];
                let r0_slice = &scratch.rank1_r0[r0_off..r0_off + r];

                match &batch.prec {
                    BatchPrec::ExpAffine {
                        basis,
                        eta_c0,
                        eta_w,
                        ranks,
                        sqrt_weights,
                    } => {
                        let k_basis = basis.len();
                        let z_basis = &mut scratch.rank1_z_basis[..k_basis];
                        for (m, &expr) in basis.iter().enumerate() {
                            z_basis[m] = expr.eval_f64(src, tape_vals);
                        }
                        let eta = &mut scratch.rank1_eta[..r];
                        eval_affine_vec(eta_c0, eta_w, r, k_basis, z_basis, eta);
                        for &e in eta.iter() {
                            if !e.is_finite() {
                                return Ok(ForwardOutcome::Invalid);
                            }
                        }
                        // Compute `inv_s[i] = exp(-eta[i])` in one vectorized AVX2 pass.
                        let inv_s = &mut scratch.rank1_inv_s[..r];
                        for i in 0..r {
                            q_buf[i] = -eta[i];
                        }
                        vmath::exp(q_buf, inv_s);

                        let taus_out = if save_grad_state {
                            &mut scratch.rank1_taus[row_base..row_base + r]
                        } else {
                            &mut []
                        };
                        for i in 0..r {
                            let is = inv_s[i];
                            let tau = is * is;
                            if !tau.is_finite() || tau <= 0.0 {
                                return Ok(ForwardOutcome::Fallback);
                            }
                            let gamma = tau * batch.weights[i];
                            if !gamma.is_finite() || gamma <= 0.0 {
                                return Ok(ForwardOutcome::Fallback);
                            }
                            let r0 = r0_slice[i];
                            c = c - ranks[i] * eta[i] - 0.5 * (gamma * r0 * r0);
                            q_buf[i] = -gamma * r0;
                            let sqrt_g = is * sqrt_weights[i];
                            let a_row = &batch.rows_a[i * d..(i + 1) * d];
                            let dst_row = &mut a_tilde[i * d..(i + 1) * d];
                            for (dst, &av) in dst_row.iter_mut().zip(a_row) {
                                *dst = sqrt_g * av;
                            }
                            if save_grad_state {
                                taus_out[i] = tau;
                            }
                        }
                    }
                    BatchPrec::PerRow(precs) => {
                        let taus_out = if save_grad_state {
                            &mut scratch.rank1_taus[row_base..row_base + r]
                        } else {
                            &mut []
                        };
                        let raws_out = if save_grad_state {
                            &mut scratch.rank1_raws[row_base..row_base + r]
                        } else {
                            &mut []
                        };
                        for i in 0..r {
                            let (tau, ln_norm, raw) = match precs[i].eval_f64(src, tape_vals) {
                                GroupPrecF64::Valid { tau, ln_norm, raw } => (tau, ln_norm, raw),
                                GroupPrecF64::OverflowOrUnderflow => {
                                    return Ok(ForwardOutcome::Fallback);
                                }
                                GroupPrecF64::Invalid => return Ok(ForwardOutcome::Invalid),
                            };
                            let gamma = tau * batch.weights[i];
                            if !gamma.is_finite() || gamma <= 0.0 {
                                return Ok(ForwardOutcome::Fallback);
                            }
                            let r0 = r0_slice[i];
                            c = c + ln_norm - 0.5 * (gamma * r0 * r0);
                            q_buf[i] = -gamma * r0;
                            let sqrt_g = gamma.sqrt();
                            let a_row = &batch.rows_a[i * d..(i + 1) * d];
                            let dst_row = &mut a_tilde[i * d..(i + 1) * d];
                            for (dst, &av) in dst_row.iter_mut().zip(a_row) {
                                *dst = sqrt_g * av;
                            }
                            if save_grad_state {
                                taus_out[i] = tau;
                                raws_out[i] = raw;
                            }
                        }
                    }
                }
                c += batch.const_alpha_sum;
                row_base += r;

                // Single AVX2 `gemv_t` for `b0 = A^T q` (replaces `R` per-row `axpy` dispatches).
                let b0 = &mut scratch.rank1_b0[slot_idx * d..(slot_idx + 1) * d];
                b0.fill(0.0);
                simd::gemv_t_accum_strided(&batch.rows_a, r, d, d, q_buf, b0);

                // Contiguous SYRK for `P_0 = A_tilde^T A_tilde`.
                let p0 = &mut scratch.rank1_p0[slot_idx * dd..(slot_idx + 1) * dd];
                rank1_syrk_lower(a_tilde, r, d, p0);

                let p = &mut scratch.mg_p[..dd];
                let b = &mut scratch.mg_b[..d];
                if has_scales {
                    let s = &scratch.rank1_scales[slot_idx * d..(slot_idx + 1) * d];
                    for i in 0..d {
                        let si = s[i];
                        let row_off = i * d;
                        for j in 0..=i {
                            p[row_off + j] += si * s[j] * p0[row_off + j];
                        }
                    }
                    for k in 0..d {
                        b[k] += s[k] * b0[k];
                    }
                    if save_grad_state {
                        scaled_bi += 1;
                    }
                } else {
                    for i in 0..d {
                        let row_off = i * d;
                        for j in 0..=i {
                            p[row_off + j] += p0[row_off + j];
                        }
                    }
                    for k in 0..d {
                        b[k] += b0[k];
                    }
                }
            }
        }

        if !c.is_finite() {
            return Ok(ForwardOutcome::NonFinite(c));
        }
        Ok(ForwardOutcome::Ok { c })
    }

    /// Assemble `(P, b)` in `f64` for `conditional` and `sample_conditional`.
    ///
    /// Returns `Err(NotPositiveDefinite)` immediately if any group has a non-positive or
    /// non-finite raw scale/precision (before consuming RNG), `Ok(false)` if a valid positive
    /// extreme scale overflowed/underflowed `tau` (`FastEval::Fallback`), or `Ok(true)` normally.
    #[allow(clippy::too_many_lines)]
    fn assemble_f64_with_scratch(
        &self,
        src: &dyn SlotSource<f64>,
        scratch: &mut FastScratch,
        p_out: &mut [f64],
        b_out: &mut [f64],
    ) -> IrResult<bool> {
        let d = self.dim;
        let dd = d * d;
        if !self.shared_tape.is_empty() {
            self.shared_tape
                .eval_f64_into(src, &mut scratch.tape_vals)?;
        }
        p_out[..dd].fill(0.0);
        b_out[..d].fill(0.0);
        let mut u_buf = [0.0_f64; MAX_GROUP_OFFSETS + 1];
        if self.any_coord_scales && scratch.mg_scales.len() < d {
            scratch.mg_scales.resize(d, 1.0);
        }

        for g in &self.groups {
            let tape_vals = &scratch.tape_vals;
            let tau = match g.header.prec.eval_f64(src, tape_vals) {
                GroupPrecF64::Valid { tau, .. } => tau,
                GroupPrecF64::OverflowOrUnderflow => return Ok(false),
                GroupPrecF64::Invalid => {
                    return Err(IrError::NotPositiveDefinite(
                        "invalid or non-finite scale in hoisted multi-group".into(),
                    ));
                }
            };
            let nu = g.header.eval_u_f64_buf(src, tape_vals, &mut u_buf);
            if g.coord_scales.is_empty() {
                match &g.mat {
                    GroupMat::Diagonal(diag) => {
                        for &(i, v) in diag {
                            p_out[i * d + i] += tau * v;
                        }
                    }
                    GroupMat::Sparse { diag, lower } => {
                        for &(i, v) in diag {
                            p_out[i * d + i] += tau * v;
                        }
                        for &(i, j, v) in lower {
                            p_out[i * d + j] += tau * v;
                        }
                    }
                    GroupMat::Dense(gram) => {
                        for i in 0..d {
                            let row_off = i * d;
                            for j in 0..=i {
                                p_out[row_off + j] += tau * gram[row_off + j];
                            }
                        }
                    }
                }
                if !g.lin_basis.is_empty() {
                    for t in 0..nu {
                        let ct = tau * u_buf[t];
                        if ct == 0.0 {
                            continue;
                        }
                        simd::axpy(&mut b_out[..d], ct, &g.lin_basis[t * d..(t + 1) * d]);
                    }
                }
            } else {
                let s = &mut scratch.mg_scales[..d];
                s.fill(1.0);
                for &(k, expr) in &g.coord_scales {
                    let sv = expr.eval_f64(src, &scratch.tape_vals);
                    if !sv.is_finite() {
                        return Err(IrError::NotPositiveDefinite(
                            "non-finite coordinate scale in hoisted multi-group".into(),
                        ));
                    }
                    s[k] = sv;
                }
                match &g.mat {
                    GroupMat::Diagonal(diag) => {
                        for &(i, v) in diag {
                            p_out[i * d + i] += tau * s[i] * s[i] * v;
                        }
                    }
                    GroupMat::Sparse { diag, lower } => {
                        for &(i, v) in diag {
                            p_out[i * d + i] += tau * s[i] * s[i] * v;
                        }
                        for &(i, j, v) in lower {
                            p_out[i * d + j] += tau * s[i] * s[j] * v;
                        }
                    }
                    GroupMat::Dense(gram) => {
                        for i in 0..d {
                            let row_off = i * d;
                            let tsi = tau * s[i];
                            for j in 0..=i {
                                p_out[row_off + j] += tsi * s[j] * gram[row_off + j];
                            }
                        }
                    }
                }
                if !g.lin_basis.is_empty() {
                    for t in 0..nu {
                        let ct = tau * u_buf[t];
                        if ct == 0.0 {
                            continue;
                        }
                        let row = &g.lin_basis[t * d..(t + 1) * d];
                        for k in 0..d {
                            b_out[k] += ct * s[k] * row[k];
                        }
                    }
                }
            }
        }

        if !self.rank1_batches.is_empty() {
            let max_r = self.max_rank1_batch_rows;
            let max_rd = max_r * d;
            if scratch.rank1_scaled.len() < max_rd {
                scratch.rank1_scaled.resize(max_rd, 0.0);
            }
            if scratch.rank1_q.len() < max_r {
                scratch.rank1_q.resize(max_r, 0.0);
            }
            if scratch.rank1_eta.len() < max_r {
                scratch.rank1_eta.resize(max_r, 0.0);
            }
            if scratch.rank1_inv_s.len() < max_r {
                scratch.rank1_inv_s.resize(max_r, 0.0);
            }
            if scratch.rank1_z_basis.len() < self.max_exp_affine_k {
                scratch.rank1_z_basis.resize(self.max_exp_affine_k, 0.0);
            }
            if scratch.rank1_r0.len() < max_r {
                scratch.rank1_r0.resize(max_r, 0.0);
            }
            if scratch.rank1_p0.len() < dd {
                scratch.rank1_p0.resize(dd, 0.0);
            }
            if scratch.rank1_b0.len() < d {
                scratch.rank1_b0.resize(d, 0.0);
            }
            for batch in &self.rank1_batches {
                let r = batch.rows;
                let has_scales = !batch.coord_scales.is_empty();
                if has_scales {
                    let s = &mut scratch.mg_scales[..d];
                    s.fill(1.0);
                    for &(k, expr) in &batch.coord_scales {
                        let sv = expr.eval_f64(src, &scratch.tape_vals);
                        if !sv.is_finite() {
                            return Err(IrError::NotPositiveDefinite(
                                "non-finite coordinate scale in hoisted rank-1 batch".into(),
                            ));
                        }
                        s[k] = sv;
                    }
                }
                let tape_vals = &scratch.tape_vals;
                let r0_slice = &mut scratch.rank1_r0[..r];
                match &batch.offset {
                    BatchOffset::Const(c0) => r0_slice.copy_from_slice(&c0[..r]),
                    BatchOffset::Affine {
                        basis,
                        shifts,
                        c0,
                        w,
                    } => {
                        let kb = basis.len();
                        let zb = &mut scratch.rank1_z_basis[..kb];
                        for (m, (&expr, &sh)) in basis.iter().zip(shifts).enumerate() {
                            zb[m] = expr.eval_f64(src, tape_vals) - sh;
                        }
                        eval_affine_vec(c0, w, r, kb, zb, r0_slice);
                    }
                    BatchOffset::Sparse { c0, ptr, terms } => {
                        for i in 0..r {
                            let mut v = c0[i];
                            let start = ptr[i] as usize;
                            let end = ptr[i + 1] as usize;
                            for &(expr, coeff, shift) in &terms[start..end] {
                                v += coeff * (expr.eval_f64(src, tape_vals) - shift);
                            }
                            r0_slice[i] = v;
                        }
                    }
                }
                let a_tilde = &mut scratch.rank1_scaled[..r * d];
                let q_buf = &mut scratch.rank1_q[..r];
                let r0_slice = &scratch.rank1_r0[..r];
                match &batch.prec {
                    BatchPrec::ExpAffine {
                        basis,
                        eta_c0,
                        eta_w,
                        sqrt_weights,
                        ..
                    } => {
                        let k_basis = basis.len();
                        let z_basis = &mut scratch.rank1_z_basis[..k_basis];
                        for (m, &expr) in basis.iter().enumerate() {
                            z_basis[m] = expr.eval_f64(src, tape_vals);
                        }
                        let eta = &mut scratch.rank1_eta[..r];
                        eval_affine_vec(eta_c0, eta_w, r, k_basis, z_basis, eta);
                        for &e in eta.iter() {
                            if !e.is_finite() {
                                return Err(IrError::NotPositiveDefinite(
                                    "invalid or non-finite log-scale in hoisted rank-1 batch"
                                        .into(),
                                ));
                            }
                        }
                        let inv_s = &mut scratch.rank1_inv_s[..r];
                        for i in 0..r {
                            q_buf[i] = -eta[i];
                        }
                        vmath::exp(q_buf, inv_s);
                        for i in 0..r {
                            let is = inv_s[i];
                            let tau = is * is;
                            if !tau.is_finite() || tau <= 0.0 {
                                return Ok(false);
                            }
                            let gamma = tau * batch.weights[i];
                            if !gamma.is_finite() || gamma <= 0.0 {
                                return Ok(false);
                            }
                            q_buf[i] = -gamma * r0_slice[i];
                            let sqrt_g = is * sqrt_weights[i];
                            let a_row = &batch.rows_a[i * d..(i + 1) * d];
                            let dst_row = &mut a_tilde[i * d..(i + 1) * d];
                            for (dst, &av) in dst_row.iter_mut().zip(a_row) {
                                *dst = sqrt_g * av;
                            }
                        }
                    }
                    BatchPrec::PerRow(precs) => {
                        for i in 0..r {
                            let tau = match precs[i].eval_f64(src, tape_vals) {
                                GroupPrecF64::Valid { tau, .. } => tau,
                                GroupPrecF64::OverflowOrUnderflow => return Ok(false),
                                GroupPrecF64::Invalid => {
                                    return Err(IrError::NotPositiveDefinite(
                                        "invalid or non-finite scale in hoisted rank-1 batch"
                                            .into(),
                                    ));
                                }
                            };
                            let gamma = tau * batch.weights[i];
                            if !gamma.is_finite() || gamma <= 0.0 {
                                return Ok(false);
                            }
                            q_buf[i] = -gamma * r0_slice[i];
                            let sqrt_g = gamma.sqrt();
                            let a_row = &batch.rows_a[i * d..(i + 1) * d];
                            let dst_row = &mut a_tilde[i * d..(i + 1) * d];
                            for (dst, &av) in dst_row.iter_mut().zip(a_row) {
                                *dst = sqrt_g * av;
                            }
                        }
                    }
                }
                let b0 = &mut scratch.rank1_b0[..d];
                b0.fill(0.0);
                simd::gemv_t_accum_strided(&batch.rows_a, r, d, d, q_buf, b0);

                let p0 = &mut scratch.rank1_p0[..dd];
                rank1_syrk_lower(a_tilde, r, d, p0);
                if has_scales {
                    let s = &scratch.mg_scales[..d];
                    for i in 0..d {
                        let si = s[i];
                        let row_off = i * d;
                        for j in 0..=i {
                            p_out[row_off + j] += si * s[j] * p0[row_off + j];
                        }
                    }
                    for k in 0..d {
                        b_out[k] += s[k] * b0[k];
                    }
                } else {
                    for i in 0..d {
                        let row_off = i * d;
                        for j in 0..=i {
                            p_out[row_off + j] += p0[row_off + j];
                        }
                    }
                    for k in 0..d {
                        b_out[k] += b0[k];
                    }
                }
            }
        }
        Ok(true)
    }

    /// Zero-allocation value-only `f64` evaluation (bit-identical to [`Self::eval_val_grad_into`]).
    pub(super) fn eval_val_f64(&self, src: &dyn SlotSource<f64>) -> IrResult<FastEval<f64>> {
        if let Some(v) = self.const_log_z {
            return Ok(FastEval::Ok(v));
        }
        if self.dim <= 2
            && self.groups.len() <= 4
            && self.any_coord_scales
            && self.shared_tape.is_empty()
            && self.rank1_batches.is_empty()
        {
            return self.eval_val_small_d2(src);
        }
        with_fast_scratch(|scratch| {
            let c = match self.assemble_forward_f64(src, scratch, false)? {
                ForwardOutcome::Ok { c } => c,
                ForwardOutcome::NonFinite(v) => return Ok(FastEval::Ok(v)),
                ForwardOutcome::Invalid => return Ok(FastEval::Ok(f64::NEG_INFINITY)),
                ForwardOutcome::Fallback => return Ok(FastEval::Fallback),
            };
            let d = self.dim;
            let dd = d * d;
            let p = &mut scratch.mg_p[..dd];
            let b = &mut scratch.mg_b[..d];
            if scratch.mg_diag.len() < d {
                scratch.mg_diag.resize(d, 0.0);
            }
            for i in 0..d {
                scratch.mg_diag[i] = p[i * d + i].abs().max(1.0);
            }
            if fast_cholesky_f64(p, d).is_err()
                || (0..d).any(|i| {
                    let lv = p[i * d + i];
                    !lv.is_finite() || lv * lv <= 1e-12 * scratch.mg_diag[i]
                })
            {
                return Ok(FastEval::Fallback);
            }
            simd::solve_lower_in_place(p, d, b);
            Ok(FastEval::Ok(log_z_from_factor_f64(c, b, p, d)))
        })
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn eval_generic<T: Real>(&self, src: &dyn SlotSource<T>) -> IrResult<FastEval<T>> {
        if let Some(v) = self.const_log_z {
            return Ok(FastEval::Ok(T::cst(v)));
        }
        let d = self.dim;
        let tape_vals = if self.shared_tape.is_empty() {
            Vec::new()
        } else {
            self.shared_tape.eval(src, None)?
        };
        let mut p = vec![T::cst(0.0); d * d];
        let mut b = vec![T::cst(0.0); d];
        let mut c = T::cst(0.0);

        for g in &self.groups {
            let (tau, ln_norm) = match g.header.prec.eval_generic(src, &tape_vals) {
                GroupPrecEval::Valid { tau, ln_norm } => (tau, ln_norm),
                GroupPrecEval::OverflowOrUnderflow => return Ok(FastEval::Fallback),
                GroupPrecEval::Invalid => return Ok(FastEval::Ok(T::cst(f64::NEG_INFINITY))),
            };
            let u = g.header.eval_u_generic(src, &tape_vals);
            let Some(rest) = g.header.eval_rest_checked(&tau, &u) else {
                return Ok(FastEval::Fallback);
            };
            c = c + ln_norm + T::cst(g.header.const_alpha) - (tau.clone() * rest).scale(0.5);
            if g.coord_scales.is_empty() {
                match &g.mat {
                    GroupMat::Diagonal(diag) => {
                        for &(i, v) in diag {
                            p[i * d + i] = p[i * d + i].clone() + tau.scale(v);
                        }
                    }
                    GroupMat::Sparse { diag, lower } => {
                        for &(i, v) in diag {
                            p[i * d + i] = p[i * d + i].clone() + tau.scale(v);
                        }
                        for &(i, j, v) in lower {
                            let tv = tau.scale(v);
                            p[i * d + j] = p[i * d + j].clone() + tv.clone();
                            p[j * d + i] = p[j * d + i].clone() + tv;
                        }
                    }
                    GroupMat::Dense(gram) => {
                        for i in 0..d {
                            for j in 0..=i {
                                let v = gram[i * d + j];
                                if v != 0.0 {
                                    let tv = tau.scale(v);
                                    p[i * d + j] = p[i * d + j].clone() + tv.clone();
                                    if i != j {
                                        p[j * d + i] = p[j * d + i].clone() + tv;
                                    }
                                }
                            }
                        }
                    }
                }
                if !g.lin_basis.is_empty() {
                    for (t, ut) in u.iter().enumerate() {
                        let ct = tau.clone() * ut.clone();
                        let row = &g.lin_basis[t * d..(t + 1) * d];
                        for k in 0..d {
                            if row[k] != 0.0 {
                                b[k] = b[k].clone() + ct.scale(row[k]);
                            }
                        }
                    }
                }
            } else {
                let mut s = vec![T::cst(1.0); d];
                for &(k, expr) in &g.coord_scales {
                    s[k] = expr.eval_generic(src, &tape_vals);
                }
                match &g.mat {
                    GroupMat::Diagonal(diag) => {
                        for &(i, v) in diag {
                            let tv = (tau.clone() * s[i].sq()).scale(v);
                            p[i * d + i] = p[i * d + i].clone() + tv;
                        }
                    }
                    GroupMat::Sparse { diag, lower } => {
                        for &(i, v) in diag {
                            let tv = (tau.clone() * s[i].sq()).scale(v);
                            p[i * d + i] = p[i * d + i].clone() + tv;
                        }
                        for &(i, j, v) in lower {
                            let tv = (tau.clone() * s[i].clone() * s[j].clone()).scale(v);
                            p[i * d + j] = p[i * d + j].clone() + tv.clone();
                            p[j * d + i] = p[j * d + i].clone() + tv;
                        }
                    }
                    GroupMat::Dense(gram) => {
                        for i in 0..d {
                            for j in 0..=i {
                                let v = gram[i * d + j];
                                if v != 0.0 {
                                    let tv = (tau.clone() * s[i].clone() * s[j].clone()).scale(v);
                                    p[i * d + j] = p[i * d + j].clone() + tv.clone();
                                    if i != j {
                                        p[j * d + i] = p[j * d + i].clone() + tv;
                                    }
                                }
                            }
                        }
                    }
                }
                if !g.lin_basis.is_empty() {
                    for (t, ut) in u.iter().enumerate() {
                        let ct = tau.clone() * ut.clone();
                        let row = &g.lin_basis[t * d..(t + 1) * d];
                        for k in 0..d {
                            if row[k] != 0.0 {
                                b[k] = b[k].clone() + (ct.clone() * s[k].clone()).scale(row[k]);
                            }
                        }
                    }
                }
            }
        }

        // Packed `Rank1Batch`es: assemble unscaled `(P_0, b_0)` per batch, then apply `S` once.
        for batch in &self.rank1_batches {
            let r = batch.rows;
            let has_scales = !batch.coord_scales.is_empty();
            let mut p0 = vec![T::cst(0.0); d * d];
            let mut b0 = vec![T::cst(0.0); d];
            let basis_vals: Vec<T> = match &batch.prec {
                BatchPrec::ExpAffine { basis, .. } => basis
                    .iter()
                    .map(|e| e.eval_generic(src, &tape_vals))
                    .collect(),
                BatchPrec::PerRow(_) => Vec::new(),
            };
            let r0_basis_vals: Vec<T> = match &batch.offset {
                BatchOffset::Affine { basis, shifts, .. } => basis
                    .iter()
                    .zip(shifts)
                    .map(|(e, &sh)| {
                        let ev = e.eval_generic(src, &tape_vals);
                        if sh == 0.0 { ev } else { ev - T::cst(sh) }
                    })
                    .collect(),
                BatchOffset::Const(_) | BatchOffset::Sparse { .. } => Vec::new(),
            };
            for i in 0..r {
                let (tau, ln_norm) = match &batch.prec {
                    BatchPrec::ExpAffine {
                        eta_c0,
                        eta_w,
                        ranks,
                        ..
                    } => {
                        let k_b = basis_vals.len();
                        let mut eta = T::cst(eta_c0[i]);
                        let wrow = &eta_w[i * k_b..(i + 1) * k_b];
                        for (zm, &wm) in basis_vals.iter().zip(wrow) {
                            if wm != 0.0 {
                                eta = eta + zm.scale(wm);
                            }
                        }
                        if !T::is_enclosure() && !eta.value().is_finite() {
                            return Ok(FastEval::Ok(T::cst(f64::NEG_INFINITY)));
                        }
                        let inv_s = (-eta.clone()).exp();
                        let tau = inv_s.sq();
                        let tv = tau.value();
                        if !T::is_enclosure() && (!tv.is_finite() || tv <= 0.0) {
                            return Ok(FastEval::Fallback);
                        }
                        (tau, -eta.scale(ranks[i]))
                    }
                    BatchPrec::PerRow(precs) => match precs[i].eval_generic(src, &tape_vals) {
                        GroupPrecEval::Valid { tau, ln_norm } => (tau, ln_norm),
                        GroupPrecEval::OverflowOrUnderflow => return Ok(FastEval::Fallback),
                        GroupPrecEval::Invalid => {
                            return Ok(FastEval::Ok(T::cst(f64::NEG_INFINITY)));
                        }
                    },
                };
                let gamma = tau.scale(batch.weights[i]);
                let r0 = match &batch.offset {
                    BatchOffset::Const(c0) => T::cst(c0[i]),
                    BatchOffset::Affine { c0, w, .. } => {
                        let ko = r0_basis_vals.len();
                        let mut v = T::cst(c0[i]);
                        let wrow = &w[i * ko..(i + 1) * ko];
                        for (zm, &wm) in r0_basis_vals.iter().zip(wrow) {
                            if wm != 0.0 {
                                v = v + zm.scale(wm);
                            }
                        }
                        v
                    }
                    BatchOffset::Sparse { c0, ptr, terms } => {
                        let mut v = T::cst(c0[i]);
                        let start = ptr[i] as usize;
                        let end = ptr[i + 1] as usize;
                        for &(expr, coeff, shift) in &terms[start..end] {
                            let ev = expr.eval_generic(src, &tape_vals);
                            let term = if shift == 0.0 { ev } else { ev - T::cst(shift) };
                            v = v + term.scale(coeff);
                        }
                        v
                    }
                };
                c = c + ln_norm - (gamma.clone() * r0.sq()).scale(0.5);
                let q = -(gamma.clone() * r0);
                let a_row = &batch.rows_a[i * d..(i + 1) * d];
                for a in 0..d {
                    let aa = a_row[a];
                    if aa == 0.0 {
                        continue;
                    }
                    b0[a] = b0[a].clone() + q.scale(aa);
                    let gaa = gamma.scale(aa);
                    for col in 0..=a {
                        let ab = a_row[col];
                        if ab != 0.0 {
                            p0[a * d + col] = p0[a * d + col].clone() + gaa.scale(ab);
                        }
                    }
                }
            }
            c = c + T::cst(batch.const_alpha_sum);
            if has_scales {
                let mut s = vec![T::cst(1.0); d];
                for &(k, expr) in &batch.coord_scales {
                    s[k] = expr.eval_generic(src, &tape_vals);
                }
                for i in 0..d {
                    for j in 0..=i {
                        let v = p0[i * d + j].clone() * s[i].clone() * s[j].clone();
                        p[i * d + j] = p[i * d + j].clone() + v.clone();
                        if i != j {
                            p[j * d + i] = p[j * d + i].clone() + v;
                        }
                    }
                    b[i] = b[i].clone() + b0[i].clone() * s[i].clone();
                }
            } else {
                for i in 0..d {
                    for j in 0..=i {
                        let v = p0[i * d + j].clone();
                        p[i * d + j] = p[i * d + j].clone() + v.clone();
                        if i != j {
                            p[j * d + i] = p[j * d + i].clone() + v;
                        }
                    }
                    b[i] = b[i].clone() + b0[i].clone();
                }
            }
        }

        if !c.value().is_finite() {
            return Ok(FastEval::Ok(c));
        }
        let p_diag: Vec<f64> = (0..d)
            .map(|i| p[i * d + i].value().abs().max(1.0))
            .collect();
        let chol_res = T::cholesky(&mut p, d);
        let cancelled = chol_res.is_err()
            || (0..d).any(|i| {
                let lv = p[i * d + i].value();
                !lv.is_finite() || lv * lv <= 1e-12 * p_diag[i]
            });
        if cancelled && !T::is_enclosure() {
            return Ok(FastEval::Fallback);
        }
        chol_res?;
        linalg::solve_lower(&p, d, &mut b);
        Ok(FastEval::Ok(log_z_from_factor(c, &b, &p, d)))
    }

    pub(super) fn eval_val_grad(
        &self,
        src: &dyn SlotSource<f64>,
    ) -> IrResult<FastEval<(f64, FastSlotGrads)>> {
        let mut grads = FastSlotGrads::new();
        match self.eval_val_grad_into(src, &mut grads)? {
            FastEval::Ok(v) => Ok(FastEval::Ok((v, grads))),
            FastEval::Fallback => Ok(FastEval::Fallback),
        }
    }

    pub(super) fn eval_val_grad_into<S: SlotGradSink + ?Sized>(
        &self,
        src: &dyn SlotSource<f64>,
        grads: &mut S,
    ) -> IrResult<FastEval<f64>> {
        if let Some(v) = self.const_log_z {
            return Ok(FastEval::Ok(v));
        }
        if self.dim <= 2
            && self.groups.len() <= 4
            && self.any_coord_scales
            && self.shared_tape.is_empty()
            && self.rank1_batches.is_empty()
        {
            return self.eval_val_grad_small_d2(src, grads);
        }
        with_fast_scratch(|scratch| self.eval_val_grad_with_scratch(src, scratch, grads))
    }

    /// Zero-TLS value-only sibling of [`Self::eval_val_grad_small_d2`] (bit-identical primal).
    fn eval_val_small_d2(&self, src: &dyn SlotSource<f64>) -> IrResult<FastEval<f64>> {
        let d = self.dim;
        let mut p = [0.0_f64; 4];
        let mut b = [0.0_f64; 2];
        let mut c = 0.0_f64;
        let mut scales = [[1.0_f64; 2]; 4];

        for (gi, g) in self.groups.iter().enumerate() {
            let (tau, ln_norm) = match g.header.prec.eval_f64(src, &[]) {
                GroupPrecF64::Valid { tau, ln_norm, .. } => (tau, ln_norm),
                GroupPrecF64::OverflowOrUnderflow => return Ok(FastEval::Fallback),
                GroupPrecF64::Invalid => return Ok(FastEval::Ok(f64::NEG_INFINITY)),
            };
            let mut u_buf = [0.0_f64; MAX_GROUP_OFFSETS + 1];
            let nu = g.header.eval_u_f64_buf(src, &[], &mut u_buf);
            let mut qu = [0.0_f64; MAX_GROUP_OFFSETS + 1];
            let Some(rest) = g
                .header
                .eval_rest_and_qu_checked_f64_buf(tau, &u_buf[..nu], &mut qu)
            else {
                return Ok(FastEval::Fallback);
            };
            c = c + ln_norm + g.header.const_alpha - (tau * rest) * 0.5;
            for &(k, expr) in &g.coord_scales {
                scales[gi][k] = expr.eval_f64(src, &[]);
            }
            let s = &scales[gi];
            match &g.mat {
                GroupMat::Diagonal(diag) => {
                    for &(i, v) in diag {
                        p[i * d + i] += tau * s[i] * s[i] * v;
                    }
                }
                GroupMat::Sparse { diag, lower } => {
                    for &(i, v) in diag {
                        p[i * d + i] += tau * s[i] * s[i] * v;
                    }
                    for &(i, j, v) in lower {
                        p[i * d + j] += tau * s[i] * s[j] * v;
                    }
                }
                GroupMat::Dense(gram) => {
                    for i in 0..d {
                        let row_off = i * d;
                        let tsi = tau * s[i];
                        for j in 0..=i {
                            p[row_off + j] += tsi * s[j] * gram[row_off + j];
                        }
                    }
                }
            }
            if !g.lin_basis.is_empty() {
                for t in 0..nu {
                    let ct = tau * u_buf[t];
                    if ct == 0.0 {
                        continue;
                    }
                    let row = &g.lin_basis[t * d..(t + 1) * d];
                    for k in 0..d {
                        b[k] += ct * s[k] * row[k];
                    }
                }
            }
        }
        if !c.is_finite() {
            return Ok(FastEval::Ok(c));
        }
        let value = if d == 1 {
            let p00 = p[0];
            if !(p00 > 0.0 && p00.is_finite()) {
                return Err(IrError::NotPositiveDefinite(
                    "non-positive 1x1 precision in hoisted multi-group".into(),
                ));
            }
            let l00 = p00.sqrt();
            let y0 = b[0] / l00;
            c + 0.5 * (y0 * y0) + HALF_LN_2PI - l00.ln()
        } else {
            let p00 = p[0];
            let p10 = p[2];
            let p11 = p[3];
            if !(p00 > 0.0 && p00.is_finite()) {
                return Err(IrError::NotPositiveDefinite(
                    "non-positive 2x2 precision in hoisted multi-group".into(),
                ));
            }
            let l00 = p00.sqrt();
            let l10 = p10 / l00;
            let d11 = p11 - l10 * l10;
            if !d11.is_finite() || d11 <= 1e-12 * p11.abs().max(1.0) {
                return Ok(FastEval::Fallback);
            }
            let l11 = d11.sqrt();
            let y0 = b[0] / l00;
            let y1 = (b[1] - l10 * y0) / l11;
            let quad = y0 * y0 + y1 * y1;
            c + 0.5 * quad + 2.0 * HALF_LN_2PI - (l00.ln() + l11.ln())
        };
        Ok(FastEval::Ok(value))
    }

    /// Zero-TLS, zero-allocation stack fast path for `d <= 2, k_groups <= 4` with per-coord
    /// parameter scales and empty `shared_tape` (e.g., 1D/2D non-centered hierarchical plate
    /// blocks like `radon_vis_nc`).
    #[allow(clippy::too_many_lines)]
    fn eval_val_grad_small_d2<S: SlotGradSink + ?Sized>(
        &self,
        src: &dyn SlotSource<f64>,
        grads: &mut S,
    ) -> IrResult<FastEval<f64>> {
        let d = self.dim;
        let k_groups = self.groups.len();
        let mut p = [0.0_f64; 4];
        let mut b = [0.0_f64; 2];
        let mut c = 0.0_f64;
        let mut taus = [0.0_f64; 4];
        let mut raws = [0.0_f64; 4];
        let mut d_tau = [0.0_f64; 4];
        let mut us = [([0.0_f64; MAX_GROUP_OFFSETS + 1], 0usize); 4];
        let mut d_u = [[0.0_f64; MAX_GROUP_OFFSETS + 1]; 4];
        let mut scales = [[1.0_f64; 2]; 4];

        for (gi, g) in self.groups.iter().enumerate() {
            let (tau, ln_norm, raw) = match g.header.prec.eval_f64(src, &[]) {
                GroupPrecF64::Valid { tau, ln_norm, raw } => (tau, ln_norm, raw),
                GroupPrecF64::OverflowOrUnderflow => return Ok(FastEval::Fallback),
                GroupPrecF64::Invalid => return Ok(FastEval::Ok(f64::NEG_INFINITY)),
            };
            let mut u_buf = [0.0_f64; MAX_GROUP_OFFSETS + 1];
            let nu = g.header.eval_u_f64_buf(src, &[], &mut u_buf);
            let mut qu = [0.0_f64; MAX_GROUP_OFFSETS + 1];
            let Some(rest) = g
                .header
                .eval_rest_and_qu_checked_f64_buf(tau, &u_buf[..nu], &mut qu)
            else {
                return Ok(FastEval::Fallback);
            };
            c = c + ln_norm + g.header.const_alpha - (tau * rest) * 0.5;
            d_tau[gi] -= 0.5 * rest;
            for t in 1..nu {
                d_u[gi][t] -= tau * qu[t];
            }
            for &(k, expr) in &g.coord_scales {
                scales[gi][k] = expr.eval_f64(src, &[]);
            }
            let s = &scales[gi];
            match &g.mat {
                GroupMat::Diagonal(diag) => {
                    for &(i, v) in diag {
                        p[i * d + i] += tau * s[i] * s[i] * v;
                    }
                }
                GroupMat::Sparse { diag, lower } => {
                    for &(i, v) in diag {
                        p[i * d + i] += tau * s[i] * s[i] * v;
                    }
                    for &(i, j, v) in lower {
                        p[i * d + j] += tau * s[i] * s[j] * v;
                    }
                }
                GroupMat::Dense(gram) => {
                    for i in 0..d {
                        let row_off = i * d;
                        let tsi = tau * s[i];
                        for j in 0..=i {
                            p[row_off + j] += tsi * s[j] * gram[row_off + j];
                        }
                    }
                }
            }
            if !g.lin_basis.is_empty() {
                for t in 0..nu {
                    let ct = tau * u_buf[t];
                    if ct == 0.0 {
                        continue;
                    }
                    let row = &g.lin_basis[t * d..(t + 1) * d];
                    for k in 0..d {
                        b[k] += ct * s[k] * row[k];
                    }
                }
            }
            taus[gi] = tau;
            raws[gi] = raw;
            us[gi] = (u_buf, nu);
        }

        if !c.is_finite() {
            return Ok(FastEval::Ok(c));
        }

        let (mu, sigma, value) = if d == 1 {
            let p00 = p[0];
            if !(p00 > 0.0 && p00.is_finite()) {
                return Err(IrError::NotPositiveDefinite(
                    "non-positive 1x1 precision in hoisted multi-group".into(),
                ));
            }
            let l00 = p00.sqrt();
            let y0 = b[0] / l00;
            let mu0 = y0 / l00;
            let inv_l00 = 1.0 / l00;
            let val = c + 0.5 * (y0 * y0) + HALF_LN_2PI - l00.ln();
            ([mu0, 0.0], [inv_l00 * inv_l00, 0.0, 0.0, 0.0], val)
        } else {
            let p00 = p[0];
            let p10 = p[2];
            let p11 = p[3];
            if !(p00 > 0.0 && p00.is_finite()) {
                return Err(IrError::NotPositiveDefinite(
                    "non-positive 2x2 precision in hoisted multi-group".into(),
                ));
            }
            let l00 = p00.sqrt();
            let l10 = p10 / l00;
            let d11 = p11 - l10 * l10;
            if !d11.is_finite() || d11 <= 1e-12 * p11.abs().max(1.0) {
                return Ok(FastEval::Fallback);
            }
            let l11 = d11.sqrt();
            let y0 = b[0] / l00;
            let y1 = (b[1] - l10 * y0) / l11;
            let quad = y0 * y0 + y1 * y1;
            let val = c + 0.5 * quad + 2.0 * HALF_LN_2PI - (l00.ln() + l11.ln());
            let mu1 = y1 / l11;
            let mu0 = (y0 - l10 * mu1) / l00;
            let inv_l00 = 1.0 / l00;
            let inv_l11 = 1.0 / l11;
            let inv_l10 = -l10 * inv_l00 * inv_l11;
            let s00 = inv_l00 * inv_l00 + inv_l10 * inv_l10;
            let s10 = inv_l10 * inv_l11;
            let s11 = inv_l11 * inv_l11;
            ([mu0, mu1], [s00, s10, s10, s11], val)
        };

        let mut empty_adj: [f64; 0] = [];
        for (gi, g) in self.groups.iter().enumerate() {
            let has_scales = !g.coord_scales.is_empty();
            let s = &scales[gi];
            let tau_g = taus[gi];
            let mut m_g_sum = 0.0;
            let mut d_s = [0.0_f64; 2];
            match &g.mat {
                GroupMat::Diagonal(diag) => {
                    for &(i, v) in diag {
                        let si = s[i];
                        let mii = mu[i] * mu[i] + sigma[i * d + i];
                        m_g_sum += mii * si * si * v;
                        if has_scales {
                            d_s[i] -= tau_g * mii * v * si;
                        }
                    }
                }
                GroupMat::Sparse { diag, lower } => {
                    for &(i, v) in diag {
                        let si = s[i];
                        let mii = mu[i] * mu[i] + sigma[i * d + i];
                        m_g_sum += mii * si * si * v;
                        if has_scales {
                            d_s[i] -= tau_g * mii * v * si;
                        }
                    }
                    for &(i, j, v) in lower {
                        let si = s[i];
                        let sj = s[j];
                        let mij = mu[i] * mu[j] + sigma[i * d + j];
                        m_g_sum += 2.0 * mij * si * sj * v;
                        if has_scales {
                            d_s[i] -= tau_g * mij * v * sj;
                            d_s[j] -= tau_g * mij * v * si;
                        }
                    }
                }
                GroupMat::Dense(gram) => {
                    for i in 0..d {
                        let si = s[i];
                        let row = &gram[i * d..(i + 1) * d];
                        let v_ii = row[i];
                        if v_ii != 0.0 {
                            let mii = mu[i] * mu[i] + sigma[i * d + i];
                            m_g_sum += mii * si * si * v_ii;
                            if has_scales {
                                d_s[i] -= tau_g * mii * v_ii * si;
                            }
                        }
                        for j in 0..i {
                            let v_ij = row[j];
                            if v_ij != 0.0 {
                                let sj = s[j];
                                let mij = mu[i] * mu[j] + sigma[i * d + j];
                                m_g_sum += 2.0 * mij * si * sj * v_ij;
                                if has_scales {
                                    d_s[i] -= tau_g * mij * v_ij * sj;
                                    d_s[j] -= tau_g * mij * v_ij * si;
                                }
                            }
                        }
                    }
                }
            }
            d_tau[gi] -= 0.5 * m_g_sum;
            if !g.lin_basis.is_empty() {
                let (ug, nu) = &us[gi];
                for t in 0..*nu {
                    let row = &g.lin_basis[t * d..(t + 1) * d];
                    let mut bm = 0.0;
                    for k in 0..d {
                        let rk = row[k];
                        if rk != 0.0 {
                            bm += rk * s[k] * mu[k];
                            if has_scales {
                                d_s[k] += tau_g * ug[t] * rk * mu[k];
                            }
                        }
                    }
                    d_tau[gi] += ug[t] * bm;
                    if t >= 1 {
                        d_u[gi][t] += tau_g * bm;
                    }
                }
            }
            if has_scales {
                for &(k, expr) in &g.coord_scales {
                    expr.accum_adj(d_s[k], &mut empty_adj, grads);
                }
            }
        }
        for gi in 0..k_groups {
            let g = &self.groups[gi];
            g.header
                .prec
                .backprop_tau(raws[gi], taus[gi], d_tau[gi], &mut empty_adj, grads);
            for (idx, &expr) in g.header.offsets.iter().enumerate() {
                expr.accum_adj(d_u[gi][1 + idx], &mut empty_adj, grads);
            }
        }
        Ok(FastEval::Ok(value))
    }

    #[allow(clippy::too_many_lines)]
    fn eval_val_grad_with_scratch<S: SlotGradSink + ?Sized>(
        &self,
        src: &dyn SlotSource<f64>,
        scratch: &mut FastScratch,
        grads: &mut S,
    ) -> IrResult<FastEval<f64>> {
        let c = match self.assemble_forward_f64(src, scratch, true)? {
            ForwardOutcome::Ok { c } => c,
            ForwardOutcome::NonFinite(v) => return Ok(FastEval::Ok(v)),
            ForwardOutcome::Invalid => return Ok(FastEval::Ok(f64::NEG_INFINITY)),
            ForwardOutcome::Fallback => return Ok(FastEval::Fallback),
        };

        let d = self.dim;
        let dd = d * d;
        let k_groups = self.groups.len();
        let has_rank1 = !self.rank1_batches.is_empty();

        // Factor `P = L L^T` with relative pivot guard BEFORE modifying `grads`.
        if scratch.mg_diag.len() < d {
            scratch.mg_diag.resize(d, 0.0);
        }
        for i in 0..d {
            scratch.mg_diag[i] = scratch.mg_p[i * d + i].abs().max(1.0);
        }
        if fast_cholesky_f64(&mut scratch.mg_p[..dd], d).is_err()
            || (0..d).any(|i| {
                let lv = scratch.mg_p[i * d + i];
                !lv.is_finite() || lv * lv <= 1e-12 * scratch.mg_diag[i]
            })
        {
            return Ok(FastEval::Fallback);
        }
        simd::solve_lower_in_place(&scratch.mg_p[..dd], d, &mut scratch.mg_b[..d]);
        let value = log_z_from_factor_f64(c, &scratch.mg_b[..d], &scratch.mg_p[..dd], d);
        // Save `y = L^{-1} b` in `scratch.rank1_mu_eff[..d]` so fused `Z_{i,:} . y` yields
        // `a_i^T S mu` without an extra pass over `A`!
        if has_rank1 {
            if scratch.rank1_mu_eff.len() < d {
                scratch.rank1_mu_eff.resize(d, 0.0);
            }
            scratch.rank1_mu_eff[..d].copy_from_slice(&scratch.mg_b[..d]);
        }
        simd::solve_upper_t_in_place(&scratch.mg_p[..dd], d, &mut scratch.mg_b[..d]);

        // Determine minimal inverse information required (zero heap allocations).
        let need_li = has_rank1
            || (!self.any_coord_scales
                && k_groups > 1
                && (self.unique_dense_group.is_some() || self.only_diag_others));
        let need_sigma = self.any_coord_scales
            || (has_rank1 && !self.groups_only_diag)
            || (!has_rank1
                && k_groups > 1
                && self.unique_dense_group.is_none()
                && !self.only_diag_others);

        if need_li {
            if scratch.mg_li.len() < dd {
                scratch.mg_li.resize(dd, 0.0);
            }
            compute_lower_inv_and_diag(
                &scratch.mg_p[..dd],
                d,
                &mut scratch.mg_li[..dd],
                &mut scratch.mg_li_row,
                &mut scratch.mg_diag[..d],
                !need_sigma,
            );
            if need_sigma {
                if scratch.mg_sigma.len() < dd {
                    scratch.mg_sigma.resize(dd, 0.0);
                }
                compute_sigma_from_li(&mut scratch.mg_li[..dd], d, &mut scratch.mg_sigma[..dd]);
            }
        } else if need_sigma {
            if scratch.mg_sigma.len() < dd {
                scratch.mg_sigma.resize(dd, 0.0);
            }
            linalg::chol_inverse_sym_with_scratch(
                &scratch.mg_p[..dd],
                d,
                &mut scratch.mg_li,
                &mut scratch.mg_sigma[..dd],
            );
        }

        // Prepare zeroed shared-tape adjoint buffer (zero heap allocations).
        let tape_len = self.shared_tape.len();
        if tape_len > 0 {
            if scratch.tape_adj.len() < tape_len {
                scratch.tape_adj.resize(tape_len, 0.0);
            }
            scratch.tape_adj[..tape_len].fill(0.0);
        }

        // -------------------------------------------------------------------------------
        // Backward Pass A: Packed `Rank1Batch`es (`V = L^{-1} S`, `Z^T = V A^T`, O(d^2) d_s)
        // -------------------------------------------------------------------------------
        if has_rank1 {
            let max_r = self.max_rank1_batch_rows;
            if scratch.rank1_v.len() < dd {
                scratch.rank1_v.resize(dd, 0.0);
            }
            let max_rd = max_r * d;
            if scratch.rank1_z.len() < max_rd {
                scratch.rank1_z.resize(max_rd, 0.0);
            }
            if scratch.rank1_mu_eff.len() < d {
                scratch.rank1_mu_eff.resize(d, 0.0);
            }
            if scratch.rank1_tr.len() < max_r {
                scratch.rank1_tr.resize(max_r, 0.0);
            }
            if scratch.rank1_yhat.len() < max_r {
                scratch.rank1_yhat.resize(max_r, 0.0);
            }

            let mu = &scratch.mg_b[..d];
            let y_chol = &scratch.rank1_mu_eff[..d];
            let li = &scratch.mg_li[..dd];
            let mut row_base = 0usize;
            let mut scaled_bi = 0usize;

            for batch in &self.rank1_batches {
                let r = batch.rows;
                let has_scales = !batch.coord_scales.is_empty();
                let v_col = &mut scratch.rank1_v[..dd];

                if has_scales {
                    let s = &scratch.rank1_scales[scaled_bi * d..(scaled_bi + 1) * d];
                    // Column-major lower-triangular `V = L^{-1} S`:
                    // column `j` of `V` is `s[j] * column j of L^{-1}` (contiguous!).
                    for j in 0..d {
                        let sj = s[j];
                        let src_col = &li[j * d + j..(j + 1) * d];
                        let dst_col = &mut v_col[j * d + j..(j + 1) * d];
                        for (dst, &lv) in dst_col.iter_mut().zip(src_col) {
                            *dst = sj * lv;
                        }
                    }
                } else {
                    v_col.copy_from_slice(li);
                }

                // Fused `tr[i] = ||Z_{i,:}||_2^2` AND `yhat[i] = Z_{i,:} . y = a_i^T S mu`
                // in ONE pass over `Z^T = V A^T` (eliminates separate `yhat = A mu_eff` GEMV!).
                let tr = &mut scratch.rank1_tr[..r];
                let yhat = &mut scratch.rank1_yhat[..r];
                rank1_trace_norms_and_yhat(
                    &batch.rows_a,
                    v_col,
                    y_chol,
                    r,
                    d,
                    &mut scratch.rank1_z[..r * d],
                    tr,
                    yhat,
                );

                let tape_adj = &mut scratch.tape_adj[..tape_len];
                let taus_b = &scratch.rank1_taus[row_base..row_base + r];
                let r0_b = &scratch.rank1_r0[row_base..row_base + r];
                let d_r0_buf = &mut scratch.rank1_q[..r];
                let has_offset_grad = !matches!(batch.offset, BatchOffset::Const(_));

                match &batch.prec {
                    BatchPrec::ExpAffine {
                        basis,
                        eta_w,
                        ranks,
                        ..
                    } => {
                        let d_eta = &mut scratch.rank1_eta[..r];
                        for i in 0..r {
                            let res = r0_b[i] + yhat[i];
                            let w = batch.weights[i];
                            let tau = taus_b[i];
                            let d_tau_i = -0.5 * w * (res * res + tr[i]);
                            d_eta[i] = -ranks[i] - 2.0 * tau * d_tau_i;
                            if has_offset_grad {
                                d_r0_buf[i] = -tau * w * res;
                            }
                        }
                        let k_basis = basis.len();
                        let dz = &mut scratch.rank1_z_basis[..k_basis];
                        accum_affine_t(eta_w, r, k_basis, d_eta, dz);
                        for (m, &expr) in basis.iter().enumerate() {
                            expr.accum_adj(dz[m], tape_adj, grads);
                        }
                    }
                    BatchPrec::PerRow(precs) => {
                        let raws_b = &scratch.rank1_raws[row_base..row_base + r];
                        for i in 0..r {
                            let res = r0_b[i] + yhat[i];
                            let w = batch.weights[i];
                            let tau = taus_b[i];
                            let d_tau_i = -0.5 * w * (res * res + tr[i]);
                            precs[i].backprop_tau(raws_b[i], tau, d_tau_i, tape_adj, grads);
                            if has_offset_grad {
                                d_r0_buf[i] = -tau * w * res;
                            }
                        }
                    }
                }

                match &batch.offset {
                    BatchOffset::Const(_) => {}
                    BatchOffset::Affine { basis, w, .. } => {
                        let ko = basis.len();
                        let dz = &mut scratch.rank1_z_basis[..ko];
                        accum_affine_t(w, r, ko, d_r0_buf, dz);
                        for (m, &expr) in basis.iter().enumerate() {
                            expr.accum_adj(dz[m], tape_adj, grads);
                        }
                    }
                    BatchOffset::Sparse { ptr, terms, .. } => {
                        for i in 0..r {
                            let start = ptr[i] as usize;
                            let end = ptr[i + 1] as usize;
                            if start < end {
                                let dr = d_r0_buf[i];
                                for &(expr, coeff, _shift) in &terms[start..end] {
                                    expr.accum_adj(dr * coeff, tape_adj, grads);
                                }
                            }
                        }
                    }
                }

                // 3. Shared `coord_scales` gradient across ALL `R` rows in O(d^2) ONCE:
                //    d ln Z / d s_k += b_{0,k} mu_k - sum_j (mu_k mu_j + Sigma_{kj}) P_{0,kj} s_j.
                if has_scales {
                    let p0 = &mut scratch.rank1_p0[scaled_bi * dd..(scaled_bi + 1) * dd];
                    for i in 0..d {
                        for j in 0..i {
                            p0[j * d + i] = p0[i * d + j];
                        }
                    }
                    let b0 = &scratch.rank1_b0[scaled_bi * d..(scaled_bi + 1) * d];
                    let s = &scratch.rank1_scales[scaled_bi * d..(scaled_bi + 1) * d];
                    let sigma = &scratch.mg_sigma[..dd];
                    for &(k, expr) in &batch.coord_scales {
                        let mk = mu[k];
                        let sig_row = &sigma[k * d..(k + 1) * d];
                        let p0_row = &p0[k * d..(k + 1) * d];
                        let mut sum_j = 0.0_f64;
                        for j in 0..d {
                            sum_j += (mk * mu[j] + sig_row[j]) * (p0_row[j] * s[j]);
                        }
                        let d_sk = mk * b0[k] - sum_j;
                        expr.accum_adj(d_sk, tape_adj, grads);
                    }
                    scaled_bi += 1;
                }
                row_base += r;
            }
        }

        // -------------------------------------------------------------------------------
        // Backward Pass B: Regular (non-rank1) precision groups
        // -------------------------------------------------------------------------------
        if k_groups > 0 {
            let mu = &scratch.mg_b[..d];
            let taus = &scratch.taus;
            let us = &scratch.us;
            let d_tau = &mut scratch.d_tau;
            let d_u = &mut scratch.d_u;
            let tape_adj = &mut scratch.tape_adj[..tape_len];

            if need_sigma {
                if self.any_coord_scales && scratch.mg_d_s.len() < d {
                    scratch.mg_d_s.resize(d, 0.0);
                }
                let sigma = &scratch.mg_sigma[..dd];
                let scales_flat = &scratch.mg_scales;
                let d_s = if self.any_coord_scales {
                    &mut scratch.mg_d_s[..d]
                } else {
                    &mut []
                };
                for (gi, g) in self.groups.iter().enumerate() {
                    let has_scales = !g.coord_scales.is_empty();
                    let s_slice = if has_scales {
                        &scales_flat[gi * d..(gi + 1) * d]
                    } else {
                        &[]
                    };
                    let tau_g = taus[gi];
                    let s_at = |idx: usize| if has_scales { s_slice[idx] } else { 1.0 };
                    let mut m_g_sum = 0.0;
                    if has_scales {
                        d_s.fill(0.0);
                    }
                    match &g.mat {
                        GroupMat::Diagonal(diag) => {
                            for &(i, v) in diag {
                                let si = s_at(i);
                                let mii = mu[i] * mu[i] + sigma[i * d + i];
                                m_g_sum += mii * si * si * v;
                                if has_scales {
                                    d_s[i] -= tau_g * mii * v * si;
                                }
                            }
                        }
                        GroupMat::Sparse { diag, lower } => {
                            for &(i, v) in diag {
                                let si = s_at(i);
                                let mii = mu[i] * mu[i] + sigma[i * d + i];
                                m_g_sum += mii * si * si * v;
                                if has_scales {
                                    d_s[i] -= tau_g * mii * v * si;
                                }
                            }
                            for &(i, j, v) in lower {
                                let si = s_at(i);
                                let sj = s_at(j);
                                let mij = mu[i] * mu[j] + sigma[i * d + j];
                                m_g_sum += 2.0 * mij * si * sj * v;
                                if has_scales {
                                    d_s[i] -= tau_g * mij * v * sj;
                                    d_s[j] -= tau_g * mij * v * si;
                                }
                            }
                        }
                        GroupMat::Dense(gram) => {
                            for i in 0..d {
                                let si = s_at(i);
                                let row = &gram[i * d..(i + 1) * d];
                                let v_ii = row[i];
                                if v_ii != 0.0 {
                                    let mii = mu[i] * mu[i] + sigma[i * d + i];
                                    m_g_sum += mii * si * si * v_ii;
                                    if has_scales {
                                        d_s[i] -= tau_g * mii * v_ii * si;
                                    }
                                }
                                for j in 0..i {
                                    let v_ij = row[j];
                                    if v_ij != 0.0 {
                                        let sj = s_at(j);
                                        let mij = mu[i] * mu[j] + sigma[i * d + j];
                                        m_g_sum += 2.0 * mij * si * sj * v_ij;
                                        if has_scales {
                                            d_s[i] -= tau_g * mij * v_ij * sj;
                                            d_s[j] -= tau_g * mij * v_ij * si;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    d_tau[gi] -= 0.5 * m_g_sum;
                    if !g.lin_basis.is_empty() {
                        let (ug, nu) = &us[gi];
                        for t in 0..*nu {
                            let row = &g.lin_basis[t * d..(t + 1) * d];
                            let mut bm = 0.0;
                            for k in 0..d {
                                let rk = row[k];
                                if rk != 0.0 {
                                    bm += rk * s_at(k) * mu[k];
                                    if has_scales {
                                        d_s[k] += tau_g * ug[t] * rk * mu[k];
                                    }
                                }
                            }
                            d_tau[gi] += ug[t] * bm;
                            if t >= 1 {
                                d_u[gi][t] += tau_g * bm;
                            }
                        }
                    }
                    if has_scales {
                        for &(k, expr) in &g.coord_scales {
                            expr.accum_adj(d_s[k], tape_adj, grads);
                        }
                    }
                }
            } else {
                // Unscaled regular groups using diagonal-inverse trace identity (zero `Sigma`).
                let traces = &mut scratch.traces;
                if !has_rank1 && k_groups == 1 && taus[0] != 0.0 {
                    #[allow(clippy::cast_precision_loss)]
                    {
                        traces[0] = (d as f64) / taus[0];
                    }
                } else {
                    let li = &scratch.mg_li[..dd];
                    let diag_pinv = &scratch.mg_diag[..d];
                    let mut sum_other = 0.0;
                    for (gi, g) in self.groups.iter().enumerate() {
                        if self.unique_dense_group == Some(gi) {
                            continue;
                        }
                        let tr = match &g.mat {
                            GroupMat::Diagonal(diag) => {
                                diag.iter().map(|&(i, v)| diag_pinv[i] * v).sum::<f64>()
                            }
                            GroupMat::Sparse { diag, lower } => {
                                let mut s: f64 = diag.iter().map(|&(i, v)| diag_pinv[i] * v).sum();
                                for &(i, j, v) in lower {
                                    s += 2.0 * v * pinv_entry_from_li(li, d, i, j);
                                }
                                s
                            }
                            GroupMat::Dense(_) => unreachable!(),
                        };
                        traces[gi] = tr;
                        sum_other += taus[gi] * tr;
                    }
                    if let Some(gd) = self.unique_dense_group {
                        let tau_d = taus[gd];
                        if tau_d == 0.0 {
                            if scratch.mg_sigma.len() < dd {
                                scratch.mg_sigma.resize(dd, 0.0);
                            }
                            compute_sigma_from_li(
                                &mut scratch.mg_li[..dd],
                                d,
                                &mut scratch.mg_sigma[..dd],
                            );
                            let sigma = &scratch.mg_sigma[..dd];
                            if let GroupMat::Dense(gram) = &self.groups[gd].mat {
                                let mut tr = 0.0;
                                for i in 0..d {
                                    tr += sigma[i * d + i] * gram[i * d + i];
                                    for j in 0..i {
                                        tr += 2.0 * sigma[i * d + j] * gram[i * d + j];
                                    }
                                }
                                traces[gd] = tr;
                            }
                        } else {
                            #[allow(clippy::cast_precision_loss)]
                            {
                                traces[gd] = ((d as f64) - sum_other) / tau_d;
                            }
                        }
                    }
                }

                for (gi, g) in self.groups.iter().enumerate() {
                    let mu_g_mu = match &g.mat {
                        GroupMat::Diagonal(diag) => {
                            diag.iter().map(|&(i, v)| mu[i] * mu[i] * v).sum::<f64>()
                        }
                        GroupMat::Sparse { diag, lower } => {
                            let mut s: f64 = diag.iter().map(|&(i, v)| mu[i] * mu[i] * v).sum();
                            for &(i, j, v) in lower {
                                s += 2.0 * v * mu[i] * mu[j];
                            }
                            s
                        }
                        GroupMat::Dense(gram) => {
                            let mut s = 0.0;
                            for i in 0..d {
                                let mi = mu[i];
                                let row = &gram[i * d..(i + 1) * d];
                                let mut rs = row[i] * mi;
                                for j in 0..i {
                                    rs += 2.0 * row[j] * mu[j];
                                }
                                s += mi * rs;
                            }
                            s
                        }
                    };
                    d_tau[gi] -= f64::midpoint(mu_g_mu, traces[gi]);
                    if !g.lin_basis.is_empty() {
                        let tau_g = taus[gi];
                        let (ug, nu) = &us[gi];
                        for t in 0..*nu {
                            let bm = simd::dot(&g.lin_basis[t * d..(t + 1) * d], mu);
                            d_tau[gi] += ug[t] * bm;
                            if t >= 1 {
                                d_u[gi][t] += tau_g * bm;
                            }
                        }
                    }
                }
            }

            for (gi, g) in self.groups.iter().enumerate() {
                g.header
                    .prec
                    .backprop_tau(scratch.raws[gi], taus[gi], d_tau[gi], tape_adj, grads);
                for (idx, &expr) in g.header.offsets.iter().enumerate() {
                    expr.accum_adj(d_u[gi][1 + idx], tape_adj, grads);
                }
            }
        }

        // -------------------------------------------------------------------------------
        // Single zero-alloc reverse sweep of the shared CSE'd tape into `grads`
        // -------------------------------------------------------------------------------
        if tape_len > 0 {
            let tv = &scratch.tape_vals[..tape_len];
            let ta = &mut scratch.tape_adj[..tape_len];
            if let Some(slice) = grads.as_slice_mut() {
                self.shared_tape.reverse_grad_into(tv, ta, slice);
            } else {
                self.shared_tape
                    .reverse_grad_with(tv, ta, |s, g| grads.add_grad(s, g));
            }
        }

        Ok(FastEval::Ok(value))
    }

    pub(super) fn conditional(
        &self,
        src: &dyn SlotSource<f64>,
    ) -> IrResult<FastEval<(Vec<f64>, Vec<f64>)>> {
        with_fast_scratch(|scratch| {
            let d = self.dim;
            let mut p = vec![0.0; d * d];
            let mut mean = vec![0.0; d];
            if !self.assemble_f64_with_scratch(src, scratch, &mut p, &mut mean)? {
                return Ok(FastEval::Fallback);
            }
            if scratch.mg_diag.len() < d {
                scratch.mg_diag.resize(d, 0.0);
            }
            for i in 0..d {
                scratch.mg_diag[i] = p[i * d + i].abs().max(1.0);
            }
            if linalg::cholesky_f64(&mut p, d).is_err()
                || (0..d).any(|i| {
                    let lv = p[i * d + i];
                    !lv.is_finite() || lv * lv <= 1e-12 * scratch.mg_diag[i]
                })
            {
                return Ok(FastEval::Fallback);
            }
            simd::solve_lower_in_place(&p, d, &mut mean);
            simd::solve_upper_t_in_place(&p, d, &mut mean);
            Ok(FastEval::Ok((mean, p)))
        })
    }

    pub(super) fn sample_conditional(
        &self,
        src: &dyn SlotSource<f64>,
        rng: &mut Substream,
    ) -> IrResult<FastEval<Vec<f64>>> {
        with_fast_scratch(|scratch| {
            let d = self.dim;
            let dd = d * d;
            if scratch.mg_diag.len() < d {
                scratch.mg_diag.resize(d, 0.0);
            }
            let mut y = vec![0.0; d];
            let mut p_buf = core::mem::take(&mut scratch.mg_p);
            if p_buf.len() < dd {
                p_buf.resize(dd, 0.0);
            }
            let res = self.assemble_f64_with_scratch(src, scratch, &mut p_buf[..dd], &mut y);
            scratch.mg_p = p_buf;
            if !res? {
                return Ok(FastEval::Fallback);
            }
            for i in 0..d {
                scratch.mg_diag[i] = scratch.mg_p[i * d + i].abs().max(1.0);
            }
            // Relative pivot guard BEFORE consuming RNG so rank-deficient / cancelled precision
            // matrices route cleanly through QR / fallback instead of sampling from roundoff noise.
            if fast_cholesky_f64(&mut scratch.mg_p[..dd], d).is_err()
                || (0..d).any(|i| {
                    let lv = scratch.mg_p[i * d + i];
                    !lv.is_finite() || lv * lv <= 1e-12 * scratch.mg_diag[i]
                })
            {
                return Ok(FastEval::Fallback);
            }
            simd::solve_lower_in_place(&scratch.mg_p[..dd], d, &mut y);
            for yi in &mut y {
                *yi += rng.normal_f64();
            }
            simd::solve_upper_t_in_place(&scratch.mg_p[..dd], d, &mut y);
            Ok(FastEval::Ok(y))
        })
    }
}
