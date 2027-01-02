//! Pre-hoisted sufficient-statistic representation, shared scratch buffers, and helper types
//! used by the exact Gaussian marginal fast paths.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};

use crate::error::IrResult;
use crate::graph::{
    BinOp, FactorKind, LocalTape, NoiseKind, OffsetKind, PrecisionKind, SlotSource, TNode, UnOp,
};
use crate::scalar::Real;
use numenomics_core::special::HALF_LN_2PI;

use super::assemble::{GaussianMarginalSpec, MemberForm, REST_CANCEL_TOL, ScalarFamily};

// =======================================================================================
// Pre-hoisted exact fast paths (Spectral 2-Group, Block-Arrowhead Schur, Multi-Group)
// =======================================================================================

/// Maximum number of distinct kept offset expressions per precision group.
pub(super) const MAX_GROUP_OFFSETS: usize = 16;
/// Maximum leaf-block size for Block-Arrowhead Schur fast path.
pub(super) const MAX_ARROWHEAD_BLOCK: usize = 8;
/// Maximum global hub size for Block-Arrowhead Schur fast path.
pub(super) const MAX_ARROWHEAD_HUB: usize = 16;
/// Maximum memory (bytes) allowed for compiling one pre-hoisted fast path.
/// Keeps high-dimensional multi-group specs bounded well within the planner's budget.
pub(super) const MAX_FAST_PATH_BYTES: usize = 32 << 20;

/// Outcome of a pre-hoisted fast-path evaluation: either an exact result or a request to
/// fall back to the general path (e.g. due to residual cancellation or intermediate overflow).
pub(crate) enum FastEval<R> {
    Ok(R),
    Fallback,
}

/// Scalar expression over kept constrained slots (direct slot, scaled slot, or compiled tape).
#[derive(Clone, Debug)]
pub(super) enum ScalarExpr {
    Slot(usize),
    ScaledSlot { slot: usize, scale: f64 },
    Tape { tape: LocalTape, root: u32 },
}

/// Sink for accumulating constrained-slot gradients (implemented for both sparse [`FastSlotGrads`]
/// and dense `&mut [f64]` buffers for zero-allocation Stage-0 evaluation).
pub(super) trait SlotGradSink {
    fn add_grad(&mut self, slot: usize, val: f64);

    #[inline]
    fn as_slice_mut(&mut self) -> Option<&mut [f64]> {
        None
    }
}

impl SlotGradSink for FastSlotGrads {
    #[inline]
    fn add_grad(&mut self, slot: usize, val: f64) {
        self.add(slot, val);
    }
}

impl SlotGradSink for [f64] {
    #[inline]
    fn add_grad(&mut self, slot: usize, val: f64) {
        if val != 0.0 {
            self[slot] += val;
        }
    }

    #[inline]
    fn as_slice_mut(&mut self) -> Option<&mut [f64]> {
        Some(self)
    }
}

const MAX_FAST_INLINE_GRADS: usize = 8;

/// Small inline-first storage for sparse slot adjoints (zero heap allocation for `<= 8` slots).
#[derive(Clone, Debug)]
pub(super) struct FastSlotGrads {
    pub(super) inline: [(usize, f64); MAX_FAST_INLINE_GRADS],
    pub(super) len: usize,
    pub(super) overflow: Vec<(usize, f64)>,
}

impl FastSlotGrads {
    #[inline]
    pub(super) const fn new() -> Self {
        Self {
            inline: [(0, 0.0); MAX_FAST_INLINE_GRADS],
            len: 0,
            overflow: Vec::new(),
        }
    }

    #[inline]
    pub(super) fn add(&mut self, slot: usize, val: f64) {
        if val == 0.0 {
            return;
        }
        for i in 0..self.len {
            if self.inline[i].0 == slot {
                self.inline[i].1 += val;
                return;
            }
        }
        for (s, g) in &mut self.overflow {
            if *s == slot {
                *g += val;
                return;
            }
        }
        if self.len < MAX_FAST_INLINE_GRADS {
            self.inline[self.len] = (slot, val);
            self.len += 1;
        } else {
            self.overflow.push((slot, val));
        }
    }

    #[inline]
    pub(super) fn scatter_into(&self, slot_grad: &mut [f64]) {
        for i in 0..self.len {
            let (s, g) = self.inline[i];
            slot_grad[s] += g;
        }
        for &(s, g) in &self.overflow {
            slot_grad[s] += g;
        }
    }
}

impl ScalarExpr {
    /// Extract a pure linear scaling `scale * slot[s]` if `node` simplifies directly to one
    /// (covers `Slot(s)`, `Neg(Slot(s))`, `Const * Slot(s)`, `Slot(s) * Const`, `Slot(s) / Const`,
    /// and nested negations/scalings without runtime `LocalTape` allocation).
    pub(super) fn try_extract_scaled_slot(tape: &LocalTape, node: u32) -> Option<(usize, f64)> {
        match tape.nodes[node as usize] {
            TNode::Slot(s) => Some((s, 1.0)),
            TNode::Un(UnOp::Neg, a) => {
                let (s, k) = Self::try_extract_scaled_slot(tape, a)?;
                Some((s, -k))
            }
            TNode::Bin(BinOp::Mul, a, b) => {
                if let TNode::Const(c) = tape.nodes[a as usize]
                    && c.is_finite()
                    && let Some((s, k)) = Self::try_extract_scaled_slot(tape, b)
                {
                    let prod = c * k;
                    return prod.is_finite().then_some((s, prod));
                }
                if let TNode::Const(c) = tape.nodes[b as usize]
                    && c.is_finite()
                    && let Some((s, k)) = Self::try_extract_scaled_slot(tape, a)
                {
                    let prod = c * k;
                    return prod.is_finite().then_some((s, prod));
                }
                None
            }
            TNode::Bin(BinOp::Div, a, b) => {
                if let TNode::Const(c) = tape.nodes[b as usize]
                    && c.is_finite()
                    && c != 0.0
                    && let Some((s, k)) = Self::try_extract_scaled_slot(tape, a)
                {
                    let q = k / c;
                    return q.is_finite().then_some((s, q));
                }
                None
            }
            _ => None,
        }
    }

    pub(super) fn from_tape_node(tape: &LocalTape, node: u32) -> (String, Self) {
        if let Some((s, scale)) = Self::try_extract_scaled_slot(tape, node) {
            if scale.to_bits() == 1.0_f64.to_bits() {
                return (format!("slot:{s}"), Self::Slot(s));
            }
            return (
                format!("sslot:{s}:{:016x}", scale.to_bits()),
                Self::ScaledSlot { slot: s, scale },
            );
        }
        let expr = tape.to_expr(node);
        let key = format!("expr:{expr:?}");
        let mut sub = LocalTape::new();
        let root = sub.push_expr(&expr);
        (key, Self::Tape { tape: sub, root })
    }

    #[inline]
    pub(super) fn eval<T: Real>(&self, src: &dyn SlotSource<T>) -> IrResult<T> {
        match self {
            Self::Slot(s) => Ok(src.slot(*s)),
            Self::ScaledSlot { slot, scale } => Ok(src.slot(*slot).scale(*scale)),
            Self::Tape { tape, root } => {
                let vals = tape.eval(src, None)?;
                Ok(vals[*root as usize].clone())
            }
        }
    }

    #[inline]
    pub(super) fn reverse_accum<S: SlotGradSink + ?Sized>(
        &self,
        src: &dyn SlotSource<f64>,
        seed: f64,
        out: &mut S,
    ) -> IrResult<()> {
        if seed == 0.0 {
            return Ok(());
        }
        match self {
            Self::Slot(s) => {
                out.add_grad(*s, seed);
                Ok(())
            }
            Self::ScaledSlot { slot, scale } => {
                out.add_grad(*slot, seed * *scale);
                Ok(())
            }
            Self::Tape { tape, root } => {
                let vals = tape.eval(src, None)?;
                let mut adj = vec![0.0_f64; tape.len()];
                adj[*root as usize] = seed;
                let max_slot = tape
                    .nodes
                    .iter()
                    .filter_map(|n| match *n {
                        TNode::Slot(s) => Some(s),
                        _ => None,
                    })
                    .max()
                    .map_or(0, |m| m + 1);
                if max_slot == 0 {
                    return Ok(());
                }
                let mut tmp = vec![0.0_f64; max_slot];
                tape.reverse_grad(&vals, &mut adj, &mut tmp);
                for (s, g) in tmp.into_iter().enumerate() {
                    if g != 0.0 {
                        out.add_grad(s, g);
                    }
                }
                Ok(())
            }
        }
    }
}

/// How a precision group's scalar multiplier `tau_g` and log-normalizer are computed.
#[derive(Clone, Debug)]
pub(super) enum GroupPrec {
    /// Constant precision `tau` (log-normalizer already absorbed in `const_alpha`).
    Const { tau: f64 },
    /// Normal scale `sigma > 0`: `tau = 1 / sigma^2`, log-normalizer `-rank * ln(sigma)`.
    InvSqSigma { expr: ScalarExpr, rank: f64 },
    /// Direct precision scale `s > 0` (`MultiNormalPrec`): `tau = s`, log-normalizer `0.5 * rank * ln(s)`.
    DirectPrec { expr: ScalarExpr, rank: f64 },
}

/// Outcome of evaluating a [`GroupPrec`] in generic `T: Real`.
pub(super) enum GroupPrecEval<T> {
    /// Positive finite raw parameter and positive finite precision `tau`.
    Valid { tau: T, ln_norm: T },
    /// Positive finite raw parameter whose precision `tau` overflowed or underflowed (caller
    /// must route to `FastEval::Fallback`, e.g. scale-invariant QR).
    OverflowOrUnderflow,
    /// Out-of-support (`<= 0`) or non-finite raw parameter (caller must fail closed with `-inf`).
    Invalid,
}

/// Outcome of evaluating a [`GroupPrec`] in `f64`.
#[derive(Clone, Copy, Debug)]
pub(super) enum GroupPrecF64 {
    /// Positive finite raw parameter and positive finite precision `tau`.
    Valid { tau: f64, ln_norm: f64, raw: f64 },
    /// Positive finite raw parameter whose precision `tau` overflowed or underflowed (caller
    /// must route to `FastEval::Fallback` before consuming RNG).
    OverflowOrUnderflow,
    /// Out-of-support (`<= 0`) or non-finite raw parameter (caller must fail closed with `-inf`
    /// or `Err(NotPositiveDefinite)` before consuming RNG).
    Invalid,
}

impl GroupPrec {
    /// Evaluate `GroupPrec` for generic `T: Real`, enforcing raw-scale positivity and finiteness
    /// for all non-enclosure types at the type level.
    #[inline]
    pub(super) fn eval<T: Real>(&self, src: &dyn SlotSource<T>) -> IrResult<GroupPrecEval<T>> {
        match self {
            Self::Const { tau } => Ok(GroupPrecEval::Valid {
                tau: T::cst(*tau),
                ln_norm: T::cst(0.0),
            }),
            Self::InvSqSigma { expr, rank } => {
                let sigma = expr.eval(src)?;
                let raw = sigma.value();
                if !T::is_enclosure() && (!raw.is_finite() || raw <= 0.0) {
                    return Ok(GroupPrecEval::Invalid);
                }
                let tau = sigma.sq().recip();
                let tv = tau.value();
                if !T::is_enclosure() && (!tv.is_finite() || tv <= 0.0) {
                    return Ok(GroupPrecEval::OverflowOrUnderflow);
                }
                let ln_norm = -sigma.ln().scale(*rank);
                Ok(GroupPrecEval::Valid { tau, ln_norm })
            }
            Self::DirectPrec { expr, rank } => {
                let s = expr.eval(src)?;
                let raw = s.value();
                if !T::is_enclosure() && (!raw.is_finite() || raw <= 0.0) {
                    return Ok(GroupPrecEval::Invalid);
                }
                let ln_norm = s.ln().scale(0.5 * *rank);
                Ok(GroupPrecEval::Valid { tau: s, ln_norm })
            }
        }
    }

    /// Evaluate `GroupPrec` in `f64`, enforcing raw-scale positivity/finiteness and precision
    /// overflow/underflow handling at the type level.
    #[inline]
    pub(super) fn eval_f64(&self, src: &dyn SlotSource<f64>) -> IrResult<GroupPrecF64> {
        match self {
            Self::Const { tau } => Ok(GroupPrecF64::Valid {
                tau: *tau,
                ln_norm: 0.0,
                raw: *tau,
            }),
            Self::InvSqSigma { expr, rank } => {
                let sigma = expr.eval(src)?;
                if !sigma.is_finite() || sigma <= 0.0 {
                    return Ok(GroupPrecF64::Invalid);
                }
                let tau = (sigma * sigma).recip();
                if !tau.is_finite() || tau <= 0.0 {
                    return Ok(GroupPrecF64::OverflowOrUnderflow);
                }
                let ln_norm = -sigma.ln() * *rank;
                Ok(GroupPrecF64::Valid {
                    tau,
                    ln_norm,
                    raw: sigma,
                })
            }
            Self::DirectPrec { expr, rank } => {
                let s = expr.eval(src)?;
                if !s.is_finite() || s <= 0.0 {
                    return Ok(GroupPrecF64::Invalid);
                }
                let ln_norm = s.ln() * (0.5 * *rank);
                Ok(GroupPrecF64::Valid {
                    tau: s,
                    ln_norm,
                    raw: s,
                })
            }
        }
    }

    /// Propagate `d ln Z / d tau` (plus log-normalizer derivative) into slot gradients.
    #[inline]
    pub(super) fn backprop_tau<S: SlotGradSink + ?Sized>(
        &self,
        src: &dyn SlotSource<f64>,
        raw_val: f64,
        tau: f64,
        d_tau: f64,
        out: &mut S,
    ) -> IrResult<()> {
        match self {
            Self::Const { .. } => Ok(()),
            Self::InvSqSigma { expr, rank } => {
                // d(-rank * ln(sigma))/dsigma = -rank / sigma; d(tau)/dsigma = -2 * tau / sigma.
                let d_sigma = (-*rank - 2.0 * tau * d_tau) / raw_val;
                expr.reverse_accum(src, d_sigma, out)
            }
            Self::DirectPrec { expr, rank } => {
                // d(0.5 * rank * ln(s))/ds = 0.5 * rank / s.
                let d_s = 0.5 * *rank / raw_val + d_tau;
                expr.reverse_accum(src, d_s, out)
            }
        }
    }
}

/// Group-level offset + scalar residual statistics (shared across all 3 fast paths).
#[derive(Clone, Debug)]
pub(super) struct GroupHeader {
    pub(super) prec: GroupPrec,
    pub(super) const_alpha: f64,
    /// Dynamic offset expressions `e_0, ..., e_{m-1}`; `u = [1.0, e_0 - a_0, ..., e_{m-1} - a_{m-1}]`.
    pub(super) offsets: Vec<ScalarExpr>,
    /// Constant centering shifts `a_0, ..., a_{m-1}` (e.g. data mean `y_bar` for a scalar
    /// regression intercept) eliminating catastrophic cancellation in `u^T Q_g u` and `(Q_g u)_i`
    /// near the posterior mode while leaving gradients w.r.t. `offsets` unchanged (`d(e - a)/de = 1`).
    pub(super) offset_shifts: Vec<f64>,
    /// Symmetric `(1 + m) x (1 + m)` matrix `Q_g` such that `rest_g = u^T Q_g u`.
    pub(super) q_res: Vec<f64>,
}

impl GroupHeader {
    pub(super) fn n_u(&self) -> usize {
        1 + self.offsets.len()
    }

    pub(super) fn eval_u<T: Real>(&self, src: &dyn SlotSource<T>) -> IrResult<Vec<T>> {
        let mut u = Vec::with_capacity(self.n_u());
        u.push(T::cst(1.0));
        for (expr, &shift) in self.offsets.iter().zip(&self.offset_shifts) {
            let v = expr.eval(src)?;
            u.push(if shift == 0.0 { v } else { v - T::cst(shift) });
        }
        Ok(u)
    }

    /// Compute `rest = u^T Q_g u` generically, returning `None` if catastrophic cancellation
    /// is detected (signaling fallback to exact unexpanded residual evaluation).
    pub(super) fn eval_rest_checked<T: Real>(&self, tau: &T, u: &[T]) -> Option<T> {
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

    /// Fill stack buffer `u[0..n_u]` in `f64` with zero heap allocation.
    #[inline]
    pub(super) fn eval_u_f64_buf(
        &self,
        src: &dyn SlotSource<f64>,
        out: &mut [f64; MAX_GROUP_OFFSETS + 1],
    ) -> IrResult<usize> {
        out[0] = 1.0;
        for (i, (expr, &shift)) in self.offsets.iter().zip(&self.offset_shifts).enumerate() {
            out[1 + i] = expr.eval(src)? - shift;
        }
        Ok(1 + self.offsets.len())
    }

    /// Compute `rest = u^T Q_g u` and `q_u = Q_g u` in `f64` into a stack buffer (zero heap alloc),
    /// returning `None` if catastrophic cancellation is detected.
    #[inline]
    pub(super) fn eval_rest_and_qu_checked_f64_buf(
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

/// Memory budget tracker for fast-path compilation (returns `None` on cap overflow).
struct MemBudget {
    used: usize,
    limit: usize,
}

impl MemBudget {
    const fn new(limit: usize) -> Self {
        Self { used: 0, limit }
    }

    fn charge(&mut self, bytes: usize) -> Option<()> {
        let next = self.used.checked_add(bytes)?;
        if next > self.limit {
            return None;
        }
        self.used = next;
        Some(())
    }
}

/// Sparse-first symmetric Gram matrix accumulator: stays empty until first non-rank1 entry,
/// stays compact for diagonal/sparse groups (avoiding `O(K d^2)` allocation explosions), and
/// promotes to dense only when `nnz > 4 * d` (or `dim <= 32`) and within `MemBudget`.
enum GramAccum {
    Empty,
    Sparse(HashMap<(usize, usize), f64>),
    Dense(Vec<f64>),
}

impl GramAccum {
    const fn new() -> Self {
        Self::Empty
    }

    fn add(
        &mut self,
        dim: usize,
        i: usize,
        j: usize,
        val: f64,
        budget: &mut MemBudget,
    ) -> Option<()> {
        if val == 0.0 {
            return Some(());
        }
        if matches!(self, Self::Empty) {
            if dim <= 32 {
                let bytes = dim.checked_mul(dim)?.checked_mul(size_of::<f64>())?;
                budget.charge(bytes)?;
                *self = Self::Dense(vec![0.0; dim * dim]);
            } else {
                *self = Self::Sparse(HashMap::new());
            }
        }
        match self {
            Self::Empty => unreachable!(),
            Self::Dense(v) => {
                v[i * dim + j] += val;
                Some(())
            }
            Self::Sparse(map) => {
                if let Some(slot) = map.get_mut(&(i, j)) {
                    *slot += val;
                    return Some(());
                }
                // Approximate HashMap entry footprint (key + value + control/load factor).
                budget.charge(32)?;
                map.insert((i, j), val);
                if map.len() > 4 * dim {
                    let bytes = dim.checked_mul(dim)?.checked_mul(size_of::<f64>())?;
                    budget.charge(bytes)?;
                    let mut dense = vec![0.0; dim * dim];
                    for (&(r, c), &v) in map.iter() {
                        dense[r * dim + c] = v;
                    }
                    *self = Self::Dense(dense);
                }
                Some(())
            }
        }
    }

    fn into_group_mat(self, dim: usize) -> GroupMat {
        match self {
            Self::Empty => GroupMat::Diagonal(Vec::new()),
            Self::Dense(gram) => classify_group_mat(&gram, dim),
            Self::Sparse(map) => {
                let mut diag = Vec::new();
                let mut lower = Vec::new();
                for ((i, j), v) in map {
                    if v == 0.0 {
                        continue;
                    }
                    if i == j {
                        diag.push((i, v));
                    } else if i > j {
                        lower.push((i, j, v));
                    }
                }
                diag.sort_unstable_by_key(|&(i, _)| i);
                lower.sort_unstable_by_key(|&(i, j, _)| (i, j));
                if lower.is_empty() {
                    GroupMat::Diagonal(diag)
                } else {
                    GroupMat::Sparse { diag, lower }
                }
            }
        }
    }
}

/// Exact compact rank-1 observation `weight * (r0(u) + sum_k a_k s_k(θ) w_k)^2` stored
/// without expanding `a a^T` into an `O(d^2)` dense Gram matrix.
#[derive(Clone, Debug)]
pub(super) struct HoistedRank1 {
    /// Positive scalar weight `w_i > 0`.
    pub(super) weight: f64,
    /// Sorted nonzero `(coord_index, a_k)` pairs (`coefs.len() >= 2`).
    pub(super) coefs: Vec<(usize, f64)>,
    /// Constant offset term `c_0` of `r0(u) = c_0 + sum_t c_t * (e_t - shift_t)`.
    pub(super) r0_const: f64,
    /// Dynamic offset terms `(offset_idx, c_t)` indexing `header.offsets[offset_idx]`.
    pub(super) r0_dyn: Vec<(usize, f64)>,
}

/// Intermediate unified constant-design (or per-coordinate parameter-scaled) representation
/// extracted once from `GaussianMarginalSpec`.
pub(super) struct HoistedGroup {
    pub(super) header: GroupHeader,
    /// Compact symmetric PSD matrix `G_g` (`Diagonal`, `Sparse`, or `Dense`).
    pub(super) mat: GroupMat,
    /// Linear basis vectors `B_g` of shape `(1 + m) x d` (empty if identically zero).
    pub(super) lin_basis: Vec<f64>,
    /// Optional per-coordinate dynamic scaling `s_{g,k}(θ)` (`P_g = τ_g S_g G_g S_g`,
    /// `b_g = τ_g S_g L_g^T u_g`). Empty for constant-design groups.
    pub(super) coord_scales: Vec<(usize, ScalarExpr)>,
    /// When `Some`, this group holds a single unexpanded rank-1 observation (avoiding `O(d^2)`
    /// Gram storage). Legacy consumers (`SpectralTwoGroup`, `BlockArrowhead`) must materialize
    /// via [`HoistedForm::materialize_rank1_for_legacy`] before inspecting `mat`/`lin_basis`/`q_res`.
    pub(super) rank1: Option<HoistedRank1>,
}

impl HoistedGroup {
    #[inline]
    pub(super) fn lin_get(&self, d: usize, t: usize, k: usize) -> f64 {
        if self.lin_basis.is_empty() {
            0.0
        } else {
            self.lin_basis[t * d + k]
        }
    }
}

pub(super) struct HoistedForm {
    pub(super) dim: usize,
    pub(super) groups: Vec<HoistedGroup>,
}

impl HoistedForm {
    /// Materialize `mat`, `lin_basis`, and `header.q_res` for any rank-1 groups so legacy
    /// fast paths (`SpectralTwoGroup`, `BlockArrowhead`) can inspect them without altering
    /// `rank1`. Returns `false` if any rank-1 group exceeds `max_nnz` or total materialized
    /// storage exceeds `MAX_FAST_PATH_BYTES`.
    pub(super) fn materialize_rank1_for_legacy(&mut self, max_nnz: usize) -> bool {
        let d = self.dim;
        let mut budget = MemBudget::new(MAX_FAST_PATH_BYTES);
        for g in &self.groups {
            if let Some(r1) = &g.rank1
                && r1.coefs.len() > max_nnz
            {
                return false;
            }
        }
        for g in &mut self.groups {
            let Some(r1) = &g.rank1 else {
                continue;
            };
            if !g.header.q_res.is_empty() {
                continue;
            }
            let m = g.header.n_u();
            let mut gram = GramAccum::new();
            let mut r0_terms: Vec<(usize, f64)> = Vec::with_capacity(1 + r1.r0_dyn.len());
            if r1.r0_const != 0.0 {
                r0_terms.push((0, r1.r0_const));
            }
            for &(oidx, c) in &r1.r0_dyn {
                r0_terms.push((1 + oidx, c));
            }
            let mut any_lin = false;
            let mut lin_basis = Vec::new();
            for &(k, ak) in &r1.coefs {
                let wak = r1.weight * ak;
                for &(l, al) in &r1.coefs {
                    if gram.add(d, k, l, wak * al, &mut budget).is_none() {
                        return false;
                    }
                }
                for &(u_idx, c_u) in &r0_terms {
                    if c_u == 0.0 {
                        continue;
                    }
                    if !any_lin {
                        let Some(bytes) = m
                            .checked_mul(d)
                            .and_then(|v| v.checked_mul(size_of::<f64>()))
                        else {
                            return false;
                        };
                        if budget.charge(bytes).is_none() {
                            return false;
                        }
                        lin_basis.resize(m * d, 0.0);
                        any_lin = true;
                    }
                    lin_basis[u_idx * d + k] -= wak * c_u;
                }
            }
            let mut q_res = vec![0.0; m * m];
            for &(u1, c1) in &r0_terms {
                let wc1 = r1.weight * c1;
                for &(u2, c2) in &r0_terms {
                    q_res[u1 * m + u2] += wc1 * c2;
                }
            }
            g.mat = gram.into_group_mat(d);
            g.lin_basis = lin_basis;
            g.header.q_res = q_res;
        }
        true
    }
}

/// Evaluate a tape node if it is purely constant (reads no slots or holes).
fn eval_const_node(tape: &LocalTape, node: u32) -> Option<f64> {
    fn rec(nodes: &[TNode], idx: u32) -> Option<f64> {
        match nodes[idx as usize] {
            TNode::Const(v) => v.is_finite().then_some(v),
            TNode::Slot(_) | TNode::Hole => None,
            TNode::Un(op, a) => {
                let x = rec(nodes, a)?;
                let y = crate::graph::expr::apply_un(op, &x);
                y.is_finite().then_some(y)
            }
            TNode::Bin(op, a, b) => {
                let x = rec(nodes, a)?;
                let y = rec(nodes, b)?;
                let z = match op {
                    BinOp::Add => x + y,
                    BinOp::Sub => x - y,
                    BinOp::Mul => x * y,
                    BinOp::Div => x / y,
                    BinOp::LogAddExp => f64::log_add_exp(&x, &y),
                    BinOp::LogDiffExp => f64::log_diff_exp(&x, &y),
                    BinOp::Max => f64::fmax(&x, &y),
                    BinOp::Min => f64::fmin(&x, &y),
                    BinOp::Log1pSqDiv => f64::log1p_sq_div(&x, &y),
                };
                z.is_finite().then_some(z)
            }
        }
    }
    rec(&tape.nodes, node)
}

/// Decompose a `keep`-only tape node into `const_val + sum_k coef_k * expr_k`.
pub(super) fn decompose_offset(
    tape: &LocalTape,
    node: u32,
    scale: f64,
    const_out: &mut f64,
    terms_out: &mut BTreeMap<String, (ScalarExpr, f64)>,
) -> Option<()> {
    if scale == 0.0 {
        return Some(());
    }
    if let Some(c) = eval_const_node(tape, node) {
        *const_out += scale * c;
        return Some(());
    }
    match tape.nodes[node as usize] {
        TNode::Hole => None,
        TNode::Un(UnOp::Neg, a) => decompose_offset(tape, a, -scale, const_out, terms_out),
        TNode::Bin(BinOp::Add, a, b) => {
            decompose_offset(tape, a, scale, const_out, terms_out)?;
            decompose_offset(tape, b, scale, const_out, terms_out)
        }
        TNode::Bin(BinOp::Sub, a, b) => {
            decompose_offset(tape, a, scale, const_out, terms_out)?;
            decompose_offset(tape, b, -scale, const_out, terms_out)
        }
        TNode::Bin(BinOp::Mul, a, b) => {
            if let Some(ca) = eval_const_node(tape, a) {
                decompose_offset(tape, b, scale * ca, const_out, terms_out)
            } else if let Some(cb) = eval_const_node(tape, b) {
                decompose_offset(tape, a, scale * cb, const_out, terms_out)
            } else {
                let (key, expr) = ScalarExpr::from_tape_node(tape, node);
                let entry = terms_out.entry(key).or_insert((expr, 0.0));
                entry.1 += scale;
                Some(())
            }
        }
        TNode::Bin(BinOp::Div, a, b) => {
            if let Some(cb) = eval_const_node(tape, b)
                && cb != 0.0
            {
                decompose_offset(tape, a, scale / cb, const_out, terms_out)
            } else {
                let (key, expr) = ScalarExpr::from_tape_node(tape, node);
                let entry = terms_out.entry(key).or_insert((expr, 0.0));
                entry.1 += scale;
                Some(())
            }
        }
        _ => {
            let (key, expr) = ScalarExpr::from_tape_node(tape, node);
            let entry = terms_out.entry(key).or_insert((expr, 0.0));
            entry.1 += scale;
            Some(())
        }
    }
}

/// Extract a scalar coefficient `c_node = const_factor * optional_dynamic_scale(θ)` from a
/// `keep`-only tape node (e.g. `-floor[n] * sigma_beta` -> `(-floor[n], Some(sigma_beta))`).
fn extract_scaled_coef(tape: &LocalTape, node: u32) -> Option<(f64, Option<(String, ScalarExpr)>)> {
    if let Some(c) = eval_const_node(tape, node) {
        return Some((c, None));
    }
    match tape.nodes[node as usize] {
        TNode::Hole => None,
        TNode::Un(UnOp::Neg, a) => {
            let (c, s) = extract_scaled_coef(tape, a)?;
            Some((-c, s))
        }
        TNode::Bin(BinOp::Mul, a, b) => {
            if let Some(ca) = eval_const_node(tape, a) {
                if ca == 0.0 {
                    return Some((0.0, None));
                }
                let (cb, s) = extract_scaled_coef(tape, b)?;
                Some((ca * cb, s))
            } else if let Some(cb) = eval_const_node(tape, b) {
                if cb == 0.0 {
                    return Some((0.0, None));
                }
                let (ca, s) = extract_scaled_coef(tape, a)?;
                Some((ca * cb, s))
            } else {
                Some((1.0, Some(ScalarExpr::from_tape_node(tape, node))))
            }
        }
        TNode::Bin(BinOp::Div, a, b) => {
            if let Some(cb) = eval_const_node(tape, b)
                && cb != 0.0
            {
                let (ca, s) = extract_scaled_coef(tape, a)?;
                Some((ca / cb, s))
            } else {
                Some((1.0, Some(ScalarExpr::from_tape_node(tape, node))))
            }
        }
        _ => Some((1.0, Some(ScalarExpr::from_tape_node(tape, node)))),
    }
}

#[derive(Clone)]
enum CoordScaleKey {
    Unset,
    Unit,
    Scaled(String),
}

struct PendingRank1 {
    weight: f64,
    coefs: Vec<(usize, f64)>,
    r0_terms: Vec<(usize, f64)>,
}

struct GroupBuilder {
    prec: GroupPrec,
    const_alpha: f64,
    offset_map: HashMap<String, usize>,
    offsets: Vec<ScalarExpr>,
    offset_shifts: Vec<f64>,
    gram: GramAccum,
    /// Per-u-index linear basis row of length `d` allocated lazily on first nonzero entry.
    lin_rows: Vec<Option<Vec<f64>>>,
    /// Per-u-index symmetric residual matrix stored dynamically as `Vec<Vec<f64>>`.
    q_rows: Vec<Vec<f64>>,
    /// Unexpanded single rank-1 observation, flushed lazily if a second contribution arrives.
    pending_rank1: Option<PendingRank1>,
    /// Set once any general (non-rank1 or multi-observation) contribution has been accumulated.
    has_non_rank1: bool,
    /// Per-coordinate dynamic scale lock (`Unset`, constant `1.0`, or keyed `ScalarExpr`).
    coord_scale_keys: Vec<CoordScaleKey>,
    coord_scales: Vec<Option<ScalarExpr>>,
    dim: usize,
}

impl GroupBuilder {
    fn new(prec: GroupPrec, dim: usize) -> Self {
        Self {
            prec,
            const_alpha: 0.0,
            offset_map: HashMap::new(),
            offsets: Vec::new(),
            offset_shifts: Vec::new(),
            gram: GramAccum::new(),
            lin_rows: vec![None],
            q_rows: vec![vec![0.0]],
            pending_rank1: None,
            has_non_rank1: false,
            coord_scale_keys: vec![CoordScaleKey::Unset; dim],
            coord_scales: vec![None; dim],
            dim,
        }
    }

    fn flush_pending_rank1(&mut self, budget: &mut MemBudget) -> Option<()> {
        let Some(r1) = self.pending_rank1.take() else {
            return Some(());
        };
        self.has_non_rank1 = true;
        for &(k, ak) in &r1.coefs {
            let wak = r1.weight * ak;
            for &(l, al) in &r1.coefs {
                self.gram.add(self.dim, k, l, wak * al, budget)?;
            }
            for &(u_idx, c_u) in &r1.r0_terms {
                self.add_lin_raw(u_idx, k, -wak * c_u, budget)?;
            }
        }
        for &(u1, c1) in &r1.r0_terms {
            let wc1 = r1.weight * c1;
            for &(u2, c2) in &r1.r0_terms {
                self.q_rows[u1][u2] += wc1 * c2;
            }
        }
        Some(())
    }

    fn ensure_general(&mut self, budget: &mut MemBudget) -> Option<()> {
        self.flush_pending_rank1(budget)?;
        self.has_non_rank1 = true;
        Some(())
    }

    fn register_coord_scale(
        &mut self,
        k: usize,
        scale: Option<(String, ScalarExpr)>,
    ) -> Option<()> {
        match (&self.coord_scale_keys[k], scale) {
            (CoordScaleKey::Unset, None) => {
                self.coord_scale_keys[k] = CoordScaleKey::Unit;
                Some(())
            }
            (CoordScaleKey::Unset, Some((key, expr))) => {
                self.coord_scale_keys[k] = CoordScaleKey::Scaled(key);
                self.coord_scales[k] = Some(expr);
                Some(())
            }
            (CoordScaleKey::Unit, None) => Some(()),
            (CoordScaleKey::Scaled(prev), Some((key, _))) if *prev == key => Some(()),
            _ => None,
        }
    }

    fn intern_offset(&mut self, key: String, expr: ScalarExpr) -> Option<usize> {
        if let Some(&idx) = self.offset_map.get(&key) {
            return Some(idx);
        }
        if self.offsets.len() >= MAX_GROUP_OFFSETS {
            return None;
        }
        let u_idx = 1 + self.offsets.len();
        self.offsets.push(expr);
        self.offset_shifts.push(0.0);
        self.offset_map.insert(key, u_idx);
        self.lin_rows.push(None);
        let new_m = 1 + self.offsets.len();
        for row in &mut self.q_rows {
            row.resize(new_m, 0.0);
        }
        self.q_rows.push(vec![0.0; new_m]);
        Some(u_idx)
    }

    /// `true` iff offset `u_idx >= 1` has not yet been accumulated into `lin_rows`, `q_rows`,
    /// or `pending_rank1`, so its constant centering shift `offset_shifts[u_idx - 1]` may be
    /// chosen freely.
    fn offset_unused(&self, u_idx: usize) -> bool {
        let used_in_r1 = self
            .pending_rank1
            .as_ref()
            .is_some_and(|r1| r1.r0_terms.iter().any(|&(idx, _)| idx == u_idx));
        !used_in_r1
            && self.lin_rows[u_idx].is_none()
            && self.q_rows[u_idx].iter().all(|&x| x == 0.0)
            && self.q_rows.iter().all(|row| row[u_idx] == 0.0)
    }

    /// Express `r0_const + sum_k c_k e_{u_k - 1}` in the shifted basis
    /// `u_t = e_{t-1} - offset_shifts[t-1]`.
    fn shift_r0_terms(&self, r0_const: f64, dyn_terms: &[(usize, f64)]) -> Vec<(usize, f64)> {
        let mut c0 = r0_const;
        for &(u_idx, c) in dyn_terms {
            c0 += c * self.offset_shifts[u_idx - 1];
        }
        let mut out = Vec::with_capacity(1 + dyn_terms.len());
        if c0 != 0.0 {
            out.push((0, c0));
        }
        out.extend_from_slice(dyn_terms);
        out
    }

    fn add_gram(&mut self, i: usize, j: usize, val: f64, budget: &mut MemBudget) -> Option<()> {
        self.ensure_general(budget)?;
        self.gram.add(self.dim, i, j, val, budget)
    }

    fn add_lin_raw(
        &mut self,
        u_idx: usize,
        k: usize,
        val: f64,
        budget: &mut MemBudget,
    ) -> Option<()> {
        if val == 0.0 {
            return Some(());
        }
        if self.lin_rows[u_idx].is_none() {
            let bytes = self.dim.checked_mul(size_of::<f64>())?;
            budget.charge(bytes)?;
            self.lin_rows[u_idx] = Some(vec![0.0; self.dim]);
        }
        if let Some(row) = &mut self.lin_rows[u_idx] {
            row[k] += val;
        }
        Some(())
    }

    fn add_lin(&mut self, u_idx: usize, k: usize, val: f64, budget: &mut MemBudget) -> Option<()> {
        self.ensure_general(budget)?;
        self.add_lin_raw(u_idx, k, val, budget)
    }

    /// Add one scalar quadratic residual term `r = r0(u) + sum_k a_k w_k` with weight `w_scale`
    /// (`P += tau * w_scale * a a^T`, `b -= tau * w_scale * r0 a`, `c -= 0.5 * tau * w_scale * r0^2`).
    fn add_rank1_residual(
        &mut self,
        w_scale: f64,
        r0_terms: &[(usize, f64)],
        coefs: &[(usize, f64)],
        budget: &mut MemBudget,
    ) -> Option<()> {
        if w_scale == 0.0 {
            return Some(());
        }
        if !self.has_non_rank1
            && self.pending_rank1.is_none()
            && w_scale > 0.0
            && w_scale.is_finite()
            && coefs.len() >= 2
        {
            let bytes = coefs.len().checked_mul(size_of::<(usize, f64)>())?;
            budget.charge(bytes)?;
            self.pending_rank1 = Some(PendingRank1 {
                weight: w_scale,
                coefs: coefs.to_vec(),
                r0_terms: r0_terms.to_vec(),
            });
            return Some(());
        }
        self.ensure_general(budget)?;
        for &(k, ak) in coefs {
            let wak = w_scale * ak;
            for &(l, al) in coefs {
                self.gram.add(self.dim, k, l, wak * al, budget)?;
            }
            for &(u_idx, c_u) in r0_terms {
                self.add_lin_raw(u_idx, k, -wak * c_u, budget)?;
            }
        }
        for &(u1, c1) in r0_terms {
            let wc1 = w_scale * c1;
            for &(u2, c2) in r0_terms {
                self.q_rows[u1][u2] += wc1 * c2;
            }
        }
        Some(())
    }

    fn finish(self, budget: &mut MemBudget) -> Option<HoistedGroup> {
        let coord_scales: Vec<(usize, ScalarExpr)> = self
            .coord_scales
            .into_iter()
            .enumerate()
            .filter_map(|(k, opt)| opt.map(|expr| (k, expr)))
            .collect();
        if let Some(r1) = self.pending_rank1 {
            // Canonicalize sorted `coefs` (summing any duplicate coordinate entries).
            let mut coefs = r1.coefs;
            coefs.sort_unstable_by_key(|&(k, _)| k);
            let mut dedup_coefs: Vec<(usize, f64)> = Vec::with_capacity(coefs.len());
            for (k, v) in coefs {
                if let Some(last) = dedup_coefs.last_mut()
                    && last.0 == k
                {
                    last.1 += v;
                } else {
                    dedup_coefs.push((k, v));
                }
            }
            dedup_coefs.retain(|&(_, v)| v != 0.0);
            let mut r0_const = 0.0_f64;
            let mut r0_dyn: Vec<(usize, f64)> = Vec::new();
            for (u_idx, c) in r1.r0_terms {
                if c == 0.0 {
                    continue;
                }
                if u_idx == 0 {
                    r0_const += c;
                } else {
                    let oidx = u_idx - 1;
                    if let Some(existing) = r0_dyn.iter_mut().find(|(i, _)| *i == oidx) {
                        existing.1 += c;
                    } else {
                        r0_dyn.push((oidx, c));
                    }
                }
            }
            r0_dyn.retain(|&(_, c)| c != 0.0);
            return Some(HoistedGroup {
                header: GroupHeader {
                    prec: self.prec,
                    const_alpha: self.const_alpha,
                    offsets: self.offsets,
                    offset_shifts: self.offset_shifts,
                    q_res: Vec::new(),
                },
                mat: GroupMat::Diagonal(Vec::new()),
                lin_basis: Vec::new(),
                coord_scales,
                rank1: Some(HoistedRank1 {
                    weight: r1.weight,
                    coefs: dedup_coefs,
                    r0_const,
                    r0_dyn,
                }),
            });
        }
        let m = 1 + self.offsets.len();
        let d = self.dim;
        let any_lin = self
            .lin_rows
            .iter()
            .any(|row| row.as_ref().is_some_and(|r| r.iter().any(|&x| x != 0.0)));
        let lin_basis = if any_lin {
            let alloc_rows = self.lin_rows.iter().filter(|r| r.is_some()).count();
            let extra_rows = m.saturating_sub(alloc_rows);
            if extra_rows > 0 {
                let bytes = extra_rows.checked_mul(d)?.checked_mul(size_of::<f64>())?;
                budget.charge(bytes)?;
            }
            let mut basis = vec![0.0; m * d];
            for (t, row_opt) in self.lin_rows.iter().enumerate() {
                if let Some(row) = row_opt {
                    basis[t * d..(t + 1) * d].copy_from_slice(row);
                }
            }
            basis
        } else {
            Vec::new()
        };
        let mut q_res = vec![0.0; m * m];
        for i in 0..m {
            for j in 0..m {
                q_res[i * m + j] = self.q_rows[i][j];
            }
        }
        Some(HoistedGroup {
            header: GroupHeader {
                prec: self.prec,
                const_alpha: self.const_alpha,
                offsets: self.offsets,
                offset_shifts: self.offset_shifts,
                q_res,
            },
            mat: self.gram.into_group_mat(d),
            lin_basis,
            coord_scales,
            rank1: None,
        })
    }
}

/// Extract a unified constant-design `HoistedForm` from `spec`.
/// Returns `None` if any member has a `keep`-dependent design matrix, Wiener factor,
/// per-row noise/offset, or exceeds memory/size bounds (triggering exact fallback to the general path).
#[allow(clippy::too_many_lines)]
pub(super) fn extract_hoisted_form(spec: &GaussianMarginalSpec) -> Option<HoistedForm> {
    let d = spec.dim;
    if d == 0 || spec.members.len() != spec.forms.len() || spec.members.is_empty() {
        return None;
    }

    let mut budget = MemBudget::new(MAX_FAST_PATH_BYTES);
    let mut group_map: HashMap<String, usize> = HashMap::new();
    let mut builders: Vec<GroupBuilder> = Vec::new();

    let get_or_insert = |map: &mut HashMap<String, usize>,
                         builders: &mut Vec<GroupBuilder>,
                         _budget: &mut MemBudget,
                         key: String,
                         prec: GroupPrec|
     -> Option<usize> {
        if let Some(&idx) = map.get(&key) {
            Some(idx)
        } else {
            let idx = builders.len();
            builders.push(GroupBuilder::new(prec, d));
            map.insert(key, idx);
            Some(idx)
        }
    };

    for (m_raw, form) in spec.members.iter().zip(&spec.forms) {
        #[allow(clippy::cast_precision_loss)]
        let (m, mult) = match &m_raw.kind {
            FactorKind::AggregatedCell(cell) => (cell.member.as_ref(), cell.count as f64),
            _ => (m_raw, 1.0),
        };
        match form {
            MemberForm::Scalar { r, family } => {
                // Extract `const_factor * optional_coord_scale(θ)` per eliminated coordinate.
                let mut coefs: Vec<(usize, f64)> = Vec::with_capacity(r.terms.len());
                let mut coef_scales: Vec<(usize, Option<(String, ScalarExpr)>)> =
                    Vec::with_capacity(r.terms.len());
                for &(k, c_node) in &r.terms {
                    let (c_val, scale_opt) = extract_scaled_coef(&m.tape, c_node)?;
                    if c_val != 0.0 {
                        coefs.push((k, c_val));
                        coef_scales.push((k, scale_opt));
                    }
                }
                let (gi, weight) = match family {
                    ScalarFamily::StdNormal => {
                        let gi = get_or_insert(
                            &mut group_map,
                            &mut builders,
                            &mut budget,
                            "const:1".to_owned(),
                            GroupPrec::Const { tau: 1.0 },
                        )?;
                        builders[gi].const_alpha -= mult * HALF_LN_2PI;
                        (gi, mult)
                    }
                    ScalarFamily::Normal => {
                        let s_node = m.args[2];
                        if let Some(s_val) = eval_const_node(&m.tape, s_node) {
                            if !(s_val > 0.0) || !s_val.is_finite() {
                                return None;
                            }
                            let tau = mult / (s_val * s_val);
                            let gi = get_or_insert(
                                &mut group_map,
                                &mut builders,
                                &mut budget,
                                "const:1".to_owned(),
                                GroupPrec::Const { tau: 1.0 },
                            )?;
                            builders[gi].const_alpha += mult * (-s_val.ln() - HALF_LN_2PI);
                            (gi, tau)
                        } else {
                            let (s_key, s_expr) = ScalarExpr::from_tape_node(&m.tape, s_node);
                            let gi = get_or_insert(
                                &mut group_map,
                                &mut builders,
                                &mut budget,
                                format!("inv_sq:{s_key}"),
                                GroupPrec::InvSqSigma {
                                    expr: s_expr,
                                    rank: 0.0,
                                },
                            )?;
                            if let GroupPrec::InvSqSigma { rank, .. } = &mut builders[gi].prec {
                                *rank += mult;
                            }
                            builders[gi].const_alpha -= mult * HALF_LN_2PI;
                            (gi, mult)
                        }
                    }
                    ScalarFamily::Wiener { .. } => return None,
                };

                let mut r0_const = 0.0;
                let mut r0_map: BTreeMap<String, (ScalarExpr, f64)> = BTreeMap::new();
                decompose_offset(&m.tape, r.offset, 1.0, &mut r0_const, &mut r0_map)?;

                let gb = &mut builders[gi];
                for (k, scale_opt) in coef_scales {
                    gb.register_coord_scale(k, scale_opt)?;
                }
                let mut dyn_terms: Vec<(usize, f64)> = Vec::with_capacity(r0_map.len());
                for (okey, (oexpr, c)) in r0_map {
                    if c != 0.0 {
                        let u_idx = gb.intern_offset(okey, oexpr)?;
                        dyn_terms.push((u_idx, c));
                    }
                }
                let r0_terms = gb.shift_r0_terms(r0_const, &dyn_terms);
                gb.add_rank1_residual(weight, &r0_terms, &coefs, &mut budget)?;
            }
            MemberForm::LinearGaussian { cols } => {
                if mult.to_bits() != 1.0_f64.to_bits() {
                    return None;
                }
                let FactorKind::LinearGaussian(lg) = &m.kind else {
                    return None;
                };
                if lg.noise != NoiseKind::SharedSigma || matches!(lg.offset, OffsetKind::PerRow) {
                    return None;
                }
                let (n, p) = (lg.n, lg.p);
                #[allow(clippy::cast_precision_loss)]
                let nf = n as f64;
                let n_off = usize::from(matches!(lg.offset, OffsetKind::Scalar));
                let noise0 = p + n_off;
                let s_node = m.args[noise0];
                let (gi, weight) = if let Some(s_val) = eval_const_node(&m.tape, s_node) {
                    if !(s_val > 0.0) || !s_val.is_finite() {
                        return None;
                    }
                    let gi = get_or_insert(
                        &mut group_map,
                        &mut builders,
                        &mut budget,
                        "const:1".to_owned(),
                        GroupPrec::Const { tau: 1.0 },
                    )?;
                    builders[gi].const_alpha += -nf * s_val.ln() - nf * HALF_LN_2PI;
                    (gi, 1.0 / (s_val * s_val))
                } else {
                    let (s_key, s_expr) = ScalarExpr::from_tape_node(&m.tape, s_node);
                    let gi = get_or_insert(
                        &mut group_map,
                        &mut builders,
                        &mut budget,
                        format!("inv_sq:{s_key}"),
                        GroupPrec::InvSqSigma {
                            expr: s_expr,
                            rank: 0.0,
                        },
                    )?;
                    if let GroupPrec::InvSqSigma { rank, .. } = &mut builders[gi].prec {
                        *rank += nf;
                    }
                    builders[gi].const_alpha -= nf * HALF_LN_2PI;
                    (gi, 1.0)
                };

                let gb = &mut builders[gi];

                // LinearGaussian always contributes unscaled (unit-scale) eliminated columns:
                // lock unit scale on every eliminated coordinate touched by this member so a
                // keep-dependent `coord_scale` from a scalar member in the same precision group
                // cannot silently rescale this LinearGaussian contribution.
                for &kw in cols.iter().flatten() {
                    gb.register_coord_scale(kw, None)?;
                }
                let mut o_const = 0.0;
                let mut o_terms: Vec<(usize, f64)> = Vec::new();
                if matches!(lg.offset, OffsetKind::Scalar) {
                    let mut omap = BTreeMap::new();
                    decompose_offset(&m.tape, m.args[p], 1.0, &mut o_const, &mut omap)?;
                    for (okey, (oexpr, c)) in omap {
                        if c != 0.0 {
                            let u_idx = gb.intern_offset(okey, oexpr)?;
                            o_terms.push((u_idx, c));
                        }
                    }
                }
                let mut kept_decomp: Vec<(usize, f64, Vec<(usize, f64)>)> = Vec::new();
                for (j, cj) in cols.iter().enumerate() {
                    if cj.is_none() {
                        let mut xc = 0.0;
                        let mut xmap = BTreeMap::new();
                        decompose_offset(&m.tape, m.args[j], 1.0, &mut xc, &mut xmap)?;
                        let mut xterms = Vec::new();
                        for (okey, (oexpr, c)) in xmap {
                            if c != 0.0 {
                                let u_idx = gb.intern_offset(okey, oexpr)?;
                                xterms.push((u_idx, c));
                            }
                        }
                        kept_decomp.push((j, xc, xterms));
                    }
                }

                // Center a fresh single-variable scalar intercept (e.g. `Intercept` in GLM
                // regressions) at the response mean `y_bar = mean(y)` so `y - o` is accumulated
                // directly around `y - y_bar`, eliminating catastrophic cancellation in
                // `u^T Q_g u` and `(Q_g u)_i` near the posterior mode.
                if matches!(lg.offset, OffsetKind::Scalar) && o_terms.len() == 1 && n > 0 {
                    let (u_idx, c) = o_terms[0];
                    if c != 0.0 && gb.offset_unused(u_idx) {
                        let y_bar = lg.y.iter().sum::<f64>() / nf;
                        let shift = (y_bar - o_const) / c;
                        if shift.is_finite() {
                            gb.offset_shifts[u_idx - 1] = shift;
                        }
                    }
                }
                let mut o_const_shifted = o_const;
                for &(u_idx, c) in &o_terms {
                    o_const_shifted += c * gb.offset_shifts[u_idx - 1];
                }
                for (_, xc, xterms) in &mut kept_decomp {
                    for &(u_idx, c) in xterms.iter() {
                        *xc += c * gb.offset_shifts[u_idx - 1];
                    }
                }
                let y_shift = if o_const_shifted.is_finite() {
                    o_const_shifted
                } else {
                    0.0
                };
                let o_const = o_const_shifted - y_shift;

                // Compute (or reuse) sufficient statistics around `dy_r = y_r - y_shift`
                // (`G = A^T A`, `A^T dy`, `A^T 1`, `dy^T dy`, `sum dy`).
                let (gram_a, aty, at1, yty, sum_y): (
                    std::borrow::Cow<'_, [f64]>,
                    std::borrow::Cow<'_, [f64]>,
                    std::borrow::Cow<'_, [f64]>,
                    f64,
                    f64,
                ) = if let Some(h) = &lg.hoisted {
                    if y_shift == 0.0 {
                        (
                            std::borrow::Cow::Borrowed(&h.gram),
                            std::borrow::Cow::Borrowed(&h.aty),
                            std::borrow::Cow::Borrowed(&h.at1),
                            h.yty,
                            h.sum_y,
                        )
                    } else {
                        let mut ay = vec![0.0; p];
                        let mut yy = 0.0;
                        let mut sy = 0.0;
                        for r in 0..n {
                            let dy = lg.y[r] - y_shift;
                            yy += dy * dy;
                            sy += dy;
                            let row = &lg.design[r * p..(r + 1) * p];
                            for j in 0..p {
                                let aj = row[j];
                                if aj != 0.0 {
                                    ay[j] += aj * dy;
                                }
                            }
                        }
                        (
                            std::borrow::Cow::Borrowed(&h.gram),
                            std::borrow::Cow::Owned(ay),
                            std::borrow::Cow::Borrowed(&h.at1),
                            yy,
                            sy,
                        )
                    }
                } else {
                    let gr_bytes = p.checked_mul(p)?.checked_mul(size_of::<f64>())?;
                    if gr_bytes > MAX_FAST_PATH_BYTES {
                        return None;
                    }
                    let mut gr = vec![0.0; p * p];
                    let mut ay = vec![0.0; p];
                    let mut a1 = vec![0.0; p];
                    let mut yy = 0.0;
                    let mut sy = 0.0;
                    for r in 0..n {
                        let dy = lg.y[r] - y_shift;
                        yy += dy * dy;
                        sy += dy;
                        let row = &lg.design[r * p..(r + 1) * p];
                        for j in 0..p {
                            let aj = row[j];
                            if aj == 0.0 {
                                continue;
                            }
                            ay[j] += aj * dy;
                            a1[j] += aj;
                            for l in j..p {
                                let al = row[l];
                                if al != 0.0 {
                                    gr[j * p + l] += aj * al;
                                }
                            }
                        }
                    }
                    for j in 0..p {
                        for l in 0..j {
                            gr[j * p + l] = gr[l * p + j];
                        }
                    }
                    (
                        std::borrow::Cow::Owned(gr),
                        std::borrow::Cow::Owned(ay),
                        std::borrow::Cow::Owned(a1),
                        yy,
                        sy,
                    )
                };

                // Helper: map `o` and `x_j` into u-vector terms:
                // r_{0, i} = (y_i - o_const - sum_m A_{im} xc_m) - sum_t o_t u_t - sum_{m, t} A_{im} x_{m, t} u_t.
                // 1) Eliminated-eliminated Gram block:
                for (j, cj) in cols.iter().enumerate() {
                    let Some(kw) = *cj else { continue };
                    for (l, cl) in cols.iter().enumerate() {
                        if let Some(lw) = *cl {
                            let gm = gram_a[j * p + l];
                            if gm != 0.0 {
                                gb.add_gram(kw, lw, weight * gm, &mut budget)?;
                            }
                        }
                    }
                    // Linear basis row 0 (const): weight * (aty[j] - o_const * at1[j] - sum_m gram_a[j, m] * xc_m).
                    let mut b0 = aty[j] - o_const * at1[j];
                    for &(jm, xc, _) in &kept_decomp {
                        if xc != 0.0 {
                            b0 -= gram_a[j * p + jm] * xc;
                        }
                    }
                    gb.add_lin(0, kw, weight * b0, &mut budget)?;
                    // Linear basis from `o` dynamic terms: -at1[j] * c
                    for &(u_idx, c) in &o_terms {
                        gb.add_lin(u_idx, kw, -weight * at1[j] * c, &mut budget)?;
                    }
                    // Linear basis from kept columns dynamic terms: -gram_a[j, jm] * c
                    for (jm, _, xterms) in &kept_decomp {
                        let gm = gram_a[j * p + *jm];
                        if gm != 0.0 {
                            for &(u_idx, c) in xterms {
                                gb.add_lin(u_idx, kw, -weight * gm * c, &mut budget)?;
                            }
                        }
                    }
                }

                // 2) Scalar residual matrix Q_g = u^T Q_g u:
                // Express r0_i = (y_i) * u_0 + (-o_const * u_0 - sum o_t u_t) * 1 + sum_m (-xc_m u_0 - sum x_{m,t} u_t) A_{im}.
                // Let `o_all = [(0, o_const)] + o_terms`, `x_all[m] = [(0, xc_m)] + xterms_m`.
                gb.ensure_general(&mut budget)?;
                let mut o_all: Vec<(usize, f64)> = Vec::with_capacity(1 + o_terms.len());
                if o_const != 0.0 {
                    o_all.push((0, o_const));
                }
                o_all.extend_from_slice(&o_terms);

                // y^T y on (0, 0)
                gb.q_rows[0][0] += weight * yty;
                // -2 (y^T 1) o
                for &(u_idx, c) in &o_all {
                    let v = -weight * sum_y * c;
                    gb.q_rows[0][u_idx] += v;
                    gb.q_rows[u_idx][0] += v;
                }
                // + n o^2
                for &(u1, c1) in &o_all {
                    for &(u2, c2) in &o_all {
                        gb.q_rows[u1][u2] += weight * nf * c1 * c2;
                    }
                }
                // Kept columns terms
                for (idx1, (j1, xc1, xt1)) in kept_decomp.iter().enumerate() {
                    let mut x1_all: Vec<(usize, f64)> = Vec::with_capacity(1 + xt1.len());
                    if *xc1 != 0.0 {
                        x1_all.push((0, *xc1));
                    }
                    x1_all.extend_from_slice(xt1);
                    // -2 (A^T y)[j1] * x1
                    for &(u_idx, c) in &x1_all {
                        let v = -weight * aty[*j1] * c;
                        gb.q_rows[0][u_idx] += v;
                        gb.q_rows[u_idx][0] += v;
                    }
                    // +2 (A^T 1)[j1] * o * x1
                    for &(uo, co) in &o_all {
                        for &(ux, cx) in &x1_all {
                            let v = weight * at1[*j1] * co * cx;
                            gb.q_rows[uo][ux] += v;
                            gb.q_rows[ux][uo] += v;
                        }
                    }
                    // + x1 * gram_a[j1, j2] * x2
                    for (idx2, (j2, xc2, xt2)) in kept_decomp.iter().enumerate() {
                        if idx2 < idx1 {
                            continue;
                        }
                        let gm = gram_a[*j1 * p + *j2];
                        if gm == 0.0 {
                            continue;
                        }
                        let mut x2_all: Vec<(usize, f64)> = Vec::with_capacity(1 + xt2.len());
                        if *xc2 != 0.0 {
                            x2_all.push((0, *xc2));
                        }
                        x2_all.extend_from_slice(xt2);
                        for &(u1, c1) in &x1_all {
                            for &(u2, c2) in &x2_all {
                                let v = weight * gm * c1 * c2;
                                gb.q_rows[u1][u2] += v;
                                if idx1 != idx2 {
                                    gb.q_rows[u2][u1] += v;
                                }
                            }
                        }
                    }
                }
            }
            MemberForm::Mvn { r } => {
                if mult.to_bits() != 1.0_f64.to_bits() {
                    return None;
                }
                let FactorKind::MultiNormalPrec(mv) = &m.kind else {
                    return None;
                };
                let dm = mv.d;
                let mut row_coefs: Vec<Vec<(usize, f64)>> = Vec::with_capacity(dm);
                for ri in r {
                    let mut cs = Vec::with_capacity(ri.terms.len());
                    for &(k, c_node) in &ri.terms {
                        let c_val = eval_const_node(&m.tape, c_node)?;
                        if c_val != 0.0 {
                            cs.push((k, c_val));
                        }
                    }
                    row_coefs.push(cs);
                }
                match &mv.prec {
                    PrecisionKind::Diagonal => {
                        for i in 0..dm {
                            let q_node = m.args[2 * dm + i];
                            let (gi, weight) = if let Some(qv) = eval_const_node(&m.tape, q_node) {
                                if !(qv > 0.0) || !qv.is_finite() {
                                    return None;
                                }
                                let gi = get_or_insert(
                                    &mut group_map,
                                    &mut builders,
                                    &mut budget,
                                    "const:1".to_owned(),
                                    GroupPrec::Const { tau: 1.0 },
                                )?;
                                builders[gi].const_alpha += 0.5 * qv.ln() - HALF_LN_2PI;
                                (gi, qv)
                            } else {
                                let (q_key, q_expr) = ScalarExpr::from_tape_node(&m.tape, q_node);
                                let gi = get_or_insert(
                                    &mut group_map,
                                    &mut builders,
                                    &mut budget,
                                    format!("prec:{q_key}"),
                                    GroupPrec::DirectPrec {
                                        expr: q_expr,
                                        rank: 0.0,
                                    },
                                )?;
                                if let GroupPrec::DirectPrec { rank, .. } = &mut builders[gi].prec {
                                    *rank += 1.0;
                                }
                                builders[gi].const_alpha -= HALF_LN_2PI;
                                (gi, 1.0)
                            };
                            let mut r0_const = 0.0;
                            let mut r0_map = BTreeMap::new();
                            decompose_offset(
                                &m.tape,
                                r[i].offset,
                                1.0,
                                &mut r0_const,
                                &mut r0_map,
                            )?;
                            let gb = &mut builders[gi];
                            for &(k, _) in &row_coefs[i] {
                                gb.register_coord_scale(k, None)?;
                            }
                            let mut dyn_terms = Vec::with_capacity(r0_map.len());
                            for (okey, (oexpr, c)) in r0_map {
                                if c != 0.0 {
                                    let u_idx = gb.intern_offset(okey, oexpr)?;
                                    dyn_terms.push((u_idx, c));
                                }
                            }
                            let r0_terms = gb.shift_r0_terms(r0_const, &dyn_terms);
                            gb.add_rank1_residual(weight, &r0_terms, &row_coefs[i], &mut budget)?;
                        }
                    }
                    PrecisionKind::DenseScaled { q0, log_det_q0 }
                    | PrecisionKind::SemiDefiniteScaled {
                        q0,
                        log_pdet_q0: log_det_q0,
                        ..
                    } => {
                        #[allow(clippy::cast_precision_loss)]
                        let rf = match &mv.prec {
                            PrecisionKind::DenseScaled { .. } => dm as f64,
                            PrecisionKind::SemiDefiniteScaled { rank, .. } => *rank as f64,
                            PrecisionKind::Diagonal => unreachable!(),
                        };
                        let s_node = m.args[2 * dm];
                        let (gi, weight) = if let Some(sv) = eval_const_node(&m.tape, s_node) {
                            if !(sv > 0.0) || !sv.is_finite() {
                                return None;
                            }
                            let gi = get_or_insert(
                                &mut group_map,
                                &mut builders,
                                &mut budget,
                                "const:1".to_owned(),
                                GroupPrec::Const { tau: 1.0 },
                            )?;
                            builders[gi].const_alpha +=
                                f64::midpoint(rf * sv.ln(), *log_det_q0) - rf * HALF_LN_2PI;
                            (gi, sv)
                        } else {
                            let (s_key, s_expr) = ScalarExpr::from_tape_node(&m.tape, s_node);
                            let gi = get_or_insert(
                                &mut group_map,
                                &mut builders,
                                &mut budget,
                                format!("prec:{s_key}"),
                                GroupPrec::DirectPrec {
                                    expr: s_expr,
                                    rank: 0.0,
                                },
                            )?;
                            if let GroupPrec::DirectPrec { rank, .. } = &mut builders[gi].prec {
                                *rank += rf;
                            }
                            builders[gi].const_alpha += 0.5 * *log_det_q0 - rf * HALF_LN_2PI;
                            (gi, 1.0)
                        };
                        let gb = &mut builders[gi];
                        for cs in &row_coefs {
                            for &(k, _) in cs {
                                gb.register_coord_scale(k, None)?;
                            }
                        }
                        let mut row_r0: Vec<Vec<(usize, f64)>> = Vec::with_capacity(dm);
                        for ri in r {
                            let mut r0c = 0.0;
                            let mut r0m = BTreeMap::new();
                            decompose_offset(&m.tape, ri.offset, 1.0, &mut r0c, &mut r0m)?;
                            let mut dyn_terms = Vec::with_capacity(r0m.len());
                            for (okey, (oexpr, c)) in r0m {
                                if c != 0.0 {
                                    let u_idx = gb.intern_offset(okey, oexpr)?;
                                    dyn_terms.push((u_idx, c));
                                }
                            }
                            row_r0.push(gb.shift_r0_terms(r0c, &dyn_terms));
                        }
                        gb.ensure_general(&mut budget)?;
                        for i in 0..dm {
                            for j in 0..dm {
                                let qij = q0[i * dm + j];
                                if qij == 0.0 {
                                    continue;
                                }
                                let wq = weight * qij;
                                for &(k, ck) in &row_coefs[i] {
                                    for &(l, cl) in &row_coefs[j] {
                                        gb.add_gram(k, l, wq * ck * cl, &mut budget)?;
                                    }
                                    for &(u_idx, cu) in &row_r0[j] {
                                        gb.add_lin(u_idx, k, -wq * ck * cu, &mut budget)?;
                                    }
                                }
                                for &(u1, c1) in &row_r0[i] {
                                    for &(u2, c2) in &row_r0[j] {
                                        gb.q_rows[u1][u2] += wq * c1 * c2;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if builders.is_empty() {
        return None;
    }
    let mut groups = Vec::with_capacity(builders.len());
    for gb in builders {
        groups.push(gb.finish(&mut budget)?);
    }
    Some(HoistedForm { dim: d, groups })
}

pub(super) fn find_components_excluding(adj: &[Vec<usize>], excluded: &[bool]) -> Vec<Vec<usize>> {
    let d = adj.len();
    let mut visited = excluded.to_vec();
    let mut comps = Vec::new();
    let mut stack = Vec::new();
    for i in 0..d {
        if visited[i] {
            continue;
        }
        visited[i] = true;
        stack.push(i);
        let mut comp = Vec::new();
        while let Some(u) = stack.pop() {
            comp.push(u);
            for &v in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    stack.push(v);
                }
            }
        }
        comp.sort_unstable();
        comps.push(comp);
    }
    comps
}

/// Reusable thread-local scratch buffers for zero-allocation `BlockArrowhead` and
/// `HoistedMultiGroup` evaluations.
#[derive(Default)]
pub(super) struct FastScratch {
    pub(super) taus: Vec<f64>,
    pub(super) raws: Vec<f64>,
    pub(super) us: Vec<([f64; MAX_GROUP_OFFSETS + 1], usize)>,
    pub(super) coefs: Vec<[f64; MAX_GROUP_OFFSETS + 1]>,
    pub(super) d_tau: Vec<f64>,
    pub(super) d_u: Vec<[f64; MAX_GROUP_OFFSETS + 1]>,
    pub(super) traces: Vec<f64>,
    pub(super) ba_l: Vec<f64>,
    pub(super) ba_y: Vec<f64>,
    pub(super) ba_u: Vec<f64>,
    pub(super) ba_meta: Vec<(usize, usize, usize, bool)>,
    /// Compact per-block factor cache for the `b_dim == 2, h_dim == 2` hot path:
    /// `[l00, l10, l11, y0, y1, u00, u01, u10, u11]`.
    pub(super) ba_2x2: Vec<[f64; 9]>,
    pub(super) mg_p: Vec<f64>,
    pub(super) mg_b: Vec<f64>,
    pub(super) mg_li: Vec<f64>,
    pub(super) mg_li_row: Vec<f64>,
    pub(super) mg_diag: Vec<f64>,
    pub(super) mg_scales: Vec<f64>,
    pub(super) mg_sigma: Vec<f64>,
    pub(super) mg_d_s: Vec<f64>,
    /// Reusable shared-tape forward primal values & reverse adjoints (zero-alloc hot path).
    pub(super) tape_vals: Vec<f64>,
    pub(super) tape_adj: Vec<f64>,
    /// Reusable packed `Rank1Batch` work buffers (zero-alloc SYRK / TRMM / backward).
    pub(super) rank1_scaled: Vec<f64>,
    pub(super) rank1_p0: Vec<f64>,
    pub(super) rank1_b0: Vec<f64>,
    pub(super) rank1_v: Vec<f64>,
    pub(super) rank1_z: Vec<f64>,
    pub(super) rank1_mu_eff: Vec<f64>,
    pub(super) rank1_taus: Vec<f64>,
    pub(super) rank1_raws: Vec<f64>,
    pub(super) rank1_r0: Vec<f64>,
    pub(super) rank1_scales: Vec<f64>,
    pub(super) rank1_tr: Vec<f64>,
    pub(super) rank1_q: Vec<f64>,
    pub(super) rank1_yhat: Vec<f64>,
    pub(super) rank1_eta: Vec<f64>,
    pub(super) rank1_inv_s: Vec<f64>,
    pub(super) rank1_z_basis: Vec<f64>,
}

thread_local! {
    static FAST_SCRATCH: RefCell<FastScratch> = RefCell::new(FastScratch::default());
}

#[inline]
pub(super) fn with_fast_scratch<R>(f: impl FnOnce(&mut FastScratch) -> R) -> R {
    FAST_SCRATCH.with(|cell| {
        if let Ok(mut sc) = cell.try_borrow_mut() {
            return f(&mut sc);
        }
        let mut fallback = FastScratch::default();
        f(&mut fallback)
    })
}

#[derive(Clone, Debug)]
pub(super) enum GroupMat {
    Diagonal(Vec<(usize, f64)>),
    Sparse {
        /// Diagonal entries `(i, val)`, sorted by `i`.
        diag: Vec<(usize, f64)>,
        /// Strictly lower-triangle entries `(i, j, val)` with `i > j`, sorted by `(i, j)`.
        lower: Vec<(usize, usize, f64)>,
    },
    Dense(Vec<f64>),
}

impl GroupMat {
    #[inline]
    pub(super) fn get(&self, d: usize, i: usize, j: usize) -> f64 {
        match self {
            Self::Diagonal(diag) => {
                if i != j {
                    return 0.0;
                }
                diag.binary_search_by_key(&i, |&(idx, _)| idx)
                    .map_or(0.0, |pos| diag[pos].1)
            }
            Self::Sparse { diag, lower } => {
                if i == j {
                    diag.binary_search_by_key(&i, |&(idx, _)| idx)
                        .map_or(0.0, |pos| diag[pos].1)
                } else {
                    let (r, c) = if i > j { (i, j) } else { (j, i) };
                    lower
                        .binary_search_by_key(&(r, c), |&(ri, ci, _)| (ri, ci))
                        .map_or(0.0, |pos| lower[pos].2)
                }
            }
            Self::Dense(gram) => gram[i * d + j],
        }
    }

    pub(super) fn to_dense(&self, d: usize) -> Vec<f64> {
        match self {
            Self::Dense(gram) => gram.clone(),
            Self::Diagonal(diag) => {
                let mut out = vec![0.0; d * d];
                for &(i, v) in diag {
                    out[i * d + i] = v;
                }
                out
            }
            Self::Sparse { diag, lower } => {
                let mut out = vec![0.0; d * d];
                for &(i, v) in diag {
                    out[i * d + i] = v;
                }
                for &(i, j, v) in lower {
                    out[i * d + j] = v;
                    out[j * d + i] = v;
                }
                out
            }
        }
    }
}

pub(super) fn classify_group_mat(gram: &[f64], d: usize) -> GroupMat {
    let mut diag = Vec::new();
    let mut lower = Vec::new();
    for i in 0..d {
        let di = gram[i * d + i];
        if di != 0.0 {
            diag.push((i, di));
        }
        for j in 0..i {
            let v = gram[i * d + j];
            if v != 0.0 {
                lower.push((i, j, v));
            }
        }
    }
    if lower.is_empty() {
        GroupMat::Diagonal(diag)
    } else if lower.len() <= 2 * d {
        GroupMat::Sparse { diag, lower }
    } else {
        GroupMat::Dense(gram.to_vec())
    }
}

/// Empty slot source used when evaluating slot-free compile-time constant member tapes.
pub(super) struct EmptySlotSource;

impl SlotSource<f64> for EmptySlotSource {
    #[inline]
    fn slot(&self, _s: usize) -> f64 {
        0.0
    }
    #[inline]
    fn disc(&self, _s: usize) -> i64 {
        0
    }
}
