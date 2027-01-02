//! PPL-agnostic [`ModelGraph`] intermediate representation with structural funnel
//! extraction, certified Schur elimination blocks (Astra §2.1), and zero-allocation
//! reverse-mode evaluation of scalar expressions.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::{Arc, Mutex, OnceLock};

use numenomics_core::special::{HALF_LN_2PI, lgamma};
use numenomics_kernels::v06_checkers::{
    v06_cpr_color_conflict, v06_ir_pass_admit_structural, v06_schur_block_dims_valid,
};
use serde::{Deserialize, Serialize};

use crate::compiled_density::{CompiledDensity, DensityScratch};
use crate::error::IrResult;
use crate::graph::expr::apply_un;
use crate::graph::{
    BinOp, CompiledSubDensity, Expr, FactorGraph, FactorKind, FactorNode, LocalTape,
    OpaqueLeafSpec, Plate, PrecisionKind, TNode, UnOp, VarBlock,
};
use crate::linalg::cholesky_f64;
use crate::scalar::Real;
use crate::schema::{SupportConstraint, VarType};
use crate::stan_mir::{AffinePeel, LiftLevel, LiftOptions, Prepared, RawUncollapsedGp};

/// Mean tape length beyond which a model is compiled from its source instead of its graph.
const MAX_NODES_PER_FACTOR: usize = 64;

/// Default upper bound passed to [`v06_schur_block_dims_valid`].
const DEFAULT_MAX_SCHUR_BLOCK_DIM: u32 = 4096;

/// Guard against exponential expansion when distributing multipliers over large sums.
const MAX_ADDITIVE_TERMS: usize = 20_000;

/// Reusable buffers for allocation-free forward/reverse evaluation of [`CompiledScalarExpr`].
#[derive(Clone, Debug, Default)]
pub struct TapeScratch {
    /// Forward primal values per tape node.
    pub vals: Vec<f64>,
    /// Reverse adjoints per tape node.
    pub adj: Vec<f64>,
}

/// Compiled smooth scalar expression over unconstrained coordinates `u`.
///
/// Evaluating value + exact gradient takes `O(tape.len())` time with zero heap
/// allocations on the hot path once [`TapeScratch`] is sized.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompiledScalarExpr {
    /// Straight-line expression tape (slots index directly into unconstrained `u`).
    pub tape: LocalTape,
    /// Root node id in `tape`.
    pub root: u32,
    /// Sorted, deduplicated unconstrained coordinate dependencies.
    pub deps: Vec<usize>,
}

impl CompiledScalarExpr {
    /// Compile an expression tree (already expressed in unconstrained coordinates `u`).
    #[must_use]
    pub fn from_expr(expr: &Expr) -> Self {
        let mut tape = LocalTape::new();
        let root = tape.push_expr(expr);
        let deps = tape.slots_of(root);
        Self { tape, root, deps }
    }

    /// Validate that this compiled tape is well-formed (non-empty, in-bounds `root`,
    /// acyclic topologically ordered operand indices, no `Hole` nodes) and that every
    /// `Slot(s)` index (and every `deps` entry) is strictly `< max_slots`.
    #[must_use]
    pub fn validate_slots(&self, max_slots: usize) -> bool {
        let n = self.tape.nodes.len();
        if n == 0 || (self.root as usize) >= n {
            return false;
        }
        for (i, node) in self.tape.nodes.iter().enumerate() {
            match *node {
                TNode::Const(_) => {}
                TNode::Slot(s) => {
                    if s >= max_slots {
                        return false;
                    }
                }
                TNode::Hole => return false,
                TNode::Un(_, a) => {
                    if (a as usize) >= i {
                        return false;
                    }
                }
                TNode::Bin(_, a, b) => {
                    if (a as usize) >= i || (b as usize) >= i {
                        return false;
                    }
                }
            }
        }
        self.deps.iter().all(|&s| s < max_slots)
    }

    /// Evaluate the scalar value at unconstrained point `u`.
    #[inline]
    pub fn eval_val(&self, u: &[f64], scratch: &mut TapeScratch) -> f64 {
        let nodes = &self.tape.nodes;
        let root = self.root as usize;
        // Fast path for single-node tapes (e.g. direct `Slot(p)` or `Const(c)`).
        match nodes[root] {
            TNode::Const(x) => return x,
            TNode::Slot(s) => return u[s],
            TNode::Hole => return f64::NAN,
            _ => {}
        }
        let n = nodes.len();
        if scratch.vals.len() < n {
            scratch.vals.resize(n, 0.0);
        }
        let vals = &mut scratch.vals[..n];
        for (i, node) in nodes.iter().enumerate() {
            vals[i] = match *node {
                TNode::Const(x) => x,
                TNode::Slot(s) => u[s],
                TNode::Hole => f64::NAN,
                TNode::Un(op, a) => apply_un(op, &vals[a as usize]),
                TNode::Bin(op, a, b) => match op {
                    BinOp::Add => vals[a as usize] + vals[b as usize],
                    BinOp::Sub => vals[a as usize] - vals[b as usize],
                    BinOp::Mul => vals[a as usize] * vals[b as usize],
                    BinOp::Div => vals[a as usize] / vals[b as usize],
                    BinOp::LogAddExp => f64::log_add_exp(&vals[a as usize], &vals[b as usize]),
                    BinOp::LogDiffExp => f64::log_diff_exp(&vals[a as usize], &vals[b as usize]),
                    BinOp::Max => f64::fmax(&vals[a as usize], &vals[b as usize]),
                    BinOp::Min => f64::fmin(&vals[a as usize], &vals[b as usize]),
                    BinOp::Log1pSqDiv => f64::log1p_sq_div(&vals[a as usize], &vals[b as usize]),
                },
            };
        }
        vals[root]
    }

    /// Evaluate `val = f(u)` and accumulate `grad_u[i] += mult * df/du_i` with zero heap
    /// allocations once `scratch` is warmed up.
    #[inline]
    pub fn eval_val_and_accum_grad(
        &self,
        u: &[f64],
        mult: f64,
        grad_u: &mut [f64],
        scratch: &mut TapeScratch,
    ) -> f64 {
        let root = self.root as usize;
        match self.tape.nodes[root] {
            TNode::Const(x) => return x,
            TNode::Slot(s) => {
                if mult != 0.0 {
                    grad_u[s] += mult;
                }
                return u[s];
            }
            TNode::Hole => return f64::NAN,
            _ => {}
        }
        let val = self.eval_val(u, scratch);
        if mult == 0.0 {
            return val;
        }
        let n = self.tape.nodes.len();
        if scratch.adj.len() < n {
            scratch.adj.resize(n, 0.0);
        }
        scratch.adj[..n].fill(0.0);
        scratch.adj[root] = mult;
        self.tape
            .reverse_grad(&scratch.vals[..n], &mut scratch.adj[..n], grad_u);
        val
    }

    /// Evaluate `val = f(u)` and write sparse `(coord, df/du_coord)` pairs into `grad_out`.
    pub fn eval_val_and_grad(
        &self,
        u: &[f64],
        grad_out: &mut [(usize, f64)],
        scratch: &mut TapeScratch,
    ) -> f64 {
        let val = self.eval_val(u, scratch);
        let n = self.tape.nodes.len();
        scratch.adj.clear();
        scratch.adj.resize(n, 0.0);
        scratch.adj[self.root as usize] = 1.0;
        let mut slot_grad = vec![0.0; u.len()];
        self.tape
            .reverse_grad(&scratch.vals, &mut scratch.adj, &mut slot_grad);
        for (idx, (slot, g)) in grad_out.iter_mut().enumerate() {
            if let Some(&dep) = self.deps.get(idx) {
                *slot = dep;
                *g = slot_grad[dep];
            }
        }
        val
    }

    /// Soundly prove via structural open/closed interval propagation over all finite real inputs
    /// `u in R^d` that this expression strictly satisfies `|f(u)| < 1` everywhere it is finite.
    ///
    /// Returns `false` (fails closed) whenever the expression could reach `|f(u)| >= 1` or cannot
    /// be structurally bounded (e.g., an unconstrained coordinate `Slot(k)`).
    #[must_use]
    pub fn is_proved_abs_lt_one(&self) -> bool {
        self.structural_range_bound().is_strictly_abs_lt_one()
    }

    /// Soundly prove via structural open/closed interval propagation over all finite real inputs
    /// `u in R^d` that this expression strictly satisfies `f(u) > 0` everywhere it is finite.
    ///
    /// Returns `false` (fails closed) whenever the expression could reach `f(u) <= 0` or cannot
    /// be structurally bounded.
    #[must_use]
    pub fn is_proved_strictly_positive(&self) -> bool {
        self.structural_range_bound().is_strictly_positive()
    }

    /// Soundly prove via structural open/closed interval propagation over all finite real inputs
    /// `u in R^d` that this expression strictly satisfies `0 < f(u) < 1` everywhere it is finite.
    ///
    /// Returns `false` (fails closed) whenever the expression could reach `<= 0`, `>= 1`, or
    /// cannot be structurally bounded.
    #[must_use]
    pub fn is_proved_unit_interval(&self) -> bool {
        self.structural_range_bound().is_strictly_unit_interval()
    }

    /// If this expression is literally a direct single unconstrained coordinate `Slot(k)`,
    /// returns `Some(k)`.
    #[must_use]
    pub fn single_identity_slot(&self) -> Option<usize> {
        match self.tape.nodes.get(self.root as usize)? {
            TNode::Slot(s) => Some(*s),
            _ => None,
        }
    }

    /// If this expression is literally `Exp(Slot(k))`, returns `Some(k)`.
    #[must_use]
    pub fn single_exp_slot(&self) -> Option<usize> {
        match self.tape.nodes.get(self.root as usize)? {
            TNode::Un(UnOp::Exp, a) => match self.tape.nodes.get(*a as usize)? {
                TNode::Slot(s) => Some(*s),
                _ => None,
            },
            _ => None,
        }
    }

    /// If this expression is literally `Sigmoid(Slot(k))`, returns `Some(k)`.
    #[must_use]
    pub fn single_sigmoid_slot(&self) -> Option<usize> {
        match self.tape.nodes.get(self.root as usize)? {
            TNode::Un(UnOp::Sigmoid, a) => match self.tape.nodes.get(*a as usize)? {
                TNode::Slot(s) => Some(*s),
                _ => None,
            },
            _ => None,
        }
    }

    fn structural_range_bound(&self) -> RangeBound {
        let nodes = &self.tape.nodes;
        let mut bounds: Vec<RangeBound> = Vec::with_capacity(nodes.len());
        for node in nodes {
            let b = match *node {
                TNode::Const(c) => RangeBound::point(c),
                TNode::Slot(_) | TNode::Hole => RangeBound::UNBOUNDED,
                TNode::Un(op, a) => bounds[a as usize].apply_un(op),
                TNode::Bin(op, a, b) => bounds[a as usize].apply_bin(op, bounds[b as usize]),
            };
            bounds.push(b);
        }
        bounds
            .get(self.root as usize)
            .copied()
            .unwrap_or(RangeBound::UNBOUNDED)
    }
}

/// Sound open/closed interval bound over all finite real evaluations of a [`LocalTape`].
#[derive(Clone, Copy, Debug)]
struct RangeBound {
    lo: f64,
    hi: f64,
    lo_open: bool,
    hi_open: bool,
}

#[allow(clippy::float_cmp)]
impl RangeBound {
    const UNBOUNDED: Self = Self {
        lo: f64::NEG_INFINITY,
        hi: f64::INFINITY,
        lo_open: true,
        hi_open: true,
    };

    const fn point(c: f64) -> Self {
        if c.is_finite() {
            Self {
                lo: c,
                hi: c,
                lo_open: false,
                hi_open: false,
            }
        } else {
            Self::UNBOUNDED
        }
    }

    const fn open(lo: f64, hi: f64) -> Self {
        Self {
            lo,
            hi,
            lo_open: true,
            hi_open: true,
        }
    }

    const fn closed(lo: f64, hi: f64) -> Self {
        Self {
            lo,
            hi,
            lo_open: false,
            hi_open: false,
        }
    }

    const fn nonneg_unbounded() -> Self {
        Self {
            lo: 0.0,
            hi: f64::INFINITY,
            lo_open: false,
            hi_open: true,
        }
    }

    fn as_const(self) -> Option<f64> {
        if !self.lo_open && !self.hi_open && self.lo.is_finite() && self.lo == self.hi {
            Some(self.lo)
        } else {
            None
        }
    }

    fn is_strictly_positive(self) -> bool {
        self.lo <= self.hi && (self.lo > 0.0 || (self.lo == 0.0 && self.lo_open))
    }

    fn is_strictly_abs_lt_one(self) -> bool {
        self.lo <= self.hi
            && (self.lo > -1.0 || (self.lo == -1.0 && self.lo_open))
            && (self.hi < 1.0 || (self.hi == 1.0 && self.hi_open))
    }

    fn is_strictly_unit_interval(self) -> bool {
        self.lo <= self.hi
            && (self.lo > 0.0 || (self.lo == 0.0 && self.lo_open))
            && (self.hi < 1.0 || (self.hi == 1.0 && self.hi_open))
    }

    const fn neg(self) -> Self {
        Self {
            lo: -self.hi,
            hi: -self.lo,
            lo_open: self.hi_open,
            hi_open: self.lo_open,
        }
    }

    fn add(self, rhs: Self) -> Self {
        let lo = if self.lo.is_finite() && rhs.lo.is_finite() {
            self.lo + rhs.lo
        } else {
            f64::NEG_INFINITY
        };
        let hi = if self.hi.is_finite() && rhs.hi.is_finite() {
            self.hi + rhs.hi
        } else {
            f64::INFINITY
        };
        Self {
            lo,
            hi,
            lo_open: self.lo_open || rhs.lo_open || !lo.is_finite(),
            hi_open: self.hi_open || rhs.hi_open || !hi.is_finite(),
        }
    }

    fn scale(self, c: f64) -> Self {
        if !c.is_finite() {
            return Self::UNBOUNDED;
        }
        if c == 0.0 {
            return Self::point(0.0);
        }
        let mul_end = |end: f64| {
            if end.is_finite() {
                let p = c * end;
                if p.is_finite() {
                    p
                } else if p.is_sign_positive() {
                    f64::INFINITY
                } else {
                    f64::NEG_INFINITY
                }
            } else if (end > 0.0) == (c > 0.0) {
                f64::INFINITY
            } else {
                f64::NEG_INFINITY
            }
        };
        if c > 0.0 {
            let lo = mul_end(self.lo);
            let hi = mul_end(self.hi);
            Self {
                lo,
                hi,
                lo_open: self.lo_open || !lo.is_finite(),
                hi_open: self.hi_open || !hi.is_finite(),
            }
        } else {
            let lo = mul_end(self.hi);
            let hi = mul_end(self.lo);
            Self {
                lo,
                hi,
                lo_open: self.hi_open || !lo.is_finite(),
                hi_open: self.lo_open || !hi.is_finite(),
            }
        }
    }

    fn mul(self, rhs: Self) -> Self {
        if let Some(c) = self.as_const() {
            return rhs.scale(c);
        }
        if let Some(c) = rhs.as_const() {
            return self.scale(c);
        }
        if self.lo.is_finite() && self.hi.is_finite() && rhs.lo.is_finite() && rhs.hi.is_finite() {
            let corners = [
                (self.lo, self.lo_open, rhs.lo, rhs.lo_open),
                (self.lo, self.lo_open, rhs.hi, rhs.hi_open),
                (self.hi, self.hi_open, rhs.lo, rhs.lo_open),
                (self.hi, self.hi_open, rhs.hi, rhs.hi_open),
            ];
            let mut lo = f64::INFINITY;
            let mut lo_open = true;
            let mut hi = f64::NEG_INFINITY;
            let mut hi_open = true;
            for (vx, ox, vy, oy) in corners {
                let p = vx * vy;
                if !p.is_finite() {
                    return Self::UNBOUNDED;
                }
                let p_open = (ox && vy != 0.0) || (oy && vx != 0.0) || (ox && oy);
                if p < lo {
                    lo = p;
                    lo_open = p_open;
                } else if p == lo {
                    lo_open &= p_open;
                }
                if p > hi {
                    hi = p;
                    hi_open = p_open;
                } else if p == hi {
                    hi_open &= p_open;
                }
            }
            return Self {
                lo,
                hi,
                lo_open,
                hi_open,
            };
        }
        if self.is_strictly_positive() && rhs.is_strictly_positive() {
            return Self::open(0.0, f64::INFINITY);
        }
        if self.lo >= 0.0 && rhs.lo >= 0.0 {
            return Self::nonneg_unbounded();
        }
        Self::UNBOUNDED
    }

    fn div(self, rhs: Self) -> Self {
        if let Some(c) = rhs.as_const() {
            if c == 0.0 || !c.is_finite() {
                return Self::UNBOUNDED;
            }
            let div_end = |end: f64| {
                if end.is_finite() {
                    let q = end / c;
                    if q.is_finite() {
                        q
                    } else if q.is_sign_positive() {
                        f64::INFINITY
                    } else {
                        f64::NEG_INFINITY
                    }
                } else if (end > 0.0) == (c > 0.0) {
                    f64::INFINITY
                } else {
                    f64::NEG_INFINITY
                }
            };
            return if c > 0.0 {
                let lo = div_end(self.lo);
                let hi = div_end(self.hi);
                Self {
                    lo,
                    hi,
                    lo_open: self.lo_open || !lo.is_finite(),
                    hi_open: self.hi_open || !hi.is_finite(),
                }
            } else {
                let lo = div_end(self.hi);
                let hi = div_end(self.lo);
                Self {
                    lo,
                    hi,
                    lo_open: self.hi_open || !lo.is_finite(),
                    hi_open: self.lo_open || !hi.is_finite(),
                }
            };
        }
        if self.is_strictly_positive() && rhs.is_strictly_positive() {
            return Self::open(0.0, f64::INFINITY);
        }
        Self::UNBOUNDED
    }

    fn apply_un(self, op: UnOp) -> Self {
        match op {
            UnOp::Neg => self.neg(),
            UnOp::Abs => {
                if self.is_strictly_positive() {
                    self
                } else if self.neg().is_strictly_positive() {
                    self.neg()
                } else {
                    Self::nonneg_unbounded()
                }
            }
            UnOp::Exp | UnOp::Softplus => Self::open(0.0, f64::INFINITY),
            UnOp::Sigmoid => Self::open(0.0, 1.0),
            UnOp::Erf => Self::open(-1.0, 1.0),
            UnOp::Atan => Self::open(-core::f64::consts::FRAC_PI_2, core::f64::consts::FRAC_PI_2),
            UnOp::Sin | UnOp::Cos => Self::closed(-1.0, 1.0),
            UnOp::Sqrt => {
                if self.is_strictly_positive() {
                    Self::open(0.0, f64::INFINITY)
                } else {
                    Self::nonneg_unbounded()
                }
            }
            UnOp::Square => {
                if self.is_strictly_positive() || self.neg().is_strictly_positive() {
                    Self::open(0.0, f64::INFINITY)
                } else {
                    Self::nonneg_unbounded()
                }
            }
            UnOp::Recip => {
                if self.is_strictly_positive() {
                    Self::open(0.0, f64::INFINITY)
                } else {
                    Self::UNBOUNDED
                }
            }
            UnOp::PowI(0) => Self::point(1.0),
            UnOp::PowI(1) => self,
            UnOp::PowI(n) if n > 0 && n % 2 == 0 => {
                if self.is_strictly_positive() || self.neg().is_strictly_positive() {
                    Self::open(0.0, f64::INFINITY)
                } else {
                    Self::nonneg_unbounded()
                }
            }
            UnOp::PowI(n) if n < 0 && n % 2 == 0 => Self::open(0.0, f64::INFINITY),
            UnOp::AssertPosFinite => Self::point(0.0),
            UnOp::Log1pSq => Self::nonneg_unbounded(),
            UnOp::BesselIve(n) => {
                if self.lo >= 0.0 || (n.unsigned_abs() & 1) == 0 {
                    Self::closed(0.0, 1.0)
                } else {
                    Self::closed(-1.0, 1.0)
                }
            }
            UnOp::Ln
            | UnOp::Ln1p
            | UnOp::Expm1
            | UnOp::LogSigmoid
            | UnOp::NormalLcdf
            | UnOp::NormalLccdf
            | UnOp::Lgamma
            | UnOp::PowI(_) => Self::UNBOUNDED,
        }
    }

    fn apply_bin(self, op: BinOp, rhs: Self) -> Self {
        match op {
            BinOp::Add => self.add(rhs),
            BinOp::Sub => self.add(rhs.neg()),
            BinOp::Mul => self.mul(rhs),
            BinOp::Div => self.div(rhs),
            BinOp::Min => {
                let lo = self.lo.min(rhs.lo);
                let lo_open = (self.lo != lo || self.lo_open) && (rhs.lo != lo || rhs.lo_open);
                let hi = self.hi.min(rhs.hi);
                let hi_open = (self.hi == hi && self.hi_open) || (rhs.hi == hi && rhs.hi_open);
                Self {
                    lo,
                    hi,
                    lo_open,
                    hi_open,
                }
            }
            BinOp::Max => {
                let lo = self.lo.max(rhs.lo);
                let lo_open = (self.lo == lo && self.lo_open) || (rhs.lo == lo && rhs.lo_open);
                let hi = self.hi.max(rhs.hi);
                let hi_open = (self.hi != hi || self.hi_open) && (rhs.hi != hi || rhs.hi_open);
                Self {
                    lo,
                    hi,
                    lo_open,
                    hi_open,
                }
            }
            BinOp::LogAddExp | BinOp::LogDiffExp | BinOp::Log1pSqDiv => Self::UNBOUNDED,
        }
    }
}

/// Directed structural non-centered funnel edge:
/// `u[child] = mu(u_parents) + exp(phi(u_parents)) * v[child]`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StructuralFunnelEdge {
    /// Child unconstrained coordinate index.
    pub child: usize,
    /// Sorted, deduplicated parent unconstrained coordinate indices (`child` excluded).
    pub parents: Vec<usize>,
    /// Optional smooth location expression `mu(u_parents)` (`None` means identically `0`).
    pub loc_expr: Option<CompiledScalarExpr>,
    /// Smooth log-scale expression `phi(u_parents)`.
    pub log_scale_expr: CompiledScalarExpr,
    /// `true` iff `parents`/`child`/expressions are expressed in post-affine-peel coordinates `u`
    /// rather than raw target coordinates `z`.
    #[serde(default)]
    pub requires_affine_peel: bool,
}

impl StructuralFunnelEdge {
    /// Evaluate `u[child]` given `u` (parents already populated) and `v_child`,
    /// returning `(u_child, log_scale)`.
    pub fn forward_scalar(&self, u: &[f64], v_child: f64, scratch: &mut TapeScratch) -> (f64, f64) {
        let phi = self.log_scale_expr.eval_val(u, scratch);
        let mu = self
            .loc_expr
            .as_ref()
            .map_or(0.0, |loc| loc.eval_val(u, scratch));
        (mu + phi.exp() * v_child, phi)
    }

    /// Evaluate `v[child] = (u[child] - mu(u_pa)) * exp(-phi(u_pa))`, returning
    /// `(v_child, log_scale)`.
    pub fn inverse_scalar(&self, u: &[f64], scratch: &mut TapeScratch) -> (f64, f64) {
        let phi = self.log_scale_expr.eval_val(u, scratch);
        let mu = self
            .loc_expr
            .as_ref()
            .map_or(0.0, |loc| loc.eval_val(u, scratch));
        ((u[self.child] - mu) * (-phi).exp(), phi)
    }
}

/// Apply a topologically ordered funnel DAG forward: `v -> u`, returning `log |det du/dv|`.
pub fn apply_funnel_forward(
    edges: &[StructuralFunnelEdge],
    v: &[f64],
    u: &mut [f64],
    scratch: &mut TapeScratch,
) -> f64 {
    u.copy_from_slice(v);
    let mut log_det = 0.0;
    for e in edges {
        let (u_c, phi) = e.forward_scalar(u, v[e.child], scratch);
        u[e.child] = u_c;
        log_det += phi;
    }
    log_det
}

/// Apply a topologically ordered funnel DAG inversely: `u -> v`, returning `log |det du/dv|`.
pub fn apply_funnel_inverse(
    edges: &[StructuralFunnelEdge],
    u: &[f64],
    v: &mut [f64],
    scratch: &mut TapeScratch,
) -> f64 {
    v.copy_from_slice(u);
    let mut log_det = 0.0;
    for e in edges {
        let (v_c, phi) = e.inverse_scalar(u, scratch);
        v[e.child] = v_c;
        log_det += phi;
    }
    log_det
}

/// Exact reverse-topological VJP pullback for `L(v) = lp_u(u(v)) + sum_c phi_c(u_pa)`.
///
/// Given `u` from [`apply_funnel_forward`] and `grad_lp_u = d(lp_u)/du`, writes
/// `grad_v = dL/dv`. `adj_u` is caller-owned scratch of length `u.len()`.
pub fn apply_funnel_vjp(
    edges: &[StructuralFunnelEdge],
    u: &[f64],
    grad_lp_u: &[f64],
    grad_v: &mut [f64],
    adj_u: &mut [f64],
    scratch: &mut TapeScratch,
) {
    let dim = u.len();
    let mut is_child = vec![false; dim];
    for e in edges {
        is_child[e.child] = true;
    }
    apply_funnel_vjp_with_mask(edges, &is_child, u, grad_lp_u, grad_v, adj_u, scratch);
}

/// Zero-allocation reverse-topological VJP pullback using a precomputed `is_child` mask
/// (`is_child[j] == true` iff coordinate `j` is the child of some edge in `edges`).
pub fn apply_funnel_vjp_with_mask(
    edges: &[StructuralFunnelEdge],
    is_child: &[bool],
    u: &[f64],
    grad_lp_u: &[f64],
    grad_v: &mut [f64],
    adj_u: &mut [f64],
    scratch: &mut TapeScratch,
) {
    let dim = u.len();
    adj_u.copy_from_slice(grad_lp_u);
    grad_v.fill(0.0);
    for e in edges.iter().rev() {
        let c = e.child;
        let g_c = adj_u[c];
        let mu = match &e.loc_expr {
            Some(loc) => loc.eval_val_and_accum_grad(u, g_c, adj_u, scratch),
            None => 0.0,
        };
        let mult_phi = g_c * (u[c] - mu) + 1.0;
        let phi = e
            .log_scale_expr
            .eval_val_and_accum_grad(u, mult_phi, adj_u, scratch);
        grad_v[c] = g_c * phi.exp();
    }
    for j in 0..dim {
        if !is_child[j] {
            grad_v[j] = adj_u[j];
        }
    }
}

/// One symbolic positive-semidefinite rank-1 quadratic factor contributing
/// `weight(u_core) * (sum_k coeff_k(u_core) * w_k)^2` to the conditional precision `H_WW(u_core)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SymbolicQuadFactor {
    /// Strictly positive scalar weight expression `p(u_core)` indexed over `0..core_coords.len()`.
    pub weight: CompiledScalarExpr,
    /// Linear terms `(local_w_idx, coeff(u_core))` with `local_w_idx in 0..elim_coords.len()`.
    pub terms: Vec<(usize, CompiledScalarExpr)>,
}

/// Exact symbolic sparse precision `H_WW(u_core) = H_base(u) + sum_f p_f(u) c_f(u) c_f(u)^T`
/// for a non-diagonal certified Schur block. Keeping rank-1 factors unmerged enables
/// cancellation-free Lagrange Schur complement elimination across extreme funnel scales.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SymbolicSparsePrec {
    /// Upper-triangular base entries `(i, j, H_{ij}(u))` (`i <= j`) not decomposed into
    /// rank-1 factors (e.g. hoisted `LinearGaussian` `X^T X / sigma^2` terms).
    pub base_entries: Vec<(usize, usize, CompiledScalarExpr)>,
    /// Positive-semidefinite rank-1 quadratic factors `weight(u) * (sum_k coeff_k(u) w_k)^2`.
    pub rank1_factors: Vec<SymbolicQuadFactor>,
}

/// Astra §2.1 certified Schur elimination block over unconstrained coordinates.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CertifiedSchurBlock {
    /// Eliminated unconstrained coordinate indices `W`.
    pub elim_coords: Vec<usize>,
    /// Remaining core unconstrained coordinate indices `C`.
    pub core_coords: Vec<usize>,
    /// Sorted, deduplicated structural support superset `S_WW` (local indices `a <= b`).
    pub support_pairs: Vec<(usize, usize)>,
    /// Distance-2 CPR color per local coordinate in `0..elim_coords.len()`.
    pub cpr_colors: Vec<usize>,
    /// Number of CPR colors used.
    pub n_colors: usize,
    /// Sorted, deduplicated indices into `core_coords` on which `W`'s precision depends.
    pub prec_parent_core_indices: Vec<usize>,
    /// `true` iff `S_WW` is strictly diagonal (`a == b` for all pairs).
    pub is_diagonal: bool,
    /// Optional exact symbolic diagonal precision expressions `H_{kk}(u_core)` indexed over
    /// `0..core_coords.len()` (populated for L2-certified diagonal blocks so Schur collapse
    /// computes `log det H_WW` and its exact reverse-mode gradient in `O(b)` without FD-HVPs).
    #[serde(default)]
    pub diag_prec_exprs: Option<Vec<CompiledScalarExpr>>,
    /// Optional exact symbolic sparse precision for non-diagonal blocks (populated for
    /// L2-certified sparse/arrowhead/small-dense blocks so Schur collapse computes `H_WW(u)`,
    /// `log det H_WW(u)`, and its exact reverse-mode gradient in strictly 2 target evaluations
    /// per core step with zero HVP/FD loops and zero catastrophic cancellation).
    #[serde(default)]
    pub sparse_prec_exprs: Option<SymbolicSparsePrec>,
    /// `true` iff this block's coordinates and symbolic expressions are bound to the
    /// post-affine-peel frame `u` rather than raw target coordinates `z`.
    #[serde(default)]
    pub requires_affine_peel: bool,
    /// `true` iff strict positive definiteness of `H_WW` was structurally certified
    /// (not merely positive diagonal terms).
    #[serde(default)]
    pub precision_spd_certified: bool,
}

/// Certified Woodbury low-rank conditionally Gaussian regression block:
/// `P(u_core) = D(u_core)^{-1} + X^T Sigma(u_core)^{-1} X` with `X` of shape `N x P`
/// (`N < P <= 256`). Enables `O(N^2 P + N^3)` exact marginal evaluation, gradient, moments,
/// and Matheron sampling instead of `O(P^3)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WoodburyLinearBlock {
    /// Eliminated unconstrained coordinate indices `w` (`len == p`).
    pub elim_coords: Vec<usize>,
    /// Remaining core unconstrained coordinate indices `u_core`.
    pub core_coords: Vec<usize>,
    /// Number of observations `N` (`N < P`).
    pub n_obs: usize,
    /// Number of eliminated regression coefficients `P` (`P <= 256`).
    pub p_dim: usize,
    /// Row-major `N x P` data design matrix `X`.
    pub design_x: Vec<f64>,
    /// Prior diagonal variance expressions `d_j(u_core)` (`len == p_dim`).
    pub prior_var_exprs: Vec<CompiledScalarExpr>,
    /// Observation diagonal variance expressions `sigma_i^2(u_core)` (`len == 1` for
    /// shared scalar variance or `len == n_obs` for heteroscedastic diagonal noise).
    pub obs_var_exprs: Vec<CompiledScalarExpr>,
    /// `true` iff this block's coordinates and expressions are bound to the post-affine-peel frame.
    #[serde(default)]
    pub requires_affine_peel: bool,
}

/// Lazily compiled source density for [`ModelGraph::compile_density`], deferring unpeeled
/// density lowering until actually requested while preserving `Clone`, `Debug`, `Send`, and `Sync`.
#[derive(Clone)]
struct LazySourceDensity(Arc<LazySourceDensityInner>);

struct LazySourceDensityInner {
    compiled: OnceLock<Result<CompiledDensity, String>>,
    pending: Mutex<Option<Prepared>>,
}

impl LazySourceDensity {
    fn deferred(prepared: Prepared) -> Self {
        Self(Arc::new(LazySourceDensityInner {
            compiled: OnceLock::new(),
            pending: Mutex::new(Some(prepared)),
        }))
    }

    fn precompiled(density: CompiledDensity) -> Self {
        let compiled = OnceLock::new();
        let _ = compiled.set(Ok(density));
        Self(Arc::new(LazySourceDensityInner {
            compiled,
            pending: Mutex::new(None),
        }))
    }

    fn get_or_compile(&self) -> Result<CompiledDensity, String> {
        self.0
            .compiled
            .get_or_init(|| {
                let prepared = self
                    .0
                    .pending
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take();
                match prepared {
                    Some(p) => p.into_density(),
                    None => Err("deferred source density state already consumed".into()),
                }
            })
            .clone()
    }
}

impl std::fmt::Debug for LazySourceDensity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LazySourceDensity")
            .field("compiled", &self.0.compiled.get())
            .finish()
    }
}

/// Candidate specification for exact uncollapsed-GP marginal collapse:
/// `z_gp ~ N(0, I_N)`, `f = alpha(u) * (cholesky_decompose(R(u)) * z_gp)`,
/// `y | z_gp, u ~ N(mu(u) + f, sigma(u)^2 I_N)` where
/// `R_{ij}(u) = r_scale(u) * exp(r_rate(u) * sq_dist_{ij}) + diag_jitter_i * delta_{ij}`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UncollapsedGpSpec {
    /// Number of GP observations `N` (`N == elim_coords.len()`).
    pub n_obs: usize,
    /// Eliminated unconstrained coordinates `z_gp` (len `N`).
    pub elim_coords: Vec<usize>,
    /// Retained core unconstrained coordinates `u` (len `dim - N`).
    pub core_coords: Vec<usize>,
    /// Row-major `N x N` symmetric nonnegative squared-distance matrix (`diag == 0`).
    pub sq_dist: Vec<f64>,
    /// Per-diagonal additive nugget/jitter `diag_jitter_i >= 0` (len `N`).
    pub diag_jitter: Vec<f64>,
    /// Base kernel multiplier `r_scale(u_core)`.
    pub r_scale_expr: CompiledScalarExpr,
    /// Kernel rate `r_rate(u_core)`.
    pub r_rate_expr: CompiledScalarExpr,
    /// Outer GP amplitude multiplier `alpha(u_core)` in `A(u) = alpha(u) * chol(R(u))`.
    pub alpha_expr: CompiledScalarExpr,
    /// Residual offset expressions `r_0(u_core) = y - mu(u_core)` (len `N`).
    pub residual_offset_exprs: Vec<CompiledScalarExpr>,
    /// Observation noise variance `sigma(u_core)^2` (strictly positive).
    pub sigma2_expr: CompiledScalarExpr,
    /// `true` iff the GP likelihood was a full `normal_lpdf` (so `-N * (log sigma + half_ln_2pi)`
    /// is NOT inside `core_prior_graph`); `false` iff it was quadratic-only (`dot_self`).
    pub includes_normal_norm: bool,
    /// Non-GP core prior factor graph over unconstrained `core_coords` (`0..core_coords.len()`).
    pub core_prior_graph: FactorGraph,
    /// `true` iff this spec's coordinates and expressions are bound to the post-affine-peel frame.
    #[serde(default)]
    pub requires_affine_peel: bool,
}

/// Parameterization of an AR(1) stochastic-volatility latent chain in unconstrained coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SvLatentParam {
    /// Non-centered innovation coordinates `h_std[0..T] ~ N(0, I_T)` where
    /// `h = mu * 1 + sigma * B_phi^{-1} h_std`.
    ///
    /// Transport map: `h_std(theta, u) = B_phi * L(theta)^{-T} (v(theta) + u)` with exact
    /// log-Jacobian `0.5 * ln(1 - phi^2) - sum_i ln(L_{ii}(theta))`.
    NonCenteredInnovations,
    /// Centered log-volatility coordinates `h[0..T]` where
    /// `h[0] ~ N(mu, sigma / sqrt(1 - phi^2))`, `h[t] ~ N(mu + phi * (h[t-1] - mu), sigma)`.
    ///
    /// Transport map: `h(theta, u) = mu * 1 + sigma * L(theta)^{-T} (v(theta) + u)` with exact
    /// log-Jacobian `T * ln(sigma) - sum_i ln(L_{ii}(theta))`.
    CenteredVolatility,
}

/// Structural specification for Stage-0 / Layer-2 tridiagonal sparse-Gaussian transport of
/// an AR(1) stochastic-volatility latent chain (`Cascade.Transforms.SparseGaussian`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SvTridiagTransportSpec {
    /// Sequence length `T >= 4` (`latent_coords.len() == n_steps`).
    pub n_steps: usize,
    /// Unconstrained coordinate indices of the latent chain (`h_std[0..T]` or `h[0..T]`).
    pub latent_coords: Vec<usize>,
    /// Smooth expression for AR(1) mean `mu(theta)` (must be independent of `latent_coords`).
    pub mu_expr: CompiledScalarExpr,
    /// Smooth expression for stationary persistence `phi(theta) in (-1, 1)` (independent of
    /// `latent_coords`).
    pub phi_expr: CompiledScalarExpr,
    /// Smooth expression for innovation scale `sigma(theta)` (independent of `latent_coords`).
    /// May take any finite real value for [`SvLatentParam::NonCenteredInnovations`]; must be
    /// structurally proved strictly positive for [`SvLatentParam::CenteredVolatility`].
    pub sigma_expr: CompiledScalarExpr,
    /// Frozen non-negative observation precision diagonal `D[0..T]` (`D_t >= 0`).
    pub obs_prec: Vec<f64>,
    /// Frozen observation linear term `b[0..T]` (quadratic approx `b_t h_t - 0.5 D_t h_t^2`).
    pub obs_linear: Vec<f64>,
    /// Whether `latent_coords` represent `h_std` (non-centered) or `h` (centered).
    pub parameterization: SvLatentParam,
    /// `true` iff coordinates and expressions are bound to the post-affine-peel frame.
    #[serde(default)]
    pub requires_affine_peel: bool,
}

/// Observation likelihood family recognized for Lean-backed `guarded` semi-BYM2 transport.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Bym2LikelihoodSpec {
    /// Poisson log-rate likelihood:
    /// `y[i] ~ poisson_log(offset[i] + beta0 + sigma * (sqrt(1 - rho) * theta[i] + sqrt(rho / c) * phi[i]))`.
    PoissonLog {
        /// Non-negative observed counts `y[0..N]`.
        y: Vec<f64>,
        /// Finite log-exposure / constant offsets `offset[0..N]`.
        offset: Vec<f64>,
    },
    /// Gaussian likelihood with constant per-node precision:
    /// `y[i] ~ normal(offset[i] + beta0 + sigma * (sqrt(1 - rho) * theta[i] + sqrt(rho / c) * phi[i]), 1 / sqrt(obs_prec[i]))`.
    Gaussian {
        /// Finite observed responses `y[0..N]`.
        y: Vec<f64>,
        /// Finite constant offsets `offset[0..N]`.
        offset: Vec<f64>,
        /// Strictly positive observation precisions `obs_prec[0..N]`.
        obs_prec: Vec<f64>,
    },
}

/// Structural specification for Stage-0 / Layer-2 Lean-backed `guarded` semi-BYM2 spatial
/// transport (`Cascade.Transforms.GuardedRoot`, `GuardedTransport`, `PriorWarps`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Bym2GuardedTransportSpec {
    /// Number of spatial regions `N >= 4`.
    pub n_nodes: usize,
    /// Unconstrained coordinate indices of the spatial ICAR field `phi[0..N]`.
    pub phi_coords: Vec<usize>,
    /// Unconstrained coordinate indices of the IID unstructured field `theta[0..N]`.
    pub theta_coords: Vec<usize>,
    /// Deduplicated undirected positive-weight edges `(u, v, weight)` (`u < v < n_nodes`, `weight > 0`).
    pub edges: Vec<(usize, usize, f64)>,
    /// Positive soft sum-to-zero precision `kappa > 0` (`-0.5 * kappa * (sum phi)^2`).
    pub soft_sum_prec: f64,
    /// Positive BYM2 spatial variance scaling factor `c > 0` (`b = sigma * sqrt(rho / c)`).
    pub scaling_factor: f64,
    /// Smooth intercept expression `beta0(g)` (independent of `phi`, `theta`, and `rho_logit_coord`).
    pub beta0_expr: CompiledScalarExpr,
    /// Direct unconstrained coordinate when `beta0_expr == Slot(k)`.
    pub beta0_coord: Option<usize>,
    /// Smooth scale expression `sigma(g)` (structurally proved `> 0`, independent of `phi`,
    /// `theta`, and `rho_logit_coord`).
    pub sigma_expr: CompiledScalarExpr,
    /// Direct unconstrained log-scale coordinate when `sigma_expr == Exp(Slot(k))`.
    pub sigma_log_coord: Option<usize>,
    /// Smooth mixing weight expression `rho(g)` (structurally proved in `(0, 1)`, independent of
    /// `phi` and `theta`).
    pub rho_expr: CompiledScalarExpr,
    /// Direct unconstrained logit coordinate when `rho_expr == Sigmoid(Slot(k))` (enables exact
    /// `Beta(1/2, 1/2)` warp `rho = sin^2(pi/2 * Phi(u))`).
    pub rho_logit_coord: Option<usize>,
    /// Recognized observation likelihood (`PoissonLog` or `Gaussian`).
    pub likelihood: Bym2LikelihoodSpec,
    /// `true` iff coordinates and expressions are bound to the post-affine-peel frame.
    #[serde(default)]
    pub requires_affine_peel: bool,
}

/// Prior parameterization for an uncollapsed latent Gaussian GP / GMRF block eligible for
/// `ESS + ASIS` (`NumenomicsPPL.V010EllipticalAsis`, `pudding#189`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum EssAsisPriorParam {
    /// Centered covariance prior `f | φ ~ mv_normal(μ(φ), K(φ))` (`L(φ) = chol(K(φ))`).
    Covariance,
    /// Centered Cholesky prior `f | φ ~ mv_normal_chol(μ(φ), L(φ))` (`K(φ) = L(φ) L(φ)^T`).
    Cholesky,
}

/// Parametric covariance or Cholesky-factor kernel specification over hyperparameter
/// coordinates `φ` (`0..phi_coords.len()`) for [`EssAsisGpSpec`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum EssAsisKernelSpec {
    /// Squared-exponential (RBF) covariance:
    /// `K_{ij}(φ) = α(φ)² exp(-0.5 * sq_dist_{ij} / ℓ(φ)²) + diag_jitter_i δ_{ij}`.
    Rbf {
        /// Row-major `N × N` symmetric nonnegative squared-distance matrix (`diag == 0`).
        sq_dist: Vec<f64>,
        /// Additive diagonal jitter `diag_jitter_i >= 0` (length `N`).
        diag_jitter: Vec<f64>,
        /// Amplitude `α(φ) > 0` in `phi_coords` indexing (`0..d_phi`).
        amplitude_expr: CompiledScalarExpr,
        /// Length-scale `ℓ(φ) > 0` in `phi_coords` indexing (`0..d_phi`).
        length_scale_expr: CompiledScalarExpr,
    },
    /// Matérn-3/2 covariance:
    /// `K_{ij}(φ) = α(φ)² (1 + s) exp(-s) + diag_jitter_i δ_{ij}`, `s = √3 * dist_{ij} / ℓ(φ)`.
    Matern32 {
        /// Row-major `N × N` symmetric nonnegative Euclidean distance matrix (`diag == 0`).
        dist: Vec<f64>,
        /// Additive diagonal jitter `diag_jitter_i >= 0` (length `N`).
        diag_jitter: Vec<f64>,
        /// Amplitude `α(φ) > 0` in `phi_coords` indexing (`0..d_phi`).
        amplitude_expr: CompiledScalarExpr,
        /// Length-scale `ℓ(φ) > 0` in `phi_coords` indexing (`0..d_phi`).
        length_scale_expr: CompiledScalarExpr,
    },
    /// Matérn-5/2 covariance:
    /// `K_{ij}(φ) = α(φ)² (1 + s + s²/3) exp(-s) + diag_jitter_i δ_{ij}`, `s = √5 * dist_{ij} / ℓ(φ)`.
    Matern52 {
        /// Row-major `N × N` symmetric nonnegative Euclidean distance matrix (`diag == 0`).
        dist: Vec<f64>,
        /// Additive diagonal jitter `diag_jitter_i >= 0` (length `N`).
        diag_jitter: Vec<f64>,
        /// Amplitude `α(φ) > 0` in `phi_coords` indexing (`0..d_phi`).
        amplitude_expr: CompiledScalarExpr,
        /// Length-scale `ℓ(φ) > 0` in `phi_coords` indexing (`0..d_phi`).
        length_scale_expr: CompiledScalarExpr,
    },
    /// Scaled constant covariance or Cholesky factor:
    /// - When `is_cholesky == false`: `K(φ) = scale(φ) * base_matrix + diag_jitter * I`
    ///   (for `scale(φ) > 0`, e.g. `α(φ)² * R_0`).
    /// - When `is_cholesky == true`: `L(φ) = scale(φ) * base_matrix` (`scale(φ) > 0`,
    ///   lower-triangular `base_matrix` with positive diagonal).
    ScaledBaseMatrix {
        /// Row-major `N × N` constant base matrix (symmetric SPD or lower-triangular Cholesky).
        base_matrix: Vec<f64>,
        /// Additive diagonal jitter `diag_jitter_i >= 0` (length `N`; ignored when `is_cholesky`).
        diag_jitter: Vec<f64>,
        /// Positive scalar multiplier `scale(φ) > 0` in `phi_coords` indexing (`0..d_phi`).
        scale_expr: CompiledScalarExpr,
        /// `true` iff `base_matrix` is already a lower-triangular Cholesky factor `L_0`.
        is_cholesky: bool,
    },
}

/// Observation likelihood family `L(y | f, φ)` paired with an uncollapsed latent Gaussian
/// GP / GMRF block in [`EssAsisGpSpec`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum EssAsisLikelihoodSpec {
    /// Poisson log-rate likelihood:
    /// `y[i] ~ Poisson(exp(log_offset[i] + shift(φ) + f[i]))`.
    PoissonLog {
        /// Non-negative observed counts `y[0..N]`.
        counts: Vec<f64>,
        /// Finite constant log-exposure / offset `log_offset[0..N]`.
        log_offset: Vec<f64>,
        /// Optional scalar shift `shift(φ)` in `phi_coords` indexing (`0..d_phi`).
        linear_shift_expr: Option<CompiledScalarExpr>,
    },
    /// Bernoulli logit likelihood:
    /// `y[i] ~ BernoulliLogit(offset[i] + shift(φ) + f[i])`.
    BernoulliLogit {
        /// Observed binary outcomes `{0.0, 1.0}` of length `N`.
        y: Vec<f64>,
        /// Finite constant offsets `offset[0..N]`.
        offset: Vec<f64>,
        /// Optional scalar shift `shift(φ)` in `phi_coords` indexing (`0..d_phi`).
        linear_shift_expr: Option<CompiledScalarExpr>,
    },
    /// Binomial logit likelihood:
    /// `successes[i] ~ BinomialLogit(trials[i], offset[i] + shift(φ) + f[i])`.
    BinomialLogit {
        /// Observed successes `0 <= successes[i] <= trials[i]` (length `N`).
        successes: Vec<f64>,
        /// Trial counts `trials[i] >= 0` (length `N`).
        trials: Vec<f64>,
        /// Finite constant offsets `offset[0..N]`.
        offset: Vec<f64>,
        /// Optional scalar shift `shift(φ)` in `phi_coords` indexing (`0..d_phi`).
        linear_shift_expr: Option<CompiledScalarExpr>,
    },
    /// Student-`t` robust observation likelihood:
    /// `y[i] ~ StudentT(df(φ), offset[i] + shift(φ) + f[i], scale(φ))`.
    StudentT {
        /// Finite observed responses `y[0..N]`.
        y: Vec<f64>,
        /// Finite constant offsets `offset[0..N]`.
        offset: Vec<f64>,
        /// Degrees of freedom `df(φ) > 0` in `phi_coords` indexing (`0..d_phi`).
        df_expr: CompiledScalarExpr,
        /// Observation scale `scale(φ) > 0` in `phi_coords` indexing (`0..d_phi`).
        scale_expr: CompiledScalarExpr,
        /// Optional scalar shift `shift(φ)` in `phi_coords` indexing (`0..d_phi`).
        linear_shift_expr: Option<CompiledScalarExpr>,
    },
    /// Uncollapsed Gaussian observation likelihood (used ONLY when Gaussian GP collapse did
    /// NOT already marginalize `f`, e.g. centered GP lengthscale funnels):
    /// `y[i] ~ Normal(offset[i] + shift(φ) + f[i], scale(φ))`.
    Normal {
        /// Finite observed responses `y[0..N]`.
        y: Vec<f64>,
        /// Finite constant offsets `offset[0..N]`.
        offset: Vec<f64>,
        /// Observation scale `scale(φ) > 0` in `phi_coords` indexing (`0..d_phi`).
        scale_expr: CompiledScalarExpr,
        /// Optional scalar shift `shift(φ)` in `phi_coords` indexing (`0..d_phi`).
        linear_shift_expr: Option<CompiledScalarExpr>,
    },
}

impl EssAsisLikelihoodSpec {
    /// Returns `true` iff this likelihood is non-Gaussian (non-conjugate to the Gaussian prior).
    #[must_use]
    pub const fn is_non_gaussian(&self) -> bool {
        !matches!(self, Self::Normal { .. })
    }

    /// Returns `true` iff `log L(y | f, φ)` directly depends on `φ` (so centered `φ | f`
    /// must re-evaluate the likelihood).
    #[must_use]
    pub fn depends_on_phi(&self) -> bool {
        match self {
            Self::PoissonLog {
                linear_shift_expr, ..
            }
            | Self::BernoulliLogit {
                linear_shift_expr, ..
            }
            | Self::BinomialLogit {
                linear_shift_expr, ..
            } => linear_shift_expr
                .as_ref()
                .is_some_and(|e| !e.deps.is_empty()),
            Self::StudentT {
                df_expr,
                scale_expr,
                linear_shift_expr,
                ..
            } => {
                !df_expr.deps.is_empty()
                    || !scale_expr.deps.is_empty()
                    || linear_shift_expr
                        .as_ref()
                        .is_some_and(|e| !e.deps.is_empty())
            }
            Self::Normal {
                scale_expr,
                linear_shift_expr,
                ..
            } => {
                !scale_expr.deps.is_empty()
                    || linear_shift_expr
                        .as_ref()
                        .is_some_and(|e| !e.deps.is_empty())
            }
        }
    }
}

/// Structural provenance of an [`EssAsisGpSpec`], gating whether density replacement
/// (`EssAsisSpecModel`) is permitted during Cascade Layer-2 `ESS + ASIS`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EssAsisProvenance {
    /// Externally supplied, manually constructed, or deserialized without compiler structural
    /// verification. Local probe checks alone cannot rule out extra potentials outside probe
    /// support, so unverified specs are NEVER permitted to replace the outer target density.
    #[default]
    Unverified,
    /// Structurally extracted directly from the exact compiled model IR by a trusted compiler
    /// lift (e.g. `numenomics-passes::runtime::model_graph::build_model_graph`), proving
    /// complete factor coverage (unique Gaussian latent prior + unique observed likelihood +
    /// compiled non-opaque `phi_prior_graph` + zero modifiers).
    CompilerVerified,
}

/// Structural specification for an uncollapsed latent-Gaussian GP / GMRF block eligible for
/// Cascade Layer-2 `ESS + ASIS` (`C3-A3`: standard adaptive Elliptical Slice Sampling on
/// `f | φ, y` + centered/non-centered ASIS interweaving + warmup-only Vihola RAM on `φ`,
/// formally verified in `NumenomicsPPL.V010EllipticalAsis` (`pudding#189`) and
/// `NumenomicsPPL.V010OmelyanSymplectic` (`pudding#195`)).
///
/// All fields are private and exposed strictly via read-only getters so external crates
/// cannot mutate `likelihood`, `kernel`, `phi_prior_graph`, or `mean_exprs` after
/// structural verification:
///
/// ```compile_fail
/// use numenomics_ir::{EssAsisGpSpec, CompiledScalarExpr, graph::Expr};
/// fn mutate(spec: &mut EssAsisGpSpec) {
///     spec.mean_exprs[0] = CompiledScalarExpr::from_expr(&Expr::c(0.0));
/// }
/// ```
///
/// ```compile_fail
/// use numenomics_ir::{EssAsisGpSpec, EssAsisLikelihoodSpec};
/// fn mutate_lik(spec: &mut EssAsisGpSpec, lik: EssAsisLikelihoodSpec) {
///     spec.likelihood = lik;
/// }
/// ```
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EssAsisGpSpec {
    /// Dimension `N` of the latent Gaussian field `f` (`N == latent_coords.len()`).
    n_latent: usize,
    /// Unconstrained coordinate indices of `f` (length `n_latent`).
    latent_coords: Vec<usize>,
    /// Unconstrained coordinate indices of hyperparameters `φ` (length `d_phi`).
    phi_coords: Vec<usize>,
    /// Prior parameterization (`mv_normal` covariance or `mv_normal_chol` Cholesky factor).
    prior_param: EssAsisPriorParam,
    /// Prior mean `μ_i(φ)` expressions in `phi_coords` indexing (`0..d_phi`, length `n_latent`).
    mean_exprs: Vec<CompiledScalarExpr>,
    /// Parametric covariance or Cholesky-factor kernel `K(φ)` / `L(φ)`.
    kernel: EssAsisKernelSpec,
    /// Observation likelihood `L(y | f, φ)`.
    likelihood: EssAsisLikelihoodSpec,
    /// Factor graph over `0..d_phi` encoding the exact unconstrained prior `log p(φ)`
    /// (including Pass-6 support bijector log-Jacobians).
    phi_prior_graph: FactorGraph,
    /// Optional initial unconstrained hyperparameter center `φ_0` (length `d_phi`); defaults
    /// to zeros when `None`.
    #[serde(default)]
    initial_phi: Option<Vec<f64>>,
    /// `true` iff any factor in the model carried an unsupported distribution modifier
    /// (truncation, censoring, missingness, power scaling) — causes fail-closed rejection.
    #[serde(default)]
    has_unsupported_modifiers: bool,
    /// `true` iff coordinates and expressions are bound to the post-affine-peel frame.
    #[serde(default)]
    requires_affine_peel: bool,
    /// Non-serialized structural provenance; deserialized specs always default to
    /// [`EssAsisProvenance::Unverified`].
    #[serde(skip)]
    provenance: EssAsisProvenance,
    /// Structural fingerprint of the exact [`ModelGraph`] that verified this spec.
    /// Non-serialized so deserialized or cross-graph specs never inherit verification.
    #[serde(skip)]
    graph_fingerprint: Option<u64>,
}

impl EssAsisGpSpec {
    /// Construct an externally supplied / unverified [`EssAsisGpSpec`].
    ///
    /// Carries [`EssAsisProvenance::Unverified`] and `graph_fingerprint = None`. Must pass
    /// [`ModelGraph::verify_and_attach_ess_asis_gp`] against a matching [`ModelGraph`]
    /// before density replacement is permitted.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn new_unverified(
        n_latent: usize,
        latent_coords: Vec<usize>,
        phi_coords: Vec<usize>,
        prior_param: EssAsisPriorParam,
        mean_exprs: Vec<CompiledScalarExpr>,
        kernel: EssAsisKernelSpec,
        likelihood: EssAsisLikelihoodSpec,
        phi_prior_graph: FactorGraph,
        initial_phi: Option<Vec<f64>>,
        has_unsupported_modifiers: bool,
        requires_affine_peel: bool,
    ) -> Self {
        Self {
            n_latent,
            latent_coords,
            phi_coords,
            prior_param,
            mean_exprs,
            kernel,
            likelihood,
            phi_prior_graph,
            initial_phi,
            has_unsupported_modifiers,
            requires_affine_peel,
            provenance: EssAsisProvenance::Unverified,
            graph_fingerprint: None,
        }
    }

    /// Dimension `N` of the latent Gaussian field `f`.
    #[must_use]
    pub const fn n_latent(&self) -> usize {
        self.n_latent
    }

    /// Unconstrained coordinate indices of `f`.
    #[must_use]
    pub fn latent_coords(&self) -> &[usize] {
        &self.latent_coords
    }

    /// Unconstrained coordinate indices of hyperparameters `φ`.
    #[must_use]
    pub fn phi_coords(&self) -> &[usize] {
        &self.phi_coords
    }

    /// Prior parameterization (`mv_normal` covariance or `mv_normal_chol` Cholesky factor).
    #[must_use]
    pub const fn prior_param(&self) -> EssAsisPriorParam {
        self.prior_param
    }

    /// Prior mean `μ_i(φ)` scalar expression tapes in `0..d_phi` indexing.
    #[must_use]
    pub fn mean_exprs(&self) -> &[CompiledScalarExpr] {
        &self.mean_exprs
    }

    /// Parametric covariance or Cholesky-factor kernel `K(φ)` / `L(φ)`.
    #[must_use]
    pub const fn kernel(&self) -> &EssAsisKernelSpec {
        &self.kernel
    }

    /// Observation likelihood `L(y | f, φ)`.
    #[must_use]
    pub const fn likelihood(&self) -> &EssAsisLikelihoodSpec {
        &self.likelihood
    }

    /// Factor graph over `0..d_phi` encoding the exact unconstrained prior `log p(φ)`.
    #[must_use]
    pub const fn phi_prior_graph(&self) -> &FactorGraph {
        &self.phi_prior_graph
    }

    /// Optional initial unconstrained hyperparameter center `φ_0`.
    #[must_use]
    pub fn initial_phi(&self) -> Option<&[f64]> {
        self.initial_phi.as_deref()
    }

    /// `true` iff the model carried an unsupported distribution modifier.
    #[must_use]
    pub const fn has_unsupported_modifiers(&self) -> bool {
        self.has_unsupported_modifiers
    }

    /// `true` iff coordinates and expressions are bound to the post-affine-peel frame.
    #[must_use]
    pub const fn requires_affine_peel(&self) -> bool {
        self.requires_affine_peel
    }

    /// Structural provenance of this specification.
    #[must_use]
    pub const fn provenance(&self) -> EssAsisProvenance {
        self.provenance
    }

    /// Returns `true` iff this specification carries [`EssAsisProvenance::CompilerVerified`]
    /// bound to a [`ModelGraph`] structural fingerprint.
    #[must_use]
    pub const fn is_compiler_verified(&self) -> bool {
        matches!(self.provenance, EssAsisProvenance::CompilerVerified)
            && self.graph_fingerprint.is_some()
    }

    /// Structural fingerprint of the [`ModelGraph`] that verified this specification, if any.
    #[must_use]
    pub const fn graph_fingerprint(&self) -> Option<u64> {
        self.graph_fingerprint
    }

    /// Verify that `latent_coords` and `phi_coords` form a disjoint, complete partition of
    /// `0..total_dim` and that `mean_exprs.len() == n_latent`.
    #[must_use]
    pub fn is_valid_partition(&self, total_dim: usize) -> bool {
        if self.latent_coords.len() != self.n_latent
            || self.mean_exprs.len() != self.n_latent
            || self.n_latent.checked_add(self.phi_coords.len()) != Some(total_dim)
        {
            return false;
        }
        let mut seen = vec![false; total_dim];
        for &idx in self.latent_coords.iter().chain(self.phi_coords.iter()) {
            if idx >= total_dim || seen[idx] {
                return false;
            }
            seen[idx] = true;
        }
        seen.iter().all(|&s| s)
    }

    /// Validate EVERY scalar expression tape in `mean_exprs`, `kernel`, and `likelihood`
    /// against `d_phi = self.phi_coords.len()`, ensuring no out-of-bounds slot index,
    /// invalid tape root, malformed operand reference, or `Hole` node can panic during
    /// evaluation.
    #[must_use]
    pub fn validate_expr_tapes(&self) -> bool {
        let d_phi = self.phi_coords.len();
        if self.mean_exprs.len() != self.n_latent {
            return false;
        }
        if !self.mean_exprs.iter().all(|e| e.validate_slots(d_phi)) {
            return false;
        }
        let kernel_ok = match &self.kernel {
            EssAsisKernelSpec::Rbf {
                amplitude_expr,
                length_scale_expr,
                ..
            }
            | EssAsisKernelSpec::Matern32 {
                amplitude_expr,
                length_scale_expr,
                ..
            }
            | EssAsisKernelSpec::Matern52 {
                amplitude_expr,
                length_scale_expr,
                ..
            } => amplitude_expr.validate_slots(d_phi) && length_scale_expr.validate_slots(d_phi),
            EssAsisKernelSpec::ScaledBaseMatrix { scale_expr, .. } => {
                scale_expr.validate_slots(d_phi)
            }
        };
        if !kernel_ok {
            return false;
        }
        match &self.likelihood {
            EssAsisLikelihoodSpec::PoissonLog {
                linear_shift_expr, ..
            }
            | EssAsisLikelihoodSpec::BernoulliLogit {
                linear_shift_expr, ..
            }
            | EssAsisLikelihoodSpec::BinomialLogit {
                linear_shift_expr, ..
            } => linear_shift_expr
                .as_ref()
                .is_none_or(|e| e.validate_slots(d_phi)),
            EssAsisLikelihoodSpec::StudentT {
                df_expr,
                scale_expr,
                linear_shift_expr,
                ..
            } => {
                df_expr.validate_slots(d_phi)
                    && scale_expr.validate_slots(d_phi)
                    && linear_shift_expr
                        .as_ref()
                        .is_none_or(|e| e.validate_slots(d_phi))
            }
            EssAsisLikelihoodSpec::Normal {
                scale_expr,
                linear_shift_expr,
                ..
            } => {
                scale_expr.validate_slots(d_phi)
                    && linear_shift_expr
                        .as_ref()
                        .is_none_or(|e| e.validate_slots(d_phi))
            }
        }
    }
}

/// Provenance of the compiled density available to audit a [`ModelGraph`] against an oracle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DensityAuditProvenance {
    /// Compiled directly from [`ModelGraph::graph`]: certifying/auditing it genuinely
    /// cross-checks the lifted `FactorGraph` (and its extracted structural certificates)
    /// against the oracle.
    DirectFromGraph,
    /// Compiled from an independent source-level lift distinct from [`ModelGraph::graph`]
    /// (e.g., Stan MIR -> `CompiledDensity` audited against `BridgeStan` C++, or a peeled
    /// `u`-space lowering audited against a `z`-space oracle). Certifies the compiled density
    /// (and [`ModelGraph::affine_peel`] when peeled), but does NOT directly verify
    /// [`ModelGraph::graph`]'s structural certificates.
    IndependentSourceLift,
    /// No independent compiled density is available for audit (e.g., [`ModelGraph::graph`]
    /// contains opaque leaves or fails direct compilation, or `graph` is in peeled coordinates
    /// without an independent unpeeled source density). Audit is explicitly unverified rather
    /// than tautologically self-checking a clone of the oracle's own density.
    Unverified,
}

/// PPL-agnostic structural model graph consumed by Cascade Layer-2 passes.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelGraph {
    /// Unconstrained parameter dimension.
    pub dim: usize,
    /// Origin PPL identifier (e.g. `"stan"`, `"pymc"`, `"manual"`).
    pub source_ppl: String,
    /// Structural lifting level achieved.
    pub lift_level: LiftLevel,
    /// Leading affine reparameterization `u = A * z + b` peeled by Pass 0, if any.
    pub affine_peel: Option<AffinePeel>,
    /// `true` iff this graph's structural certificates (`funnel_edges`, `schur_blocks`)
    /// are defined in the post-affine-peel frame `u` and must be invalidated if peeling is
    /// disabled or rejected at runtime.
    #[serde(default)]
    pub requires_affine_peel: bool,
    /// Certified structural funnel edges in strict topological order (Kahn's algorithm).
    pub funnel_edges: Vec<StructuralFunnelEdge>,
    /// Astra §2.1 certified Schur elimination blocks.
    pub schur_blocks: Vec<CertifiedSchurBlock>,
    /// Certified Woodbury low-rank conditionally Gaussian regression blocks (`N < P <= 256`).
    #[serde(default)]
    pub woodbury_blocks: Vec<WoodburyLinearBlock>,
    /// Candidate exact uncollapsed-GP marginal collapse specification, if recognized.
    #[serde(default)]
    pub uncollapsed_gp: Option<UncollapsedGpSpec>,
    /// Candidate tridiagonal sparse-Gaussian transport for AR(1) stochastic-volatility latents,
    /// if recognized.
    #[serde(default)]
    pub sv_tridiag_transport: Option<SvTridiagTransportSpec>,
    /// Candidate Lean-backed `guarded` semi-BYM2 spatial transport, if recognized.
    #[serde(default)]
    pub bym2_guarded_transport: Option<Bym2GuardedTransportSpec>,
    /// Candidate uncollapsed latent-Gaussian GP / GMRF block eligible for Layer-2 `ESS + ASIS`
    /// (`NumenomicsPPL.V010EllipticalAsis`, `V010OmelyanSymplectic`), if recognized.
    ///
    /// Sealed private field (read-only via [`Self::ess_asis_gp`]) so external callers cannot
    /// transplant a verified spec onto a mismatched [`ModelGraph`].
    #[serde(default)]
    ess_asis_gp: Option<EssAsisGpSpec>,
    /// `true` if `log_sum_exp` or `log_mix` appeared in the model body.
    pub has_log_sum_exp: bool,
    /// Number of hoistable `LinearGaussian` linear predictors in the graph.
    pub hoisted_linear_predictors: usize,
    /// Underlying typed factor graph.
    pub graph: FactorGraph,
    /// Lazily cached direct compilation outcome of [`Self::graph`] for unpeeled density
    /// evaluation and audit. Deferred via [`OnceLock`] so constructing a [`ModelGraph`]
    /// skips `CompiledDensity::compile` unless the unpeeled density is actually requested.
    #[serde(skip)]
    graph_compiled_density: Arc<OnceLock<Result<CompiledDensity, String>>>,
    /// Lazily compiled density from the model source, where [`Self::graph`] is not the
    /// complete density in the original coordinates.
    #[serde(skip)]
    source_density: Option<LazySourceDensity>,
    /// Density compiled directly in post-affine-peel coordinates `u = A * z + b`, when
    /// [`Self::affine_peel`] is `Some`.
    #[serde(skip)]
    peeled_source_density: Option<Result<CompiledDensity, String>>,
    /// `true` iff `peeled_source_density` was compiled directly from [`Self::graph`]
    /// rather than from a separate source-level lift.
    #[serde(skip)]
    peeled_density_from_graph: bool,
}

impl ModelGraph {
    /// Build a [`ModelGraph`] from `stanc3 --debug-mir` text, optional `--info` JSON,
    /// and Stan JSON data, enabling Pass 0 leading affine peeling.
    ///
    /// # Errors
    /// Returns any parse, data, or lifting error from [`crate::stan_mir::lift_stan_mir_with_options`].
    pub fn from_stan_mir(mir: &str, info: Option<&str>, data_json: &str) -> IrResult<Self> {
        let prepared = Prepared::new(mir, data_json)?;
        let lifted = prepared.lift_with_options(
            info,
            LiftOptions {
                peel_leading_affine: true,
            },
        )?;
        let mut mg = Self::from_factor_graph("stan", lifted.graph);
        mg.lift_level = lifted.report.level;
        let has_peel = lifted.affine_peel.is_some();
        mg.affine_peel = lifted.affine_peel;
        mg.requires_affine_peel = has_peel;
        mg.uncollapsed_gp = extract_uncollapsed_gp(&mg.graph, &lifted.uncollapsed_gps, has_peel);
        if has_peel {
            for e in &mut mg.funnel_edges {
                e.requires_affine_peel = true;
            }
            for b in &mut mg.schur_blocks {
                b.requires_affine_peel = true;
            }
            for wb in &mut mg.woodbury_blocks {
                wb.requires_affine_peel = true;
            }
            if let Some(sv) = &mut mg.sv_tridiag_transport {
                sv.requires_affine_peel = true;
            }
            if let Some(bym2) = &mut mg.bym2_guarded_transport {
                bym2.requires_affine_peel = true;
            }
            if let Some(ea) = &mut mg.ess_asis_gp {
                ea.requires_affine_peel = true;
            }
        }
        mg.has_log_sum_exp = lifted.report.has_log_sum_exp;
        if let Some(peel) = &mg.affine_peel {
            let graph_peeled = if compiles_well(&mg.graph) && !mg.graph.factors().is_empty() {
                CompiledDensity::compile(&mg.graph)
            } else {
                Err("graph does not compile directly".into())
            };
            mg.peeled_source_density = Some(if let Ok(density) = graph_peeled {
                mg.peeled_density_from_graph = true;
                Ok(density)
            } else {
                mg.peeled_density_from_graph = false;
                prepared.lift_density_peeled(peel)
            });
        }
        if has_peel || !compiles_well(&mg.graph) {
            mg.source_density = Some(LazySourceDensity::deferred(prepared));
        }
        Ok(mg)
    }

    /// Build a [`ModelGraph`] directly from any lifted [`FactorGraph`] with optional Pass 0
    /// leading affine peel, `has_log_sum_exp` metadata, and a lazy independently lowered
    /// peeled `u`-space density builder (PPL-agnostic entrypoint used by native `.num` and
    /// imported `.stan` frontends).
    ///
    /// **Soundness (non-tautological audit):** never accepts or substitutes a clone of the
    /// unpeeled oracle density when `graph` cannot compile on its own. When `affine_peel` is
    /// `None`, [`Self::compile_density`] compiles strictly from `graph`; if `graph` contains
    /// opaque leaves or fails direct compilation, [`Self::density_audit_provenance`] reports
    /// [`DensityAuditProvenance::Unverified`] and [`Self::compile_density`] returns `Err(...)`.
    ///
    /// When `affine_peel` is `Some`, `graph` MUST already be expressed in post-peel
    /// coordinates `u = A * z + b`; all extracted `funnel_edges`, `schur_blocks`, and
    /// `woodbury_blocks` are marked `requires_affine_peel = true`, and `peeled_source_density`
    /// is populated directly from `graph` whenever `CompiledDensity::compile(&graph)` succeeds
    /// (yielding [`DensityAuditProvenance::DirectFromGraph`] regardless of tape size heuristic),
    /// lazily invoking `build_peeled_source_density` (yielding
    /// [`DensityAuditProvenance::IndependentSourceLift`]) only when `graph` cannot compile on
    /// its own.
    #[must_use]
    pub fn from_lifted_factor_graph(
        source_ppl: impl Into<String>,
        graph: FactorGraph,
        affine_peel: Option<AffinePeel>,
        has_log_sum_exp: bool,
        build_peeled_source_density: impl FnOnce() -> Option<CompiledDensity>,
    ) -> Self {
        let mut mg = Self::from_factor_graph(source_ppl, graph);
        let has_peel = affine_peel.is_some();
        mg.affine_peel = affine_peel;
        mg.requires_affine_peel = has_peel;
        if has_peel {
            for e in &mut mg.funnel_edges {
                e.requires_affine_peel = true;
            }
            for b in &mut mg.schur_blocks {
                b.requires_affine_peel = true;
            }
            for wb in &mut mg.woodbury_blocks {
                wb.requires_affine_peel = true;
            }
            if let Some(sv) = &mut mg.sv_tridiag_transport {
                sv.requires_affine_peel = true;
            }
            if let Some(bym2) = &mut mg.bym2_guarded_transport {
                bym2.requires_affine_peel = true;
            }
            if let Some(ea) = &mut mg.ess_asis_gp {
                ea.requires_affine_peel = true;
            }
        }
        mg.has_log_sum_exp = has_log_sum_exp;
        if has_peel {
            // Determine direct provenance by whether `mg.graph` actually compiles cleanly,
            // NOT by the `MAX_NODES_PER_FACTOR` size heuristic (e.g. `friends_dyadic_network`
            // averages 66 nodes/factor yet compiles and certifies directly from `mg.graph`).
            let graph_peeled = if !mg.graph.factors().is_empty()
                && !mg.graph.has_opaque()
                && mg.graph.blocks().iter().all(|b| b.ty.is_elementwise())
            {
                CompiledDensity::compile(&mg.graph)
            } else {
                Err("lifted FactorGraph does not compile directly in peeled space".into())
            };
            mg.peeled_source_density = Some(if let Ok(density) = graph_peeled {
                mg.peeled_density_from_graph = true;
                Ok(density)
            } else if let Some(density) = build_peeled_source_density() {
                mg.peeled_density_from_graph = false;
                Ok(density)
            } else {
                mg.peeled_density_from_graph = false;
                Err(
                    "lifted FactorGraph cannot compile independently for peeled audit (unverified)"
                        .into(),
                )
            });
        }
        // When `has_peel` is false, leave `mg.graph_compiled_density` uninitialized so
        // `compile_density()` compiles strictly from `mg.graph` lazily on first demand
        // (via `OnceLock`) without any oracle-cloning fallback.
        mg
    }

    /// Build a [`ModelGraph`] directly from any [`FactorGraph`] (PPL-agnostic entrypoint).
    #[must_use]
    pub fn from_factor_graph(source_ppl: impl Into<String>, graph: FactorGraph) -> Self {
        let dim = graph.dim();
        let lift_level = if graph.has_opaque() {
            LiftLevel::L1
        } else {
            LiftLevel::L2
        };
        let funnel_edges = extract_funnel_edges(&graph);
        let schur_blocks = extract_certified_schur_blocks(&graph);
        let woodbury_blocks = extract_woodbury_blocks(&graph);
        let hoisted_linear_predictors = graph
            .factors()
            .iter()
            .filter(|f| matches!(&f.kind, FactorKind::LinearGaussian(lg) if lg.hoistable()))
            .count();
        Self {
            dim,
            source_ppl: source_ppl.into(),
            lift_level,
            affine_peel: None,
            requires_affine_peel: false,
            funnel_edges,
            schur_blocks,
            woodbury_blocks,
            uncollapsed_gp: None,
            sv_tridiag_transport: None,
            bym2_guarded_transport: None,
            ess_asis_gp: None,
            has_log_sum_exp: false,
            hoisted_linear_predictors,
            graph,
            graph_compiled_density: Arc::new(OnceLock::new()),
            source_density: None,
            peeled_source_density: None,
            peeled_density_from_graph: false,
        }
    }

    /// Attach a separately compiled source density override (distinct from [`Self::graph`]).
    #[must_use]
    pub fn with_source_density(mut self, density: CompiledDensity) -> Self {
        self.source_density = Some(LazySourceDensity::precompiled(density));
        self
    }

    /// Return a clone retaining only [`Self::affine_peel`] (with all unverified
    /// [`Self::graph`]-derived structural certificates cleared).
    ///
    /// Used when an independent peeled density passed oracle certification (certifying
    /// `affine_peel`), while `graph` itself was not directly compiled and therefore its
    /// `funnel_edges`, `schur_blocks`, `woodbury_blocks`, and `uncollapsed_gp` must not
    /// activate under strict lift certification.
    #[must_use]
    pub fn peel_only_clone(&self) -> Self {
        let mut stripped = self.clone();
        stripped.funnel_edges.clear();
        stripped.schur_blocks.clear();
        stripped.woodbury_blocks.clear();
        stripped.uncollapsed_gp = None;
        stripped.sv_tridiag_transport = None;
        stripped.bym2_guarded_transport = None;
        stripped.ess_asis_gp = None;
        stripped
    }

    /// Return a clone retaining ONLY certified global diffeomorphism transports
    /// ([`Self::sv_tridiag_transport`] and/or [`Self::bym2_guarded_transport`]), with all
    /// graph-derived collapse/peel/funnel/density-replacement certificates stripped.
    ///
    /// Safe under `require_certified_lift` when `graph` contains opaque leaves because
    /// global diffeomorphism transports wrap the exact oracle target rather than replacing
    /// its log-density. Never retains [`Self::ess_asis_gp`] (which replaces density evaluation).
    #[must_use]
    pub fn global_transport_only_clone(&self) -> Option<Self> {
        if self.requires_affine_peel {
            return None;
        }
        let sv = self
            .sv_tridiag_transport
            .as_ref()
            .filter(|s| !s.requires_affine_peel)
            .cloned();
        let bym2 = self
            .bym2_guarded_transport
            .as_ref()
            .filter(|b| !b.requires_affine_peel)
            .cloned();
        if sv.is_none() && bym2.is_none() {
            return None;
        }
        let mut stripped = self.clone();
        stripped.affine_peel = None;
        stripped.requires_affine_peel = false;
        stripped.funnel_edges.clear();
        stripped.schur_blocks.clear();
        stripped.woodbury_blocks.clear();
        stripped.uncollapsed_gp = None;
        stripped.sv_tridiag_transport = sv;
        stripped.bym2_guarded_transport = bym2;
        stripped.ess_asis_gp = None;
        Some(stripped)
    }

    /// Read-only access to the attached [`EssAsisGpSpec`], if any.
    ///
    /// The field is private so external callers cannot overwrite or cross-attach a verified
    /// spec onto a different [`ModelGraph`]:
    ///
    /// ```compile_fail
    /// use numenomics_ir::{EssAsisGpSpec, ModelGraph};
    /// fn hijack(mg: &mut ModelGraph, spec: EssAsisGpSpec) {
    ///     mg.ess_asis_gp = Some(spec);
    /// }
    /// ```
    #[must_use]
    pub const fn ess_asis_gp(&self) -> Option<&EssAsisGpSpec> {
        self.ess_asis_gp.as_ref()
    }

    /// Remove any attached [`EssAsisGpSpec`].
    pub fn clear_ess_asis_gp(&mut self) {
        self.ess_asis_gp = None;
    }

    /// Attach an unverified [`EssAsisGpSpec`] (always resetting provenance to
    /// [`EssAsisProvenance::Unverified`] and clearing its graph fingerprint).
    pub fn attach_unverified_ess_asis_gp(&mut self, mut spec: EssAsisGpSpec) {
        spec.provenance = EssAsisProvenance::Unverified;
        spec.graph_fingerprint = None;
        self.ess_asis_gp = Some(spec);
    }

    /// Deterministic 64-bit content-only structural fingerprint of this [`ModelGraph`]'s
    /// coordinate space, peel/collapse flags, variable blocks (including `VarBlock.ty`), plates,
    /// and exact `FactorGraph` factor list (including full immutable content hashes of
    /// [`FactorKind::CompiledOpaque`] sub-densities — zero pointer-address hashing).
    ///
    /// Uses exhaustive destructuring on [`ModelGraph`], [`AffinePeel`], [`VarBlock`],
    /// [`VarType`], [`SupportConstraint`], [`Plate`], [`FactorNode`], [`FactorKind`],
    /// [`OpaqueLeafSpec`], and [`CompiledOpaqueSpec`] so adding any future field causes a compile
    /// error unless explicitly accounted for. Any post-verification mutation of `self.graph`,
    /// `self.dim`, `self.affine_peel`, `self.requires_affine_peel`, `self.uncollapsed_gp`,
    /// `VarBlock.ty`, or any factor payload immediately changes this fingerprint and invalidates
    /// [`Self::has_verified_ess_asis_gp`].
    ///
    /// Note: external [`FactorKind::OpaqueLeaf`] callbacks (`Arc<dyn OpaqueDensity>`) cannot be
    /// content-fingerprinted (they could carry interior mutability) and are therefore
    /// unconditionally rejected by [`Self::verify_and_attach_ess_asis_gp`] and
    /// [`Self::has_verified_ess_asis_gp`].
    #[must_use]
    pub fn structural_fingerprint(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        let mix_u64 = |h: &mut u64, v: u64| {
            *h ^= v;
            *h = h.wrapping_mul(0x0100_0000_01b3);
        };
        let mix_bytes = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= u64::from(b);
                *h = h.wrapping_mul(0x0100_0000_01b3);
            }
            mix_u64(h, 0xff);
        };

        // Exhaustive destructuring: adding any field to `ModelGraph` fails compilation until
        // explicitly audited here.
        let Self {
            dim,
            source_ppl: _,
            lift_level: _,
            affine_peel,
            requires_affine_peel,
            funnel_edges: _,
            schur_blocks: _,
            woodbury_blocks: _,
            uncollapsed_gp,
            sv_tridiag_transport: _,
            bym2_guarded_transport: _,
            ess_asis_gp: _,
            has_log_sum_exp,
            hoisted_linear_predictors: _,
            graph,
            graph_compiled_density: _,
            source_density,
            peeled_source_density,
            peeled_density_from_graph,
        } = self;

        mix_u64(&mut h, *dim as u64);
        mix_u64(&mut h, u64::from(*requires_affine_peel));
        mix_u64(&mut h, u64::from(uncollapsed_gp.is_some()));
        mix_u64(&mut h, u64::from(*has_log_sum_exp));
        mix_u64(&mut h, u64::from(source_density.is_some()));
        mix_u64(&mut h, u64::from(peeled_source_density.is_some()));
        mix_u64(&mut h, u64::from(*peeled_density_from_graph));

        match affine_peel {
            None => mix_u64(&mut h, 0),
            Some(peel) => {
                mix_u64(&mut h, 1);
                let AffinePeel {
                    dim: p_dim,
                    matrix_a,
                    matrix_a_inv,
                    shift_b,
                    log_abs_det_a,
                    peeled_var,
                } = peel;
                mix_u64(&mut h, *p_dim as u64);
                mix_u64(&mut h, matrix_a.len() as u64);
                for &v in matrix_a {
                    mix_u64(&mut h, v.to_bits());
                }
                mix_u64(&mut h, matrix_a_inv.len() as u64);
                for &v in matrix_a_inv {
                    mix_u64(&mut h, v.to_bits());
                }
                mix_u64(&mut h, shift_b.len() as u64);
                for &v in shift_b {
                    mix_u64(&mut h, v.to_bits());
                }
                mix_u64(&mut h, log_abs_det_a.to_bits());
                mix_bytes(&mut h, peeled_var.as_bytes());
            }
        }

        mix_u64(&mut h, graph.dim() as u64);
        mix_u64(&mut h, graph.blocks().len() as u64);
        for b in graph.blocks() {
            let VarBlock {
                name,
                ty,
                shape,
                con_offset,
                con_dim,
                unc_offset,
                unc_dim,
                disc_offset,
                replicated,
                labels,
            } = b;
            mix_bytes(&mut h, name.as_bytes());
            match ty {
                VarType::Continuous => mix_u64(&mut h, 1),
                VarType::Constrained(c) => {
                    mix_u64(&mut h, 2);
                    match c {
                        SupportConstraint::LowerBound(lo) => {
                            mix_u64(&mut h, 1);
                            mix_u64(&mut h, lo.to_bits());
                        }
                        SupportConstraint::UpperBound(hi) => {
                            mix_u64(&mut h, 2);
                            mix_u64(&mut h, hi.to_bits());
                        }
                        SupportConstraint::Bounded { lo, hi } => {
                            mix_u64(&mut h, 3);
                            mix_u64(&mut h, lo.to_bits());
                            mix_u64(&mut h, hi.to_bits());
                        }
                        SupportConstraint::Ordered => mix_u64(&mut h, 4),
                        SupportConstraint::Simplex => mix_u64(&mut h, 5),
                    }
                }
                VarType::Ordinal { lo, hi } => {
                    mix_u64(&mut h, 3);
                    mix_u64(&mut h, (*lo).cast_unsigned());
                    mix_u64(&mut h, (*hi).cast_unsigned());
                }
                VarType::Categorical { k } => {
                    mix_u64(&mut h, 4);
                    mix_u64(&mut h, *k as u64);
                }
                VarType::DiracAtom { slab_scale } => {
                    mix_u64(&mut h, 5);
                    mix_u64(&mut h, slab_scale.to_bits());
                }
            }
            mix_u64(&mut h, *con_offset as u64);
            mix_u64(&mut h, *con_dim as u64);
            mix_u64(&mut h, *unc_offset as u64);
            mix_u64(&mut h, *unc_dim as u64);
            mix_u64(&mut h, disc_offset.map_or(u64::MAX, |o| o as u64));
            mix_u64(&mut h, u64::from(*replicated));
            mix_u64(&mut h, shape.len() as u64);
            for &s in shape {
                mix_u64(&mut h, s as u64);
            }
            mix_u64(&mut h, labels.len() as u64);
            for lbl in labels {
                mix_bytes(&mut h, lbl.as_bytes());
            }
        }

        mix_u64(&mut h, graph.plates().len() as u64);
        for p in graph.plates() {
            let Plate {
                id,
                count,
                local_vars,
                shared_vars,
                instance_factors,
            } = p;
            mix_u64(&mut h, *id as u64);
            mix_u64(&mut h, *count as u64);
            mix_u64(&mut h, local_vars.len() as u64);
            for lv in local_vars {
                mix_u64(&mut h, lv.len() as u64);
                for &v in lv {
                    mix_u64(&mut h, v as u64);
                }
            }
            mix_u64(&mut h, shared_vars.len() as u64);
            for &v in shared_vars {
                mix_u64(&mut h, v as u64);
            }
            mix_u64(&mut h, instance_factors.len() as u64);
            for ifs in instance_factors {
                mix_u64(&mut h, ifs.len() as u64);
                for &fi in ifs {
                    mix_u64(&mut h, fi as u64);
                }
            }
        }

        mix_u64(&mut h, graph.factors().len() as u64);
        for f in graph.factors() {
            let FactorNode {
                label,
                kind,
                tape,
                args,
                slots,
                scope,
            } = f;
            mix_bytes(&mut h, label.as_bytes());
            mix_bytes(&mut h, kind.name().as_bytes());
            match kind {
                FactorKind::Normal
                | FactorKind::StdNormal
                | FactorKind::StudentT
                | FactorKind::Gamma
                | FactorKind::Beta
                | FactorKind::Cauchy
                | FactorKind::LogNormal
                | FactorKind::InvGamma
                | FactorKind::Exponential
                | FactorKind::Expression => mix_u64(&mut h, 0),
                FactorKind::OpaqueLeaf(op) => {
                    let OpaqueLeafSpec {
                        name: op_name,
                        handle,
                    } = op;
                    mix_u64(&mut h, 1);
                    mix_bytes(&mut h, op_name.as_bytes());
                    // External `Arc<dyn OpaqueDensity>` callbacks cannot be content-hashed
                    // (and are strictly rejected by `verify_and_attach_ess_asis_gp` /
                    // `has_verified_ess_asis_gp`); never hash pointer addresses.
                    mix_u64(&mut h, u64::from(handle.is_some()));
                }
                FactorKind::CompiledOpaque(op) => {
                    mix_u64(&mut h, 12);
                    mix_bytes(&mut h, op.name.as_bytes());
                    match op.eval() {
                        None => mix_u64(&mut h, 0),
                        Some(ev) => {
                            mix_u64(&mut h, 1);
                            mix_u64(&mut h, ev.structural_fingerprint());
                        }
                    }
                }
                FactorKind::Poisson { k } => {
                    mix_u64(&mut h, 2);
                    mix_u64(&mut h, *k);
                }
                FactorKind::PoissonLog { k } => {
                    mix_u64(&mut h, 13);
                    mix_u64(&mut h, *k);
                }
                FactorKind::BernoulliLogit { y } => {
                    mix_u64(&mut h, 3);
                    mix_u64(&mut h, u64::from(*y));
                }
                FactorKind::OrderedLogistic { k, n_cat }
                | FactorKind::OrderedProbit { k, n_cat }
                | FactorKind::Categorical { k, n_cat }
                | FactorKind::CategoricalLogit { k, n_cat } => {
                    mix_u64(&mut h, 4);
                    mix_u64(&mut h, *k as u64);
                    mix_u64(&mut h, *n_cat as u64);
                }
                FactorKind::Multinomial { counts } | FactorKind::MultinomialLogit { counts } => {
                    mix_u64(&mut h, 5);
                    mix_u64(&mut h, counts.len() as u64);
                    for &c in counts {
                        mix_u64(&mut h, c);
                    }
                }
                FactorKind::Binomial { y, n } | FactorKind::BinomialLogit { y, n } => {
                    mix_u64(&mut h, 6);
                    mix_u64(&mut h, *y);
                    mix_u64(&mut h, *n);
                }
                FactorKind::WienerFirstPassage { rt, boundary } => {
                    mix_u64(&mut h, 7);
                    mix_u64(&mut h, rt.to_bits());
                    mix_u64(&mut h, *boundary as u64);
                }
                FactorKind::WienerSurvival { rt } => {
                    mix_u64(&mut h, 8);
                    mix_u64(&mut h, rt.to_bits());
                }
                FactorKind::LogBarrier { n } => {
                    mix_u64(&mut h, 9);
                    mix_u64(&mut h, n.to_bits());
                }
                FactorKind::SelectExpression { cmp } => {
                    mix_u64(&mut h, 10);
                    mix_u64(&mut h, *cmp as u64);
                }
                FactorKind::CondBranchExpression(spec) => {
                    let crate::graph::CondBranchFactorSpec {
                        cmp,
                        scale,
                        n_captured,
                        then_tape,
                        then_root,
                        else_tape,
                        else_root,
                    } = spec.as_ref();
                    mix_u64(&mut h, 14);
                    mix_u64(&mut h, *cmp as u64);
                    mix_u64(&mut h, scale.to_bits());
                    mix_u64(&mut h, *n_captured as u64);
                    mix_u64(&mut h, u64::from(*then_root));
                    mix_u64(&mut h, u64::from(*else_root));
                    for sub_tape in [then_tape, else_tape] {
                        mix_u64(&mut h, sub_tape.nodes.len() as u64);
                        for node in &sub_tape.nodes {
                            match *node {
                                TNode::Const(c) => {
                                    mix_u64(&mut h, 1);
                                    mix_u64(&mut h, c.to_bits());
                                }
                                TNode::Slot(s) => {
                                    mix_u64(&mut h, 2);
                                    mix_u64(&mut h, s as u64);
                                }
                                TNode::Hole => mix_u64(&mut h, 3),
                                TNode::Un(op, a) => {
                                    mix_u64(&mut h, 4);
                                    let mut oh = FastHasher::default();
                                    std::hash::Hash::hash(&op, &mut oh);
                                    mix_u64(&mut h, oh.finish());
                                    mix_u64(&mut h, u64::from(a));
                                }
                                TNode::Bin(op, a, b) => {
                                    mix_u64(&mut h, 5);
                                    let mut oh = FastHasher::default();
                                    std::hash::Hash::hash(&op, &mut oh);
                                    mix_u64(&mut h, oh.finish());
                                    mix_u64(&mut h, u64::from(a));
                                    mix_u64(&mut h, u64::from(b));
                                }
                            }
                        }
                    }
                }
                FactorKind::AggregatedCell(_)
                | FactorKind::LinearGaussian(_)
                | FactorKind::MultiNormalPrec(_)
                | FactorKind::FiniteDiscreteTable(_)
                | FactorKind::GaussianMarginal(_)
                | FactorKind::DiscreteMarginal(_)
                | FactorKind::OrderedPrefixMarginal(_) => {
                    mix_u64(&mut h, 11);
                    if let Ok(bytes) = serde_json::to_vec(kind) {
                        mix_bytes(&mut h, &bytes);
                    }
                }
            }
            mix_u64(&mut h, slots.len() as u64);
            for &s in slots {
                mix_u64(&mut h, s as u64);
            }
            mix_u64(&mut h, scope.len() as u64);
            for &s in scope {
                mix_u64(&mut h, s as u64);
            }
            mix_u64(&mut h, args.len() as u64);
            for &a in args {
                mix_u64(&mut h, u64::from(a));
            }
            mix_u64(&mut h, tape.nodes.len() as u64);
            for node in &tape.nodes {
                match *node {
                    TNode::Const(c) => {
                        mix_u64(&mut h, 1);
                        mix_u64(&mut h, c.to_bits());
                    }
                    TNode::Slot(s) => {
                        mix_u64(&mut h, 2);
                        mix_u64(&mut h, s as u64);
                    }
                    TNode::Hole => mix_u64(&mut h, 3),
                    TNode::Un(op, a) => {
                        mix_u64(&mut h, 4);
                        let mut oh = FastHasher::default();
                        std::hash::Hash::hash(&op, &mut oh);
                        mix_u64(&mut h, oh.finish());
                        mix_u64(&mut h, u64::from(a));
                    }
                    TNode::Bin(op, a, b) => {
                        mix_u64(&mut h, 5);
                        let mut oh = FastHasher::default();
                        std::hash::Hash::hash(&op, &mut oh);
                        mix_u64(&mut h, oh.finish());
                        mix_u64(&mut h, u64::from(a));
                        mix_u64(&mut h, u64::from(b));
                    }
                }
            }
        }
        h
    }

    /// Returns `true` iff this [`ModelGraph`] carries an [`EssAsisGpSpec`] with
    /// [`EssAsisProvenance::CompilerVerified`] whose bound structural fingerprint still
    /// matches [`Self::structural_fingerprint`], is unpeeled & uncollapsed, and contains
    /// zero external [`FactorKind::OpaqueLeaf`] callbacks.
    #[must_use]
    pub fn has_verified_ess_asis_gp(&self) -> bool {
        self.affine_peel.is_none()
            && !self.requires_affine_peel
            && self.uncollapsed_gp.is_none()
            && !self
                .graph
                .factors()
                .iter()
                .any(|f| matches!(f.kind, FactorKind::OpaqueLeaf(_)))
            && self.ess_asis_gp.as_ref().is_some_and(|spec| {
                spec.is_compiler_verified()
                    && !spec.requires_affine_peel
                    && spec.graph_fingerprint == Some(self.structural_fingerprint())
            })
    }

    /// Structurally AND semantically verify a candidate [`EssAsisGpSpec`] against `self.graph`
    /// and attach it bound to [`Self::structural_fingerprint`]:
    /// 1. Rejects peeled (`affine_peel.is_some()` / `requires_affine_peel`), collapsed
    ///    (`uncollapsed_gp.is_some()`), empty, modifier-bearing, or external-callback-bearing
    ///    graphs (ANY [`FactorKind::OpaqueLeaf`] is unconditionally rejected so external
    ///    `dyn OpaqueDensity` callbacks with potential interior mutability can never enter a
    ///    verified ESS+ASIS graph).
    /// 2. Verifies valid coordinate partition, expression tape slot/root bounds, and bit-for-bit
    ///    `phi_prior_graph` parity against every non-latent factor of `self.graph`.
    /// 3. Verifies exclusive structural coverage of latent-touching factors: exactly one pure
    ///    immutable [`FactorKind::CompiledOpaque`] GP prior (`mv_normal` or `mv_normal_chol`)
    ///    owned by `numenomics-ir`, plus exact observation likelihood factors (`PoissonLog`,
    ///    `BernoulliLogit`, `BinomialLogit`, `StudentT`, `Normal`, etc.) verifying observation
    ///    constants (`k`, `y`, `n`), with zero extra potentials.
    /// 4. Verifies exact **multi-scale numerical equivalence** (offset-independent centered
    ///    tolerance `1e-9`) between `spec`'s joint density and `self.graph`'s direct evaluation
    ///    (compiled non-opaque factors + immutable [`CompiledSubDensity`] evaluators + block
    ///    bijector Jacobians) across small (`|f| <= 0.45`), medium (`|f| ~ 2.5`), wide
    ///    (`|f| ~ 12.0`), and per-coordinate probes.
    ///
    /// # Errors
    /// Returns a human-readable structural or semantic rejection reason if ANY check fails;
    /// `self.ess_asis_gp` is left untouched on error.
    pub fn verify_and_attach_ess_asis_gp(&mut self, mut spec: EssAsisGpSpec) -> Result<(), String> {
        if self.affine_peel.is_some() || self.requires_affine_peel || spec.requires_affine_peel {
            return Err(
                "ESS+ASIS requires an unpeeled ModelGraph (affine_peel must be None)".into(),
            );
        }
        if self.uncollapsed_gp.is_some() {
            return Err("ModelGraph already owns a conjugate UncollapsedGpSpec".into());
        }
        if self.dim != self.graph.dim() {
            return Err(format!(
                "ModelGraph dim {} != FactorGraph dim {}",
                self.dim,
                self.graph.dim()
            ));
        }
        if self.graph.factors().is_empty() {
            return Err("FactorGraph has no factors to structurally verify".into());
        }
        if let Some(op_f) = self
            .graph
            .factors()
            .iter()
            .find(|f| matches!(f.kind, FactorKind::OpaqueLeaf(_)))
        {
            return Err(format!(
                "ModelGraph contains external OpaqueLeaf factor `{}`; verified ESS+ASIS accepts only pure immutable numenomics-ir factors",
                op_f.label
            ));
        }
        if spec.has_unsupported_modifiers {
            return Err("spec reports unsupported distribution modifiers".into());
        }
        if !spec.is_valid_partition(self.dim) {
            return Err("spec coordinates do not partition 0..dim".into());
        }
        if !spec.validate_expr_tapes() {
            return Err("spec scalar expression tapes failed slot/bounds validation".into());
        }
        let compiled_phi = CompiledDensity::compile(&spec.phi_prior_graph)
            .map_err(|e| format!("phi_prior_graph failed compilation: {e}"))?;
        if compiled_phi.dim() != spec.phi_coords.len() {
            return Err(format!(
                "phi_prior_graph dim {} != d_phi {}",
                compiled_phi.dim(),
                spec.phi_coords.len()
            ));
        }

        let latent_set: HashSet<usize> = spec.latent_coords.iter().copied().collect();
        let latent_pos: HashMap<usize, usize> = spec
            .latent_coords
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, i))
            .collect();
        let phi_pos: HashMap<usize, usize> = spec
            .phi_coords
            .iter()
            .enumerate()
            .map(|(k, &c)| (c, k))
            .collect();

        // 1. Verify ALL non-latent factors in `self.graph` match `spec.phi_prior_graph` bit-for-bit.
        let mut phi_graph_factors = Vec::new();
        let mut latent_graph_factors = Vec::new();
        for f in self.graph.factors() {
            if f.scope.iter().any(|c| latent_set.contains(c)) {
                latent_graph_factors.push(f);
            } else {
                phi_graph_factors.push(f);
            }
        }
        if phi_graph_factors.len() != spec.phi_prior_graph.factors().len() {
            return Err(format!(
                "non-latent factor count {} != phi_prior_graph factor count {}",
                phi_graph_factors.len(),
                spec.phi_prior_graph.factors().len()
            ));
        }
        for (gf, pf) in phi_graph_factors
            .iter()
            .zip(spec.phi_prior_graph.factors().iter())
        {
            if matches!(
                gf.kind,
                FactorKind::OpaqueLeaf(_) | FactorKind::CompiledOpaque(_)
            ) {
                return Err(format!(
                    "non-latent factor `{}` is opaque and cannot be verified",
                    gf.label
                ));
            }
            if gf.label != pf.label
                || gf.kind.name() != pf.kind.name()
                || gf.args.len() != pf.args.len()
            {
                return Err(format!(
                    "non-latent factor `{}` does not match phi_prior_graph factor `{}`",
                    gf.label, pf.label
                ));
            }
            for (&ga, &pa) in gf.args.iter().zip(pf.args.iter()) {
                if !tape_nodes_match_remapped(&gf.tape, ga, &pf.tape, pa, &phi_pos) {
                    return Err(format!(
                        "non-latent factor `{}` tape disagrees with phi_prior_graph",
                        gf.label
                    ));
                }
            }
        }

        // 2. Verify ALL latent-touching factors consist strictly of:
        //    - exactly ONE pure immutable `CompiledOpaque` GP prior factor (`mv_normal` or
        //      `mv_normal_chol`) with a live `CompiledSubDensity` covering all `latent_coords`,
        //      AND
        //    - exact non-opaque observation likelihood factors matching `spec.likelihood`
        //      (verifying exact observation constants `k`, `y`, `n`) covering all `latent_coords`,
        //    with ZERO external `OpaqueLeaf` callbacks and ZERO extra latent potentials.
        let expected_prior_opaque = match spec.prior_param {
            EssAsisPriorParam::Covariance => "mv_normal",
            EssAsisPriorParam::Cholesky => "mv_normal_chol",
        };
        let mut prior_count = 0_usize;
        let mut lik_covered = HashSet::with_capacity(spec.n_latent);

        for gf in latent_graph_factors {
            let touched_latent: Vec<usize> = gf
                .scope
                .iter()
                .copied()
                .filter(|c| latent_set.contains(c))
                .collect();

            if let FactorKind::CompiledOpaque(op) = &gf.kind
                && op.name == expected_prior_opaque
            {
                if op.eval().is_none() {
                    return Err(format!(
                        "GP prior compiled-opaque factor `{}` has no evaluator for semantic verification",
                        gf.label
                    ));
                }
                if touched_latent.len() != spec.n_latent {
                    return Err(format!(
                        "GP prior factor `{}` covers {} latent coords, expected {}",
                        gf.label,
                        touched_latent.len(),
                        spec.n_latent
                    ));
                }
                prior_count += 1;
                continue;
            }

            let matched_lik = match &spec.likelihood {
                EssAsisLikelihoodSpec::PoissonLog { counts, .. } => match &gf.kind {
                    FactorKind::PoissonLog { k } => {
                        touched_latent.len() == 1
                            && latent_pos
                                .get(&touched_latent[0])
                                .is_some_and(|&i| (*k as f64).to_bits() == counts[i].to_bits())
                    }
                    _ => false,
                },
                EssAsisLikelihoodSpec::BinomialLogit {
                    successes, trials, ..
                } => match &gf.kind {
                    FactorKind::BinomialLogit { y, n } => {
                        touched_latent.len() == 1
                            && latent_pos.get(&touched_latent[0]).is_some_and(|&i| {
                                (*y as f64).to_bits() == successes[i].to_bits()
                                    && (*n as f64).to_bits() == trials[i].to_bits()
                            })
                    }
                    _ => false,
                },
                EssAsisLikelihoodSpec::BernoulliLogit { y, .. } => match &gf.kind {
                    FactorKind::BernoulliLogit { y: fy } => {
                        touched_latent.len() == 1
                            && latent_pos
                                .get(&touched_latent[0])
                                .is_some_and(|&i| *fy == (y[i].to_bits() == 1.0_f64.to_bits()))
                    }
                    _ => false,
                },
                EssAsisLikelihoodSpec::StudentT { .. } => {
                    matches!(&gf.kind, FactorKind::StudentT)
                }
                EssAsisLikelihoodSpec::Normal { .. } => {
                    matches!(&gf.kind, FactorKind::Normal)
                }
            };
            if !matched_lik {
                return Err(format!(
                    "unexpected or non-evaluable latent factor `{}` ({}) not matched by EssAsisGpSpec",
                    gf.label,
                    gf.kind.name()
                ));
            }
            // Every latent coordinate must be covered at most once by the likelihood
            // (either plated 1-per-site or a single vectorized factor over all N sites).
            if touched_latent.len() != 1 && touched_latent.len() != spec.n_latent {
                return Err(format!(
                    "likelihood factor `{}` touches {} latent coords (expected 1 or {})",
                    gf.label,
                    touched_latent.len(),
                    spec.n_latent
                ));
            }
            for c in touched_latent {
                if !lik_covered.insert(c) {
                    return Err(format!(
                        "duplicate likelihood factor touching latent coordinate {c}"
                    ));
                }
            }
        }

        if prior_count != 1 {
            return Err(format!(
                "expected exactly 1 `{expected_prior_opaque}` prior factor, found {prior_count}"
            ));
        }
        if lik_covered.len() != spec.n_latent {
            return Err(format!(
                "likelihood factors covered {}/{} latent coordinates",
                lik_covered.len(),
                spec.n_latent
            ));
        }

        // 3. Multi-scale numerical semantic equivalence check between `spec` and `self.graph`
        //    (compiled non-opaque factors + immutable `CompiledOpaque` evaluators + block bijectors).
        verify_ess_asis_spec_matches_factor_graph(&self.graph, &spec, &compiled_phi)?;

        let fp = self.structural_fingerprint();
        spec.provenance = EssAsisProvenance::CompilerVerified;
        spec.graph_fingerprint = Some(fp);
        self.ess_asis_gp = Some(spec);
        Ok(())
    }

    /// Return a clone retaining ONLY a compiler-verified [`Self::ess_asis_gp`] specification
    /// ([`EssAsisProvenance::CompilerVerified`]) whose structural fingerprint still matches
    /// this [`ModelGraph`], with all other unverified graph-derived certificates stripped.
    ///
    /// Returns `None` when `ess_asis_gp` is absent, requires an affine peel, lacks
    /// [`EssAsisProvenance::CompilerVerified`], or has an invalid structural fingerprint.
    #[must_use]
    pub fn compiler_verified_ess_asis_only_clone(&self) -> Option<Self> {
        if self.requires_affine_peel || !self.has_verified_ess_asis_gp() {
            return None;
        }
        let ea = self
            .ess_asis_gp
            .as_ref()
            .filter(|e| !e.requires_affine_peel && e.is_compiler_verified())
            .cloned()?;
        let mut stripped = self.clone();
        stripped.affine_peel = None;
        stripped.requires_affine_peel = false;
        stripped.funnel_edges.clear();
        stripped.schur_blocks.clear();
        stripped.woodbury_blocks.clear();
        stripped.uncollapsed_gp = None;
        stripped.sv_tridiag_transport = None;
        stripped.bym2_guarded_transport = None;
        stripped.ess_asis_gp = Some(ea);
        debug_assert!(stripped.has_verified_ess_asis_gp());
        Some(stripped)
    }

    /// Return a clone retaining ONLY a certified global diffeomorphism transport
    /// ([`Self::sv_tridiag_transport`], with all graph-derived collapse/peel/funnel certificates
    /// stripped).
    ///
    /// Safe under `require_certified_lift` when `graph` contains opaque leaves because the
    /// transport is a pure change of variables around the exact oracle target rather than a
    /// replacement density.
    #[must_use]
    pub fn sv_transport_only_clone(&self) -> Option<Self> {
        let sv = self.sv_tridiag_transport.as_ref()?;
        if sv.requires_affine_peel || self.requires_affine_peel {
            return None;
        }
        let mut stripped = self.clone();
        stripped.affine_peel = None;
        stripped.requires_affine_peel = false;
        stripped.funnel_edges.clear();
        stripped.schur_blocks.clear();
        stripped.woodbury_blocks.clear();
        stripped.uncollapsed_gp = None;
        stripped.sv_tridiag_transport = Some(sv.clone());
        stripped.bym2_guarded_transport = None;
        stripped.ess_asis_gp = None;
        Some(stripped)
    }

    /// Audit provenance of the compiled density returned by [`Self::compile_density`]
    /// (`peeled == false`) or [`Self::compile_peeled_density`] (`peeled == true`).
    #[must_use]
    pub fn density_audit_provenance(&self, peeled: bool) -> DensityAuditProvenance {
        if peeled {
            if self.affine_peel.is_none() {
                return DensityAuditProvenance::Unverified;
            }
            match &self.peeled_source_density {
                Some(Ok(_)) if self.peeled_density_from_graph => {
                    DensityAuditProvenance::DirectFromGraph
                }
                Some(Ok(_)) => DensityAuditProvenance::IndependentSourceLift,
                None if !self.graph.factors().is_empty() && !self.graph.has_opaque() => {
                    DensityAuditProvenance::DirectFromGraph
                }
                Some(Err(_)) | None => DensityAuditProvenance::Unverified,
            }
        } else {
            if self.source_density.is_some() {
                return DensityAuditProvenance::IndependentSourceLift;
            }
            if self.requires_affine_peel
                || self.graph.factors().is_empty()
                || self.graph.has_opaque()
                || !self.graph.blocks().iter().all(|b| b.ty.is_elementwise())
            {
                return DensityAuditProvenance::Unverified;
            }
            match self
                .graph_compiled_density
                .get_or_init(|| CompiledDensity::compile(&self.graph))
            {
                Ok(_) => DensityAuditProvenance::DirectFromGraph,
                Err(_) => DensityAuditProvenance::Unverified,
            }
        }
    }

    /// `true` iff [`Self::compile_density`] (for `peeled == false`) or
    /// [`Self::compile_peeled_density`] (for `peeled == true`) compiles directly from
    /// [`Self::graph`] rather than from a separately supplied or source-level density.
    #[must_use]
    pub fn compiled_density_from_graph(&self, peeled: bool) -> bool {
        self.density_audit_provenance(peeled) == DensityAuditProvenance::DirectFromGraph
    }

    /// Compile the model's log-density over its unconstrained coordinates.
    ///
    /// # Errors
    /// Returns the reason if some part of the model is not covered or if the graph is in
    /// post-affine-peel coordinates without an independent unpeeled source density.
    pub fn compile_density(&self) -> Result<CompiledDensity, String> {
        match &self.source_density {
            Some(density) => density.get_or_compile(),
            None if self.requires_affine_peel => Err(
                "unpeeled density unavailable: ModelGraph::graph is in post-affine-peel coordinates"
                    .into(),
            ),
            None => self
                .graph_compiled_density
                .get_or_init(|| {
                    if self.graph.factors().is_empty() {
                        Err("a model without factors".into())
                    } else {
                        CompiledDensity::compile(&self.graph)
                    }
                })
                .clone(),
        }
    }

    /// Compile the model's log-density directly in post-affine-peel coordinates
    /// `u = A * z + b`, omitting the leading `A * z + b` matrix-vector product.
    ///
    /// Returns `None` when [`Self::affine_peel`] is `None`.
    #[must_use]
    pub fn compile_peeled_density(&self) -> Option<Result<CompiledDensity, String>> {
        self.affine_peel.as_ref()?;
        match &self.peeled_source_density {
            Some(density) => Some(density.clone()),
            None if self.graph.factors().is_empty() => Some(Err("a model without factors".into())),
            None => Some(CompiledDensity::compile(&self.graph)),
        }
    }

    /// Apply this graph's certified funnel DAG forward (`v -> u`).
    pub fn funnel_forward(&self, v: &[f64], u: &mut [f64], scratch: &mut TapeScratch) -> f64 {
        apply_funnel_forward(&self.funnel_edges, v, u, scratch)
    }

    /// Apply this graph's certified funnel DAG inversely (`u -> v`).
    pub fn funnel_inverse(&self, u: &[f64], v: &mut [f64], scratch: &mut TapeScratch) -> f64 {
        apply_funnel_inverse(&self.funnel_edges, u, v, scratch)
    }

    /// Compute the exact reverse-topological VJP pullback through this graph's funnel DAG.
    pub fn funnel_vjp(
        &self,
        u: &[f64],
        grad_lp_u: &[f64],
        grad_v: &mut [f64],
        adj_u: &mut [f64],
        scratch: &mut TapeScratch,
    ) {
        apply_funnel_vjp(&self.funnel_edges, u, grad_lp_u, grad_v, adj_u, scratch);
    }
}

/// Evaluate a `LocalTape` at constrained slot values `con`, writing all node values into `vals`.
fn eval_local_tape_vals(tape: &LocalTape, con: &[f64], vals: &mut Vec<f64>) -> Result<(), String> {
    let n = tape.nodes.len();
    vals.resize(n, 0.0);
    for (i, node) in tape.nodes.iter().enumerate() {
        vals[i] = match *node {
            TNode::Const(x) => x,
            TNode::Slot(s) => *con
                .get(s)
                .ok_or_else(|| format!("tape slot {s} out of bounds for len {}", con.len()))?,
            TNode::Hole => return Err("tape contains Hole node".into()),
            TNode::Un(op, a) => apply_un(op, &vals[a as usize]),
            TNode::Bin(op, a, b) => match op {
                BinOp::Add => vals[a as usize] + vals[b as usize],
                BinOp::Sub => vals[a as usize] - vals[b as usize],
                BinOp::Mul => vals[a as usize] * vals[b as usize],
                BinOp::Div => vals[a as usize] / vals[b as usize],
                BinOp::LogAddExp => f64::log_add_exp(&vals[a as usize], &vals[b as usize]),
                BinOp::LogDiffExp => f64::log_diff_exp(&vals[a as usize], &vals[b as usize]),
                BinOp::Max => f64::fmax(&vals[a as usize], &vals[b as usize]),
                BinOp::Min => f64::fmin(&vals[a as usize], &vals[b as usize]),
                BinOp::Log1pSqDiv => f64::log1p_sq_div(&vals[a as usize], &vals[b as usize]),
            },
        };
    }
    Ok(())
}

/// Evaluate `spec`'s exact joint log-density `log p(φ) + log N(f | μ(φ), L(φ) L(φ)ᵀ) + log L(y | f, φ)`
/// at unconstrained point `(phi, f)` for semantic verification against `FactorGraph`.
fn eval_ess_asis_spec_joint(
    spec: &EssAsisGpSpec,
    compiled_phi: &CompiledDensity,
    phi: &[f64],
    f: &[f64],
    density_sc: &mut DensityScratch,
    tape_sc: &mut TapeScratch,
) -> f64 {
    let n = spec.n_latent;
    if !phi.iter().all(|v| v.is_finite()) || !f.iter().all(|v| v.is_finite()) {
        return f64::NEG_INFINITY;
    }
    let lp_phi = compiled_phi.log_density(phi, density_sc);
    if !lp_phi.is_finite() {
        return f64::NEG_INFINITY;
    }

    // Build prior Cholesky factor `L(φ)`.
    let mut l_mat = vec![0.0_f64; n * n];
    match &spec.kernel {
        EssAsisKernelSpec::Rbf {
            sq_dist,
            diag_jitter,
            amplitude_expr,
            length_scale_expr,
        } => {
            if sq_dist.len() != n * n || diag_jitter.len() != n {
                return f64::NEG_INFINITY;
            }
            let amp = amplitude_expr.eval_val(phi, tape_sc);
            let ell = length_scale_expr.eval_val(phi, tape_sc);
            if !(amp.is_finite() && amp > 0.0 && ell.is_finite() && ell > 0.0) {
                return f64::NEG_INFINITY;
            }
            let a2 = amp * amp;
            let inv_2l2 = 0.5 / (ell * ell);
            for i in 0..n {
                let d_ii = a2 + diag_jitter[i];
                if !(d_ii.is_finite() && d_ii > 0.0) {
                    return f64::NEG_INFINITY;
                }
                l_mat[i * n + i] = d_ii;
                for j in 0..i {
                    let v = a2 * (-sq_dist[i * n + j] * inv_2l2).exp();
                    l_mat[i * n + j] = v;
                    l_mat[j * n + i] = v;
                }
            }
            if cholesky_f64(&mut l_mat, n).is_err() {
                return f64::NEG_INFINITY;
            }
        }
        EssAsisKernelSpec::Matern32 {
            dist,
            diag_jitter,
            amplitude_expr,
            length_scale_expr,
        } => {
            if dist.len() != n * n || diag_jitter.len() != n {
                return f64::NEG_INFINITY;
            }
            let amp = amplitude_expr.eval_val(phi, tape_sc);
            let ell = length_scale_expr.eval_val(phi, tape_sc);
            if !(amp.is_finite() && amp > 0.0 && ell.is_finite() && ell > 0.0) {
                return f64::NEG_INFINITY;
            }
            let a2 = amp * amp;
            let s3 = 3.0_f64.sqrt() / ell;
            for i in 0..n {
                let d_ii = a2 + diag_jitter[i];
                if !(d_ii.is_finite() && d_ii > 0.0) {
                    return f64::NEG_INFINITY;
                }
                l_mat[i * n + i] = d_ii;
                for j in 0..i {
                    let s = dist[i * n + j] * s3;
                    let v = a2 * (1.0 + s) * (-s).exp();
                    l_mat[i * n + j] = v;
                    l_mat[j * n + i] = v;
                }
            }
            if cholesky_f64(&mut l_mat, n).is_err() {
                return f64::NEG_INFINITY;
            }
        }
        EssAsisKernelSpec::Matern52 {
            dist,
            diag_jitter,
            amplitude_expr,
            length_scale_expr,
        } => {
            if dist.len() != n * n || diag_jitter.len() != n {
                return f64::NEG_INFINITY;
            }
            let amp = amplitude_expr.eval_val(phi, tape_sc);
            let ell = length_scale_expr.eval_val(phi, tape_sc);
            if !(amp.is_finite() && amp > 0.0 && ell.is_finite() && ell > 0.0) {
                return f64::NEG_INFINITY;
            }
            let a2 = amp * amp;
            let s5 = 5.0_f64.sqrt() / ell;
            for i in 0..n {
                let d_ii = a2 + diag_jitter[i];
                if !(d_ii.is_finite() && d_ii > 0.0) {
                    return f64::NEG_INFINITY;
                }
                l_mat[i * n + i] = d_ii;
                for j in 0..i {
                    let s = dist[i * n + j] * s5;
                    let v = a2 * (1.0 + s + s * s / 3.0) * (-s).exp();
                    l_mat[i * n + j] = v;
                    l_mat[j * n + i] = v;
                }
            }
            if cholesky_f64(&mut l_mat, n).is_err() {
                return f64::NEG_INFINITY;
            }
        }
        EssAsisKernelSpec::ScaledBaseMatrix {
            base_matrix,
            diag_jitter,
            scale_expr,
            is_cholesky,
        } => {
            if base_matrix.len() != n * n || diag_jitter.len() != n {
                return f64::NEG_INFINITY;
            }
            let scale = scale_expr.eval_val(phi, tape_sc);
            if !(scale.is_finite() && scale > 0.0) {
                return f64::NEG_INFINITY;
            }
            if *is_cholesky {
                for i in 0..n {
                    for j in 0..=i {
                        l_mat[i * n + j] = scale * base_matrix[i * n + j];
                    }
                    if !(l_mat[i * n + i] > 0.0 && l_mat[i * n + i].is_finite()) {
                        return f64::NEG_INFINITY;
                    }
                }
            } else {
                for i in 0..n {
                    let d_ii = scale * base_matrix[i * n + i] + diag_jitter[i];
                    if !(d_ii.is_finite() && d_ii > 0.0) {
                        return f64::NEG_INFINITY;
                    }
                    l_mat[i * n + i] = d_ii;
                    for j in 0..i {
                        let v = scale * base_matrix[i * n + j];
                        l_mat[i * n + j] = v;
                        l_mat[j * n + i] = v;
                    }
                }
                if cholesky_f64(&mut l_mat, n).is_err() {
                    return f64::NEG_INFINITY;
                }
            }
        }
    }

    // Solve `L * work = f - mu(φ)` for `log N(f | mu, L L^T)`.
    let mut work = vec![0.0_f64; n];
    for i in 0..n {
        let mu_i = spec.mean_exprs[i].eval_val(phi, tape_sc);
        if !mu_i.is_finite() {
            return f64::NEG_INFINITY;
        }
        let diag = l_mat[i * n + i];
        if !(diag > 0.0 && diag.is_finite()) {
            return f64::NEG_INFINITY;
        }
        let mut s = f[i] - mu_i;
        for j in 0..i {
            s -= l_mat[i * n + j] * work[j];
        }
        work[i] = s / diag;
    }
    let quad: f64 = work.iter().map(|v| v * v).sum();
    let log_det_l: f64 = (0..n).map(|i| l_mat[i * n + i].ln()).sum();
    let lp_f = -0.5 * quad - log_det_l - (n as f64) * HALF_LN_2PI;
    if !lp_f.is_finite() {
        return f64::NEG_INFINITY;
    }

    // Evaluate observation log-likelihood `log L(y | f, φ)`.
    let lp_lik = match &spec.likelihood {
        EssAsisLikelihoodSpec::PoissonLog {
            counts,
            log_offset,
            linear_shift_expr,
        } => {
            if counts.len() != n || log_offset.len() != n {
                return f64::NEG_INFINITY;
            }
            let shift = linear_shift_expr
                .as_ref()
                .map_or(0.0, |e| e.eval_val(phi, tape_sc));
            if !shift.is_finite() {
                return f64::NEG_INFINITY;
            }
            let mut s = 0.0_f64;
            for i in 0..n {
                let eta = log_offset[i] + shift + f[i];
                if !eta.is_finite() || eta > 500.0 || counts[i] < 0.0 || !counts[i].is_finite() {
                    return f64::NEG_INFINITY;
                }
                s += counts[i] * eta - eta.exp() - lgamma(counts[i] + 1.0);
            }
            s
        }
        EssAsisLikelihoodSpec::BernoulliLogit {
            y,
            offset,
            linear_shift_expr,
        } => {
            if y.len() != n || offset.len() != n {
                return f64::NEG_INFINITY;
            }
            let shift = linear_shift_expr
                .as_ref()
                .map_or(0.0, |e| e.eval_val(phi, tape_sc));
            if !shift.is_finite() {
                return f64::NEG_INFINITY;
            }
            let mut s = 0.0_f64;
            for i in 0..n {
                let e = offset[i] + shift + f[i];
                if !e.is_finite() {
                    return f64::NEG_INFINITY;
                }
                let sp = if e >= 0.0 {
                    e + (-e).exp().ln_1p()
                } else {
                    e.exp().ln_1p()
                };
                s += y[i] * e - sp;
            }
            s
        }
        EssAsisLikelihoodSpec::BinomialLogit {
            successes,
            trials,
            offset,
            linear_shift_expr,
        } => {
            if successes.len() != n || trials.len() != n || offset.len() != n {
                return f64::NEG_INFINITY;
            }
            let shift = linear_shift_expr
                .as_ref()
                .map_or(0.0, |e| e.eval_val(phi, tape_sc));
            if !shift.is_finite() {
                return f64::NEG_INFINITY;
            }
            let mut s = 0.0_f64;
            for i in 0..n {
                let e = offset[i] + shift + f[i];
                if !e.is_finite() {
                    return f64::NEG_INFINITY;
                }
                let sp = if e >= 0.0 {
                    e + (-e).exp().ln_1p()
                } else {
                    e.exp().ln_1p()
                };
                let c = lgamma(trials[i] + 1.0)
                    - lgamma(successes[i] + 1.0)
                    - lgamma(trials[i] - successes[i] + 1.0);
                s += c + successes[i] * e - trials[i] * sp;
            }
            s
        }
        EssAsisLikelihoodSpec::StudentT {
            y,
            offset,
            df_expr,
            scale_expr,
            linear_shift_expr,
        } => {
            if y.len() != n || offset.len() != n {
                return f64::NEG_INFINITY;
            }
            let nu = df_expr.eval_val(phi, tape_sc);
            let scale = scale_expr.eval_val(phi, tape_sc);
            let shift = linear_shift_expr
                .as_ref()
                .map_or(0.0, |e| e.eval_val(phi, tape_sc));
            if !(nu.is_finite()
                && nu > 0.0
                && scale.is_finite()
                && scale > 0.0
                && shift.is_finite())
            {
                return f64::NEG_INFINITY;
            }
            let half_nup1 = f64::midpoint(nu, 1.0);
            let c0 = lgamma(half_nup1)
                - lgamma(0.5 * nu)
                - 0.5 * (nu * core::f64::consts::PI).ln()
                - scale.ln();
            let inv_nu_s2 = 1.0 / (nu * scale * scale);
            let mut s = (n as f64) * c0;
            for i in 0..n {
                let r = y[i] - (offset[i] + shift + f[i]);
                s -= half_nup1 * (r * r * inv_nu_s2).ln_1p();
            }
            s
        }
        EssAsisLikelihoodSpec::Normal {
            y,
            offset,
            scale_expr,
            linear_shift_expr,
        } => {
            if y.len() != n || offset.len() != n {
                return f64::NEG_INFINITY;
            }
            let scale = scale_expr.eval_val(phi, tape_sc);
            let shift = linear_shift_expr
                .as_ref()
                .map_or(0.0, |e| e.eval_val(phi, tape_sc));
            if !(scale.is_finite() && scale > 0.0 && shift.is_finite()) {
                return f64::NEG_INFINITY;
            }
            let inv_s2 = 1.0 / (scale * scale);
            let mut rss = 0.0_f64;
            for i in 0..n {
                let r = y[i] - (offset[i] + shift + f[i]);
                rss += r * r;
            }
            -0.5 * rss * inv_s2 - (n as f64) * (scale.ln() + HALF_LN_2PI)
        }
    };
    let tot = lp_phi + lp_f + lp_lik;
    if tot.is_finite() {
        tot
    } else {
        f64::NEG_INFINITY
    }
}

/// Verify multi-scale numerical equivalence between `spec` and `graph` (compiled non-opaque
/// factors + pure immutable `CompiledOpaque` evaluators + block bijector Jacobians) across small
/// (`|f| <= 0.45`), medium (`|f| ~ 2.5`), wide (`|f| ~ 12.0`), and per-coordinate probes.
///
/// Unconditionally rejects any external [`FactorKind::OpaqueLeaf`] factor.
fn verify_ess_asis_spec_matches_factor_graph(
    graph: &FactorGraph,
    spec: &EssAsisGpSpec,
    compiled_phi: &CompiledDensity,
) -> Result<(), String> {
    const SEMANTIC_REL_TOL: f64 = 1e-9;

    let total_dim = graph.dim();
    let d_phi = spec.phi_coords.len();
    let n = spec.n_latent;
    let total_con: usize = graph.blocks().iter().map(|b| b.con_dim).sum();

    // Build compiled evaluator for all non-opaque factors (preserving all `VarBlock` bijectors).
    let mut non_opaque_fg = FactorGraph::new();
    for b in graph.blocks() {
        non_opaque_fg
            .add_block(&b.name, b.ty.clone(), &b.shape, b.replicated)
            .map_err(|e| format!("clone block `{}`: {e}", b.name))?;
    }
    let mut compiled_opaque_factors: Vec<(&FactorNode, &CompiledSubDensity)> = Vec::new();
    for gf in graph.factors() {
        match &gf.kind {
            FactorKind::OpaqueLeaf(op) => {
                return Err(format!(
                    "external OpaqueLeaf `{}` (`{}`) is forbidden in verified ESS+ASIS graphs",
                    gf.label, op.name
                ));
            }
            FactorKind::CompiledOpaque(op) => {
                let ev = op.eval().ok_or_else(|| {
                    format!(
                        "compiled-opaque factor `{}` (`{}`) lacks immutable evaluator",
                        gf.label, op.name
                    )
                })?;
                compiled_opaque_factors.push((gf, ev));
            }
            _ => {
                non_opaque_fg
                    .add_compiled_factor(gf.clone())
                    .map_err(|e| format!("clone factor `{}`: {e}", gf.label))?;
            }
        }
    }
    let compiled_non_opaque = if non_opaque_fg.factors().is_empty() {
        None
    } else {
        Some(
            CompiledDensity::compile(&non_opaque_fg)
                .map_err(|e| format!("compile non-opaque graph factors: {e}"))?,
        )
    };

    let mut graph_sc = DensityScratch::default();
    let mut sub_sc = DensityScratch::default();
    let mut phi_sc = DensityScratch::default();
    let mut tape_sc = TapeScratch::default();
    let mut con_buf = vec![0.0_f64; total_con];
    let mut tape_vals = Vec::new();
    let mut arg_vals = Vec::new();

    let mut eval_graph = |u: &[f64]| -> Result<f64, String> {
        let mut bijector_jac = 0.0_f64;
        for b in graph.blocks() {
            if b.ty.is_discrete() {
                return Err(format!("discrete block `{}` unsupported", b.name));
            }
            let jac = b.ty.constrain(
                &u[b.unc_offset..b.unc_offset + b.unc_dim],
                &mut con_buf[b.con_offset..b.con_offset + b.con_dim],
            );
            bijector_jac += jac;
        }
        let mut lp = match &compiled_non_opaque {
            Some(cd) => cd.log_density(u, &mut graph_sc),
            None => bijector_jac,
        };
        if !lp.is_finite() {
            return Ok(f64::NEG_INFINITY);
        }
        for &(gf, ev) in &compiled_opaque_factors {
            eval_local_tape_vals(&gf.tape, &con_buf, &mut tape_vals)?;
            arg_vals.clear();
            for &a in &gf.args {
                let v = *tape_vals.get(a as usize).ok_or_else(|| {
                    format!(
                        "compiled-opaque factor `{}` arg root out of bounds",
                        gf.label
                    )
                })?;
                arg_vals.push(v);
            }
            let op_lp = ev.log_density_with_scratch(&arg_vals, &mut sub_sc);
            if !op_lp.is_finite() {
                return Ok(f64::NEG_INFINITY);
            }
            lp += op_lp;
        }
        Ok(if lp.is_finite() {
            lp
        } else {
            f64::NEG_INFINITY
        })
    };

    let base_phi = match &spec.initial_phi {
        Some(init) if init.len() == d_phi && init.iter().all(|v| v.is_finite()) => init.clone(),
        _ => vec![0.0_f64; d_phi],
    };
    let phi_a: Vec<f64> = (0..d_phi)
        .map(|j| base_phi[j] + 0.13 * (((j % 5) as f64) - 2.0) + 0.05)
        .collect();
    let phi_b: Vec<f64> = (0..d_phi)
        .map(|j| base_phi[j] - 0.14 * (((j % 7) as f64) - 3.0) - 0.07)
        .collect();

    // Multi-scale probe suite: (phi, f, required_finite).
    let mut probes: Vec<(Vec<f64>, Vec<f64>, bool)> = Vec::new();
    let f_small: [Vec<f64>; 4] = [
        (0..n)
            .map(|i| 0.35 * ((i as f64) * 1.13 + 0.37).sin() + 0.11)
            .collect(),
        (0..n)
            .map(|i| -0.41 * ((i as f64) * 0.89 + 1.11).cos() - 0.09)
            .collect(),
        (0..n)
            .map(|i| 0.29 * ((i as f64) * 0.73 - 0.51).cos() + 0.07)
            .collect(),
        (0..n)
            .map(|i| -0.33 * ((i as f64) * 1.27 + 0.19).sin() - 0.13)
            .collect(),
    ];
    for (k, fv) in f_small.iter().enumerate() {
        probes.push((
            if k < 2 { phi_a.clone() } else { phi_b.clone() },
            fv.clone(),
            true,
        ));
    }
    // Medium amplitude (`|f| ~ 2.5`) probes.
    probes.push((
        phi_a.clone(),
        (0..n)
            .map(|i| 2.4 * ((i as f64) * 0.97 + 0.41).cos() + 0.25)
            .collect(),
        false,
    ));
    probes.push((
        phi_b.clone(),
        (0..n)
            .map(|i| -2.6 * ((i as f64) * 1.23 - 0.33).sin() - 0.2)
            .collect(),
        false,
    ));
    // Wide amplitude (`|f| ~ 12.0`) probes (both positive and negative tails).
    probes.push((
        phi_a.clone(),
        (0..n)
            .map(|i| 12.0 * ((i as f64) * 0.83 + 0.29).cos())
            .collect(),
        false,
    ));
    probes.push((
        phi_b.clone(),
        (0..n)
            .map(|i| -12.0 * ((i as f64) * 1.07 + 0.17).sin())
            .collect(),
        false,
    ));
    // Per-coordinate perturbations on representative latent coords (`0`, `n/2`, `n-1`) and all `phi`.
    for &idx in &[0_usize, n / 2, n - 1] {
        for sign in [3.0_f64, -3.0_f64] {
            let mut fv = f_small[0].clone();
            fv[idx] = sign;
            probes.push((phi_a.clone(), fv, false));
        }
    }
    for j in 0..d_phi {
        for delta in [0.35_f64, -0.35_f64] {
            let mut pv = base_phi.clone();
            pv[j] += delta;
            probes.push((pv, f_small[1].clone(), false));
        }
    }

    let mut u = vec![0.0_f64; total_dim];
    let mut anchor: Option<(f64, f64)> = None;
    let mut non_small_finite_checked = 0_usize;

    for (p_idx, (phi, f, required_finite)) in probes.iter().enumerate() {
        for (&idx, &val) in spec.phi_coords.iter().zip(phi.iter()) {
            u[idx] = val;
        }
        for (&idx, &val) in spec.latent_coords.iter().zip(f.iter()) {
            u[idx] = val;
        }
        let lp_graph = eval_graph(&u)?;
        let lp_spec =
            eval_ess_asis_spec_joint(spec, compiled_phi, phi, f, &mut phi_sc, &mut tape_sc);
        match (lp_graph.is_finite(), lp_spec.is_finite()) {
            (false, false) => {
                if *required_finite {
                    return Err(format!(
                        "semantic probe {p_idx} produced non-finite density on both graph and spec"
                    ));
                }
                continue;
            }
            (true, false) | (false, true) => {
                return Err(format!(
                    "semantic probe {p_idx} finiteness mismatch: graph={lp_graph}, spec={lp_spec}"
                ));
            }
            (true, true) => {}
        }
        if let Some((g0, s0)) = anchor {
            let d_graph = lp_graph - g0;
            let d_spec = lp_spec - s0;
            let err = (d_spec - d_graph).abs();
            let scale = 1.0_f64.max(d_spec.abs()).max(d_graph.abs());
            if !err.is_finite() || err > SEMANTIC_REL_TOL * scale {
                return Err(format!(
                    "semantic probe {p_idx} density mismatch: d_spec={d_spec}, d_graph={d_graph}, err={err}"
                ));
            }
        } else {
            anchor = Some((lp_graph, lp_spec));
        }
        if !*required_finite {
            non_small_finite_checked += 1;
        }
    }

    if anchor.is_none() || non_small_finite_checked == 0 {
        return Err(
            "semantic verification failed: insufficient finite multi-scale probes agreed".into(),
        );
    }
    Ok(())
}

/// Verify two tape sub-DAGs are structurally identical up to `phi_pos` slot remapping.
fn tape_nodes_match_remapped(
    g_tape: &LocalTape,
    g_root: u32,
    p_tape: &LocalTape,
    p_root: u32,
    phi_pos: &HashMap<usize, usize>,
) -> bool {
    let mut stack = vec![(g_root, p_root)];
    let mut steps = 0_usize;
    while let Some((gi, pi)) = stack.pop() {
        steps += 1;
        if steps > 100_000 {
            return false;
        }
        let (Some(gn), Some(pn)) = (g_tape.nodes.get(gi as usize), p_tape.nodes.get(pi as usize))
        else {
            return false;
        };
        match (*gn, *pn) {
            (TNode::Const(a), TNode::Const(b)) => {
                if a.to_bits() != b.to_bits() {
                    return false;
                }
            }
            (TNode::Slot(gs), TNode::Slot(ps)) => {
                if phi_pos.get(&gs) != Some(&ps) {
                    return false;
                }
            }
            (TNode::Un(go, ga), TNode::Un(po, pa)) => {
                if go != po {
                    return false;
                }
                stack.push((ga, pa));
            }
            (TNode::Bin(go, ga, gb), TNode::Bin(po, pa, pb)) => {
                if go != po {
                    return false;
                }
                stack.push((ga, pa));
                stack.push((gb, pb));
            }
            _ => return false,
        }
    }
    true
}

/// Whether [`CompiledDensity::compile`] covers `graph` and gives a program about as small as
/// the source. A graph spells out every factor on its own, so quantities that all observations
/// share, such as a trend over time, show as long tapes.
fn compiles_well(graph: &FactorGraph) -> bool {
    let nodes: usize = graph.factors().iter().map(|f| f.tape.len()).sum();
    !graph.has_opaque()
        && nodes <= MAX_NODES_PER_FACTOR * graph.factors().len()
        && graph.blocks().iter().all(|b| b.ty.is_elementwise())
}

// =======================================================================================
// Expression mapping & symbolic simplification
// =======================================================================================

/// Map a constrained slot expression into unconstrained coordinates `u`.
fn slot_to_unc_expr(graph: &FactorGraph, s: usize) -> Option<Expr> {
    let b = &graph.blocks()[graph.block_of_slot(s).0];
    let local = s - b.con_offset;
    let c = b.unc_offset + local;
    match b.ty {
        VarType::Continuous => Some(Expr::Slot(c)),
        VarType::Constrained(SupportConstraint::LowerBound(lo)) => {
            if lo == 0.0 {
                Some(Expr::Slot(c).exp())
            } else {
                Some(Expr::c(lo) + Expr::Slot(c).exp())
            }
        }
        VarType::Constrained(SupportConstraint::UpperBound(hi)) => {
            if hi == 0.0 {
                Some(-Expr::Slot(c).exp())
            } else {
                Some(Expr::c(hi) - Expr::Slot(c).exp())
            }
        }
        VarType::Constrained(SupportConstraint::Bounded { lo, hi }) => {
            Some(Expr::c(lo) + Expr::c(hi - lo) * Expr::Slot(c).sigmoid())
        }
        VarType::Constrained(SupportConstraint::Ordered | SupportConstraint::Simplex)
        | VarType::Ordinal { .. }
        | VarType::Categorical { .. }
        | VarType::DiracAtom { .. } => None,
    }
}

/// Multiply-rotate hasher for small in-memory keys (pointers, node IDs, coord indices).
#[derive(Clone, Copy, Debug, Default)]
struct FastHasher(u64);

type FastHash = BuildHasherDefault<FastHasher>;

impl Hasher for FastHasher {
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 32)
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }

    fn write_u32(&mut self, x: u32) {
        self.write_u64(u64::from(x));
    }

    fn write_u64(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(5) ^ x).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }

    fn write_usize(&mut self, x: usize) {
        self.write_u64(x as u64);
    }
}

/// Convert a factor argument tape node directly to an [`Expr`] in unconstrained coordinates
/// `u`, checking the root opcode in `O(1)` and memoizing over tape node ids so shared DAG
/// nodes are never expanded exponentially.
fn tape_root_to_unc_expr(graph: &FactorGraph, tape: &LocalTape, root: u32) -> Option<Expr> {
    let nodes = &tape.nodes;
    let r = root as usize;
    if r >= nodes.len() {
        return None;
    }
    match nodes[r] {
        TNode::Const(x) => return Some(Expr::Const(x)),
        TNode::Slot(s) => return slot_to_unc_expr(graph, s),
        TNode::Hole => return None,
        TNode::Un(..) | TNode::Bin(..) => {}
    }
    enum Frame {
        Enter(u32),
        ExitUn(u32, UnOp, u32),
        ExitBin(u32, BinOp, u32, u32),
    }
    let mut memo: HashMap<u32, Option<Arc<Expr>>, FastHash> = HashMap::default();
    let mut stack = vec![Frame::Enter(root)];
    while let Some(frame) = stack.pop() {
        match frame {
            Frame::Enter(id) => {
                if memo.contains_key(&id) {
                    continue;
                }
                match nodes[id as usize] {
                    TNode::Const(x) => {
                        memo.insert(id, Some(Arc::new(Expr::Const(x))));
                    }
                    TNode::Slot(s) => {
                        memo.insert(id, slot_to_unc_expr(graph, s).map(Arc::new));
                    }
                    TNode::Hole => {
                        memo.insert(id, None);
                    }
                    TNode::Un(op, a) => {
                        stack.push(Frame::ExitUn(id, op, a));
                        stack.push(Frame::Enter(a));
                    }
                    TNode::Bin(op, a, b) => {
                        stack.push(Frame::ExitBin(id, op, a, b));
                        stack.push(Frame::Enter(b));
                        stack.push(Frame::Enter(a));
                    }
                }
            }
            Frame::ExitUn(id, op, a) => {
                let Some(Some(ea)) = memo.get(&a) else {
                    memo.insert(id, None);
                    continue;
                };
                memo.insert(id, Some(Arc::new(Expr::clone(ea).apply(op))));
            }
            Frame::ExitBin(id, op, a, b) => {
                let (Some(Some(ea)), Some(Some(eb))) = (memo.get(&a), memo.get(&b)) else {
                    memo.insert(id, None);
                    continue;
                };
                memo.insert(
                    id,
                    Some(Arc::new(make_bin(op, Expr::clone(ea), Expr::clone(eb)))),
                );
            }
        }
    }
    memo.remove(&root)
        .flatten()
        .map(|arc| Arc::try_unwrap(arc).unwrap_or_else(|a| (*a).clone()))
}

#[allow(clippy::float_cmp)]
fn make_bin(op: BinOp, a: Expr, b: Expr) -> Expr {
    match op {
        BinOp::Add => a + b,
        BinOp::Sub => a - b,
        BinOp::Mul => a * b,
        BinOp::Div => a / b,
        BinOp::LogAddExp => a.log_add_exp(b),
        BinOp::LogDiffExp => a.log_diff_exp(b),
        BinOp::Max => a.fmax(b),
        BinOp::Min => a.fmin(b),
        BinOp::Log1pSqDiv => a.log1p_sq_div(b),
    }
}

#[allow(clippy::float_cmp)]
fn simplify_un_reduced(op: UnOp, sa: Arc<Expr>) -> Arc<Expr> {
    match (op, sa.as_ref()) {
        (UnOp::Neg, Expr::Un(UnOp::Neg, inner))
        | (UnOp::Ln, Expr::Un(UnOp::Exp, inner))
        | (UnOp::Exp, Expr::Un(UnOp::Ln, inner))
        | (UnOp::Recip, Expr::Un(UnOp::Recip, inner)) => Arc::clone(inner),
        (UnOp::Neg, Expr::Const(x)) => Arc::new(Expr::Const(if *x == 0.0 { 0.0 } else { -*x })),
        (UnOp::Abs, Expr::Const(x)) => Arc::new(Expr::Const(x.abs())),
        (UnOp::Abs, inner) if prove_strictly_positive(inner) => sa,
        (UnOp::Abs, inner) if prove_strictly_negative(inner) => simplify_un_reduced(UnOp::Neg, sa),
        (UnOp::Square, Expr::Const(x)) => Arc::new(Expr::Const(x * x)),
        (UnOp::Square | UnOp::PowI(2), Expr::Un(UnOp::Exp, inner)) => {
            let doubled =
                simplify_bin_reduced(BinOp::Mul, Arc::new(Expr::Const(2.0)), Arc::clone(inner));
            simplify_un_reduced(UnOp::Exp, doubled)
        }
        (UnOp::Recip, Expr::Const(x)) => Arc::new(Expr::Const(1.0 / x)),
        (UnOp::Recip, Expr::Un(UnOp::Exp, inner)) => {
            let neg = simplify_un_reduced(UnOp::Neg, Arc::clone(inner));
            simplify_un_reduced(UnOp::Exp, neg)
        }
        (UnOp::Ln, Expr::Const(x)) if *x > 0.0 => Arc::new(Expr::Const(x.ln())),
        _ => Arc::new(Expr::Un(op, sa)),
    }
}

#[allow(clippy::float_cmp)]
fn simplify_bin_reduced(op: BinOp, sa: Arc<Expr>, sb: Arc<Expr>) -> Arc<Expr> {
    match (op, sa.as_ref(), sb.as_ref()) {
        (BinOp::Add, Expr::Const(0.0), _) | (BinOp::Mul, Expr::Const(1.0), _) => sb,
        (BinOp::Add | BinOp::Sub, _, Expr::Const(0.0))
        | (BinOp::Mul | BinOp::Div, _, Expr::Const(1.0)) => sa,
        (BinOp::Sub, Expr::Const(0.0), _) | (BinOp::Mul, Expr::Const(-1.0), _) => {
            simplify_un_reduced(UnOp::Neg, sb)
        }
        (BinOp::Mul | BinOp::Div, Expr::Const(0.0), _) | (BinOp::Mul, _, Expr::Const(0.0)) => {
            Arc::new(Expr::Const(0.0))
        }
        (BinOp::Mul | BinOp::Div, _, Expr::Const(-1.0)) => simplify_un_reduced(UnOp::Neg, sa),
        (BinOp::Mul, Expr::Const(c1), Expr::Bin(BinOp::Mul, c2, rest)) => {
            if let Expr::Const(v2) = **c2 {
                simplify_bin_reduced(BinOp::Mul, Arc::new(Expr::Const(c1 * v2)), Arc::clone(rest))
            } else {
                Arc::new(Expr::Bin(op, sa, sb))
            }
        }
        (BinOp::Div, Expr::Const(1.0), Expr::Un(UnOp::Exp, inner)) => {
            let neg = simplify_un_reduced(UnOp::Neg, Arc::clone(inner));
            simplify_un_reduced(UnOp::Exp, neg)
        }
        (BinOp::Mul, Expr::Const(c1), Expr::Bin(BinOp::Div, num, den)) => {
            if let Expr::Const(v) = **num {
                simplify_bin_reduced(BinOp::Div, Arc::new(Expr::Const(c1 * v)), Arc::clone(den))
            } else {
                Arc::new(Expr::Bin(op, sa, sb))
            }
        }
        (BinOp::Mul, Expr::Const(c1), Expr::Un(UnOp::Neg, inner)) => {
            simplify_bin_reduced(BinOp::Mul, Arc::new(Expr::Const(-c1)), Arc::clone(inner))
        }
        (BinOp::Mul, Expr::Un(UnOp::Neg, inner), Expr::Const(c2)) => {
            simplify_bin_reduced(BinOp::Mul, Arc::new(Expr::Const(-c2)), Arc::clone(inner))
        }
        _ => {
            if !matches!(op, BinOp::LogAddExp | BinOp::LogDiffExp | BinOp::Log1pSqDiv)
                && let (Expr::Const(x), Expr::Const(y)) = (sa.as_ref(), sb.as_ref())
            {
                let v = match op {
                    BinOp::Add => x + y,
                    BinOp::Sub => x - y,
                    BinOp::Mul => x * y,
                    BinOp::Div => x / y,
                    BinOp::Max => f64::fmax(x, y),
                    BinOp::Min => f64::fmin(x, y),
                    BinOp::LogAddExp | BinOp::LogDiffExp | BinOp::Log1pSqDiv => unreachable!(),
                };
                return Arc::new(Expr::Const(if v == 0.0 { 0.0 } else { v }));
            }
            Arc::new(Expr::Bin(op, sa, sb))
        }
    }
}

#[allow(clippy::float_cmp)]
fn simplify_expr_dag(e: &Expr, memo: &mut HashMap<*const Expr, Arc<Expr>, FastHash>) -> Arc<Expr> {
    let key = std::ptr::from_ref(e);
    if let Some(cached) = memo.get(&key) {
        return Arc::clone(cached);
    }
    let res = match e {
        Expr::Const(x) => Arc::new(Expr::Const(if *x == 0.0 { 0.0 } else { *x })),
        Expr::Slot(_) | Expr::Hole => Arc::new(e.clone()),
        Expr::Un(op, a) => {
            let sa = simplify_expr_dag(a, memo);
            simplify_un_reduced(*op, sa)
        }
        Expr::Bin(op, a, b) => {
            let sa = simplify_expr_dag(a, memo);
            let sb = simplify_expr_dag(b, memo);
            simplify_bin_reduced(*op, sa, sb)
        }
    };
    memo.insert(key, Arc::clone(&res));
    res
}

#[allow(clippy::float_cmp)]
fn simplify_expr(e: &Expr) -> Expr {
    match e {
        Expr::Const(x) => Expr::Const(if *x == 0.0 { 0.0 } else { *x }),
        Expr::Slot(_) | Expr::Hole => e.clone(),
        _ => {
            // Root `e` stays borrowed for the entire call, so every subexpression pointer
            // in `memo` remains live (no ABA possible).
            let mut memo: HashMap<*const Expr, Arc<Expr>, FastHash> = HashMap::default();
            let arc = simplify_expr_dag(e, &mut memo);
            Arc::try_unwrap(arc).unwrap_or_else(|a| (*a).clone())
        }
    }
}

/// Simplify `ln(e)` aggressively using log identities so `ln(exp(phi))` -> `phi`
/// and `ln(s1 * exp(-log_cosh))` -> `ln(s1) - log_cosh`.
fn simplify_ln(e: &Expr) -> Expr {
    let s = simplify_expr(e);
    match s {
        Expr::Const(x) if x > 0.0 => Expr::Const(x.ln()),
        Expr::Un(UnOp::Exp, inner) => simplify_expr(&inner),
        Expr::Un(UnOp::Recip, inner) => simplify_expr(&-simplify_ln(&inner)),
        Expr::Un(UnOp::Sqrt, inner) => simplify_expr(&(Expr::c(0.5) * simplify_ln(&inner))),
        Expr::Un(UnOp::Square | UnOp::PowI(2), inner) => {
            let base = if prove_strictly_positive(&inner) {
                (*inner).clone()
            } else if prove_strictly_negative(&inner) {
                -(*inner).clone()
            } else {
                (*inner).clone().abs()
            };
            simplify_expr(&(Expr::c(2.0) * simplify_ln(&base)))
        }
        Expr::Bin(BinOp::Mul, a, b) => {
            if prove_strictly_positive(&a) && prove_strictly_positive(&b) {
                simplify_expr(&(simplify_ln(&a) + simplify_ln(&b)))
            } else if prove_strictly_negative(&a) && prove_strictly_negative(&b) {
                simplify_expr(&(simplify_ln(&-(*a).clone()) + simplify_ln(&-(*b).clone())))
            } else {
                Expr::Bin(BinOp::Mul, a, b).ln()
            }
        }
        Expr::Bin(BinOp::Div, a, b) => {
            if prove_strictly_positive(&a) && prove_strictly_positive(&b) {
                simplify_expr(&(simplify_ln(&a) - simplify_ln(&b)))
            } else if prove_strictly_negative(&a) && prove_strictly_negative(&b) {
                simplify_expr(&(simplify_ln(&-(*a).clone()) - simplify_ln(&-(*b).clone())))
            } else {
                Expr::Bin(BinOp::Div, a, b).ln()
            }
        }
        other => other.ln(),
    }
}

/// Compute provable strict sign of `e`: `1` (strictly positive), `-1` (strictly negative),
/// or `0` (unknown), memoizing over shared `Arc<Expr>` DAGs once depth exceeds a small limit.
fn prove_sign(e: &Expr) -> i8 {
    fn shallow(e: &Expr, depth: u8) -> Option<i8> {
        if depth == 0 {
            return None;
        }
        let d = depth - 1;
        Some(match e {
            Expr::Const(x) => {
                if !x.is_finite() {
                    0
                } else if *x > 0.0 {
                    1
                } else if *x < 0.0 {
                    -1
                } else {
                    0
                }
            }
            Expr::Un(UnOp::Exp | UnOp::Softplus | UnOp::Sigmoid, _) => 1,
            Expr::Un(UnOp::Neg, a) => -shallow(a, d)?,
            Expr::Un(UnOp::Recip, a) => shallow(a, d)?,
            Expr::Un(UnOp::Sqrt, a) => i8::from(shallow(a, d)? == 1),
            Expr::Un(UnOp::Square | UnOp::PowI(2), a) => i8::from(shallow(a, d)? != 0),
            Expr::Bin(BinOp::Mul | BinOp::Div, a, b) => shallow(a, d)? * shallow(b, d)?,
            Expr::Bin(BinOp::Add, a, b) => {
                let sa = shallow(a, d)?;
                let sb = shallow(b, d)?;
                i8::from(
                    (sa == 1 && (sb == 1 || b.as_const() == Some(0.0)))
                        || (sb == 1 && a.as_const() == Some(0.0)),
                )
            }
            _ => 0,
        })
    }

    if let Some(s) = shallow(e, 10) {
        return s;
    }

    fn dag(e: &Expr, memo: &mut HashMap<*const Expr, i8, FastHash>) -> i8 {
        let key = std::ptr::from_ref(e);
        if let Some(&s) = memo.get(&key) {
            return s;
        }
        let s = match e {
            Expr::Const(x) => {
                if !x.is_finite() {
                    0
                } else if *x > 0.0 {
                    1
                } else if *x < 0.0 {
                    -1
                } else {
                    0
                }
            }
            Expr::Un(UnOp::Exp | UnOp::Softplus | UnOp::Sigmoid, _) => 1,
            Expr::Un(UnOp::Neg, a) => -dag(a, memo),
            Expr::Un(UnOp::Recip, a) => dag(a, memo),
            Expr::Un(UnOp::Sqrt, a) => i8::from(dag(a, memo) == 1),
            Expr::Un(UnOp::Square | UnOp::PowI(2), a) => i8::from(dag(a, memo) != 0),
            Expr::Bin(BinOp::Mul | BinOp::Div, a, b) => dag(a, memo) * dag(b, memo),
            Expr::Bin(BinOp::Add, a, b) => {
                let sa = dag(a, memo);
                let sb = dag(b, memo);
                i8::from(
                    (sa == 1 && (sb == 1 || b.as_const() == Some(0.0)))
                        || (sb == 1 && a.as_const() == Some(0.0)),
                )
            }
            _ => 0,
        };
        memo.insert(key, s);
        s
    }

    let mut memo: HashMap<*const Expr, i8, FastHash> = HashMap::default();
    dag(e, &mut memo)
}

fn prove_strictly_positive(e: &Expr) -> bool {
    prove_sign(e) == 1
}

fn prove_strictly_negative(e: &Expr) -> bool {
    prove_sign(e) == -1
}

fn expr_slots(e: &Expr) -> Vec<usize> {
    let mut out = Vec::new();
    e.collect_slots(&mut out);
    out.sort_unstable();
    out.dedup();
    out
}

fn is_mul_square(a: &Arc<Expr>, b: &Arc<Expr>) -> bool {
    Arc::ptr_eq(a, b) || a == b
}

fn is_sum_node(e: &Expr) -> bool {
    match e {
        Expr::Bin(BinOp::Add | BinOp::Sub, _, _) => true,
        Expr::Un(UnOp::Neg, inner) => is_sum_node(inner),
        Expr::Bin(BinOp::Mul, a, b) => !is_mul_square(a, b) && (is_sum_node(a) || is_sum_node(b)),
        Expr::Bin(BinOp::Div, a, _) => is_sum_node(a),
        _ => false,
    }
}

fn unwrap_square(e: &Expr) -> Option<&Expr> {
    match e {
        Expr::Un(UnOp::Square | UnOp::PowI(2), inner) => Some(inner),
        Expr::Bin(BinOp::Mul, a, b) if is_mul_square(a, b) => Some(a),
        _ => None,
    }
}

/// Flatten a nested product/quotient tree looking for a single squared factor `inner^2`,
/// returning `(remaining_weight, inner)` if found.
/// Handles left- and right-associated chains like `(-0.5 * square(x)) * inv_s2` or
/// `(-0.5 * n_j * square(theta - y_bar)) / square(sigma_y)`.
fn extract_product_square(e: &Expr) -> Option<(Expr, Expr)> {
    if let Some(inner) = unwrap_square(e) {
        return Some((Expr::c(1.0), inner.clone()));
    }
    match e {
        Expr::Un(UnOp::Neg, inner) => {
            let (w, sq) = extract_product_square(inner)?;
            Some((simplify_expr(&-w), sq))
        }
        Expr::Bin(BinOp::Mul, a, b) => {
            if let Some((w, sq)) = extract_product_square(a) {
                Some((simplify_expr(&(w * (**b).clone())), sq))
            } else if let Some((w, sq)) = extract_product_square(b) {
                Some((simplify_expr(&((**a).clone() * w)), sq))
            } else {
                None
            }
        }
        Expr::Bin(BinOp::Div, a, b) => {
            let (w, sq) = extract_product_square(a)?;
            Some((simplify_expr(&(w / (**b).clone())), sq))
        }
        _ => None,
    }
}

/// Flatten an expression into signed/weighted additive terms `(weight, payload)`.
/// For square-like terms, `is_sq` is `true` and `payload` is the unsquared `inner`.
#[derive(Clone, Debug)]
struct AddTerm {
    weight: Expr,
    payload: Expr,
    is_sq: bool,
}

fn collect_additive(e: &Expr, mult: Expr, out: &mut Vec<AddTerm>) -> bool {
    collect_additive_inner(e, mult, 0, out)
}

const MAX_ADDITIVE_DIST_DEPTH: usize = 12;

fn collect_additive_inner(e: &Expr, mult: Expr, dist_depth: usize, out: &mut Vec<AddTerm>) -> bool {
    if out.len() > MAX_ADDITIVE_TERMS || dist_depth > MAX_ADDITIVE_DIST_DEPTH {
        return false;
    }
    match e {
        Expr::Bin(BinOp::Add, a, b) => {
            collect_additive_inner(a, mult.clone(), dist_depth, out)
                && collect_additive_inner(b, mult, dist_depth, out)
        }
        Expr::Bin(BinOp::Sub, a, b) => {
            collect_additive_inner(a, mult.clone(), dist_depth, out)
                && collect_additive_inner(b, -mult, dist_depth, out)
        }
        Expr::Un(UnOp::Neg, a) => collect_additive_inner(a, -mult, dist_depth, out),
        Expr::Bin(BinOp::Mul, a, b) if !is_mul_square(a, b) && is_sum_node(b) => {
            collect_additive_inner(
                b,
                simplify_expr(&(mult * (**a).clone())),
                dist_depth + 1,
                out,
            )
        }
        Expr::Bin(BinOp::Mul, a, b) if !is_mul_square(a, b) && is_sum_node(a) => {
            collect_additive_inner(
                a,
                simplify_expr(&(mult * (**b).clone())),
                dist_depth + 1,
                out,
            )
        }
        Expr::Bin(BinOp::Div, a, b) if is_sum_node(a) => collect_additive_inner(
            a,
            simplify_expr(&(mult / (**b).clone())),
            dist_depth + 1,
            out,
        ),
        _ => {
            if let Some((w_inner, sq_inner)) = extract_product_square(e) {
                out.push(AddTerm {
                    weight: simplify_expr(&(mult * w_inner)),
                    payload: sq_inner,
                    is_sq: true,
                });
            } else {
                out.push(AddTerm {
                    weight: mult,
                    payload: e.clone(),
                    is_sq: false,
                });
            }
            true
        }
    }
}

/// Returns `true` if `rest` looks like a data-observation residual (contains BOTH a
/// standalone nonzero constant additive term like `y[i]` AND at least one parameter slot).
fn looks_like_data_likelihood_residual(rest: &Expr) -> bool {
    let rest_slots = expr_slots(rest);
    if rest_slots.is_empty() {
        // Pure constant mean (e.g. `x ~ N(1.5, sigma)`) is a prior, not a likelihood.
        return false;
    }
    let mut terms = Vec::new();
    if !collect_additive(rest, Expr::c(1.0), &mut terms) {
        return true;
    }
    terms.iter().any(|t| {
        if expr_slots(&t.weight).is_empty() && expr_slots(&t.payload).is_empty() {
            let v = t.weight.eval_f64(&|_| 0.0) * t.payload.eval_f64(&|_| 0.0);
            v.is_finite() && v.abs() > 0.0
        } else {
            false
        }
    })
}

/// Fast flat pre-filter over a factor's tape nodes: returns `false` if the tape cannot
/// contain a squared factor (`Square`, `PowI(2)`, or `Mul(a, b)` with identical operands).
fn tape_may_contain_square(tape: &LocalTape) -> bool {
    tape.nodes.iter().any(|n| match *n {
        TNode::Un(UnOp::Square | UnOp::PowI(2), _) => true,
        TNode::Bin(BinOp::Mul, a, b) => a == b || tape.nodes[a as usize] == tape.nodes[b as usize],
        _ => false,
    })
}

/// Probe finiteness and non-degeneracy of a candidate log-scale expression at two precomputed points.
fn probe_phi_finite_with(
    phi: &CompiledScalarExpr,
    u1: &[f64],
    u2: &[f64],
    scratch: &mut TapeScratch,
) -> bool {
    let v1 = phi.eval_val(u1, scratch);
    let v2 = phi.eval_val(u2, scratch);
    v1.is_finite() && v2.is_finite()
}

// =======================================================================================
// Funnel extraction
// =======================================================================================

/// Replace every `AssertPosFinite(_)` domain witness in `e` with the `0.0` it evaluates to
/// inside the support, memoizing over shared `Arc<Expr>` nodes so DAGs stay linear-time.
///
/// Sound only for *detecting* a change of coordinates. Anything that evaluates a density,
/// or integrates a coordinate out of one, must keep its witnesses: they define its support.
fn strip_guards(e: &Expr) -> Expr {
    fn go(e: &Expr, memo: &mut HashMap<*const Expr, Arc<Expr>, FastHash>) -> Arc<Expr> {
        let key = std::ptr::from_ref(e);
        if let Some(cached) = memo.get(&key) {
            return Arc::clone(cached);
        }
        let res = Arc::new(match e {
            Expr::Un(UnOp::AssertPosFinite, _) => Expr::Const(0.0),
            Expr::Un(op, a) => Expr::Un(*op, go(a, memo)),
            Expr::Bin(op, a, b) => Expr::Bin(*op, go(a, memo), go(b, memo)),
            Expr::Const(_) | Expr::Slot(_) | Expr::Hole => e.clone(),
        });
        memo.insert(key, Arc::clone(&res));
        res
    }
    // Root `e` stays borrowed for the entire call, so every pointer in `memo` remains live.
    let mut memo: HashMap<*const Expr, Arc<Expr>, FastHash> = HashMap::default();
    let arc = go(e, &mut memo);
    drop(memo);
    Arc::try_unwrap(arc).unwrap_or_else(|a| (*a).clone())
}

/// Guard-free, simplified view of a factor argument in unconstrained coordinates.
///
/// Native lowering emits `a / b` as `guard(b) + guard(a / b) + a / b`; left in place, those
/// witnesses hide the affine and square structure funnel detection matches on. Dropping them
/// is sound here because a funnel edge only changes coordinates (with its own Jacobian): the
/// density evaluated through it is still the guarded one. Do NOT use this for Schur or
/// Woodbury certification, which eliminate coordinates from the density itself.
fn funnel_view(graph: &FactorGraph, tape: &LocalTape, root: u32) -> Option<Expr> {
    tape_root_to_unc_expr(graph, tape, root).map(|e| simplify_expr(&strip_guards(&e)))
}

#[derive(Clone, Debug)]
struct CandidateSqTerm {
    neg_two_w: Expr,
    inner: Expr,
}

#[allow(clippy::too_many_lines)]
fn extract_funnel_edges(graph: &FactorGraph) -> Vec<StructuralFunnelEdge> {
    let dim = graph.dim();
    let probe_u1: Vec<f64> = (0..dim).map(|i| 0.13 + 0.017 * ((i % 7) as f64)).collect();
    let probe_u2: Vec<f64> = (0..dim).map(|i| -0.21 + 0.023 * ((i % 5) as f64)).collect();
    let mut probe_scratch = TapeScratch::default();

    let mut edges_by_child: BTreeMap<usize, StructuralFunnelEdge> = BTreeMap::new();
    let mut sq_terms: Vec<CandidateSqTerm> = Vec::new();

    // Pass 1: native `FactorKind::Normal` factors.
    for f in graph.factors() {
        match &f.kind {
            FactorKind::Normal if f.args.len() == 3 => {
                let Some(Expr::Slot(c)) = funnel_view(graph, &f.tape, f.args[0]) else {
                    continue;
                };
                if edges_by_child.contains_key(&c) {
                    continue;
                }
                let (Some(mu_s), Some(sig_s)) = (
                    funnel_view(graph, &f.tape, f.args[1]),
                    funnel_view(graph, &f.tape, f.args[2]),
                ) else {
                    continue;
                };
                let phi_s = simplify_ln(&sig_s);
                let mu_deps = expr_slots(&mu_s);
                let phi_deps = expr_slots(&phi_s);
                if phi_deps.is_empty() || phi_deps.contains(&c) || mu_deps.contains(&c) {
                    continue;
                }
                let log_scale_expr = CompiledScalarExpr::from_expr(&phi_s);
                if !probe_phi_finite_with(&log_scale_expr, &probe_u1, &probe_u2, &mut probe_scratch)
                {
                    continue;
                }
                let loc_expr =
                    (mu_s.as_const() != Some(0.0)).then(|| CompiledScalarExpr::from_expr(&mu_s));
                let mut parents: Vec<usize> = phi_deps;
                parents.extend(mu_deps);
                parents.sort_unstable();
                parents.dedup();
                edges_by_child.insert(
                    c,
                    StructuralFunnelEdge {
                        child: c,
                        parents,
                        loc_expr,
                        log_scale_expr,
                        requires_affine_peel: false,
                    },
                );
            }
            FactorKind::Expression if f.args.len() == 1 => {
                if !tape_may_contain_square(&f.tape) {
                    continue;
                }
                let Some(e_u) = funnel_view(graph, &f.tape, f.args[0]) else {
                    continue;
                };
                let mut terms = Vec::new();
                if !collect_additive(&e_u, Expr::c(1.0), &mut terms) {
                    continue;
                }
                for t in terms {
                    if !t.is_sq {
                        continue;
                    }
                    let w = simplify_expr(&t.weight);
                    if !prove_strictly_negative(&w) {
                        continue;
                    }
                    let neg_two_w = simplify_expr(&(Expr::c(-2.0) * w));
                    if !prove_strictly_positive(&neg_two_w) {
                        continue;
                    }
                    sq_terms.push(CandidateSqTerm {
                        neg_two_w,
                        inner: simplify_expr(&t.payload),
                    });
                }
            }
            _ => {}
        }
    }

    // Identify coordinates with an explicit constant-scale prior (e.g. `mu ~ N(0, 2)`) or
    // shared across multiple hierarchical squared terms so they are treated as location
    // parents rather than competing child candidates in `theta_j - mu`.
    let mut const_prior_slots: BTreeSet<usize> = BTreeSet::new();
    for f in graph.factors() {
        match &f.kind {
            FactorKind::Normal if f.args.len() == 3 => {
                if let (Some(Expr::Slot(c)), Some(sig_s)) = (
                    funnel_view(graph, &f.tape, f.args[0]),
                    funnel_view(graph, &f.tape, f.args[2]),
                ) && expr_slots(&sig_s).is_empty()
                {
                    const_prior_slots.insert(c);
                }
            }
            FactorKind::StdNormal if f.args.len() == 1 => {
                if let Some(Expr::Slot(c)) = funnel_view(graph, &f.tape, f.args[0]) {
                    const_prior_slots.insert(c);
                }
            }
            _ => {}
        }
    }
    let mut sq_slot_counts: BTreeMap<usize, usize> = BTreeMap::new();
    let mut single_slot_scale_children: BTreeSet<usize> = BTreeSet::new();
    // Precompute tape + joint affine decomposition once per `CandidateSqTerm` to avoid
    // rebuilding tapes or repeating per-slot `tape.affine` sweeps on wide linear predictors.
    struct JointSqInfo {
        /// `(slot, simplified_coeff, coeff_is_nonzero_sign)`
        terms: Vec<(usize, Expr, bool)>,
        /// Nonzero constant offset forces `looks_like_data_likelihood_residual(&rest)` to be
        /// `true` whenever at least one other nonzero-coefficient slot remains in `rest`.
        offset_nonzero_const: bool,
        nonzero_term_count: usize,
    }
    struct PreparedSqTerm {
        tape: LocalTape,
        root: u32,
        slots: Vec<usize>,
        linear_slots: BTreeSet<usize>,
        joint: Option<JointSqInfo>,
    }
    let mut slot_to_pos: Vec<Option<usize>> = vec![None; dim];
    let mut prepared: Vec<PreparedSqTerm> = Vec::with_capacity(sq_terms.len());
    for st in &sq_terms {
        let slots = expr_slots(&st.inner);
        let w_slots = expr_slots(&st.neg_two_w);
        let mut tape = LocalTape::new();
        let root = tape.push_expr(&st.inner);

        // Single-pass joint affine attempt over all `slots` in `st.inner` (Affine Restriction Lemma).
        for (pos, &s) in slots.iter().enumerate() {
            if s < dim {
                slot_to_pos[s] = Some(pos);
            }
        }
        let mut joint_tape = tape.clone();
        let joint_form = if slots.is_empty() {
            None
        } else {
            joint_tape.affine(root, &|s| slot_to_pos.get(s).copied().flatten())
        };
        for &s in &slots {
            if s < dim {
                slot_to_pos[s] = None;
            }
        }

        let joint = joint_form.map(|jf| {
            let offset_expr = match joint_tape.nodes[jf.offset as usize] {
                TNode::Const(x) => Expr::Const(x),
                _ => simplify_expr(&joint_tape.to_expr(jf.offset)),
            };
            let offset_val = match offset_expr {
                Expr::Const(x) => x,
                _ => offset_expr.eval_f64(&|_| 0.0),
            };
            let offset_nonzero_const = (matches!(offset_expr, Expr::Const(_))
                || expr_slots(&offset_expr).is_empty())
                && offset_val.is_finite()
                && offset_val.abs() > 0.0;
            // Fast path: when offset is a nonzero constant and >= 2 terms have nonzero constant
            // coefficients, every candidate's residual is guaranteed to look like a data
            // likelihood residual, so we can skip building Exprs for the remaining terms.
            if offset_nonzero_const && jf.terms.len() >= 2 {
                let mut nz = 0usize;
                for &(_, cnode) in &jf.terms {
                    let is_nz = match joint_tape.nodes[cnode as usize] {
                        TNode::Const(v) => v != 0.0,
                        _ => simplify_expr(&joint_tape.to_expr(cnode)).as_const() != Some(0.0),
                    };
                    if is_nz {
                        nz += 1;
                        if nz >= 2 {
                            return JointSqInfo {
                                terms: Vec::new(),
                                offset_nonzero_const: true,
                                nonzero_term_count: nz,
                            };
                        }
                    }
                }
            }
            let mut terms = Vec::with_capacity(jf.terms.len());
            let mut nonzero_term_count = 0usize;
            for &(pos, cnode) in &jf.terms {
                let s = slots[pos];
                let (ce, is_nz, ok_sign) = if let TNode::Const(v) = joint_tape.nodes[cnode as usize]
                {
                    let nz = v != 0.0;
                    (Expr::Const(v), nz, v.is_finite() && nz)
                } else {
                    let ce = simplify_expr(&joint_tape.to_expr(cnode));
                    let nz = ce.as_const() != Some(0.0);
                    let ok = nz && (prove_strictly_positive(&ce) || prove_strictly_negative(&ce));
                    (ce, nz, ok)
                };
                if is_nz {
                    nonzero_term_count += 1;
                }
                terms.push((s, ce, ok_sign));
            }
            JointSqInfo {
                terms,
                offset_nonzero_const,
                nonzero_term_count,
            }
        });

        // A single-slot squared term with constant weight and ZERO offset (e.g. `-0.5 * (mu / 2)^2`)
        // marks `mu` as having a constant-scale prior (avoiding data likelihoods like `(theta_j - y_bar_j)^2`).
        if slots.len() == 1 && w_slots.is_empty() {
            let c = slots[0];
            if let Some(j) = &joint {
                if j.terms.len() == 1
                    && expr_slots(&j.terms[0].1).is_empty()
                    && !j.offset_nonzero_const
                    && simplify_expr(&st.inner).eval_f64(&|_| 0.0) == 0.0
                {
                    let mut t = tape.clone();
                    if let Some(form) = t.affine(root, &|s| (s == c).then_some(0))
                        && form.terms.len() == 1
                        && expr_slots(&simplify_expr(&t.to_expr(form.terms[0].1))).is_empty()
                        && simplify_expr(&t.to_expr(form.offset)).as_const() == Some(0.0)
                    {
                        const_prior_slots.insert(c);
                    }
                }
            } else {
                let mut t = tape.clone();
                if let Some(form) = t.affine(root, &|s| (s == c).then_some(0))
                    && form.terms.len() == 1
                    && expr_slots(&simplify_expr(&t.to_expr(form.terms[0].1))).is_empty()
                    && simplify_expr(&t.to_expr(form.offset)).as_const() == Some(0.0)
                {
                    const_prior_slots.insert(c);
                }
            }
        }
        let mut linear_slots = BTreeSet::new();
        // A term with exactly 1 linear slot and a parameter-dependent scale (e.g. `gh / sg`)
        // identifies a genuine marginal child even if a downstream Cholesky term references it.
        let inner_is_data_lik = if let Some(j) = &joint {
            !slots.is_empty() && j.offset_nonzero_const
        } else {
            looks_like_data_likelihood_residual(&st.inner)
        };
        if !inner_is_data_lik {
            if let Some(j) = &joint {
                for &(s, _, _) in &j.terms {
                    linear_slots.insert(s);
                }
            } else {
                for &s in &slots {
                    let mut t = tape.clone();
                    if t.affine(root, &|x| (x == s).then_some(0))
                        .is_some_and(|f| f.terms.len() == 1)
                    {
                        linear_slots.insert(s);
                    }
                }
            }
            if linear_slots.len() == 1 && (!w_slots.is_empty() || slots.len() >= 2) {
                let only = *linear_slots.iter().next().expect("len == 1");
                single_slot_scale_children.insert(only);
            }
            if linear_slots.len() >= 2 {
                for &s in &linear_slots {
                    *sq_slot_counts.entry(s).or_insert(0) += 1;
                }
            }
        }
        prepared.push(PreparedSqTerm {
            tape,
            root,
            slots,
            linear_slots,
            joint,
        });
    }

    // Pass 2a & 2b: Expression squared terms.
    // Pass 2a accepts terms with exactly 1 unclaimed affine candidate slot (treating
    // constant-prior / multi-child shared slots as location parents rather than competing
    // children). Pass 2b then accepts terms whose residual references already-claimed
    // children (e.g., Cholesky dyadic pairs!).
    for allow_claimed_refs in [false, true] {
        for (st, prep) in sq_terms.iter().zip(prepared.iter()) {
            let slots = &prep.slots;
            if slots.is_empty() {
                continue;
            }
            let is_location_parent = |s: usize| -> bool {
                !single_slot_scale_children.contains(&s)
                    && (const_prior_slots.contains(&s)
                        || sq_slot_counts.get(&s).copied().unwrap_or(0) > 1)
            };

            let mut valid_candidates: Vec<(usize, Expr, Expr)> = Vec::new();
            if let Some(j) = &prep.joint {
                // Joint-affine fast path (Affine Restriction Lemma):
                // If offset is a nonzero constant and >= 2 nonzero terms exist, every candidate's
                // residual still has both the nonzero constant and another parameter slot, so
                // `looks_like_data_likelihood_residual(&rest)` is guaranteed true for all slots.
                if j.offset_nonzero_const && j.nonzero_term_count >= 2 {
                    continue;
                }
                // Pre-count non-parent / unclaimed linear slots for O(1) multi-candidate skip.
                let mut non_parent_linear_count = 0usize;
                let mut unclaimed_non_parent_linear_count = 0usize;
                for &(s, ref ce, _) in &j.terms {
                    if ce.as_const() != Some(0.0)
                        && prep.linear_slots.contains(&s)
                        && !is_location_parent(s)
                    {
                        non_parent_linear_count += 1;
                        if !edges_by_child.contains_key(&s) {
                            unclaimed_non_parent_linear_count += 1;
                        }
                    }
                }
                if (!allow_claimed_refs && non_parent_linear_count >= 2)
                    || (allow_claimed_refs && unclaimed_non_parent_linear_count >= 2)
                {
                    continue;
                }
                let mut surviving_c: Option<usize> = None;
                let mut multiple = false;
                for &(c, ref ce, ok_sign) in &j.terms {
                    if !ok_sign || edges_by_child.contains_key(&c) || is_location_parent(c) {
                        continue;
                    }
                    let c_in_lin = ce.as_const() != Some(0.0) && prep.linear_slots.contains(&c);
                    let other_bad = if allow_claimed_refs {
                        unclaimed_non_parent_linear_count > usize::from(c_in_lin)
                    } else {
                        non_parent_linear_count > usize::from(c_in_lin)
                    };
                    if other_bad {
                        continue;
                    }
                    if surviving_c.is_some() {
                        multiple = true;
                        break;
                    }
                    surviving_c = Some(c);
                }
                if multiple {
                    continue;
                }
                if let Some(c) = surviving_c {
                    let mut tape = prep.tape.clone();
                    if let Some(form) = tape.affine(prep.root, &|s| (s == c).then_some(0))
                        && form.terms.len() == 1
                    {
                        let coeff = simplify_expr(&tape.to_expr(form.terms[0].1));
                        let rest = simplify_expr(&tape.to_expr(form.offset));
                        if coeff.as_const() != Some(0.0)
                            && (prove_strictly_positive(&coeff) || prove_strictly_negative(&coeff))
                            && !looks_like_data_likelihood_residual(&rest)
                        {
                            let rest_slots = expr_slots(&rest);
                            let other_conflict = if allow_claimed_refs {
                                rest_slots.iter().any(|&s| {
                                    !edges_by_child.contains_key(&s)
                                        && !is_location_parent(s)
                                        && prep.linear_slots.contains(&s)
                                })
                            } else {
                                rest_slots.iter().any(|&s| {
                                    !is_location_parent(s) && prep.linear_slots.contains(&s)
                                })
                            };
                            if !other_conflict {
                                valid_candidates.push((c, coeff, rest));
                            }
                        }
                    }
                }
            } else {
                for &c in slots {
                    if edges_by_child.contains_key(&c) || is_location_parent(c) {
                        continue;
                    }
                    let mut tape = prep.tape.clone();
                    let root = prep.root;
                    let wi = |s: usize| (s == c).then_some(0);
                    let Some(form) = tape.affine(root, &wi) else {
                        continue;
                    };
                    if form.terms.len() != 1 {
                        continue;
                    }
                    let coeff = simplify_expr(&tape.to_expr(form.terms[0].1));
                    let rest = simplify_expr(&tape.to_expr(form.offset));
                    if coeff.as_const() == Some(0.0) {
                        continue;
                    }
                    if !(prove_strictly_positive(&coeff) || prove_strictly_negative(&coeff)) {
                        continue;
                    }
                    if looks_like_data_likelihood_residual(&rest) {
                        continue;
                    }
                    let rest_slots = expr_slots(&rest);
                    if allow_claimed_refs {
                        let other_unclaimed = rest_slots.iter().any(|&s| {
                            !edges_by_child.contains_key(&s)
                                && !is_location_parent(s)
                                && prep.linear_slots.contains(&s)
                        });
                        if other_unclaimed {
                            continue;
                        }
                    } else {
                        let has_other_candidate = rest_slots
                            .iter()
                            .any(|&s| !is_location_parent(s) && prep.linear_slots.contains(&s));
                        if has_other_candidate {
                            continue;
                        }
                    }
                    valid_candidates.push((c, coeff, rest));
                    if valid_candidates.len() > 1 {
                        break;
                    }
                }
            }
            if valid_candidates.len() != 1 {
                continue;
            }
            let (c, coeff, rest) = valid_candidates.pop().expect("len == 1");
            let abs_coeff = if prove_strictly_positive(&coeff) {
                coeff.clone()
            } else {
                simplify_expr(&-coeff.clone())
            };
            let phi_expr = simplify_expr(
                &(Expr::c(-0.5) * simplify_ln(&st.neg_two_w) - simplify_ln(&abs_coeff)),
            );
            let phi_deps = expr_slots(&phi_expr);
            if phi_deps.is_empty() || phi_deps.contains(&c) {
                continue;
            }
            let log_scale_expr = CompiledScalarExpr::from_expr(&phi_expr);
            if !probe_phi_finite_with(&log_scale_expr, &probe_u1, &probe_u2, &mut probe_scratch) {
                continue;
            }
            let (loc_expr, mu_deps) = if rest.as_const() == Some(0.0) {
                (None, Vec::new())
            } else {
                let mu = simplify_expr(&(-rest / coeff));
                let deps = expr_slots(&mu);
                if deps.contains(&c) {
                    continue;
                }
                (Some(CompiledScalarExpr::from_expr(&mu)), deps)
            };
            let mut parents = phi_deps;
            parents.extend(mu_deps);
            parents.sort_unstable();
            parents.dedup();
            edges_by_child.insert(
                c,
                StructuralFunnelEdge {
                    child: c,
                    parents,
                    loc_expr,
                    log_scale_expr,
                    requires_affine_peel: false,
                },
            );
        }
    }

    // Kahn's algorithm to guarantee a strict topological DAG order (dropping any cycles).
    kahn_topological_sort(&edges_by_child)
}

fn kahn_topological_sort(
    edges_by_child: &BTreeMap<usize, StructuralFunnelEdge>,
) -> Vec<StructuralFunnelEdge> {
    let mut indeg: BTreeMap<usize, usize> = BTreeMap::new();
    let mut dependents: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (&c, e) in edges_by_child {
        let mut d = 0usize;
        for &p in &e.parents {
            if edges_by_child.contains_key(&p) {
                d += 1;
                dependents.entry(p).or_default().push(c);
            }
        }
        indeg.insert(c, d);
    }
    let mut queue: VecDeque<usize> = indeg
        .iter()
        .filter_map(|(&c, &d)| (d == 0).then_some(c))
        .collect();
    let mut ordered = Vec::with_capacity(edges_by_child.len());
    while let Some(c) = queue.pop_front() {
        if let Some(edge) = edges_by_child.get(&c) {
            ordered.push(edge.clone());
        }
        if let Some(deps) = dependents.get(&c) {
            for &child in deps {
                if let Some(d) = indeg.get_mut(&child) {
                    *d -= 1;
                    if *d == 0 {
                        queue.push_back(child);
                    }
                }
            }
        }
    }
    ordered
}

// =======================================================================================
// Certified Schur block extraction (Astra §2.1 + Anneal v06_checkers)
// =======================================================================================

struct JointContTerm {
    unc_coord: usize,
    cnode_slots: Vec<usize>,
    cnode_unc_expr: Option<Expr>,
    cnode_strict_sign: bool,
}

struct CachedSqTerm {
    weight_slots: Vec<usize>,
    weight_strictly_neg: bool,
    weight_unc_expr: Option<Expr>,
    payload_tape: LocalTape,
    payload_root: u32,
    /// Present when `payload` is jointly affine in all continuous slots it touches
    /// (Affine Restriction Lemma: restricting to any `W ⊆ Continuous` needs no re-parse).
    joint_cont_affine: Option<Vec<JointContTerm>>,
}

struct CachedNonSqTerm {
    tape: LocalTape,
    root: u32,
    /// `true` if jointly affine in all continuous slots it touches.
    joint_cont_affine: bool,
}

enum ParsedExprFactor {
    TooComplex,
    Parsed {
        sq_terms: Vec<CachedSqTerm>,
        non_sq_terms: Vec<CachedNonSqTerm>,
        /// Continuous unconstrained coordinates appearing in any squared term's weight.
        weight_cont_coords: HashSet<usize, FastHash>,
        /// Inverted index: continuous unconstrained coordinate -> indices into `sq_terms`.
        sq_by_coord: HashMap<usize, Vec<usize>, FastHash>,
        /// Inverted index: continuous unconstrained coordinate -> indices into `non_sq_terms`.
        non_sq_by_coord: HashMap<usize, Vec<usize>, FastHash>,
    },
}

/// Lazy per-factor cache shared across all `certify_schur_block` calls within one
/// `extract_certified_schur_blocks` invocation.
struct SchurFactorCache {
    /// For each constrained slot `s`, `Some(unc_coord)` if `s` belongs to a `Continuous` block.
    cont_slot_to_unc: Vec<Option<usize>>,
    /// Lazily parsed `FactorKind::Expression` factors indexed by factor id.
    expr_factors: Vec<Option<ParsedExprFactor>>,
    /// Reusable stamp buffer for gathering touching factors of a candidate block.
    factor_stamp: Vec<usize>,
    factor_stamp_ctr: usize,
    /// Reusable stamp buffer for deduplicating expression terms across multi-coord blocks.
    term_stamp: Vec<usize>,
    term_stamp_ctr: usize,
}

impl SchurFactorCache {
    fn new(graph: &FactorGraph) -> Self {
        let mut cont_slot_to_unc = vec![None; graph.n_slots()];
        for b in graph.blocks() {
            if matches!(b.ty, VarType::Continuous) {
                for local in 0..b.con_dim {
                    cont_slot_to_unc[b.con_offset + local] = Some(b.unc_offset + local);
                }
            }
        }
        Self {
            cont_slot_to_unc,
            expr_factors: (0..graph.factors().len()).map(|_| None).collect(),
            factor_stamp: vec![0; graph.factors().len()],
            factor_stamp_ctr: 0,
            term_stamp: Vec::new(),
            term_stamp_ctr: 0,
        }
    }

    fn parse_expr_factor(
        cont_slot_to_unc: &[Option<usize>],
        graph: &FactorGraph,
        fi: usize,
    ) -> ParsedExprFactor {
        let f = &graph.factors()[fi];
        let expr = f.tape.to_expr(f.args[0]);
        let mut terms = Vec::new();
        if !collect_additive(&expr, Expr::c(1.0), &mut terms) {
            return ParsedExprFactor::TooComplex;
        }
        let mut sq_terms = Vec::new();
        let mut non_sq_terms = Vec::new();
        let mut weight_cont_coords: HashSet<usize, FastHash> = HashSet::default();
        let mut sq_by_coord: HashMap<usize, Vec<usize>, FastHash> = HashMap::default();
        let mut non_sq_by_coord: HashMap<usize, Vec<usize>, FastHash> = HashMap::default();
        let mut local_slot_idx: Vec<Option<usize>> = Vec::new();

        for t in terms {
            if t.is_sq {
                let weight_slots = expr_slots(&t.weight);
                for &s in &weight_slots {
                    if let Some(c) = cont_slot_to_unc[s] {
                        weight_cont_coords.insert(c);
                    }
                }
                let inner_slots = expr_slots(&t.payload);
                let mut inner_cont_coords: Vec<usize> = inner_slots
                    .iter()
                    .filter_map(|&s| cont_slot_to_unc[s])
                    .collect();
                inner_cont_coords.sort_unstable();
                inner_cont_coords.dedup();
                if inner_cont_coords.is_empty() {
                    continue;
                }
                let weight_s = simplify_expr(&t.weight);
                let weight_strictly_neg = prove_strictly_negative(&weight_s);
                let weight_unc_expr = {
                    let mut wt = LocalTape::new();
                    let wr = wt.push_expr(&weight_s);
                    tape_root_to_unc_expr(graph, &wt, wr)
                };
                let mut payload_tape = LocalTape::new();
                let payload_root = payload_tape.push_expr(&t.payload);

                // Joint-affine fast path over all continuous slots touched by `t.payload`.
                if local_slot_idx.len() < graph.n_slots() {
                    local_slot_idx.resize(graph.n_slots(), None);
                }
                let mut cont_slots: Vec<(usize, usize)> = Vec::new();
                for &s in &inner_slots {
                    if let Some(c) = cont_slot_to_unc[s] {
                        let idx = cont_slots.len();
                        local_slot_idx[s] = Some(idx);
                        cont_slots.push((s, c));
                    }
                }
                let mut joint_tape = payload_tape.clone();
                let jf = joint_tape.affine(payload_root, &|s| local_slot_idx[s]);
                for &(s, _) in &cont_slots {
                    local_slot_idx[s] = None;
                }
                let joint_cont_affine = jf.map(|form| {
                    form.terms
                        .into_iter()
                        .map(|(idx, cnode)| {
                            let unc_coord = cont_slots[idx].1;
                            if let TNode::Const(v) = joint_tape.nodes[cnode as usize] {
                                return JointContTerm {
                                    unc_coord,
                                    cnode_slots: Vec::new(),
                                    cnode_unc_expr: Some(Expr::Const(v)),
                                    cnode_strict_sign: v.is_finite() && v != 0.0,
                                };
                            }
                            let cnode_slots = joint_tape.slots_of(cnode);
                            let cnode_unc_expr = tape_root_to_unc_expr(graph, &joint_tape, cnode)
                                .map(|e| simplify_expr(&e));
                            let cnode_strict_sign = cnode_unc_expr.as_ref().is_some_and(|ce| {
                                prove_strictly_positive(ce) || prove_strictly_negative(ce)
                            });
                            JointContTerm {
                                unc_coord,
                                cnode_slots,
                                cnode_unc_expr,
                                cnode_strict_sign,
                            }
                        })
                        .collect()
                });

                let tidx = sq_terms.len();
                for c in inner_cont_coords {
                    sq_by_coord.entry(c).or_default().push(tidx);
                }
                sq_terms.push(CachedSqTerm {
                    weight_slots,
                    weight_strictly_neg,
                    weight_unc_expr,
                    payload_tape,
                    payload_root,
                    joint_cont_affine,
                });
            } else {
                let combined = t.weight * t.payload;
                let c_slots = expr_slots(&combined);
                let mut c_cont_coords: Vec<usize> = c_slots
                    .iter()
                    .filter_map(|&s| cont_slot_to_unc[s])
                    .collect();
                c_cont_coords.sort_unstable();
                c_cont_coords.dedup();
                if c_cont_coords.is_empty() {
                    continue;
                }
                let mut tape = LocalTape::new();
                let root = tape.push_expr(&combined);
                if local_slot_idx.len() < graph.n_slots() {
                    local_slot_idx.resize(graph.n_slots(), None);
                }
                let mut cont_slots = Vec::new();
                for &s in &c_slots {
                    if cont_slot_to_unc[s].is_some() {
                        let idx = cont_slots.len();
                        local_slot_idx[s] = Some(idx);
                        cont_slots.push(s);
                    }
                }
                let mut jt = tape.clone();
                let joint_cont_affine = jt.affine(root, &|s| local_slot_idx[s]).is_some();
                for &s in &cont_slots {
                    local_slot_idx[s] = None;
                }
                let tidx = non_sq_terms.len();
                for c in c_cont_coords {
                    non_sq_by_coord.entry(c).or_default().push(tidx);
                }
                non_sq_terms.push(CachedNonSqTerm {
                    tape,
                    root,
                    joint_cont_affine,
                });
            }
        }

        ParsedExprFactor::Parsed {
            sq_terms,
            non_sq_terms,
            weight_cont_coords,
            sq_by_coord,
            non_sq_by_coord,
        }
    }
}

/// Verify in `O(V + E)` that `cpr_colors` has no distance-1 or distance-2 color conflict
/// on a symmetric irreflexive adjacency list `adj`, invoking `v06_cpr_color_conflict` on any
/// closed-neighborhood collision (Lean `IrGraphPlannerIdentities.cpr_dist2_iff_closed_nbhd_nodup`).
#[must_use]
pub fn verify_cpr_coloring(adj: &[Vec<usize>], cpr_colors: &[usize]) -> bool {
    let n = adj.len();
    if cpr_colors.len() != n {
        return false;
    }
    let max_color = cpr_colors.iter().copied().max().map_or(0, |m| m + 1);
    let mut seen_stamp = vec![0usize; max_color];
    let mut seen_vertex = vec![0usize; max_color];
    for (r, nbrs) in adj.iter().enumerate() {
        let stamp = r + 1;
        let cr = cpr_colors[r];
        seen_stamp[cr] = stamp;
        seen_vertex[cr] = r;
        for &u in nbrs {
            if u == r {
                continue;
            }
            let cu = cpr_colors[u];
            if seen_stamp[cu] == stamp {
                let other = seen_vertex[cu];
                if other != u {
                    let (a, b) = if other < u { (other, u) } else { (u, other) };
                    let (Ok(au), Ok(bu), Ok(ca), Ok(cb)) = (
                        u32::try_from(a),
                        u32::try_from(b),
                        u32::try_from(cpr_colors[a]),
                        u32::try_from(cpr_colors[b]),
                    ) else {
                        return false;
                    };
                    if v06_cpr_color_conflict(1, au, bu, ca, cb) != 0 {
                        return false;
                    }
                }
            } else {
                seen_stamp[cu] = stamp;
                seen_vertex[cu] = u;
            }
        }
    }
    true
}

/// Maximum number of distinct upper-triangular base entries stored in [`SparsePrecision`].
const MAX_SYMBOLIC_SPARSE_ENTRIES: usize = 4096;

/// Maximum number of rank-1 quadratic factors stored in [`SymbolicSparsePrec`].
const MAX_SYMBOLIC_RANK1_FACTORS: usize = 4096;

/// Maximum `LinearGaussian` width `p` for symbolic upper-triangular precision assembly
/// (larger `N < P` blocks are handled by `WoodburyLinearBlock`).
const MAX_SYMBOLIC_LINEAR_GAUSSIAN_P: usize = 32;

fn push_unique_schur_block(out: &mut Vec<CertifiedSchurBlock>, block: CertifiedSchurBlock) {
    if !out.iter().any(|b| b.elim_coords == block.elim_coords) {
        out.push(block);
    }
}

/// Extract a maximal independent set of coordinates from a non-diagonal certified block
/// using ascending-degree greedy selection, yielding the largest 1-color diagonal sub-block
/// (e.g. all leaves `theta[1..J]` of a star/arrowhead `[mu, theta[1..J]]`).
fn independent_subblock_coords(block: &CertifiedSchurBlock) -> Vec<usize> {
    let b = block.elim_coords.len();
    let mut adj = vec![Vec::<usize>::new(); b];
    for &(i, j) in &block.support_pairs {
        if i != j {
            adj[i].push(j);
            adj[j].push(i);
        }
    }
    let mut order: Vec<usize> = (0..b).collect();
    order.sort_by_key(|&v| (adj[v].len(), v));
    let mut blocked = vec![false; b];
    let mut chosen = Vec::new();
    for v in order {
        if blocked[v] {
            continue;
        }
        chosen.push(block.elim_coords[v]);
        blocked[v] = true;
        for &nbr in &adj[v] {
            blocked[nbr] = true;
        }
    }
    chosen.sort_unstable();
    chosen
}

fn extract_certified_schur_blocks(graph: &FactorGraph) -> Vec<CertifiedSchurBlock> {
    let dim = graph.dim();
    if dim == 0 {
        return Vec::new();
    }
    let mut cache = SchurFactorCache::new(graph);
    // Candidate blocks:
    // 1. Named continuous unconstrained blocks (e.g. `theta[1..8]` in multi-block Stan models),
    //    plus merged arrowhead extensions incorporating jointly Gaussian scalar hyper-means
    //    (e.g. `mu + theta[1..8]`) while retaining the 1-color diagonal sub-block candidate.
    // 2. For single-vector packed models (e.g. salted `vector[D] z` peeled to `u`), discover
    //    both full multi-color Gaussian blocks AND 1-color diagonal sub-block candidates so
    //    `select_schur_block` never loses a feasible 1-color sub-block to a wider block.
    let mut candidates: Vec<(usize, bool, Vec<usize>)> = graph
        .blocks()
        .iter()
        .filter(|b| {
            matches!(b.ty, VarType::Continuous) && b.unc_dim > 0 && (b.replicated || b.unc_dim >= 2)
        })
        .map(|b| (b.unc_dim, b.replicated, b.coords().collect()))
        .collect();
    candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));

    let mut used_coords = vec![false; dim];
    let mut out = Vec::new();
    for (_sz, _rep, elim_coords) in candidates {
        if elim_coords.len() >= dim || elim_coords.iter().any(|&c| used_coords[c]) {
            continue;
        }
        if let Some(block) = certify_schur_block(graph, &elim_coords, &mut cache, true) {
            for &c in &block.elim_coords {
                used_coords[c] = true;
            }
            push_unique_schur_block(&mut out, block);
        }
    }

    // Coordinate-level discovery strictly for single-block packed vector models (`vector[D] z`
    // peeled to `u`), never partially slicing a named multi-block model.
    if out.is_empty() && graph.blocks().len() == 1 && (3..=512).contains(&dim) {
        // Test each continuous coordinate c individually ONCE and cache the certified result
        // (`compute_diag_prec = false` since discovery only inspects eligibility and parent sets).
        let mut quad_singles: Vec<usize> = Vec::new();
        let mut single_prec_parents: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for c in 0..dim {
            if let Some(single) = certify_schur_block(graph, &[c], &mut cache, false) {
                let parent_coords: Vec<usize> = single
                    .prec_parent_core_indices
                    .iter()
                    .map(|&ci| single.core_coords[ci])
                    .collect();
                single_prec_parents.insert(c, parent_coords);
                quad_singles.push(c);
            }
        }
        if quad_singles.len() >= 2 && quad_singles.len() < dim {
            // Try the full quadratic set first. If it certifies as a non-diagonal (multi-color)
            // block, ALSO extract its maximal independent 1-color diagonal sub-block and
            // precision-parent sub-groups so a wider block never shadows a 1-color sub-block.
            let mut full_is_diagonal = false;
            let mut full_certified = false;
            if let Some(block) = certify_schur_block(graph, &quad_singles, &mut cache, true) {
                full_certified = true;
                full_is_diagonal = block.is_diagonal;
                if !block.is_diagonal {
                    let indep = independent_subblock_coords(&block);
                    if indep.len() >= 2
                        && indep.len() < block.elim_coords.len()
                        && let Some(sub) = certify_schur_block(graph, &indep, &mut cache, true)
                    {
                        push_unique_schur_block(&mut out, sub);
                    }
                }
                push_unique_schur_block(&mut out, block);
            }

            if !full_is_diagonal {
                let mut by_prec_parents: BTreeMap<Vec<usize>, Vec<usize>> = BTreeMap::new();
                for &c in &quad_singles {
                    if let Some(parents) = single_prec_parents.get(&c) {
                        by_prec_parents.entry(parents.clone()).or_default().push(c);
                    }
                }
                let mut groups: Vec<Vec<usize>> = by_prec_parents
                    .into_values()
                    .filter(|g| g.len() >= 2 && g.len() < dim)
                    .collect();
                groups.sort_by_key(|g| core::cmp::Reverse(g.len()));
                let mut group_blocks: Vec<CertifiedSchurBlock> = Vec::new();
                let mut group_used = vec![false; dim];
                for group in groups {
                    if group.iter().any(|&c| group_used[c]) {
                        continue;
                    }
                    if let Some(block) = certify_schur_block(graph, &group, &mut cache, true) {
                        for &c in &block.elim_coords {
                            group_used[c] = true;
                        }
                        group_blocks.push(block.clone());
                        push_unique_schur_block(&mut out, block);
                    }
                }

                // When the full quadratic set failed because of a bilinear spoiler (e.g. `bx`
                // multiplying `x_true` in `measerr199`), combine all compatible multi-coord
                // precision-parent groups disjoint from the primary group's precision parents
                // (e.g. `alpha[1..12] + x_true[1..180]`, yielding a diagonal-hub block arrowhead
                // that shrinks `measerr199`'s core from 19D -> 7D while retaining the 1-color
                // `x_true` sub-block candidate).
                if !full_certified && group_blocks.len() >= 2 {
                    let primary = &group_blocks[0];
                    let primary_parents: BTreeSet<usize> = primary
                        .prec_parent_core_indices
                        .iter()
                        .map(|&ci| primary.core_coords[ci])
                        .collect();
                    let mut combined_groups: Vec<usize> = group_blocks
                        .iter()
                        .flat_map(|b| b.elim_coords.iter().copied())
                        .filter(|c| !primary_parents.contains(c))
                        .collect();
                    combined_groups.sort_unstable();
                    combined_groups.dedup();
                    if combined_groups.len() > primary.elim_coords.len()
                        && combined_groups.len() < dim
                        && let Some(merged) =
                            certify_schur_block(graph, &combined_groups, &mut cache, true)
                    {
                        push_unique_schur_block(&mut out, merged);
                    }
                }
            }
        }
    }
    out
}

/// Symbolic precision accumulator collecting both base upper-triangular entries (e.g.
/// hoisted `LinearGaussian` `X^T X / sigma^2`) and unmerged rank-1 quadratic factors
/// `weight(u) * (sum_k coeff_k(u) w_k)^2`.
struct SparsePrecision {
    tape: LocalTape,
    /// Per upper-triangular entry `(i, j)` (`i <= j`), map from tape node id to scalar weight.
    /// Used for diagonal blocks and for non-rank-1 base entries (`LinearGaussian`).
    diag_entries: BTreeMap<(usize, usize), BTreeMap<u32, f64>>,
    base_entries: BTreeMap<(usize, usize), BTreeMap<u32, f64>>,
    rank1_factors: Vec<SymbolicQuadFactor>,
}

impl SparsePrecision {
    fn new() -> Self {
        Self {
            tape: LocalTape::new(),
            diag_entries: BTreeMap::new(),
            base_entries: BTreeMap::new(),
            rank1_factors: Vec::new(),
        }
    }

    fn add_base_weighted(&mut self, i: usize, j: usize, weight: f64, term: &Expr) -> bool {
        if !weight.is_finite() {
            return false;
        }
        if weight == 0.0 {
            return true;
        }
        let key = (i.min(j), i.max(j));
        if !self.base_entries.contains_key(&key)
            && self.base_entries.len() >= MAX_SYMBOLIC_SPARSE_ENTRIES
        {
            return false;
        }
        let id = self.tape.push_expr(&simplify_expr(term));
        *self
            .base_entries
            .entry(key)
            .or_default()
            .entry(id)
            .or_default() += weight;
        if i == j {
            *self
                .diag_entries
                .entry(key)
                .or_default()
                .entry(id)
                .or_default() += weight;
        }
        true
    }

    /// Accumulate a positive-semidefinite rank-1 quadratic factor
    /// `scale * (sum_a c_a w_{k_a})^2`.
    fn add_rank1(&mut self, coeffs: &[(usize, Expr)], scale: &Expr) -> bool {
        if coeffs.is_empty() {
            return true;
        }
        if coeffs.len() == 1 {
            let (k, ref c) = coeffs[0];
            let term = simplify_expr(&(scale.clone() * c.clone().square()));
            let id = self.tape.push_expr(&term);
            *self
                .diag_entries
                .entry((k, k))
                .or_default()
                .entry(id)
                .or_default() += 1.0;
        }
        if self.rank1_factors.len() >= MAX_SYMBOLIC_RANK1_FACTORS {
            return false;
        }
        let weight = CompiledScalarExpr::from_expr(&simplify_expr(scale));
        let terms = coeffs
            .iter()
            .map(|(k, c)| (*k, CompiledScalarExpr::from_expr(&simplify_expr(c))))
            .collect();
        self.rank1_factors
            .push(SymbolicQuadFactor { weight, terms });
        true
    }

    fn build_entry(tape: &LocalTape, counts: &BTreeMap<u32, f64>) -> CompiledScalarExpr {
        let sum = counts.iter().fold(Expr::c(0.0), |acc, (&id, &n)| {
            if n == 0.0 {
                acc
            } else {
                acc + Expr::c(n) * tape.to_expr(id)
            }
        });
        CompiledScalarExpr::from_expr(&simplify_expr(&sum))
    }

    fn finish_diag(self, elim_dim: usize) -> Vec<CompiledScalarExpr> {
        let empty = BTreeMap::new();
        (0..elim_dim)
            .map(|k| {
                let counts = self.diag_entries.get(&(k, k)).unwrap_or(&empty);
                Self::build_entry(&self.tape, counts)
            })
            .collect()
    }

    fn finish_sparse(self) -> SymbolicSparsePrec {
        let base_entries = self
            .base_entries
            .iter()
            .filter_map(|(&(i, j), counts)| {
                if counts.values().all(|&n| n == 0.0) {
                    return None;
                }
                Some((i, j, Self::build_entry(&self.tape, counts)))
            })
            .collect();
        SymbolicSparsePrec {
            base_entries,
            rank1_factors: self.rank1_factors,
        }
    }
}

#[allow(clippy::too_many_lines)]
fn record_spd_expr_clause(
    coeffs: &[(usize, Expr)],
    has_positive_quad_diag: &mut [bool],
    solo_diag_spd: &mut [bool],
    spd_clauses: &mut Vec<Vec<usize>>,
) {
    let mut active = Vec::with_capacity(coeffs.len());
    let mut all_proven_nonzero = true;
    for (k, c) in coeffs {
        if c.as_const() == Some(0.0) {
            continue;
        }
        if prove_strictly_positive(c) || prove_strictly_negative(c) {
            has_positive_quad_diag[*k] = true;
            active.push(*k);
        } else {
            all_proven_nonzero = false;
        }
    }
    if !all_proven_nonzero {
        return;
    }
    active.sort_unstable();
    active.dedup();
    if active.len() == 1 {
        solo_diag_spd[active[0]] = true;
    } else if active.len() >= 2 {
        spd_clauses.push(active);
    }
}

fn certify_schur_block(
    graph: &FactorGraph,
    elim_coords: &[usize],
    cache: &mut SchurFactorCache,
    compute_diag_prec: bool,
) -> Option<CertifiedSchurBlock> {
    let dim = graph.dim();
    let elim_dim = elim_coords.len();
    if elim_dim == 0 || elim_dim > dim {
        return None;
    }
    let core_dim = dim - elim_dim;
    let max_block_dim = DEFAULT_MAX_SCHUR_BLOCK_DIM.max(u32::try_from(dim).unwrap_or(u32::MAX));
    if v06_schur_block_dims_valid(
        u32::try_from(dim).ok()?,
        u32::try_from(core_dim).ok()?,
        u32::try_from(elim_dim).ok()?,
        max_block_dim,
    ) != 1
    {
        return None;
    }

    let mut coord_to_local: Vec<Option<usize>> = vec![None; dim];
    for (local, &c) in elim_coords.iter().enumerate() {
        coord_to_local[c] = Some(local);
    }
    let mut core_coords = Vec::with_capacity(core_dim);
    let mut core_pos: Vec<Option<usize>> = vec![None; dim];
    for c in 0..dim {
        if coord_to_local[c].is_none() {
            core_pos[c] = Some(core_coords.len());
            core_coords.push(c);
        }
    }

    let SchurFactorCache {
        cont_slot_to_unc,
        expr_factors,
        factor_stamp,
        factor_stamp_ctr,
        term_stamp,
        term_stamp_ctr,
    } = cache;
    let w_index =
        |s: usize| -> Option<usize> { cont_slot_to_unc[s].and_then(|c| coord_to_local[c]) };
    let is_w = |s: usize| w_index(s).is_some();

    // Gather touching factors in ascending index order via `graph.factors_of_coord`.
    *factor_stamp_ctr += 1;
    let f_stamp = *factor_stamp_ctr;
    let mut touching_factors: Vec<usize> = Vec::new();
    for &c in elim_coords {
        for &fi in graph.factors_of_coord(c) {
            if factor_stamp[fi] != f_stamp {
                factor_stamp[fi] = f_stamp;
                touching_factors.push(fi);
            }
        }
    }
    touching_factors.sort_unstable();

    // Check Astra §2.1: zero opaque factors may touch any coordinate in `elim_coords`.
    let has_opaque_touching = touching_factors.iter().any(|&fi| {
        matches!(
            graph.factors()[fi].kind,
            FactorKind::OpaqueLeaf(_) | FactorKind::CompiledOpaque(_)
        )
    });

    let mut has_structural_cert = true;
    let mut precision_spd_ok = true;
    let mut non_diag_terms_psd = true;
    let mut has_positive_quad_diag = vec![false; elim_dim];
    let mut solo_diag_spd = vec![false; elim_dim];
    let mut spd_clauses: Vec<Vec<usize>> = Vec::new();
    let mut prec_acc = compute_diag_prec.then(SparsePrecision::new);

    // Dense bitmatrix for `elim_dim <= 512`, flat off-diagonal list otherwise.
    let use_bitmat = elim_dim <= 512;
    let words = elim_dim.div_ceil(64);
    let mut support_bits: Vec<u64> = if use_bitmat {
        let mut bits = vec![0u64; elim_dim * words];
        for i in 0..elim_dim {
            bits[i * words + (i >> 6)] |= 1u64 << (i & 63);
        }
        bits
    } else {
        Vec::new()
    };
    let mut clique_mask: Vec<u64> = if use_bitmat {
        vec![0u64; words]
    } else {
        Vec::new()
    };
    let mut support_offdiag: Vec<(usize, usize)> = Vec::new();
    let mut prec_parent_core: BTreeSet<usize> = BTreeSet::new();

    let map_unc_to_core = |u_expr: &Expr| -> Option<Expr> {
        let mut slots = Vec::new();
        u_expr.collect_slots(&mut slots);
        if !slots.iter().all(|&unc| core_pos[unc].is_some()) {
            return None;
        }
        Some(u_expr.map_slots(&|unc| core_pos[unc].expect("checked")))
    };
    let unc_expr_in_core = |tape: &LocalTape, node: u32| -> Option<Expr> {
        let u_expr = tape_root_to_unc_expr(graph, tape, node)?;
        map_unc_to_core(&u_expr)
    };

    let mut add_clique = |local_idxs: &[usize]| {
        if local_idxs.len() <= 1 {
            return;
        }
        if use_bitmat {
            clique_mask.fill(0);
            for &j in local_idxs {
                clique_mask[j >> 6] |= 1u64 << (j & 63);
            }
            for &i in local_idxs {
                let row = &mut support_bits[i * words..(i + 1) * words];
                for (r, &m) in row.iter_mut().zip(clique_mask.iter()) {
                    *r |= m;
                }
            }
        } else {
            for (a, &i) in local_idxs.iter().enumerate() {
                for &j in &local_idxs[a + 1..] {
                    support_offdiag.push((i.min(j), i.max(j)));
                }
            }
        }
    };
    let mut record_prec_parents = |slots: &[usize]| {
        for &s in slots {
            for c in graph.scope_of_slots(&[s]) {
                if let Some(ci) = core_pos[c] {
                    prec_parent_core.insert(ci);
                }
            }
        }
    };

    for &fi in &touching_factors {
        let f = &graph.factors()[fi];
        match &f.kind {
            FactorKind::StdNormal if f.args.len() == 1 => {
                let mut tape = f.tape.clone();
                let Some(form) = tape.affine(f.args[0], &w_index) else {
                    has_structural_cert = false;
                    break;
                };
                let locals: Vec<usize> = form.terms.iter().map(|&(k, _)| k).collect();
                let mut coeffs = Vec::with_capacity(form.terms.len());
                let mut all_coeffs_ok = true;
                for &(k, cnode) in &form.terms {
                    if let Some(ce) = unc_expr_in_core(&tape, cnode) {
                        coeffs.push((k, simplify_expr(&ce)));
                    } else {
                        all_coeffs_ok = false;
                    }
                }
                if all_coeffs_ok {
                    record_spd_expr_clause(
                        &coeffs,
                        &mut has_positive_quad_diag,
                        &mut solo_diag_spd,
                        &mut spd_clauses,
                    );
                    if let Some(acc) = prec_acc.as_mut()
                        && !acc.add_rank1(&coeffs, &Expr::c(1.0))
                    {
                        prec_acc = None;
                    }
                } else {
                    prec_acc = None;
                }
                add_clique(&locals);
                for &(_, cnode) in &form.terms {
                    record_prec_parents(&tape.slots_of(cnode));
                }
            }
            FactorKind::Normal if f.args.len() == 3 => {
                if f.tape.depends_on(f.args[2], &is_w) {
                    has_structural_cert = false;
                    break;
                }
                let mut tape = f.tape.clone();
                let Some(fx) = tape.affine(f.args[0], &w_index) else {
                    has_structural_cert = false;
                    break;
                };
                let Some(fm) = tape.affine(f.args[1], &w_index) else {
                    has_structural_cert = false;
                    break;
                };
                let mut locals: Vec<usize> = fx
                    .terms
                    .iter()
                    .chain(fm.terms.iter())
                    .map(|&(k, _)| k)
                    .collect();
                locals.sort_unstable();
                locals.dedup();
                let sig = unc_expr_in_core(&f.tape, f.args[2]).map(|s| simplify_expr(&s));
                let mut coeffs = Vec::with_capacity(locals.len());
                let mut all_coeffs_ok = sig.is_some();
                for &k in &locals {
                    let cx = fx
                        .terms
                        .iter()
                        .find(|&&(j, _)| j == k)
                        .map(|&(_, n)| unc_expr_in_core(&tape, n));
                    let cm = fm
                        .terms
                        .iter()
                        .find(|&&(j, _)| j == k)
                        .map(|&(_, n)| unc_expr_in_core(&tape, n));
                    let coeff_opt = match (cx, cm) {
                        (Some(Some(a)), Some(Some(b))) => Some(simplify_expr(&(a - b))),
                        (Some(Some(a)), None) => Some(simplify_expr(&a)),
                        (None, Some(Some(b))) => Some(simplify_expr(&-b)),
                        _ => None,
                    };
                    if let Some(ce) = coeff_opt {
                        coeffs.push((k, ce));
                    } else {
                        all_coeffs_ok = false;
                    }
                }
                if all_coeffs_ok && let Some(se_s) = sig {
                    if prove_strictly_positive(&se_s) {
                        record_spd_expr_clause(
                            &coeffs,
                            &mut has_positive_quad_diag,
                            &mut solo_diag_spd,
                            &mut spd_clauses,
                        );
                    }
                    if let Some(acc) = prec_acc.as_mut() {
                        let inv_sig2 = simplify_expr(&(Expr::c(1.0) / se_s.square()));
                        if !acc.add_rank1(&coeffs, &inv_sig2) {
                            prec_acc = None;
                        }
                    }
                } else {
                    prec_acc = None;
                }
                add_clique(&locals);
                for &(_, cnode) in fx.terms.iter().chain(fm.terms.iter()) {
                    record_prec_parents(&tape.slots_of(cnode));
                }
                record_prec_parents(&f.tape.slots_of(f.args[2]));
            }
            FactorKind::LinearGaussian(lg) => {
                let noise_start = lg.p
                    + match lg.offset {
                        crate::graph::OffsetKind::None => 0,
                        crate::graph::OffsetKind::Scalar => 1,
                        crate::graph::OffsetKind::PerRow => lg.n,
                    };
                for &na in &f.args[noise_start..] {
                    if f.tape.depends_on(na, &is_w) {
                        has_structural_cert = false;
                        break;
                    }
                    record_prec_parents(&f.tape.slots_of(na));
                }
                if !has_structural_cert {
                    break;
                }
                let mut locals = Vec::new();
                let mut sym_lg_cols: Option<Vec<Option<(usize, f64)>>> = if lg.p
                    <= MAX_SYMBOLIC_LINEAR_GAUSSIAN_P
                    && matches!(lg.noise, crate::graph::NoiseKind::SharedSigma)
                    && matches!(
                        lg.offset,
                        crate::graph::OffsetKind::None | crate::graph::OffsetKind::Scalar
                    )
                    && lg.design.len() == lg.n * lg.p
                {
                    Some(Vec::with_capacity(noise_start))
                } else {
                    None
                };
                for &xa in &f.args[..noise_start] {
                    let mut tape = f.tape.clone();
                    let Some(form) = tape.affine(xa, &w_index) else {
                        has_structural_cert = false;
                        break;
                    };
                    for &(_, cnode) in &form.terms {
                        record_prec_parents(&tape.slots_of(cnode));
                    }
                    if let Some(cols) = sym_lg_cols.as_mut() {
                        match form.terms.as_slice() {
                            [] => cols.push(None),
                            &[(k, cnode)] => {
                                if let Some(val) = unc_expr_in_core(&tape, cnode)
                                    .and_then(|e| simplify_expr(&e).as_const())
                                {
                                    cols.push(Some((k, val)));
                                } else {
                                    sym_lg_cols = None;
                                }
                            }
                            _ => sym_lg_cols = None,
                        }
                    }
                    locals.extend(form.terms.iter().map(|&(k, _)| k));
                }
                if !has_structural_cert {
                    break;
                }
                if let (Some(cols), Some(sig)) = (
                    sym_lg_cols,
                    unc_expr_in_core(&f.tape, f.args[noise_start]).map(|s| simplify_expr(&s)),
                ) {
                    let sig_pos = prove_strictly_positive(&sig);
                    let mut active_cols: Vec<(usize, f64, Option<usize>)> = Vec::new();
                    for (ci, entry) in cols.iter().enumerate() {
                        if let Some((k, scale)) = *entry {
                            let design_col = if ci < lg.p { Some(ci) } else { None };
                            active_cols.push((k, scale, design_col));
                        }
                    }
                    if sig_pos {
                        let mut by_coord: BTreeMap<usize, Vec<(f64, Option<usize>)>> =
                            BTreeMap::new();
                        for &(ka, sa, ca) in &active_cols {
                            by_coord.entry(ka).or_default().push((sa, ca));
                        }
                        let unique_coords = by_coord.len();
                        for (ka, entries) in by_coord {
                            let mut norm_sq = 0.0_f64;
                            for r in 0..lg.n {
                                let mut row_coeff = 0.0_f64;
                                for &(sa, ca) in &entries {
                                    let xa = ca.map_or(1.0, |c| lg.design[r * lg.p + c]);
                                    row_coeff += sa * xa;
                                }
                                norm_sq += row_coeff * row_coeff;
                            }
                            if norm_sq > 0.0 && norm_sq.is_finite() {
                                has_positive_quad_diag[ka] = true;
                                if unique_coords == 1 {
                                    solo_diag_spd[ka] = true;
                                }
                            }
                        }
                    }
                    if let Some(acc) = prec_acc.as_mut() {
                        let inv_sig2 = simplify_expr(&(Expr::c(1.0) / sig.square()));
                        let mut ok = true;
                        for a in 0..active_cols.len() {
                            let (ka, sa, ca) = active_cols[a];
                            for b in a..active_cols.len() {
                                let (kb, sb, cb) = active_cols[b];
                                let mut dot = 0.0_f64;
                                for r in 0..lg.n {
                                    let xa = ca.map_or(1.0, |c| lg.design[r * lg.p + c]);
                                    let xb = cb.map_or(1.0, |c| lg.design[r * lg.p + c]);
                                    dot += xa * xb;
                                }
                                let weight = dot * sa * sb;
                                if !acc.add_base_weighted(ka, kb, weight, &inv_sig2) {
                                    ok = false;
                                    break;
                                }
                            }
                            if !ok {
                                break;
                            }
                        }
                        if !ok {
                            prec_acc = None;
                        }
                    }
                } else {
                    prec_acc = None;
                }
                locals.sort_unstable();
                locals.dedup();
                add_clique(&locals);
            }
            FactorKind::MultiNormalPrec(mvn) => {
                prec_acc = None;
                let d = mvn.d;
                for &pa in &f.args[2 * d..] {
                    if f.tape.depends_on(pa, &is_w) {
                        has_structural_cert = false;
                        break;
                    }
                    record_prec_parents(&f.tape.slots_of(pa));
                }
                if !has_structural_cert {
                    break;
                }
                let mut locals = Vec::new();
                let mut mvn_diag_nonzero = vec![false; elim_dim];
                let prec_has_pos_diag = matches!(
                    mvn.prec,
                    PrecisionKind::Diagonal | PrecisionKind::DenseScaled { .. }
                );
                for j in 0..d {
                    let mut tape = f.tape.clone();
                    let Some(fx) = tape.affine(f.args[j], &w_index) else {
                        has_structural_cert = false;
                        break;
                    };
                    let Some(fm) = tape.affine(f.args[d + j], &w_index) else {
                        has_structural_cert = false;
                        break;
                    };
                    for &(_, cnode) in fx.terms.iter().chain(fm.terms.iter()) {
                        record_prec_parents(&tape.slots_of(cnode));
                    }
                    let mut comp_locals: Vec<usize> = fx
                        .terms
                        .iter()
                        .chain(fm.terms.iter())
                        .map(|&(k, _)| k)
                        .collect();
                    comp_locals.sort_unstable();
                    comp_locals.dedup();
                    if prec_has_pos_diag {
                        for &k in &comp_locals {
                            let cx = fx
                                .terms
                                .iter()
                                .find(|&&(jj, _)| jj == k)
                                .map(|&(_, n)| unc_expr_in_core(&tape, n));
                            let cm = fm
                                .terms
                                .iter()
                                .find(|&&(jj, _)| jj == k)
                                .map(|&(_, n)| unc_expr_in_core(&tape, n));
                            let coeff_opt = match (cx, cm) {
                                (Some(Some(a)), Some(Some(b))) => Some(simplify_expr(&(a - b))),
                                (Some(Some(a)), None) => Some(simplify_expr(&a)),
                                (None, Some(Some(b))) => Some(simplify_expr(&-b)),
                                _ => None,
                            };
                            if let Some(ce) = coeff_opt
                                && (prove_strictly_positive(&ce) || prove_strictly_negative(&ce))
                            {
                                mvn_diag_nonzero[k] = true;
                            }
                        }
                    }
                    locals.extend(comp_locals);
                }
                if !has_structural_cert {
                    break;
                }
                locals.sort_unstable();
                locals.dedup();
                if locals.len() > 1 || !matches!(mvn.prec, PrecisionKind::Diagonal) {
                    non_diag_terms_psd = false;
                }
                if prec_has_pos_diag {
                    for (k, &ok) in mvn_diag_nonzero.iter().enumerate() {
                        if ok {
                            has_positive_quad_diag[k] = true;
                        }
                    }
                }
                add_clique(&locals);
            }
            FactorKind::Expression if f.args.len() == 1 => {
                if expr_factors[fi].is_none() {
                    expr_factors[fi] = Some(SchurFactorCache::parse_expr_factor(
                        cont_slot_to_unc,
                        graph,
                        fi,
                    ));
                }
                let parsed = expr_factors[fi].as_ref().expect("cached");
                let ParsedExprFactor::Parsed {
                    sq_terms,
                    non_sq_terms,
                    weight_cont_coords,
                    sq_by_coord,
                    non_sq_by_coord,
                } = parsed
                else {
                    has_structural_cert = false;
                    break;
                };

                if elim_coords.iter().any(|c| weight_cont_coords.contains(c)) {
                    has_structural_cert = false;
                    break;
                }

                // Gather indices of squared and non-squared terms touching `elim_coords`.
                let mut active_sq: Vec<usize> = Vec::new();
                let mut active_non_sq: Vec<usize> = Vec::new();
                if elim_dim == 1 {
                    let c = elim_coords[0];
                    if let Some(list) = sq_by_coord.get(&c) {
                        active_sq.extend_from_slice(list);
                    }
                    if let Some(list) = non_sq_by_coord.get(&c) {
                        active_non_sq.extend_from_slice(list);
                    }
                } else {
                    let max_t = sq_terms.len().max(non_sq_terms.len());
                    if term_stamp.len() < max_t {
                        term_stamp.resize(max_t, 0);
                    }
                    *term_stamp_ctr += 1;
                    let ts = *term_stamp_ctr;
                    for &c in elim_coords {
                        if let Some(list) = sq_by_coord.get(&c) {
                            for &ti in list {
                                if term_stamp[ti] != ts {
                                    term_stamp[ti] = ts;
                                    active_sq.push(ti);
                                }
                            }
                        }
                    }
                    active_sq.sort_unstable();

                    *term_stamp_ctr += 1;
                    let ts2 = *term_stamp_ctr;
                    for &c in elim_coords {
                        if let Some(list) = non_sq_by_coord.get(&c) {
                            for &ti in list {
                                if term_stamp[ti] != ts2 {
                                    term_stamp[ti] = ts2;
                                    active_non_sq.push(ti);
                                }
                            }
                        }
                    }
                    active_non_sq.sort_unstable();
                }

                for &ti in &active_sq {
                    let sq = &sq_terms[ti];
                    if !sq.weight_strictly_neg {
                        precision_spd_ok = false;
                    }
                    if let Some(joint_terms) = &sq.joint_cont_affine {
                        let mut locals: Vec<usize> = Vec::new();
                        let mut active_jts: Vec<(usize, &JointContTerm)> = Vec::new();
                        for jt in joint_terms {
                            if let Some(k) = coord_to_local[jt.unc_coord] {
                                locals.push(k);
                                active_jts.push((k, jt));
                                record_prec_parents(&jt.cnode_slots);
                            }
                        }
                        if active_jts.len() == 1
                            && prec_acc.is_none()
                            && solo_diag_spd[active_jts[0].0]
                        {
                            // Already certified solo SPD and symbolic precision expressions
                            // are not needed; avoid redundant `map_unc_to_core` clones.
                        } else {
                            let w_in_core = sq.weight_unc_expr.as_ref().and_then(map_unc_to_core);
                            let mut coeffs: Vec<(usize, Expr)> =
                                Vec::with_capacity(active_jts.len());
                            let mut all_coeffs_ok = w_in_core.is_some();
                            for &(k, jt) in &active_jts {
                                if let Some(ce) =
                                    jt.cnode_unc_expr.as_ref().and_then(map_unc_to_core)
                                {
                                    coeffs.push((k, ce));
                                } else {
                                    all_coeffs_ok = false;
                                }
                            }
                            if all_coeffs_ok && let Some(we) = w_in_core {
                                if sq.weight_strictly_neg {
                                    for &(k, jt) in &active_jts {
                                        if jt.cnode_strict_sign {
                                            has_positive_quad_diag[k] = true;
                                        }
                                    }
                                    if !active_jts.is_empty()
                                        && active_jts.iter().all(|(_, jt)| jt.cnode_strict_sign)
                                    {
                                        let mut clause: Vec<usize> =
                                            active_jts.iter().map(|&(k, _)| k).collect();
                                        clause.sort_unstable();
                                        clause.dedup();
                                        if clause.len() == 1 {
                                            solo_diag_spd[clause[0]] = true;
                                        } else if clause.len() >= 2 {
                                            spd_clauses.push(clause);
                                        }
                                    }
                                }
                                if let Some(acc) = prec_acc.as_mut() {
                                    let neg_two_we = simplify_expr(&(Expr::c(-2.0) * we));
                                    if !acc.add_rank1(&coeffs, &neg_two_we) {
                                        prec_acc = None;
                                    }
                                }
                            } else {
                                prec_acc = None;
                            }
                        }
                        add_clique(&locals);
                        record_prec_parents(&sq.weight_slots);
                    } else {
                        let mut tape = sq.payload_tape.clone();
                        let Some(form) = tape.affine(sq.payload_root, &w_index) else {
                            has_structural_cert = false;
                            break;
                        };
                        let locals: Vec<usize> = form.terms.iter().map(|&(k, _)| k).collect();
                        let w_in_core = sq.weight_unc_expr.as_ref().and_then(map_unc_to_core);
                        let mut coeffs = Vec::with_capacity(form.terms.len());
                        let mut all_coeffs_ok = w_in_core.is_some();
                        for &(k, cnode) in &form.terms {
                            if let Some(ce) = unc_expr_in_core(&tape, cnode) {
                                coeffs.push((k, simplify_expr(&ce)));
                            } else {
                                all_coeffs_ok = false;
                            }
                        }
                        if all_coeffs_ok && let Some(we) = w_in_core {
                            if sq.weight_strictly_neg {
                                record_spd_expr_clause(
                                    &coeffs,
                                    &mut has_positive_quad_diag,
                                    &mut solo_diag_spd,
                                    &mut spd_clauses,
                                );
                            }
                            if let Some(acc) = prec_acc.as_mut() {
                                let neg_two_we = simplify_expr(&(Expr::c(-2.0) * we));
                                if !acc.add_rank1(&coeffs, &neg_two_we) {
                                    prec_acc = None;
                                }
                            }
                        } else {
                            prec_acc = None;
                        }
                        add_clique(&locals);
                        record_prec_parents(&sq.weight_slots);
                        for &(_, cnode) in &form.terms {
                            record_prec_parents(&tape.slots_of(cnode));
                        }
                    }
                }
                if !has_structural_cert {
                    break;
                }
                for &ti in &active_non_sq {
                    let nsq = &non_sq_terms[ti];
                    if nsq.joint_cont_affine {
                        continue;
                    }
                    let mut tape = nsq.tape.clone();
                    if tape.affine(nsq.root, &w_index).is_none() {
                        has_structural_cert = false;
                        break;
                    }
                }
                if !has_structural_cert {
                    break;
                }
            }
            _ => {
                has_structural_cert = false;
                break;
            }
        }
    }

    let support_pairs: Vec<(usize, usize)> = if use_bitmat {
        let mut pairs = Vec::with_capacity(elim_dim);
        for i in 0..elim_dim {
            let row = &support_bits[i * words..(i + 1) * words];
            let start_w = i >> 6;
            for (w_off, &word_raw) in row[start_w..].iter().enumerate() {
                let w = start_w + w_off;
                let mut bits = word_raw;
                if w == start_w {
                    bits &= !0u64 << (i & 63);
                }
                while bits != 0 {
                    let tz = bits.trailing_zeros() as usize;
                    let j = (w << 6) + tz;
                    if j < elim_dim {
                        pairs.push((i, j));
                    }
                    bits &= bits - 1;
                }
            }
        }
        pairs
    } else {
        support_offdiag.reserve(elim_dim);
        for i in 0..elim_dim {
            support_offdiag.push((i, i));
        }
        support_offdiag.sort_unstable();
        support_offdiag.dedup();
        support_offdiag
    };
    let is_diagonal = support_pairs.len() == elim_dim;

    // Separate structural eligibility from established SPD: for diagonal blocks positive
    // quadratic diagonals suffice; for non-diagonal blocks require every off-diagonal term
    // to be provably PSD and every coordinate to be grounded by triangular unit propagation
    // from strictly positive solo diagonal terms through strictly-positive-weight affine
    // clauses with provably nonzero coefficients (generalizing 2-variable edges to full-rank
    // triangular factors such as Thin-QR `R_ast^{-1} @ theta` priors).
    let mut grounded_spd = solo_diag_spd;
    if !is_diagonal && non_diag_terms_psd && !spd_clauses.is_empty() {
        let mut remaining: Vec<usize> = spd_clauses.iter().map(Vec::len).collect();
        let mut coord_to_clauses: Vec<Vec<usize>> = vec![Vec::new(); elim_dim];
        for (ci, clause) in spd_clauses.iter().enumerate() {
            for &k in clause {
                coord_to_clauses[k].push(ci);
            }
        }
        let mut queue: VecDeque<usize> = grounded_spd
            .iter()
            .enumerate()
            .filter_map(|(i, &ok)| ok.then_some(i))
            .collect();
        while let Some(v) = queue.pop_front() {
            for &ci in &coord_to_clauses[v] {
                remaining[ci] = remaining[ci].saturating_sub(1);
                if remaining[ci] == 1
                    && let Some(&u) = spd_clauses[ci].iter().find(|&&k| !grounded_spd[k])
                {
                    grounded_spd[u] = true;
                    queue.push_back(u);
                }
            }
        }
    }
    let precision_spd_certified = precision_spd_ok
        && if is_diagonal {
            has_positive_quad_diag.iter().all(|&ok| ok)
        } else {
            non_diag_terms_psd && grounded_spd.iter().all(|&ok| ok)
        };

    if v06_ir_pass_admit_structural(
        u32::from(has_structural_cert),
        u32::from(has_opaque_touching),
        u32::from(precision_spd_certified),
    ) != 1
    {
        return None;
    }

    let mut adj = vec![Vec::new(); elim_dim];
    for &(a, b) in &support_pairs {
        if a != b {
            adj[a].push(b);
            adj[b].push(a);
        }
    }
    let (cpr_colors, n_colors) = greedy_distance2_coloring(&adj);

    // O(V + E) closed-neighborhood CPR verification (invoking `v06_cpr_color_conflict` on any collision).
    if !verify_cpr_coloring(&adj, &cpr_colors) {
        return None;
    }

    let (diag_prec_exprs, sparse_prec_exprs) = match prec_acc {
        Some(acc) if is_diagonal => (Some(acc.finish_diag(elim_dim)), None),
        Some(acc) => {
            let sp = acc.finish_sparse();
            let mut touched = vec![false; elim_dim];
            for &(r, c, _) in &sp.base_entries {
                if r == c {
                    touched[r] = true;
                }
            }
            for f in &sp.rank1_factors {
                for &(k, _) in &f.terms {
                    touched[k] = true;
                }
            }
            if touched.iter().all(|&ok| ok) {
                (None, Some(sp))
            } else {
                (None, None)
            }
        }
        None => (None, None),
    };

    // Always union core variable dependencies directly from symbolic precision expressions
    // so precision parents can never be silently omitted.
    if let Some(exprs) = &diag_prec_exprs {
        for expr in exprs {
            for &ci in &expr.deps {
                prec_parent_core.insert(ci);
            }
        }
    }
    if let Some(sp) = &sparse_prec_exprs {
        for (_, _, expr) in &sp.base_entries {
            for &ci in &expr.deps {
                prec_parent_core.insert(ci);
            }
        }
        for f in &sp.rank1_factors {
            for &ci in &f.weight.deps {
                prec_parent_core.insert(ci);
            }
            for (_, expr) in &f.terms {
                for &ci in &expr.deps {
                    prec_parent_core.insert(ci);
                }
            }
        }
    }

    Some(CertifiedSchurBlock {
        elim_coords: elim_coords.to_vec(),
        core_coords,
        support_pairs,
        cpr_colors,
        n_colors,
        prec_parent_core_indices: prec_parent_core.into_iter().collect(),
        is_diagonal,
        diag_prec_exprs,
        sparse_prec_exprs,
        requires_affine_peel: false,
        precision_spd_certified,
    })
}

fn greedy_distance2_coloring(adj: &[Vec<usize>]) -> (Vec<usize>, usize) {
    let n = adj.len();
    let mut colors = vec![usize::MAX; n];
    let mut forbidden = vec![usize::MAX; n + 1];
    let mut n_colors = 0;
    for v in 0..n {
        let mut used_forbidden = 0usize;
        for &w in &adj[v] {
            let cw = colors[w];
            if cw != usize::MAX && forbidden[cw] != v {
                forbidden[cw] = v;
                used_forbidden += 1;
            }
        }
        if used_forbidden < n_colors {
            'outer: for &w in &adj[v] {
                for &x in &adj[w] {
                    if x != v {
                        let cx = colors[x];
                        if cx != usize::MAX && forbidden[cx] != v {
                            forbidden[cx] = v;
                            used_forbidden += 1;
                            if used_forbidden == n_colors {
                                break 'outer;
                            }
                        }
                    }
                }
            }
        }
        let c = if used_forbidden == n_colors {
            n_colors
        } else {
            let mut c = 0;
            while c < forbidden.len() && forbidden[c] == v {
                c += 1;
            }
            c
        };
        colors[v] = c;
        n_colors = n_colors.max(c + 1);
    }
    (colors, n_colors)
}

// =======================================================================================
// Certified Woodbury low-rank linear-Gaussian regression block extraction (N < P <= 256)
// =======================================================================================

/// Maximum eliminated coefficient dimension `P` accepted for Woodbury collapse.
const MAX_WOODBURY_P_DIM: usize = 256;

/// Peel strictly nonzero scalar multipliers/divisors out of a squared residual
/// `weight * (payload)^2`, rewriting `w * (num / den)^2 -> (w / den^2) * num^2` and
/// `w * (s * sum)^2 -> (w * s^2) * sum^2`.
fn peel_sq_scale(weight: &Expr, payload: Expr) -> (Expr, Expr) {
    let mut w = simplify_expr(weight);
    let mut p = payload;
    loop {
        match p {
            Expr::Un(UnOp::Neg, inner) => {
                p = (*inner).clone();
            }
            Expr::Bin(BinOp::Div, num, den)
                if prove_strictly_positive(&den) || prove_strictly_negative(&den) =>
            {
                let den_sq = simplify_expr(&(*den).clone().square());
                w = simplify_expr(&(w / den_sq));
                p = (*num).clone();
            }
            Expr::Bin(BinOp::Mul, a, b)
                if is_sum_node(&b)
                    && !is_sum_node(&a)
                    && (prove_strictly_positive(&a) || prove_strictly_negative(&a)) =>
            {
                let a_sq = simplify_expr(&(*a).clone().square());
                w = simplify_expr(&(w * a_sq));
                p = (*b).clone();
            }
            Expr::Bin(BinOp::Mul, a, b)
                if is_sum_node(&a)
                    && !is_sum_node(&b)
                    && (prove_strictly_positive(&b) || prove_strictly_negative(&b)) =>
            {
                let b_sq = simplify_expr(&(*b).clone().square());
                w = simplify_expr(&(w * b_sq));
                p = (*a).clone();
            }
            other => return (w, other),
        }
    }
}

/// Extract constant-coefficient linear occurrences of unconstrained coordinates from `e`,
/// recording any slot that appears nonlinearly or with a non-constant coefficient in
/// `non_linear`.
fn extract_const_linear_terms(
    e: &Expr,
    scale: f64,
    coeffs: &mut BTreeMap<usize, f64>,
    non_linear: &mut BTreeSet<usize>,
) {
    if !scale.is_finite() {
        for s in expr_slots(e) {
            non_linear.insert(s);
        }
        return;
    }
    match e {
        Expr::Const(_) => {}
        Expr::Slot(c) => {
            *coeffs.entry(*c).or_insert(0.0) += scale;
        }
        Expr::Un(UnOp::Neg, a) => extract_const_linear_terms(a, -scale, coeffs, non_linear),
        Expr::Bin(BinOp::Add, a, b) => {
            extract_const_linear_terms(a, scale, coeffs, non_linear);
            extract_const_linear_terms(b, scale, coeffs, non_linear);
        }
        Expr::Bin(BinOp::Sub, a, b) => {
            extract_const_linear_terms(a, scale, coeffs, non_linear);
            extract_const_linear_terms(b, -scale, coeffs, non_linear);
        }
        Expr::Bin(BinOp::Mul, a, b) => {
            if let Some(k) = a.as_const() {
                extract_const_linear_terms(b, scale * k, coeffs, non_linear);
            } else if let Some(k) = b.as_const() {
                extract_const_linear_terms(a, scale * k, coeffs, non_linear);
            } else {
                for s in expr_slots(e) {
                    non_linear.insert(s);
                }
            }
        }
        Expr::Bin(BinOp::Div, a, b) => {
            if let Some(k) = b.as_const()
                && k != 0.0
            {
                extract_const_linear_terms(a, scale / k, coeffs, non_linear);
            } else {
                for s in expr_slots(e) {
                    non_linear.insert(s);
                }
            }
        }
        _ => {
            for s in expr_slots(e) {
                non_linear.insert(s);
            }
        }
    }
}

/// One candidate linear-Gaussian likelihood row extracted from either a `LinearGaussian`
/// factor or a quadratic `Expression` summand (`-0.5 / sigma_i^2 * (r_i)^2`).
struct WoodburyLikRow {
    /// Constant linear coefficients `c -> X_{i, c}` in full unconstrained coordinates.
    coeffs: BTreeMap<usize, f64>,
    /// Observation variance expression `sigma_i^2(u)` in full unconstrained coordinates.
    obs_var_unc: Expr,
}

enum WoodburyLikSource {
    LinearGaussian(usize),
    /// Consumed `(factor_idx -> set of collect_additive term indices)` already accounted
    /// for by the Woodbury likelihood rows.
    ExpressionRows(BTreeMap<usize, BTreeSet<usize>>),
    /// Consumed `FactorKind::Normal` factor indices already accounted for by the Woodbury rows.
    NormalFactors(BTreeSet<usize>),
}

struct WoodburyCandidate {
    source: WoodburyLikSource,
    cand_coords: Vec<usize>,
    rows: Vec<WoodburyLikRow>,
}

/// Verify that `elim_coords` forms a strictly sound Woodbury linear-Gaussian block given
/// `cand`, returning either the built block or the subset of `elim_coords` that violated
/// diagonal Gaussianity / prior requirements (so callers can drop e.g. a non-Gaussian
/// intercept into `core_coords` and retry once).
fn try_verify_woodbury_candidate(
    graph: &FactorGraph,
    cand: &WoodburyCandidate,
    elim_coords: &[usize],
) -> Result<WoodburyLinearBlock, BTreeSet<usize>> {
    let dim = graph.dim();
    let n_obs = cand.rows.len();
    let p_dim = elim_coords.len();
    if n_obs == 0 || n_obs >= p_dim || p_dim > MAX_WOODBURY_P_DIM || p_dim >= dim {
        return Err(BTreeSet::new());
    }
    let elim_set: BTreeSet<usize> = elim_coords.iter().copied().collect();
    if elim_set.len() != p_dim {
        return Err(BTreeSet::new());
    }
    let core_coords: Vec<usize> = (0..dim).filter(|c| !elim_set.contains(c)).collect();
    let core_pos: BTreeMap<usize, usize> = core_coords
        .iter()
        .enumerate()
        .map(|(i, &c)| (c, i))
        .collect();
    let map_unc_to_core = |e: &Expr| -> Option<Expr> {
        let slots = expr_slots(e);
        if !slots.iter().all(|c| core_pos.contains_key(c)) {
            return None;
        }
        Some(e.map_slots(&|c| core_pos[&c]))
    };
    let unc_in_core = |tape: &LocalTape, node: u32| -> Option<Expr> {
        let u = tape_root_to_unc_expr(graph, tape, node)?;
        map_unc_to_core(&u)
    };

    // Every observation variance must be strictly positive and free of `elim_coords`.
    let mut obs_var_core = Vec::with_capacity(n_obs);
    for row in &cand.rows {
        let Some(ov) = map_unc_to_core(&row.obs_var_unc).map(|e| simplify_expr(&e)) else {
            return Err(BTreeSet::new());
        };
        if !prove_strictly_positive(&ov) {
            return Err(BTreeSet::new());
        }
        obs_var_core.push(ov);
    }

    let mut coord_to_local = BTreeMap::new();
    for (local, &c) in elim_coords.iter().enumerate() {
        coord_to_local.insert(c, local);
    }
    let w_index_slot = |s: usize| -> Option<usize> {
        let b = &graph.blocks()[graph.block_of_slot(s).0];
        if !matches!(b.ty, VarType::Continuous) {
            return None;
        }
        let local = s - b.con_offset;
        coord_to_local.get(&(b.unc_offset + local)).copied()
    };
    let is_w_slot = |s: usize| w_index_slot(s).is_some();
    let w_index_unc = |c: usize| -> Option<usize> { coord_to_local.get(&c).copied() };

    let mut prior_prec = vec![Expr::c(0.0); p_dim];
    let mut has_prior = vec![false; p_dim];
    let mut bad_coords: BTreeSet<usize> = BTreeSet::new();

    for (fj, other) in graph.factors().iter().enumerate() {
        let touching: Vec<usize> = other
            .scope
            .iter()
            .copied()
            .filter(|c| elim_set.contains(c))
            .collect();
        if touching.is_empty() {
            continue;
        }
        match &other.kind {
            FactorKind::LinearGaussian(_) => {
                if !matches!(cand.source, WoodburyLikSource::LinearGaussian(fi) if fi == fj) {
                    bad_coords.extend(touching);
                }
            }
            FactorKind::StdNormal if other.args.len() == 1 => {
                let mut tape = other.tape.clone();
                let Some(form) = tape.affine(other.args[0], &w_index_slot) else {
                    bad_coords.extend(touching);
                    continue;
                };
                if form.terms.len() != 1 {
                    bad_coords.extend(touching);
                    continue;
                }
                let (k, cnode) = form.terms[0];
                let Some(ce) = unc_in_core(&tape, cnode).map(|e| simplify_expr(&e)) else {
                    bad_coords.extend(touching);
                    continue;
                };
                if !(prove_strictly_positive(&ce) || prove_strictly_negative(&ce)) {
                    bad_coords.extend(touching);
                    continue;
                }
                prior_prec[k] = simplify_expr(&(prior_prec[k].clone() + ce.square()));
                has_prior[k] = true;
            }
            FactorKind::Normal if other.args.len() == 3 => {
                if matches!(&cand.source, WoodburyLikSource::NormalFactors(set) if set.contains(&fj))
                {
                    continue;
                }
                if other.tape.depends_on(other.args[2], &is_w_slot) {
                    bad_coords.extend(touching);
                    continue;
                }
                let mut tape = other.tape.clone();
                let (Some(fx), Some(fm)) = (
                    tape.affine(other.args[0], &w_index_slot),
                    tape.affine(other.args[1], &w_index_slot),
                ) else {
                    bad_coords.extend(touching);
                    continue;
                };
                let mut locals: Vec<usize> = fx
                    .terms
                    .iter()
                    .chain(fm.terms.iter())
                    .map(|&(k, _)| k)
                    .collect();
                locals.sort_unstable();
                locals.dedup();
                if locals.len() != 1 {
                    bad_coords.extend(touching);
                    continue;
                }
                let k = locals[0];
                let cx = fx
                    .terms
                    .iter()
                    .find(|&&(j, _)| j == k)
                    .map(|&(_, n)| unc_in_core(&tape, n));
                let cm = fm
                    .terms
                    .iter()
                    .find(|&&(j, _)| j == k)
                    .map(|&(_, n)| unc_in_core(&tape, n));
                let coeff = match (cx, cm) {
                    (Some(Some(a)), Some(Some(b))) => simplify_expr(&(a - b)),
                    (Some(Some(a)), None) => simplify_expr(&a),
                    (None, Some(Some(b))) => simplify_expr(&-b),
                    _ => {
                        bad_coords.extend(touching);
                        continue;
                    }
                };
                let Some(sig) = unc_in_core(&other.tape, other.args[2]).map(|e| simplify_expr(&e))
                else {
                    bad_coords.extend(touching);
                    continue;
                };
                if !(prove_strictly_positive(&coeff) || prove_strictly_negative(&coeff))
                    || !prove_strictly_positive(&sig)
                {
                    bad_coords.extend(touching);
                    continue;
                }
                prior_prec[k] = simplify_expr(&(prior_prec[k].clone() + (coeff / sig).square()));
                has_prior[k] = true;
            }
            FactorKind::Expression if other.args.len() == 1 => {
                let Some(e_u) = tape_root_to_unc_expr(graph, &other.tape, other.args[0]) else {
                    bad_coords.extend(touching);
                    continue;
                };
                let mut terms = Vec::new();
                if !collect_additive(&e_u, Expr::c(1.0), &mut terms) {
                    bad_coords.extend(touching);
                    continue;
                }
                let consumed_here = match &cand.source {
                    WoodburyLikSource::ExpressionRows(map) => map.get(&fj),
                    WoodburyLikSource::LinearGaussian(_) | WoodburyLikSource::NormalFactors(_) => {
                        None
                    }
                };
                for (ti, t) in terms.into_iter().enumerate() {
                    if consumed_here.is_some_and(|set| set.contains(&ti)) {
                        continue;
                    }
                    if t.is_sq {
                        let (w_s, payload) = peel_sq_scale(&t.weight, t.payload);
                        let w_slots = expr_slots(&w_s);
                        let p_slots = expr_slots(&payload);
                        let term_elim: Vec<usize> = w_slots
                            .iter()
                            .chain(p_slots.iter())
                            .copied()
                            .filter(|c| elim_set.contains(c))
                            .collect();
                        if term_elim.is_empty() {
                            continue;
                        }
                        if w_slots.iter().any(|c| elim_set.contains(c))
                            || !prove_strictly_negative(&w_s)
                        {
                            bad_coords.extend(term_elim);
                            continue;
                        }
                        let mut tape = LocalTape::new();
                        let root = tape.push_expr(&payload);
                        let Some(form) = tape.affine(root, &w_index_unc) else {
                            bad_coords.extend(term_elim);
                            continue;
                        };
                        if form.terms.len() != 1 {
                            bad_coords.extend(term_elim);
                            continue;
                        }
                        let (k, cnode) = form.terms[0];
                        let ce_unc = simplify_expr(&tape.to_expr(cnode));
                        let (Some(we_core), Some(ce_core)) =
                            (map_unc_to_core(&w_s), map_unc_to_core(&ce_unc))
                        else {
                            bad_coords.extend(term_elim);
                            continue;
                        };
                        let neg_two_w = simplify_expr(&(Expr::c(-2.0) * we_core));
                        if !prove_strictly_positive(&neg_two_w)
                            || !(prove_strictly_positive(&ce_core)
                                || prove_strictly_negative(&ce_core))
                        {
                            bad_coords.extend(term_elim);
                            continue;
                        }
                        let contrib = simplify_expr(&(neg_two_w * ce_core.square()));
                        prior_prec[k] = simplify_expr(&(prior_prec[k].clone() + contrib));
                        has_prior[k] = true;
                    } else {
                        let combined = t.weight * t.payload;
                        let c_slots = expr_slots(&combined);
                        let term_elim: Vec<usize> = c_slots
                            .iter()
                            .copied()
                            .filter(|c| elim_set.contains(c))
                            .collect();
                        if term_elim.is_empty() {
                            continue;
                        }
                        let mut tape = LocalTape::new();
                        let root = tape.push_expr(&combined);
                        if tape.affine(root, &w_index_unc).is_none() {
                            bad_coords.extend(term_elim);
                        }
                    }
                }
            }
            _ => {
                bad_coords.extend(touching);
            }
        }
    }

    for (k, &h) in has_prior.iter().enumerate() {
        if !h || !prove_strictly_positive(&prior_prec[k]) {
            bad_coords.insert(elim_coords[k]);
        }
    }
    if !bad_coords.is_empty() {
        return Err(bad_coords);
    }

    let mut design_x = vec![0.0_f64; n_obs * p_dim];
    for (i, row) in cand.rows.iter().enumerate() {
        for (k, &c) in elim_coords.iter().enumerate() {
            let v = row.coeffs.get(&c).copied().unwrap_or(0.0);
            if !v.is_finite() {
                return Err(BTreeSet::new());
            }
            design_x[i * p_dim + k] = v;
        }
    }
    let prior_var_exprs: Vec<CompiledScalarExpr> = prior_prec
        .into_iter()
        .map(|p| CompiledScalarExpr::from_expr(&simplify_expr(&(Expr::c(1.0) / p))))
        .collect();
    let all_same_obs_var = obs_var_core.windows(2).all(|w| w[0] == w[1]);
    let obs_var_exprs: Vec<CompiledScalarExpr> = if all_same_obs_var {
        vec![CompiledScalarExpr::from_expr(&obs_var_core[0])]
    } else {
        obs_var_core
            .iter()
            .map(CompiledScalarExpr::from_expr)
            .collect()
    };

    Ok(WoodburyLinearBlock {
        elim_coords: elim_coords.to_vec(),
        core_coords,
        n_obs,
        p_dim,
        design_x,
        prior_var_exprs,
        obs_var_exprs,
        requires_affine_peel: false,
    })
}

fn finalize_woodbury_candidate(
    graph: &FactorGraph,
    cand: &WoodburyCandidate,
    used_coords: &mut BTreeSet<usize>,
    out: &mut Vec<WoodburyLinearBlock>,
) {
    let mut elim: Vec<usize> = cand
        .cand_coords
        .iter()
        .copied()
        .filter(|c| !used_coords.contains(c))
        .collect();
    // Allow at most one retry dropping non-Gaussian / prior-less coordinates (e.g. a Cauchy
    // intercept `alpha`) into `core_coords` while keeping the Gaussian regression vector `beta`.
    for attempt in 0..2 {
        if cand.rows.is_empty() || cand.rows.len() >= elim.len() || elim.len() > MAX_WOODBURY_P_DIM
        {
            if attempt == 0 && elim.len() > MAX_WOODBURY_P_DIM {
                // Only proceed if a single-pass check can filter down below MAX_WOODBURY_P_DIM;
                // otherwise bail out.
                return;
            }
            return;
        }
        match try_verify_woodbury_candidate(graph, cand, &elim) {
            Ok(block) => {
                used_coords.extend(block.elim_coords.iter().copied());
                out.push(block);
                return;
            }
            Err(bad) if attempt == 0 && !bad.is_empty() => {
                let prev_len = elim.len();
                elim.retain(|c| !bad.contains(c));
                if elim.len() == prev_len {
                    return;
                }
            }
            Err(_) => return,
        }
    }
}

struct ExtractedExprRow {
    factor_idx: usize,
    term_idx: usize,
    obs_var_unc: Expr,
    coeffs: BTreeMap<usize, f64>,
    forbidden: BTreeSet<usize>,
}

/// Pass 3 helper: scan row-by-row `FactorKind::Normal(y_i, alpha + X_i beta, sigma)`
/// factors for qualifying Woodbury likelihood rows.
///
/// Stops scanning as soon as the count of **qualifying** rows reaches `max_rows`
/// (`min(dim - used_coords.len(), MAX_WOODBURY_P_DIM)`), because a valid Woodbury
/// block requires strictly fewer rows than candidate coordinates (`rows.len() < cand_coords.len()`)
/// and `cand_coords.len() <= MAX_WOODBURY_P_DIM`. Only rows that pass the full
/// qualification predicate count toward `max_rows`, so non-qualifying `Normal` factors
/// can never prematurely suppress a valid block.
///
/// Returns `(rows, factors_scanned)` where `rows` is cleared when early-stopped.
fn scan_woodbury_normal_rows(
    graph: &FactorGraph,
    used_coords: &BTreeSet<usize>,
    max_rows: usize,
) -> (Vec<ExtractedExprRow>, usize) {
    let mut normal_rows: Vec<ExtractedExprRow> = Vec::new();
    if max_rows == 0 {
        return (normal_rows, 0);
    }
    let mut factors_scanned = 0_usize;
    for (fi, f) in graph.factors().iter().enumerate() {
        factors_scanned += 1;
        if !matches!(f.kind, FactorKind::Normal) || f.args.len() != 3 || f.scope.len() < 2 {
            continue;
        }
        // Check `x - mu` BEFORE lowering/simplifying `sigma` so heteroscedastic/scan
        // observations with constant `x` and `mu` (e.g. `y[t] ~ normal(0, exp(0.5 * h[t]))`)
        // skip immediately instead of expanding deep `sigma` tapes.
        let (Some(x_u), Some(mu_u)) = (
            tape_root_to_unc_expr(graph, &f.tape, f.args[0]),
            tape_root_to_unc_expr(graph, &f.tape, f.args[1]),
        ) else {
            continue;
        };
        let payload = x_u - mu_u;
        let mut forbidden: BTreeSet<usize> = BTreeSet::new();
        let mut coeffs = BTreeMap::new();
        extract_const_linear_terms(&payload, 1.0, &mut coeffs, &mut forbidden);
        coeffs.retain(|&c, v| {
            !forbidden.contains(&c)
                && !used_coords.contains(&c)
                && matches!(
                    graph.blocks()[graph.block_of_coord(c).0].ty,
                    VarType::Continuous
                )
                && v.is_finite()
                && *v != 0.0
        });
        if coeffs.len() < 2 {
            continue;
        }
        let Some(sig_u) =
            tape_root_to_unc_expr(graph, &f.tape, f.args[2]).map(|e| simplify_expr(&e))
        else {
            continue;
        };
        if !prove_strictly_positive(&sig_u) {
            continue;
        }
        let obs_var_unc = simplify_expr(&sig_u.square());
        forbidden.extend(expr_slots(&obs_var_unc));
        coeffs.retain(|&c, _| !forbidden.contains(&c));
        if coeffs.len() >= 2 {
            normal_rows.push(ExtractedExprRow {
                factor_idx: fi,
                term_idx: 0,
                obs_var_unc,
                coeffs,
                forbidden,
            });
            if normal_rows.len() >= max_rows {
                normal_rows.clear();
                break;
            }
        }
    }
    (normal_rows, factors_scanned)
}

fn extract_woodbury_blocks(graph: &FactorGraph) -> Vec<WoodburyLinearBlock> {
    let dim = graph.dim();
    let mut used_coords: BTreeSet<usize> = BTreeSet::new();
    let mut out = Vec::new();

    // Pass 1: native `FactorKind::LinearGaussian` likelihoods.
    for (fi, f) in graph.factors().iter().enumerate() {
        let FactorKind::LinearGaussian(lg) = &f.kind else {
            continue;
        };
        if lg.n == 0
            || lg.n >= lg.p
            || lg.p > MAX_WOODBURY_P_DIM
            || !matches!(lg.noise, crate::graph::NoiseKind::SharedSigma)
            || lg.design.len() != lg.n * lg.p
            || lg.design.iter().any(|x| !x.is_finite())
            || f.args.len() != lg.n_args()
        {
            continue;
        }
        let mut cand_coords = Vec::with_capacity(lg.p);
        let mut elim_set = BTreeSet::new();
        let mut ok_args = true;
        for &arg in &f.args[..lg.p] {
            let Some(Expr::Slot(c)) =
                tape_root_to_unc_expr(graph, &f.tape, arg).map(|e| simplify_expr(&e))
            else {
                ok_args = false;
                break;
            };
            let blk = &graph.blocks()[graph.block_of_coord(c).0];
            if !matches!(blk.ty, VarType::Continuous)
                || used_coords.contains(&c)
                || !elim_set.insert(c)
            {
                ok_args = false;
                break;
            }
            cand_coords.push(c);
        }
        if !ok_args || cand_coords.len() >= dim {
            continue;
        }
        let noise_start = lg.p
            + match lg.offset {
                crate::graph::OffsetKind::None => 0,
                crate::graph::OffsetKind::Scalar => 1,
                crate::graph::OffsetKind::PerRow => lg.n,
            };
        // Offsets and noise must be free of `cand_coords`.
        let mut offset_ok = true;
        for &a in &f.args[lg.p..noise_start] {
            let Some(u) = tape_root_to_unc_expr(graph, &f.tape, a) else {
                offset_ok = false;
                break;
            };
            if expr_slots(&u).iter().any(|c| elim_set.contains(c)) {
                offset_ok = false;
                break;
            }
        }
        if !offset_ok {
            continue;
        }
        let Some(sigma_unc) =
            tape_root_to_unc_expr(graph, &f.tape, f.args[noise_start]).map(|e| simplify_expr(&e))
        else {
            continue;
        };
        if expr_slots(&sigma_unc).iter().any(|c| elim_set.contains(c))
            || !prove_strictly_positive(&sigma_unc)
        {
            continue;
        }
        let obs_var_unc = simplify_expr(&sigma_unc.square());
        let mut rows = Vec::with_capacity(lg.n);
        for i in 0..lg.n {
            let mut coeffs = BTreeMap::new();
            for (k, &c) in cand_coords.iter().enumerate() {
                let v = lg.design[i * lg.p + k];
                if v != 0.0 {
                    coeffs.insert(c, v);
                }
            }
            rows.push(WoodburyLikRow {
                coeffs,
                obs_var_unc: obs_var_unc.clone(),
            });
        }
        let cand = WoodburyCandidate {
            source: WoodburyLikSource::LinearGaussian(fi),
            cand_coords,
            rows,
        };
        finalize_woodbury_candidate(graph, &cand, &mut used_coords, &mut out);
    }

    // Pass 2: hand-written `FactorKind::Expression` Gaussian quadratic likelihoods
    // (e.g. `-0.5 * dot_self(y - (alpha + X * beta)) * exp(-2.0 * log_sigma)` or
    // `-0.5 * dot_self((y - X * beta) / sigma)`), both single-factor (`dot_self`) and
    // multi-factor (`for (i in 1:N) target += -0.5 * square(...)`).
    let mut single_row_pool: Vec<ExtractedExprRow> = Vec::new();
    for (fi, f) in graph.factors().iter().enumerate() {
        if !matches!(f.kind, FactorKind::Expression)
            || f.args.len() != 1
            || f.scope.len() < 2
            || !tape_may_contain_square(&f.tape)
        {
            continue;
        }
        let Some(e_u) = tape_root_to_unc_expr(graph, &f.tape, f.args[0]) else {
            continue;
        };
        let mut terms = Vec::new();
        if !collect_additive(&e_u, Expr::c(1.0), &mut terms) {
            continue;
        }
        let mut factor_rows: Vec<ExtractedExprRow> = Vec::new();
        for (ti, t) in terms.into_iter().enumerate() {
            if !t.is_sq {
                continue;
            }
            let (w_s, payload) = peel_sq_scale(&t.weight, t.payload);
            if !prove_strictly_negative(&w_s) {
                continue;
            }
            let inv_var = simplify_expr(&(Expr::c(-2.0) * w_s));
            if !prove_strictly_positive(&inv_var) {
                continue;
            }
            let obs_var_unc = simplify_expr(&(Expr::c(1.0) / inv_var));
            let mut forbidden: BTreeSet<usize> = expr_slots(&obs_var_unc).into_iter().collect();
            let mut coeffs = BTreeMap::new();
            extract_const_linear_terms(&payload, 1.0, &mut coeffs, &mut forbidden);
            coeffs.retain(|&c, v| {
                !forbidden.contains(&c)
                    && !used_coords.contains(&c)
                    && matches!(
                        graph.blocks()[graph.block_of_coord(c).0].ty,
                        VarType::Continuous
                    )
                    && v.is_finite()
                    && *v != 0.0
            });
            if coeffs.len() >= 2 {
                factor_rows.push(ExtractedExprRow {
                    factor_idx: fi,
                    term_idx: ti,
                    obs_var_unc,
                    coeffs,
                    forbidden,
                });
            }
        }
        if factor_rows.is_empty() {
            continue;
        }
        if factor_rows.len() == 1 {
            single_row_pool.push(factor_rows.pop().expect("len == 1"));
            continue;
        }
        let mut all_forbidden = BTreeSet::new();
        let mut cand_set = BTreeSet::new();
        let mut consumed = BTreeMap::<usize, BTreeSet<usize>>::new();
        let mut rows = Vec::with_capacity(factor_rows.len());
        for r in factor_rows {
            all_forbidden.extend(r.forbidden);
            cand_set.extend(r.coeffs.keys().copied());
            consumed.entry(r.factor_idx).or_default().insert(r.term_idx);
            rows.push(WoodburyLikRow {
                coeffs: r.coeffs,
                obs_var_unc: r.obs_var_unc,
            });
        }
        let cand_coords: Vec<usize> = cand_set
            .into_iter()
            .filter(|c| !all_forbidden.contains(c) && !used_coords.contains(c))
            .collect();
        let cand = WoodburyCandidate {
            source: WoodburyLikSource::ExpressionRows(consumed),
            cand_coords,
            rows,
        };
        finalize_woodbury_candidate(graph, &cand, &mut used_coords, &mut out);
    }

    // Group row-by-row `for (i in 1:N) target += -0.5 * square(...)` expression factors
    // sharing the same candidate regression coordinates.
    if !single_row_pool.is_empty() {
        let mut all_forbidden = BTreeSet::new();
        let mut cand_set = BTreeSet::new();
        let mut consumed = BTreeMap::<usize, BTreeSet<usize>>::new();
        let mut rows = Vec::with_capacity(single_row_pool.len());
        for r in single_row_pool {
            all_forbidden.extend(r.forbidden);
            cand_set.extend(r.coeffs.keys().copied());
            consumed.entry(r.factor_idx).or_default().insert(r.term_idx);
            rows.push(WoodburyLikRow {
                coeffs: r.coeffs,
                obs_var_unc: r.obs_var_unc,
            });
        }
        let cand_coords: Vec<usize> = cand_set
            .into_iter()
            .filter(|c| !all_forbidden.contains(c) && !used_coords.contains(c))
            .collect();
        if rows.len() < cand_coords.len() && cand_coords.len() <= MAX_WOODBURY_P_DIM {
            let cand = WoodburyCandidate {
                source: WoodburyLikSource::ExpressionRows(consumed),
                cand_coords,
                rows,
            };
            finalize_woodbury_candidate(graph, &cand, &mut used_coords, &mut out);
        }
    }

    // Pass 3: row-by-row `FactorKind::Normal(y_i, alpha + X_i beta, sigma)` likelihoods
    // (common in native `.num` plated linear regressions like `friends_horseshoe_sparse`).
    let max_normal_rows = dim
        .saturating_sub(used_coords.len())
        .min(MAX_WOODBURY_P_DIM);
    let (normal_rows, _factors_scanned) =
        scan_woodbury_normal_rows(graph, &used_coords, max_normal_rows);
    if !normal_rows.is_empty() {
        let mut all_forbidden = BTreeSet::new();
        let mut cand_set = BTreeSet::new();
        let mut consumed = BTreeSet::new();
        let mut rows = Vec::with_capacity(normal_rows.len());
        for r in normal_rows {
            all_forbidden.extend(r.forbidden);
            cand_set.extend(r.coeffs.keys().copied());
            consumed.insert(r.factor_idx);
            rows.push(WoodburyLikRow {
                coeffs: r.coeffs,
                obs_var_unc: r.obs_var_unc,
            });
        }
        let cand_coords: Vec<usize> = cand_set
            .into_iter()
            .filter(|c| !all_forbidden.contains(c) && !used_coords.contains(c))
            .collect();
        if rows.len() < cand_coords.len() && cand_coords.len() <= MAX_WOODBURY_P_DIM {
            let cand = WoodburyCandidate {
                source: WoodburyLikSource::NormalFactors(consumed),
                cand_coords,
                rows,
            };
            finalize_woodbury_candidate(graph, &cand, &mut used_coords, &mut out);
        }
    }

    out
}

// =======================================================================================
// Exact uncollapsed-GP marginal collapse extraction
// =======================================================================================

/// Convert an expression over constrained `FactorGraph` slots into an expression over
/// unconstrained `core_coords` (`0..core_pos.len()`). Returns `None` if any slot maps
/// outside `core_pos` or belongs to a non-elementwise transform block.
fn expr_to_unc_core(
    graph: &FactorGraph,
    expr: &Expr,
    core_pos: &BTreeMap<usize, usize>,
) -> Option<Expr> {
    let mut tape = LocalTape::new();
    let root = tape.push_expr(expr);
    let unc = tape_root_to_unc_expr(graph, &tape, root)?;
    let slots = expr_slots(&unc);
    if !slots.iter().all(|c| core_pos.contains_key(c)) {
        return None;
    }
    Some(simplify_expr(&unc.map_slots(&|c| core_pos[&c])))
}

/// Build an [`UncollapsedGpSpec`] from a single raw uncollapsed-GP likelihood candidate,
/// verifying:
/// 1. Every latent `z_gp[i]` is unconstrained continuous and carries exact `StdNormal` prior.
/// 2. No other non-GP factor touches any `z_gp[i]` and no other `OpaqueLeaf` exists.
/// 3. All kernel / mean / noise expressions depend solely on `core_coords`.
/// 4. The residual core prior graph compiles cleanly to a [`CompiledDensity`].
fn extract_uncollapsed_gp(
    graph: &FactorGraph,
    raws: &[RawUncollapsedGp],
    requires_affine_peel: bool,
) -> Option<UncollapsedGpSpec> {
    if raws.len() != 1 {
        return None;
    }
    let raw = &raws[0];
    let n = raw.n_obs;
    let dim = graph.dim();
    if !(4..=512).contains(&n)
        || n >= dim
        || raw.z_slots.len() != n
        || raw.sq_dist.len() != n * n
        || raw.diag_jitter.len() != n
        || raw.residual_offset.len() != n
        || raw.opaque_factor_idx >= graph.factors().len()
    {
        return None;
    }
    // Map latent slots `z_slots` to distinct unconstrained continuous coordinates.
    let mut elim_coords = Vec::with_capacity(n);
    let mut elim_set = BTreeSet::new();
    for &s in &raw.z_slots {
        if s >= graph.n_slots() {
            return None;
        }
        let blk = &graph.blocks()[graph.block_of_slot(s).0];
        if !matches!(blk.ty, VarType::Continuous) {
            return None;
        }
        let coord = blk.unc_offset + (s - blk.con_offset);
        if coord >= dim || !elim_set.insert(coord) {
            return None;
        }
        elim_coords.push(coord);
    }
    let core_coords: Vec<usize> = (0..dim).filter(|c| !elim_set.contains(c)).collect();
    if core_coords.is_empty() {
        return None;
    }
    let core_pos: BTreeMap<usize, usize> = core_coords
        .iter()
        .enumerate()
        .map(|(i, &c)| (c, i))
        .collect();

    // Verify exact `StdNormal(z_gp[i])` prior on every eliminated coordinate, and ensure
    // no other factor touches `elim_coords` and no other `OpaqueLeaf` exists.
    let mut std_normal_seen = vec![false; n];
    let mut std_normal_factors = BTreeSet::new();
    let elim_local: BTreeMap<usize, usize> = elim_coords
        .iter()
        .enumerate()
        .map(|(i, &c)| (c, i))
        .collect();

    for (fi, f) in graph.factors().iter().enumerate() {
        if fi == raw.opaque_factor_idx {
            if !matches!(
                f.kind,
                FactorKind::OpaqueLeaf(_) | FactorKind::CompiledOpaque(_)
            ) {
                return None;
            }
            continue;
        }
        if matches!(
            f.kind,
            FactorKind::OpaqueLeaf(_) | FactorKind::CompiledOpaque(_)
        ) {
            return None;
        }
        let touches_elim = f.scope.iter().any(|c| elim_set.contains(c));
        if touches_elim {
            if matches!(f.kind, FactorKind::StdNormal)
                && f.args.len() == 1
                && let Some(Expr::Slot(c)) =
                    tape_root_to_unc_expr(graph, &f.tape, f.args[0]).map(|e| simplify_expr(&e))
                && let Some(&local_i) = elim_local.get(&c)
                && !std_normal_seen[local_i]
            {
                std_normal_seen[local_i] = true;
                std_normal_factors.insert(fi);
            } else {
                return None;
            }
        }
    }
    if std_normal_seen.iter().any(|&seen| !seen) {
        return None;
    }

    // Compile kernel, scaling, offset, and noise expressions in unconstrained `core_coords`.
    let r_scale_expr =
        CompiledScalarExpr::from_expr(&expr_to_unc_core(graph, &raw.r_scale, &core_pos)?);
    let r_rate_expr =
        CompiledScalarExpr::from_expr(&expr_to_unc_core(graph, &raw.r_rate, &core_pos)?);
    let alpha_expr =
        CompiledScalarExpr::from_expr(&expr_to_unc_core(graph, &raw.alpha, &core_pos)?);
    let sigma2_expr =
        CompiledScalarExpr::from_expr(&expr_to_unc_core(graph, &raw.sigma2, &core_pos)?);
    let mut residual_offset_exprs = Vec::with_capacity(n);
    for off in &raw.residual_offset {
        residual_offset_exprs.push(CompiledScalarExpr::from_expr(&expr_to_unc_core(
            graph, off, &core_pos,
        )?));
    }

    // Assemble the core-only prior `FactorGraph` over unconstrained `core_coords` (`0..c`),
    // adding elementwise transform Jacobians for any constrained core parameters.
    let mut core_prior_graph = FactorGraph::new();
    core_prior_graph
        .add_block("u_core", VarType::Continuous, &[core_coords.len()], false)
        .ok()?;
    for (j, &c) in core_coords.iter().enumerate() {
        let blk = &graph.blocks()[graph.block_of_coord(c).0];
        let jac_expr = match blk.ty {
            VarType::Continuous => None,
            VarType::Constrained(
                SupportConstraint::LowerBound(_) | SupportConstraint::UpperBound(_),
            ) => Some(Expr::Slot(j)),
            VarType::Constrained(SupportConstraint::Bounded { lo, hi }) => {
                let width = hi - lo;
                if !(width > 0.0 && width.is_finite()) {
                    return None;
                }
                let y = Expr::Slot(j);
                Some(Expr::c(width.ln()) - (-y.clone()).softplus() - y.softplus())
            }
            _ => return None,
        };
        if let Some(je) = jac_expr {
            core_prior_graph
                .add_factor(format!("core_jacobian[{j}]"), FactorKind::Expression, &[je])
                .ok()?;
        }
    }
    for (fi, f) in graph.factors().iter().enumerate() {
        if fi == raw.opaque_factor_idx || std_normal_factors.contains(&fi) {
            continue;
        }
        let mut mapped_args = Vec::with_capacity(f.args.len());
        for &arg in &f.args {
            let unc = tape_root_to_unc_expr(graph, &f.tape, arg)?;
            let slots = expr_slots(&unc);
            if !slots.iter().all(|c| core_pos.contains_key(c)) {
                return None;
            }
            mapped_args.push(simplify_expr(&unc.map_slots(&|c| core_pos[&c])));
        }
        core_prior_graph
            .add_factor(f.label.clone(), f.kind.clone(), &mapped_args)
            .ok()?;
    }

    // Verify the core prior graph compiles cleanly before advertising the spec.
    if CompiledDensity::compile(&core_prior_graph).is_err() {
        return None;
    }

    Some(UncollapsedGpSpec {
        n_obs: n,
        elim_coords,
        core_coords,
        sq_dist: raw.sq_dist.clone(),
        diag_jitter: raw.diag_jitter.clone(),
        r_scale_expr,
        r_rate_expr,
        alpha_expr,
        residual_offset_exprs,
        sigma2_expr,
        includes_normal_norm: raw.includes_normal_norm,
        core_prior_graph,
        requires_affine_peel,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compiled_density::DensityScratch;

    #[test]
    fn strip_guards_is_linear_on_shared_dags() {
        // `h[k+1] = (guard(h[k]) + h[k]) + 0.5 * h[k]` has over 3^64 paths but O(64) nodes.
        let mut h = Expr::Slot(0);
        for _ in 0..64 {
            let guard = (h.clone().abs() + Expr::c(1.0)).apply(UnOp::AssertPosFinite);
            h = guard + h.clone() + Expr::c(0.5) * h;
        }
        let stripped = strip_guards(&h);
        let mut tape = LocalTape::new();
        tape.push_expr(&stripped);
        assert!(tape.len() < 64 * 6, "{} nodes", tape.len());
        assert!(
            !tape
                .nodes
                .iter()
                .any(|n| matches!(n, TNode::Un(UnOp::AssertPosFinite, _)))
        );
        assert_eq!(expr_slots(&simplify_expr(&stripped)), [0]);
    }

    #[test]
    fn strip_guards_preserves_in_support_value() {
        let (a, b) = (Expr::Slot(0), Expr::Slot(1).exp());
        let q = a / b.clone();
        let guarded = b.abs().apply(UnOp::AssertPosFinite) + q.clone();
        let at = |s: usize| [1.7, -0.4][s];
        let want = q.eval_f64(&at);
        assert!((guarded.eval_f64(&at) - want).abs() < 1e-15);
        assert!((strip_guards(&guarded).eval_f64(&at) - want).abs() < 1e-15);
        assert_eq!(simplify_expr(&strip_guards(&guarded)), q);
    }

    fn dense_salt_json(d: usize) -> (Vec<f64>, Vec<f64>, String, String) {
        let mut a = vec![0.0_f64; d * d];
        let mut b = vec![0.0_f64; d];
        for i in 0..d {
            b[i] = 0.25 * ((i as f64) * 0.37).sin() - 0.1;
            for j in 0..d {
                let off = 0.04 * (((i * 7 + j * 13) as f64) * 0.23).sin() / (d as f64).sqrt();
                a[i * d + j] = if i == j {
                    1.2 + 0.3 * ((i as f64) * 0.19).cos() + off
                } else {
                    off
                };
            }
        }
        let rows: Vec<String> = (0..d)
            .map(|i| {
                let row: Vec<String> = (0..d).map(|j| format!("{}", a[i * d + j])).collect();
                format!("[{}]", row.join(","))
            })
            .collect();
        let b_str: Vec<String> = b.iter().map(|v| format!("{v}")).collect();
        (
            a,
            b,
            format!("[{}]", rows.join(",")),
            format!("[{}]", b_str.join(",")),
        )
    }

    #[test]
    fn peeled_compiled_density_matches_unpeeled_for_salted_bnn_and_funnel() {
        // 1. Salted BNN (P=8, H=10, N=48 => D=90) where `!compiles_well(&mg.graph)` exercises
        //    `lift_density_peeled` directly.
        let (n, p, h) = (48_usize, 8_usize, 10_usize);
        let d = (p + 1) * h;
        let (a, b, a_json, b_json) = dense_salt_json(d);
        let x_rows: Vec<String> = (0..n)
            .map(|i| {
                let row: Vec<String> = (0..p)
                    .map(|j| format!("{:.12}", (((i * 11 + j * 5) as f64) * 0.31).sin()))
                    .collect();
                format!("[{}]", row.join(","))
            })
            .collect();
        let y_vals: Vec<String> = (0..n)
            .map(|i| format!("{:.12}", ((i as f64) * 0.43).cos()))
            .collect();
        let mir = r"
        ((input_vars
          ((D <opaque> SInt)
           (N <opaque> SInt)
           (P <opaque> SInt)
           (H <opaque> SInt)
           (A <opaque> (SMatrix AoS (Var D) (Var D)))
           (b <opaque> (SVector AoS (Var D)))
           (X <opaque> (SMatrix AoS (Var N) (Var P)))
           (y <opaque> (SVector AoS (Var N)))))
         (prepare_data
          ((Decl (decl_adtype DataOnly) (decl_id D) (decl_type (Sized SInt)) (initialize Default))
           (Decl (decl_adtype DataOnly) (decl_id N) (decl_type (Sized SInt)) (initialize Default))
           (Decl (decl_adtype DataOnly) (decl_id P) (decl_type (Sized SInt)) (initialize Default))
           (Decl (decl_adtype DataOnly) (decl_id H) (decl_type (Sized SInt)) (initialize Default))
           (Decl (decl_adtype DataOnly) (decl_id A) (decl_type (Sized (SMatrix AoS (Var D) (Var D)))) (initialize Default))
           (Decl (decl_adtype DataOnly) (decl_id b) (decl_type (Sized (SVector AoS (Var D)))) (initialize Default))
           (Decl (decl_adtype DataOnly) (decl_id X) (decl_type (Sized (SMatrix AoS (Var N) (Var P)))) (initialize Default))
           (Decl (decl_adtype DataOnly) (decl_id y) (decl_type (Sized (SVector AoS (Var N)))) (initialize Default))))
         (log_prob
          ((Decl (decl_adtype AutoDiffable) (decl_id z) (decl_type (Sized (SVector AoS (Var D)))) (initialize Unassigned))
           (Decl (decl_adtype AutoDiffable) (decl_id u) (decl_type (Sized (SVector AoS (Var D))))
            (initialize (Assign (FunApp (StanLib Plus__) ((FunApp (StanLib Times__) ((Var A) (Var z))) (Var b))))))
           (Decl (decl_adtype AutoDiffable) (decl_id W1) (decl_type (Sized (SMatrix AoS (Var P) (Var H))))
            (initialize (Assign (FunApp (StanLib to_matrix)
             ((Indexed (Var u) ((Between (Lit Int 1) (FunApp (StanLib Times__) ((Var P) (Var H))))))
              (Var P) (Var H))))))
           (Decl (decl_adtype AutoDiffable) (decl_id w2) (decl_type (Sized (SVector AoS (Var H))))
            (initialize (Assign (Indexed (Var u)
             ((Between (FunApp (StanLib Plus__) ((FunApp (StanLib Times__) ((Var P) (Var H))) (Lit Int 1))) (Var D)))))))
           (Decl (decl_adtype AutoDiffable) (decl_id hidden) (decl_type (Sized (SMatrix AoS (Var N) (Var H))))
            (initialize (Assign (FunApp (StanLib tanh) ((FunApp (StanLib Times__) ((Var X) (Var W1))))))))
           (Decl (decl_adtype AutoDiffable) (decl_id pred) (decl_type (Sized (SVector AoS (Var N))))
            (initialize (Assign (FunApp (StanLib Times__) ((Var hidden) (Var w2))))))
           (TargetPE (FunApp (StanLib normal_lpdf) ((Var u) (Lit Real 0.0) (Lit Real 1.0))))
           (TargetPE (FunApp (StanLib normal_lpdf) ((Var y) (Var pred) (Lit Real 0.5))))))
         (output_vars
          ((z <opaque> ((out_unconstrained_st (SVector AoS (Var D)))
               (out_constrained_st (SVector AoS (Var D)))
               (out_block Parameters)
               (out_trans Identity))))))
        ";
        let data = format!(
            r#"{{"D":{d},"N":{n},"P":{p},"H":{h},"A":{a_json},"b":{b_json},"X":[{}],"y":[{}]}}"#,
            x_rows.join(","),
            y_vals.join(",")
        );
        let mg = ModelGraph::from_stan_mir(mir, None, &data).unwrap();
        assert!(mg.affine_peel.is_some());
        assert!(
            !compiles_well(&mg.graph),
            "salted BNN must exercise lift_density_peeled"
        );
        let z_density = mg.compile_density().unwrap();
        let u_density = mg.compile_peeled_density().unwrap().unwrap();
        assert!(
            u_density.stats().operations < z_density.stats().operations,
            "peeled BNN should omit the leading affine matvec ops: {} vs {}",
            u_density.stats().operations,
            z_density.stats().operations
        );

        let mut sc = DensityScratch::default();
        let z: Vec<f64> = (0..d)
            .map(|i| 0.3 * ((i as f64) * 0.41).sin() - 0.05)
            .collect();
        let mut u = vec![0.0; d];
        for i in 0..d {
            u[i] = b[i] + (0..d).map(|j| a[i * d + j] * z[j]).sum::<f64>();
        }
        let mut grad_z = vec![0.0; d];
        let mut grad_u = vec![0.0; d];
        let lp_z = z_density.log_density_grad(&z, &mut grad_z, &mut sc);
        let lp_u = u_density.log_density_grad(&u, &mut grad_u, &mut sc);
        assert!((lp_z - lp_u).abs() < 1e-11, "lp_z={lp_z} vs lp_u={lp_u}");
        for j in 0..d {
            let expected_gz: f64 = (0..d).map(|i| a[i * d + j] * grad_u[i]).sum();
            assert!(
                (grad_z[j] - expected_gz).abs() < 1e-11,
                "grad[{j}]: {} vs {expected_gz}",
                grad_z[j]
            );
        }
    }

    #[test]
    fn from_lifted_factor_graph_builds_peeled_density_lazily() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let make_peel = || {
            AffinePeel::new(vec![1.0, 0.2, 0.0, 1.5], vec![0.1, -0.3], 2, "u")
                .expect("valid 2x2 AffinePeel")
        };

        let make_direct_graph = || {
            let mut g = FactorGraph::new();
            let u = g.add_block("u", VarType::Continuous, &[2], false).unwrap();
            let u0 = g.var(u, 0);
            let u1 = g.var(u, 1);
            g.add_factor("p0", FactorKind::StdNormal, &[u0]).unwrap();
            g.add_factor("p1", FactorKind::StdNormal, &[u1]).unwrap();
            g
        };

        // 1. No affine peel -> closure is never invoked AND unpeeled graph compilation is
        //    deferred lazily via `OnceLock` until `compile_density()` is requested.
        let calls = AtomicUsize::new(0);
        let mg_no_peel =
            ModelGraph::from_lifted_factor_graph("num", make_direct_graph(), None, false, || {
                calls.fetch_add(1, Ordering::SeqCst);
                None
            });
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert!(mg_no_peel.compile_peeled_density().is_none());
        assert!(
            mg_no_peel.graph_compiled_density.get().is_none(),
            "unpeeled graph density must NOT be compiled eagerly in from_lifted_factor_graph"
        );
        let mg_no_peel_clone = mg_no_peel.clone();
        assert_eq!(
            mg_no_peel.density_audit_provenance(false),
            DensityAuditProvenance::DirectFromGraph
        );
        assert!(
            mg_no_peel.graph_compiled_density.get().is_some(),
            "density_audit_provenance(false) lazily populates the OnceLock cache"
        );
        assert!(
            mg_no_peel_clone.graph_compiled_density.get().is_some(),
            "clones share the lazily compiled OnceLock entry"
        );
        assert!(mg_no_peel.compile_density().is_ok());

        // Non-elementwise block graph (Ordered) reports Unverified without compiling.
        let mut g_ordered = FactorGraph::new();
        let ord = g_ordered
            .add_block(
                "ord",
                VarType::Constrained(SupportConstraint::Ordered),
                &[2],
                false,
            )
            .unwrap();
        let o0 = g_ordered.var(ord, 0);
        g_ordered
            .add_factor("p0", FactorKind::StdNormal, &[o0])
            .unwrap();
        let mg_ordered =
            ModelGraph::from_lifted_factor_graph("num", g_ordered, None, false, || None);
        assert!(mg_ordered.graph_compiled_density.get().is_none());
        assert_eq!(
            mg_ordered.density_audit_provenance(false),
            DensityAuditProvenance::Unverified
        );
        assert!(
            mg_ordered.graph_compiled_density.get().is_none(),
            "non-elementwise block short-circuits to Unverified without invoking compiler"
        );
        assert!(mg_ordered.compile_density().is_err());
        assert_eq!(
            mg_ordered.density_audit_provenance(false),
            DensityAuditProvenance::Unverified
        );

        // 2. Affine peel + direct-compilable graph -> closure is NOT invoked.
        let calls = AtomicUsize::new(0);
        let mg_direct = ModelGraph::from_lifted_factor_graph(
            "num",
            make_direct_graph(),
            Some(make_peel()),
            false,
            || {
                calls.fetch_add(1, Ordering::SeqCst);
                None
            },
        );
        assert_eq!(
            calls.load(Ordering::SeqCst),
            0,
            "lazy peeled density builder must NOT run when the direct graph compiles"
        );
        assert!(mg_direct.compiled_density_from_graph(true));
        let direct_cd = mg_direct
            .compile_peeled_density()
            .expect("peeled density present")
            .expect("direct graph compiles");

        // 3. Affine peel + non-compilable graph (OpaqueLeaf) -> closure IS invoked as fallback.
        let mut g_opaque = make_direct_graph();
        let op_args = vec![Expr::slot(0), Expr::slot(1)];
        g_opaque
            .add_factor(
                "opaque",
                FactorKind::OpaqueLeaf(crate::graph::OpaqueLeafSpec {
                    name: "custom_opaque".into(),
                    handle: None,
                }),
                &op_args,
            )
            .unwrap();
        assert!(!compiles_well(&g_opaque));

        let fallback_cd = CompiledDensity::compile(&make_direct_graph()).unwrap();
        let calls = AtomicUsize::new(0);
        let mg_fallback =
            ModelGraph::from_lifted_factor_graph("num", g_opaque, Some(make_peel()), false, || {
                calls.fetch_add(1, Ordering::SeqCst);
                Some(fallback_cd)
            });
        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "lazy peeled density builder MUST run once when fallback triggers"
        );
        assert!(!mg_fallback.compiled_density_from_graph(true));
        let used_cd = mg_fallback
            .compile_peeled_density()
            .expect("peeled fallback present")
            .expect("peeled fallback ok");
        let mut sc = DensityScratch::default();
        let u = [0.4, -0.7];
        let mut g1 = [0.0; 2];
        let mut g2 = [0.0; 2];
        assert_eq!(
            direct_cd.log_density_grad(&u, &mut g1, &mut sc).to_bits(),
            used_cd.log_density_grad(&u, &mut g2, &mut sc).to_bits()
        );
        assert_eq!(g1, g2);

        // 4. Affine peel + empty graph + fallback returns None -> closure invoked, returns Err.
        let mut g_empty = FactorGraph::new();
        g_empty
            .add_block("u", VarType::Continuous, &[2], false)
            .unwrap();
        let calls = AtomicUsize::new(0);
        let mg_empty =
            ModelGraph::from_lifted_factor_graph("num", g_empty, Some(make_peel()), false, || {
                calls.fetch_add(1, Ordering::SeqCst);
                None
            });
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert!(!mg_empty.compiled_density_from_graph(true));
        assert!(mg_empty.compile_peeled_density().unwrap().is_err());
    }

    #[test]
    fn woodbury_pass3_finds_valid_block_after_non_qualifying_normal_factors() {
        // dim = 10: log_sigma (0), aux (1), beta[0..8] (2..10).
        // Put 30 non-qualifying Normal factors (all with scope.len() >= 2!) BEFORE
        // 4 qualifying Normal regression rows on beta[0..8]. Early-stop MUST count only
        // qualifying rows, so this valid 4x8 Woodbury block is still extracted.
        let p = 8_usize;
        let n_obs = 4_usize;
        let mut g = FactorGraph::new();
        let lsig_b = g
            .add_block("log_sigma", VarType::Continuous, &[], false)
            .unwrap();
        let aux_b = g.add_block("aux", VarType::Continuous, &[], false).unwrap();
        let beta_b = g
            .add_block("beta", VarType::Continuous, &[p], false)
            .unwrap();
        let lsig = g.var(lsig_b, 0);
        let aux = g.var(aux_b, 0);
        g.add_factor("p_lsig", FactorKind::StdNormal, std::slice::from_ref(&lsig))
            .unwrap();
        g.add_factor("p_aux", FactorKind::StdNormal, std::slice::from_ref(&aux))
            .unwrap();
        for j in 0..p {
            let bj = g.var(beta_b, j);
            g.add_factor(
                format!("p_beta_{j}"),
                FactorKind::StdNormal,
                std::slice::from_ref(&bj),
            )
            .unwrap();
        }

        // 30 non-qualifying Normal factors with scope.len() >= 2 touching only core coords.
        let sigma = lsig.clone().exp();
        for k in 0..10 {
            // Nonlinear mean `aux * log_sigma`: fails `coeffs.len() >= 2`.
            g.add_factor(
                format!("nonqual_nonlin_{k}"),
                FactorKind::Normal,
                &[
                    Expr::c(0.1 * f64::from(k)),
                    aux.clone() * lsig.clone(),
                    Expr::c(1.0),
                ],
            )
            .unwrap();
            // Scale depends on `log_sigma`, mean only linear in `aux`: only 1 linear coord.
            g.add_factor(
                format!("nonqual_single_coord_{k}"),
                FactorKind::Normal,
                &[Expr::c(0.2 * f64::from(k)), aux.clone(), sigma.clone()],
            )
            .unwrap();
            // Negative constant scale: fails `prove_strictly_positive`.
            g.add_factor(
                format!("nonqual_neg_scale_{k}"),
                FactorKind::Normal,
                &[
                    Expr::c(0.3 * f64::from(k)),
                    aux.clone() + lsig.clone(),
                    Expr::c(-1.0),
                ],
            )
            .unwrap();
        }

        // 4 qualifying Normal regression rows on beta[0..8] with shared sigma = exp(log_sigma).
        for i in 0..n_obs {
            let mut lin = Expr::c(0.0);
            for j in 0..p {
                let x_ij = (((i * 7 + j * 11 + 1) as f64) * 0.37).sin();
                lin = lin + Expr::c(x_ij) * g.var(beta_b, j);
            }
            g.add_factor(
                format!("lik_{i}"),
                FactorKind::Normal,
                &[Expr::c(0.5 * (i as f64)), lin, sigma.clone()],
            )
            .unwrap();
        }

        let total_factors = g.factors().len();
        let (rows, scanned) = scan_woodbury_normal_rows(&g, &BTreeSet::new(), g.dim());
        assert_eq!(rows.len(), n_obs);
        assert_eq!(scanned, total_factors);

        let mg = ModelGraph::from_factor_graph("test", g);
        assert_eq!(
            mg.woodbury_blocks.len(),
            1,
            "valid 4x8 Woodbury block must still be extracted after 30 non-qualifying Normal factors"
        );
        assert_eq!(mg.woodbury_blocks[0].n_obs, n_obs);
        assert_eq!(mg.woodbury_blocks[0].p_dim, p);
    }

    #[test]
    fn woodbury_pass3_early_stops_at_dim_and_max_woodbury_p_dim() {
        // Case A: dim = 8 <= MAX_WOODBURY_P_DIM; 5 non-qualifying Normal factors followed by
        // 200 qualifying Normal rows -> must stop immediately on the 8th qualifying row.
        let p = 7_usize;
        let mut g = FactorGraph::new();
        let lsig_b = g
            .add_block("log_sigma", VarType::Continuous, &[], false)
            .unwrap();
        let beta_b = g
            .add_block("beta", VarType::Continuous, &[p], false)
            .unwrap();
        let lsig = g.var(lsig_b, 0);
        let sigma = lsig.clone().exp();
        g.add_factor("p_lsig", FactorKind::StdNormal, std::slice::from_ref(&lsig))
            .unwrap();
        for j in 0..p {
            let bj = g.var(beta_b, j);
            g.add_factor(
                format!("p_beta_{j}"),
                FactorKind::StdNormal,
                std::slice::from_ref(&bj),
            )
            .unwrap();
        }
        let n_priors = g.factors().len();
        for k in 0..5 {
            g.add_factor(
                format!("nonqual_{k}"),
                FactorKind::Normal,
                &[
                    Expr::c(0.0),
                    g.var(beta_b, 0) * g.var(beta_b, 1),
                    Expr::c(1.0),
                ],
            )
            .unwrap();
        }
        for i in 0..200_u32 {
            let mu = Expr::c(1.0 + 0.01 * f64::from(i)) * g.var(beta_b, 0)
                + Expr::c(0.5 - 0.01 * f64::from(i)) * g.var(beta_b, 1);
            g.add_factor(
                format!("qual_{i}"),
                FactorKind::Normal,
                &[Expr::c(f64::from(i)), mu, sigma.clone()],
            )
            .unwrap();
        }

        let dim = g.dim();
        assert_eq!(dim, 8);
        let (rows, scanned) = scan_woodbury_normal_rows(&g, &BTreeSet::new(), dim);
        assert_eq!(rows.len(), 0, "early-stopped scan must discard rows");
        assert_eq!(
            scanned,
            n_priors + 5 + dim,
            "must stop on the exact dim-th qualifying row instead of scanning all 200 rows"
        );
        let mg = ModelGraph::from_factor_graph("test", g);
        assert_eq!(mg.woodbury_blocks.len(), 0);

        // Case B: dim = 300 > MAX_WOODBURY_P_DIM (256); 3 non-qualifying + 320 qualifying rows
        // -> must stop early at MAX_WOODBURY_P_DIM qualifying rows.
        let mut g_big = FactorGraph::new();
        let lsig_b = g_big
            .add_block("log_sigma", VarType::Continuous, &[], false)
            .unwrap();
        let beta_b = g_big
            .add_block("beta", VarType::Continuous, &[299], false)
            .unwrap();
        let sigma_big = g_big.var(lsig_b, 0).exp();
        for k in 0..3 {
            g_big
                .add_factor(
                    format!("nonqual_{k}"),
                    FactorKind::Normal,
                    &[
                        Expr::c(0.0),
                        g_big.var(beta_b, 0) * g_big.var(beta_b, 1),
                        Expr::c(1.0),
                    ],
                )
                .unwrap();
        }
        for i in 0..320_u32 {
            let mu = Expr::c(1.0) * g_big.var(beta_b, 0) + Expr::c(2.0) * g_big.var(beta_b, 1);
            g_big
                .add_factor(
                    format!("qual_{i}"),
                    FactorKind::Normal,
                    &[Expr::c(f64::from(i)), mu, sigma_big.clone()],
                )
                .unwrap();
        }
        assert_eq!(g_big.dim(), 300);
        let max_rows = g_big.dim().min(MAX_WOODBURY_P_DIM);
        let (rows_big, scanned_big) = scan_woodbury_normal_rows(&g_big, &BTreeSet::new(), max_rows);
        assert_eq!(rows_big.len(), 0);
        assert_eq!(scanned_big, 3 + MAX_WOODBURY_P_DIM);
        let mg_big = ModelGraph::from_factor_graph("test", g_big);
        assert_eq!(mg_big.woodbury_blocks.len(), 0);
    }

    #[test]
    fn schur_triangular_unit_propagation_certifies_full_rank_and_rejects_underdetermined() {
        // 1. Upper-triangular 4-variable prior (like Thin-QR `R_ast^{-1} @ theta`):
        //    row 3 has 1 var, row 2 has 2, row 1 has 3, row 0 has 4 -> provably SPD.
        let mut g_tri = FactorGraph::new();
        let theta = g_tri
            .add_block("theta", VarType::Continuous, &[4], true)
            .unwrap();
        let log_sig = g_tri
            .add_block("log_sig", VarType::Continuous, &[], false)
            .unwrap();
        let sig = g_tri.var(log_sig, 0).exp();
        g_tri
            .add_factor(
                "prior_sig",
                FactorKind::Normal,
                &[g_tri.var(log_sig, 0), Expr::c(0.0), Expr::c(1.0)],
            )
            .unwrap();
        let r_rows: [&[(usize, f64)]; 4] = [
            &[(0, 1.1), (1, -0.3), (2, 0.2), (3, -0.15)],
            &[(1, 0.9), (2, 0.4), (3, -0.25)],
            &[(2, 1.3), (3, 0.5)],
            &[(3, 0.8)],
        ];
        for (row_idx, terms) in r_rows.iter().enumerate() {
            let lin = terms
                .iter()
                .map(|&(j, c)| Expr::c(c) * g_tri.var(theta, j))
                .reduce(|a, b| a + b)
                .unwrap();
            g_tri
                .add_factor(
                    format!("r_prior_{row_idx}"),
                    FactorKind::Normal,
                    &[lin, Expr::c(0.0), Expr::c(1.0)],
                )
                .unwrap();
        }
        g_tri
            .add_factor(
                "lik",
                FactorKind::Normal,
                &[
                    Expr::c(0.5),
                    g_tri.var(theta, 0)
                        + g_tri.var(theta, 1)
                        + g_tri.var(theta, 2)
                        + g_tri.var(theta, 3),
                    sig,
                ],
            )
            .unwrap();
        let mg_tri = ModelGraph::from_factor_graph("test", g_tri);
        assert_eq!(
            mg_tri.schur_blocks.len(),
            1,
            "full-rank triangular prior must certify SPD Schur block"
        );
        assert_eq!(mg_tri.schur_blocks[0].elim_coords, vec![0, 1, 2, 3]);
        assert!(mg_tri.schur_blocks[0].sparse_prec_exprs.is_some());

        // 2. Underdetermined negative control: only 2 factors on 3 variables
        //    (`x[0] ~ N(0, 1)` and `x[0] + x[1] + x[2] ~ N(0, 1)`) -> rank 2, singular -> reject.
        let mut g_sing = FactorGraph::new();
        let x = g_sing
            .add_block("x", VarType::Continuous, &[3], true)
            .unwrap();
        let hyper = g_sing
            .add_block("hyper", VarType::Continuous, &[], false)
            .unwrap();
        g_sing
            .add_factor(
                "prior_hyper",
                FactorKind::Normal,
                &[g_sing.var(hyper, 0), Expr::c(0.0), Expr::c(1.0)],
            )
            .unwrap();
        g_sing
            .add_factor(
                "f0",
                FactorKind::Normal,
                &[g_sing.var(x, 0), Expr::c(0.0), Expr::c(1.0)],
            )
            .unwrap();
        g_sing
            .add_factor(
                "f_sum",
                FactorKind::Normal,
                &[
                    g_sing.var(x, 0) + g_sing.var(x, 1) + g_sing.var(x, 2),
                    g_sing.var(hyper, 0),
                    Expr::c(1.0),
                ],
            )
            .unwrap();
        let mg_sing = ModelGraph::from_factor_graph("test", g_sing);
        assert!(
            mg_sing.schur_blocks.is_empty(),
            "underdetermined rank-deficient 3-var block must fail closed"
        );
    }

    #[test]
    fn diagonal_schur_rejects_cancelled_normal_coefficient_singular_precision() {
        // Counterexample: `x[0] ~ Normal(x[0], 1)` has residual `x[0] - x[0] = 0`, giving
        // singular diagonal precision `diag(0, 1)`. Diagonal certification must reject `x[0]`.
        let mut g = FactorGraph::new();
        let x = g.add_block("x", VarType::Continuous, &[2], true).unwrap();
        let h = g.add_block("h", VarType::Continuous, &[], false).unwrap();
        g.add_factor(
            "prior_h",
            FactorKind::Normal,
            &[g.var(h, 0), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
        g.add_factor(
            "cancelled_x0",
            FactorKind::Normal,
            &[g.var(x, 0), g.var(x, 0), Expr::c(1.0)],
        )
        .unwrap();
        g.add_factor(
            "valid_x1",
            FactorKind::Normal,
            &[g.var(x, 1), g.var(h, 0), Expr::c(1.0)],
        )
        .unwrap();

        let mut cache = SchurFactorCache::new(&g);
        assert!(
            certify_schur_block(&g, &[0, 1], &mut cache, true).is_none(),
            "diagonal block [0, 1] with cancelled x[0] precision must be rejected"
        );
        assert!(
            certify_schur_block(&g, &[0], &mut cache, true).is_none(),
            "single cancelled coordinate [0] must be rejected"
        );
        assert!(
            certify_schur_block(&g, &[1], &mut cache, true).is_some(),
            "valid non-cancelled coordinate [1] must still certify"
        );
        let mg = ModelGraph::from_factor_graph("test", g);
        assert!(
            mg.schur_blocks.iter().all(|b| !b.elim_coords.contains(&0)),
            "ModelGraph must never include cancelled coordinate x[0] in any Schur block"
        );
    }

    #[test]
    fn diagonal_schur_rejects_opposing_linear_gaussian_columns_on_repeated_coord() {
        use crate::graph::{LinearGaussianSpec, NoiseKind, OffsetKind};

        // Two LinearGaussian columns targeting the same coordinate `x[0]` with opposing
        // row coefficients (`+1 * x[0] + (-1) * x[0] = 0` in every row) yield zero precision
        // on `x[0]`; Schur certification must reject `x[0]`.
        let mut g = FactorGraph::new();
        let x = g.add_block("x", VarType::Continuous, &[2], true).unwrap();
        let h = g.add_block("h", VarType::Continuous, &[], false).unwrap();
        g.add_factor(
            "prior_h",
            FactorKind::Normal,
            &[g.var(h, 0), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
        let lg = LinearGaussianSpec {
            y: vec![0.5, -0.3],
            design: vec![1.0, -1.0, 2.0, -2.0],
            n: 2,
            p: 2,
            offset: OffsetKind::None,
            noise: NoiseKind::SharedSigma,
            hoisted: None,
        };
        g.add_factor(
            "cancelled_lg",
            FactorKind::LinearGaussian(Box::new(lg)),
            &[g.var(x, 0), g.var(x, 0), Expr::c(1.0)],
        )
        .unwrap();
        g.add_factor(
            "valid_x1",
            FactorKind::Normal,
            &[g.var(x, 1), g.var(h, 0), Expr::c(1.0)],
        )
        .unwrap();

        let mut cache = SchurFactorCache::new(&g);
        assert!(
            certify_schur_block(&g, &[0, 1], &mut cache, true).is_none(),
            "block [0, 1] with opposing LinearGaussian columns on x[0] must be rejected"
        );
        assert!(
            certify_schur_block(&g, &[0], &mut cache, true).is_none(),
            "single cancelled LinearGaussian coordinate [0] must be rejected"
        );
        assert!(
            certify_schur_block(&g, &[1], &mut cache, true).is_some(),
            "valid coordinate [1] must still certify"
        );
    }
}
