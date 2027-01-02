//! Zero-allocation compiled scalar expressions and structural funnel edge transforms.

use serde::{Deserialize, Serialize};

use crate::graph::expr::apply_un;
use crate::graph::{BinOp, Expr, LocalTape, TNode, UnOp};
use crate::scalar::Real;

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
