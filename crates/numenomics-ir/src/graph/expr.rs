//! White-box scalar expressions: owned builder trees ([`Expr`]) compiled into per-factor
//! local tapes ([`LocalTape`]) with generic evaluation and symbolic affine decomposition.

use core::ops::{Add, Div, Mul, Neg, Sub};
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::error::{IrError, IrResult};
use crate::scalar::{Dual, Real};

/// Unary operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum UnOp {
    /// `-x`.
    Neg,
    /// `|x|`.
    Abs,
    /// `e^x`.
    Exp,
    /// `ln x`.
    Ln,
    /// `sqrt x`.
    Sqrt,
    /// `x^2`.
    Square,
    /// `1/x`.
    Recip,
    /// `sin x`.
    Sin,
    /// `cos x`.
    Cos,
    /// `atan x`.
    Atan,
    /// `ln(1+x)`.
    Ln1p,
    /// Overflow-free `ln(1 + x^2)`.
    Log1pSq,
    /// `e^x - 1`.
    Expm1,
    /// `ln(1+e^x)`.
    Softplus,
    /// `1/(1+e^-x)`.
    Sigmoid,
    /// `ln sigmoid(x)`.
    LogSigmoid,
    /// `erf x`.
    Erf,
    /// `ln Phi(x)` (stable in both tails).
    NormalLcdf,
    /// `ln (1 - Phi(x))` (stable in both tails).
    NormalLccdf,
    /// `ln Gamma(x)`.
    Lgamma,
    /// `x^n`.
    PowI(i32),
    /// Branchless positive-finite domain witness: `0.0` iff `x > 0 && x.is_finite()`, else `NaN`.
    AssertPosFinite,
    /// Exponentially scaled modified Bessel function `exp(-|x|) * I_n(x)` for integer order `n`.
    BesselIve(i32),
}

/// Binary operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BinOp {
    /// `a + b`.
    Add,
    /// `a - b`.
    Sub,
    /// `a * b`.
    Mul,
    /// `a / b`.
    Div,
    /// `ln (e^a + e^b)` handling `-inf` endpoints and extreme separation cleanly.
    LogAddExp,
    /// `ln (e^a - e^b)` for `b < a` (Stan `log_diff_exp`).
    LogDiffExp,
    /// Elementwise maximum `max(a, b)` without cancellation.
    Max,
    /// Elementwise minimum `min(a, b)` without cancellation.
    Min,
    /// Overflow-free `ln(1 + a^2 / b)` for `b > 0`.
    Log1pSqDiv,
}

/// Expression over constrained slots (builder-facing representation).
///
/// Children are reference counted, so cloning an expression is `O(1)` and values that are
/// reused by later statements share their subexpressions. Traversals are still tree-sized
/// unless they memoize on [`Arc`] identity.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Expr {
    /// Constant.
    Const(f64),
    /// Constrained slot value (continuous value or discrete value cast to `f64`).
    Slot(usize),
    /// Placeholder bound at evaluation time (used by marginal factors that integrate a slot).
    Hole,
    /// Unary application.
    Un(UnOp, Arc<Expr>),
    /// Binary application.
    Bin(BinOp, Arc<Expr>, Arc<Expr>),
}

impl Expr {
    /// Constant.
    #[must_use]
    pub const fn c(x: f64) -> Self {
        Self::Const(x)
    }

    /// Slot reference.
    #[must_use]
    pub const fn slot(s: usize) -> Self {
        Self::Slot(s)
    }

    fn un(self, op: UnOp) -> Self {
        if let Self::Const(x) = self
            && let Some(v) = fold_unary(op, x)
        {
            return Self::Const(v);
        }
        Self::Un(op, Arc::new(self))
    }

    /// `|x|`.
    #[must_use]
    pub fn abs(self) -> Self {
        self.un(UnOp::Abs)
    }
    /// `e^x`.
    #[must_use]
    pub fn exp(self) -> Self {
        self.un(UnOp::Exp)
    }
    /// `ln x`.
    #[must_use]
    pub fn ln(self) -> Self {
        self.un(UnOp::Ln)
    }
    /// `sqrt x`.
    #[must_use]
    pub fn sqrt(self) -> Self {
        self.un(UnOp::Sqrt)
    }
    /// `x^2`.
    #[must_use]
    pub fn square(self) -> Self {
        self.un(UnOp::Square)
    }
    /// `1/x`.
    #[must_use]
    pub fn recip(self) -> Self {
        self.un(UnOp::Recip)
    }
    /// `softplus x`.
    #[must_use]
    pub fn softplus(self) -> Self {
        self.un(UnOp::Softplus)
    }
    /// `sigmoid x`.
    #[must_use]
    pub fn sigmoid(self) -> Self {
        self.un(UnOp::Sigmoid)
    }
    /// `ln sigmoid x`.
    #[must_use]
    pub fn log_sigmoid(self) -> Self {
        self.un(UnOp::LogSigmoid)
    }
    /// `ln Phi(x)` (stable normal log-CDF).
    #[must_use]
    pub fn normal_lcdf(self) -> Self {
        self.un(UnOp::NormalLcdf)
    }
    /// `ln (1 - Phi(x))` (stable normal log-CCDF).
    #[must_use]
    pub fn normal_lccdf(self) -> Self {
        self.un(UnOp::NormalLccdf)
    }
    /// Stable `ln (e^a + e^b)` handling `-inf` endpoints and extreme separation cleanly.
    #[must_use]
    pub fn log_add_exp(self, other: Self) -> Self {
        bin(BinOp::LogAddExp, self, other)
    }
    /// `ln (e^a - e^b)` for `b < a` (stable log-difference-of-exponentials).
    #[must_use]
    pub fn log_diff_exp(self, other: Self) -> Self {
        bin(BinOp::LogDiffExp, self, other)
    }
    /// Overflow-free `ln(1 + self^2 / nu)` for `nu > 0`.
    #[must_use]
    pub fn log1p_sq_div(self, nu: Self) -> Self {
        bin(BinOp::Log1pSqDiv, self, nu)
    }
    /// Exact elementwise maximum `max(self, other)`.
    #[must_use]
    pub fn fmax(self, other: Self) -> Self {
        bin(BinOp::Max, self, other)
    }
    /// Exact elementwise minimum `min(self, other)`.
    #[must_use]
    pub fn fmin(self, other: Self) -> Self {
        bin(BinOp::Min, self, other)
    }
    /// `x^n`.
    #[must_use]
    pub fn powi(self, n: i32) -> Self {
        self.un(UnOp::PowI(n))
    }
    /// Apply an arbitrary unary op.
    #[must_use]
    pub fn apply(self, op: UnOp) -> Self {
        self.un(op)
    }

    /// Constant value if this is a constant.
    #[must_use]
    pub const fn as_const(&self) -> Option<f64> {
        if let Self::Const(x) = self {
            Some(*x)
        } else {
            None
        }
    }

    /// Rename slots iteratively, preserving shared subexpression identity.
    #[must_use]
    pub fn map_slots(&self, f: &dyn Fn(usize) -> usize) -> Self {
        enum Frame<'a> {
            Enter(&'a Expr),
            ExitUn(&'a Expr, UnOp, &'a Expr),
            ExitBin(&'a Expr, BinOp, &'a Expr, &'a Expr),
        }
        let mut memo: HashMap<*const Self, Arc<Self>, NodeHash> = HashMap::default();
        let mut stack = vec![Frame::Enter(self)];
        while let Some(frame) = stack.pop() {
            match frame {
                Frame::Enter(e) => {
                    let key = std::ptr::from_ref(e);
                    if memo.contains_key(&key) {
                        continue;
                    }
                    match e {
                        Self::Slot(s) => {
                            memo.insert(key, Arc::new(Self::Slot(f(*s))));
                        }
                        Self::Const(_) | Self::Hole => {
                            memo.insert(key, Arc::new(e.clone()));
                        }
                        Self::Un(op, a) => {
                            stack.push(Frame::ExitUn(e, *op, a));
                            stack.push(Frame::Enter(a));
                        }
                        Self::Bin(op, a, b) => {
                            stack.push(Frame::ExitBin(e, *op, a, b));
                            stack.push(Frame::Enter(b));
                            stack.push(Frame::Enter(a));
                        }
                    }
                }
                Frame::ExitUn(e, op, a) => {
                    let ma = Arc::clone(&memo[&std::ptr::from_ref::<Self>(a)]);
                    memo.insert(std::ptr::from_ref(e), Arc::new(Self::Un(op, ma)));
                }
                Frame::ExitBin(e, op, a, b) => {
                    let ma = Arc::clone(&memo[&std::ptr::from_ref::<Self>(a)]);
                    let mb = Arc::clone(&memo[&std::ptr::from_ref::<Self>(b)]);
                    memo.insert(std::ptr::from_ref(e), Arc::new(Self::Bin(op, ma, mb)));
                }
            }
        }
        memo.remove(&std::ptr::from_ref(self)).map_or_else(
            || self.clone(),
            |arc| Arc::try_unwrap(arc).unwrap_or_else(|a| (*a).clone()),
        )
    }

    /// Collect referenced slots iteratively, memoizing shared `Un`/`Bin` nodes.
    pub fn collect_slots(&self, out: &mut Vec<usize>) {
        let mut seen: HashSet<*const Self, NodeHash> = HashSet::default();
        let mut stack = vec![self];
        while let Some(e) = stack.pop() {
            match e {
                Self::Slot(s) => out.push(*s),
                Self::Un(_, a) => {
                    if seen.insert(Arc::as_ptr(a)) {
                        stack.push(a);
                    }
                }
                Self::Bin(_, a, b) => {
                    for c in [b, a] {
                        if seen.insert(Arc::as_ptr(c)) {
                            stack.push(c);
                        }
                    }
                }
                Self::Const(_) | Self::Hole => {}
            }
        }
    }

    /// Return bounded tree size (saturating at `limit + 1`) and whether tree depth exceeds
    /// `depth_limit`, iteratively and memoized over shared `Arc<Expr>` identity (`O(|DAG|)`).
    #[must_use]
    pub fn bounded_size_and_depth(&self, limit: usize, depth_limit: usize) -> (usize, bool) {
        enum Frame<'a> {
            Enter(&'a Expr),
            ExitUn(&'a Expr, &'a Expr),
            ExitBin(&'a Expr, &'a Expr, &'a Expr),
        }
        // `(tree_size_saturated, depth_saturated)`
        let cap = limit.saturating_add(1);
        let dcap = depth_limit.saturating_add(1);
        let mut memo: HashMap<*const Self, (usize, usize), NodeHash> = HashMap::default();
        let mut stack = vec![Frame::Enter(self)];
        while let Some(frame) = stack.pop() {
            match frame {
                Frame::Enter(e) => {
                    let key = std::ptr::from_ref(e);
                    if memo.contains_key(&key) {
                        continue;
                    }
                    match e {
                        Self::Const(_) | Self::Slot(_) | Self::Hole => {
                            memo.insert(key, (1, 1));
                        }
                        Self::Un(_, a) => {
                            stack.push(Frame::ExitUn(e, a));
                            stack.push(Frame::Enter(a));
                        }
                        Self::Bin(_, a, b) => {
                            stack.push(Frame::ExitBin(e, a, b));
                            stack.push(Frame::Enter(b));
                            stack.push(Frame::Enter(a));
                        }
                    }
                }
                Frame::ExitUn(e, a) => {
                    let (sa, da) = memo[&std::ptr::from_ref::<Self>(a)];
                    let s = sa.saturating_add(1).min(cap);
                    let d = da.saturating_add(1).min(dcap);
                    if d > depth_limit || s > limit {
                        return (s, d > depth_limit);
                    }
                    memo.insert(std::ptr::from_ref(e), (s, d));
                }
                Frame::ExitBin(e, a, b) => {
                    let (sa, da) = memo[&std::ptr::from_ref::<Self>(a)];
                    let (sb, db) = memo[&std::ptr::from_ref::<Self>(b)];
                    let s = sa.saturating_add(sb).saturating_add(1).min(cap);
                    let d = da.max(db).saturating_add(1).min(dcap);
                    if d > depth_limit || s > limit {
                        return (s, d > depth_limit);
                    }
                    memo.insert(std::ptr::from_ref(e), (s, d));
                }
            }
        }
        let (s, d) = memo[&std::ptr::from_ref(self)];
        (s, d > depth_limit)
    }

    /// Evaluate with `f64` slot values iteratively, memoizing shared `Un`/`Bin` nodes.
    #[must_use]
    pub fn eval_f64(&self, slots: &dyn Fn(usize) -> f64) -> f64 {
        enum Frame<'a> {
            Enter(&'a Expr),
            ExitUn(&'a Expr, UnOp, &'a Expr),
            ExitBin(&'a Expr, BinOp, &'a Expr, &'a Expr),
        }
        let mut memo: HashMap<*const Self, f64, NodeHash> = HashMap::default();
        let mut stack = vec![Frame::Enter(self)];
        while let Some(frame) = stack.pop() {
            match frame {
                Frame::Enter(e) => {
                    let key = std::ptr::from_ref(e);
                    if memo.contains_key(&key) {
                        continue;
                    }
                    match e {
                        Self::Const(x) => {
                            memo.insert(key, *x);
                        }
                        Self::Slot(s) => {
                            memo.insert(key, slots(*s));
                        }
                        Self::Hole => {
                            memo.insert(key, f64::NAN);
                        }
                        Self::Un(op, a) => {
                            stack.push(Frame::ExitUn(e, *op, a));
                            stack.push(Frame::Enter(a));
                        }
                        Self::Bin(op, a, b) => {
                            stack.push(Frame::ExitBin(e, *op, a, b));
                            stack.push(Frame::Enter(b));
                            stack.push(Frame::Enter(a));
                        }
                    }
                }
                Frame::ExitUn(e, op, a) => {
                    let va = memo[&std::ptr::from_ref::<Self>(a)];
                    memo.insert(std::ptr::from_ref(e), apply_un(op, &va));
                }
                Frame::ExitBin(e, op, a, b) => {
                    let va = memo[&std::ptr::from_ref::<Self>(a)];
                    let vb = memo[&std::ptr::from_ref::<Self>(b)];
                    memo.insert(std::ptr::from_ref(e), apply_bin(op, va, vb));
                }
            }
        }
        memo[&std::ptr::from_ref(self)]
    }
}

fn fold_unary(op: UnOp, x: f64) -> Option<f64> {
    match op {
        UnOp::Neg => Some(-x),
        UnOp::Abs => Some(x.abs()),
        UnOp::Square => Some(x * x),
        UnOp::AssertPosFinite => Some(if x > 0.0 && x.is_finite() {
            0.0
        } else {
            f64::NAN
        }),
        _ => None,
    }
}

// Exact algebraic identities (`x + 0`, `x * 1`) are intentionally exact comparisons.
#[allow(clippy::float_cmp, clippy::redundant_guards)]
fn bin(op: BinOp, a: Expr, b: Expr) -> Expr {
    // Preserve special-function binary ops (e.g. LogAddExp / LogDiffExp) so outward interval
    // enclosures are never bypassed by point constant folding.
    if !matches!(op, BinOp::LogAddExp | BinOp::LogDiffExp | BinOp::Log1pSqDiv)
        && let (Some(x), Some(y)) = (a.as_const(), b.as_const())
    {
        return Expr::Const(apply_bin(op, x, y));
    }
    match (op, a.as_const(), b.as_const()) {
        (BinOp::Add, Some(z), _) if z == 0.0 => return b,
        (BinOp::Add | BinOp::Sub, _, Some(z)) if z == 0.0 => return a,
        (BinOp::Mul, Some(o), _) if o == 1.0 => return b,
        (BinOp::Mul | BinOp::Div, _, Some(o)) if o == 1.0 => return a,
        _ => {}
    }
    Expr::Bin(op, Arc::new(a), Arc::new(b))
}

impl Add for Expr {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        bin(BinOp::Add, self, rhs)
    }
}
impl Sub for Expr {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        bin(BinOp::Sub, self, rhs)
    }
}
impl Mul for Expr {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        bin(BinOp::Mul, self, rhs)
    }
}
impl Div for Expr {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        bin(BinOp::Div, self, rhs)
    }
}
impl Neg for Expr {
    type Output = Self;
    fn neg(self) -> Self {
        self.un(UnOp::Neg)
    }
}

/// Generic unary application.
pub(crate) fn apply_un<T: Real>(op: UnOp, x: &T) -> T {
    match op {
        UnOp::Neg => -x.clone(),
        UnOp::Abs => x.abs_val(),
        UnOp::Exp => x.exp(),
        UnOp::Ln => x.ln(),
        UnOp::Sqrt => x.sqrt(),
        UnOp::Square => x.sq(),
        UnOp::Recip => x.recip(),
        UnOp::Sin => x.sin(),
        UnOp::Cos => x.cos(),
        UnOp::Atan => x.atan(),
        UnOp::Ln1p => x.ln_1p(),
        UnOp::Log1pSq => x.log1p_sq(),
        UnOp::Expm1 => x.exp_m1(),
        UnOp::Softplus => x.softplus(),
        UnOp::Sigmoid => x.sigmoid(),
        UnOp::LogSigmoid => x.log_sigmoid(),
        UnOp::Erf => x.erf(),
        UnOp::NormalLcdf => x.normal_lcdf(),
        UnOp::NormalLccdf => x.normal_lccdf(),
        UnOp::Lgamma => x.lgamma(),
        UnOp::PowI(n) => x.powi(n),
        UnOp::BesselIve(n) => x.bessel_ive(n),
        UnOp::AssertPosFinite => x.assert_pos_finite(),
    }
}

/// `d op(x) / dx` at `x = va`, given `vi = op(va)`.
pub(crate) fn un_derivative(op: UnOp, va: f64, vi: f64) -> f64 {
    match op {
        UnOp::Neg => -1.0,
        UnOp::Exp => vi,
        UnOp::Ln => va.recip(),
        // Zero at zero, as in Stan: a radicand that underflows is flat, not infinitely steep.
        UnOp::Sqrt if vi == 0.0 => 0.0,
        UnOp::Sqrt => 0.5 / vi,
        UnOp::Square | UnOp::PowI(2) => 2.0 * va,
        UnOp::Recip => -(vi * vi),
        UnOp::Abs => {
            if va > 0.0 {
                1.0
            } else if va < 0.0 {
                -1.0
            } else if va == 0.0 {
                0.0
            } else {
                f64::NAN
            }
        }
        UnOp::Sin => va.cos(),
        UnOp::Cos => -va.sin(),
        UnOp::Atan => (1.0 + va * va).recip(),
        UnOp::Ln1p => (1.0 + va).recip(),
        UnOp::Log1pSq => {
            if va.abs() > 1.0 {
                let inv = va.recip();
                (2.0 * inv) / (1.0 + inv * inv)
            } else {
                (2.0 * va) / (1.0 + va * va)
            }
        }
        UnOp::Expm1 => vi + 1.0,
        UnOp::Sigmoid => {
            // Exact for all `va`: avoids catastrophic cancellation in `1 - vi` when `va >> 1`.
            let e = (-va.abs()).exp();
            let s = (1.0 + e).recip();
            e * s * s
        }
        UnOp::Softplus => {
            if va >= 0.0 {
                (1.0 + (-va).exp()).recip()
            } else {
                let e = va.exp();
                e / (1.0 + e)
            }
        }
        UnOp::LogSigmoid => {
            if va >= 0.0 {
                let e = (-va).exp();
                e / (1.0 + e)
            } else {
                (1.0 + va.exp()).recip()
            }
        }
        UnOp::PowI(0) => 0.0,
        UnOp::PowI(1) => 1.0,
        UnOp::PowI(n) => f64::from(n) * va.powi(n - 1),
        UnOp::AssertPosFinite => {
            if va > 0.0 && va.is_finite() {
                0.0
            } else {
                f64::NAN
            }
        }
        UnOp::Erf => core::f64::consts::FRAC_2_SQRT_PI * (-(va * va)).exp(),
        UnOp::NormalLcdf => {
            if va < -1e4 {
                -va - 1.0 / va
            } else {
                (-0.5 * va * va - numenomics_core::special::HALF_LN_2PI - vi).exp()
            }
        }
        UnOp::NormalLccdf => {
            if va > 1e4 {
                -(va + 1.0 / va)
            } else {
                -(-0.5 * va * va - numenomics_core::special::HALF_LN_2PI - vi).exp()
            }
        }
        UnOp::Lgamma => numenomics_core::special::digamma(va),
        UnOp::BesselIve(n) => numenomics_core::special::bessel_ive_int_derivs(n, va).1,
    }
}

pub(crate) fn apply_bin<T: Real>(op: BinOp, a: T, b: T) -> T {
    match op {
        BinOp::Add => a + b,
        BinOp::Sub => a - b,
        BinOp::Mul => a * b,
        BinOp::Div => a / b,
        BinOp::LogAddExp => T::log_add_exp(&a, &b),
        BinOp::LogDiffExp => T::log_diff_exp(&a, &b),
        BinOp::Max => T::fmax(&a, &b),
        BinOp::Min => T::fmin(&a, &b),
        BinOp::Log1pSqDiv => T::log1p_sq_div(&a, &b),
    }
}

/// `(d op(a, b) / da, d op(a, b) / db)`.
#[inline]
pub(crate) fn bin_derivatives(op: BinOp, a: f64, b: f64) -> (f64, f64) {
    match op {
        BinOp::Add => (1.0, 1.0),
        BinOp::Sub => (1.0, -1.0),
        BinOp::Mul => (b, a),
        BinOp::Div => (b.recip(), -(a / b) / b),
        BinOp::LogAddExp => {
            if a.is_nan() || b.is_nan() {
                (f64::NAN, f64::NAN)
            } else if a == f64::NEG_INFINITY {
                (0.0, 1.0)
            } else if b == f64::NEG_INFINITY {
                (1.0, 0.0)
            } else {
                let e = (-(a - b).abs()).exp();
                let inv = (1.0 + e).recip();
                if a >= b {
                    (inv, e * inv)
                } else {
                    (e * inv, inv)
                }
            }
        }
        BinOp::LogDiffExp => (
            apply_bin(op, Dual::seed(a, 1.0), Dual::cst(b)).d,
            apply_bin(op, Dual::cst(a), Dual::seed(b, 1.0)).d,
        ),
        BinOp::Max => {
            if a.is_nan() || b.is_nan() {
                (f64::NAN, f64::NAN)
            } else if a > b {
                (1.0, 0.0)
            } else if b > a {
                (0.0, 1.0)
            } else {
                (0.5, 0.5)
            }
        }
        BinOp::Min => {
            if a.is_nan() || b.is_nan() {
                (f64::NAN, f64::NAN)
            } else if a < b {
                (1.0, 0.0)
            } else if b < a {
                (0.0, 1.0)
            } else {
                (0.5, 0.5)
            }
        }
        BinOp::Log1pSqDiv => {
            if a.is_nan() || b.is_nan() || b <= 0.0 {
                (f64::NAN, f64::NAN)
            } else if b == f64::INFINITY {
                if a.is_finite() {
                    (0.0, 0.0)
                } else {
                    (f64::NAN, f64::NAN)
                }
            } else {
                let s = b.sqrt();
                if a.abs() > s {
                    let r = s / a;
                    let q = 1.0 + r * r;
                    ((2.0 / q) / a, (-1.0 / q) / b)
                } else {
                    let t = a / s;
                    let p = 1.0 + t * t;
                    let w = a / b;
                    ((2.0 * w) / p, -(w / p) * w)
                }
            }
        }
    }
}

/// Tape node (indices refer to earlier nodes of the same tape).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum TNode {
    /// Constant.
    Const(f64),
    /// Constrained slot.
    Slot(usize),
    /// Evaluation-time placeholder.
    Hole,
    /// Unary application.
    Un(UnOp, u32),
    /// Binary application.
    Bin(BinOp, u32, u32),
}

/// Supplies constrained slot values (and discrete values) to tape evaluation.
pub trait SlotSource<T> {
    /// Continuous (or discrete-as-real) value of constrained slot `s`.
    fn slot(&self, s: usize) -> T;
    /// Integer value of a discrete slot `s`.
    fn disc(&self, s: usize) -> i64;
}

/// Multiply-rotate hasher for the small in-memory node keys of a tape. Lowering a model
/// hashes every expression node several times, which dominates with the default hasher.
#[derive(Clone, Copy, Debug, Default)]
struct NodeHasher(u64);

type NodeHash = BuildHasherDefault<NodeHasher>;

impl Hasher for NodeHasher {
    fn finish(&self) -> u64 {
        // The table indexes with the low bits, which a multiplication mixes least.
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

    fn write_isize(&mut self, x: isize) {
        self.write_usize(x.cast_unsigned());
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum TNodeKey {
    Const(u64),
    Slot(usize),
    Hole,
    Un(UnOp, u32),
    Bin(BinOp, u32, u32),
}

impl TNode {
    fn key(self) -> TNodeKey {
        match self {
            Self::Const(x) => TNodeKey::Const(x.to_bits()),
            Self::Slot(s) => TNodeKey::Slot(s),
            Self::Hole => TNodeKey::Hole,
            Self::Un(op, a) => TNodeKey::Un(op, a),
            Self::Bin(op, a, b) => TNodeKey::Bin(op, a, b),
        }
    }
}

/// Compiled per-factor straight-line program.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LocalTape {
    /// Nodes in topological order.
    pub nodes: Vec<TNode>,
    #[serde(skip)]
    cse_cache: HashMap<TNodeKey, u32, NodeHash>,
}

/// Affine form `offset + sum_k coef_k * w_k` over eliminated coordinates, as tape node ids.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AffineForm {
    /// Node holding the `W`-free offset.
    pub offset: u32,
    /// `(w index, coefficient node)` pairs; coefficient nodes are `W`-free.
    pub terms: Vec<(usize, u32)>,
}

impl LocalTape {
    /// Empty tape.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of nodes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// `true` when the tape is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    fn push(&mut self, n: TNode) -> u32 {
        const CSE_HASH_THRESHOLD: usize = 16;
        let key = n.key();
        if self.cse_cache.is_empty() && self.nodes.len() < CSE_HASH_THRESHOLD {
            for (i, existing) in self.nodes.iter().enumerate() {
                if existing.key() == key {
                    return u32::try_from(i).unwrap_or(u32::MAX);
                }
            }
            let id = u32::try_from(self.nodes.len()).unwrap_or(u32::MAX);
            self.nodes.push(n);
            return id;
        }
        if self.cse_cache.is_empty() && !self.nodes.is_empty() {
            self.cse_cache.reserve(self.nodes.len() + 8);
            for (i, existing) in self.nodes.iter().enumerate() {
                self.cse_cache
                    .entry(existing.key())
                    .or_insert(u32::try_from(i).unwrap_or(u32::MAX));
            }
        }
        if let Some(&id) = self.cse_cache.get(&key) {
            return id;
        }
        let id = u32::try_from(self.nodes.len()).unwrap_or(u32::MAX);
        self.cse_cache.insert(key, id);
        self.nodes.push(n);
        id
    }

    /// Append a constant node.
    pub fn push_const(&mut self, x: f64) -> u32 {
        self.push(TNode::Const(x))
    }

    /// Compile an expression tree/DAG, avoiding heap scratch on small unshared trees
    /// while memoizing shared `Un`/`Bin` nodes iteratively on deep or shared DAGs.
    pub fn push_expr(&mut self, e: &Expr) -> u32 {
        if let Some(id) = Self::push_small(self, e, 32) {
            return id;
        }
        let mut memo: HashMap<*const Expr, u32, NodeHash> = HashMap::default();
        self.push_expr_memo(e, &mut memo)
    }

    /// Compile a slice of expressions sharing one DAG memoization table across all entries.
    ///
    /// Avoids `O(K * |DAG|)` rescans when a multi-argument factor (e.g. `Categorical` or
    /// `Multinomial` over a large `simplex[K]`) passes `K` expressions that share a common
    /// sub-DAG such as `log_sum_exp(logits)`.
    pub fn push_exprs(&mut self, exprs: &[Expr]) -> Vec<u32> {
        if exprs.len() <= 1 {
            return exprs.iter().map(|e| self.push_expr(e)).collect();
        }
        let mut roots = Vec::with_capacity(exprs.len());
        let mut memo: Option<HashMap<*const Expr, u32, NodeHash>> = None;
        for e in exprs {
            if let Some(ref mut m) = memo {
                roots.push(self.push_expr_memo(e, m));
            } else if let Some(id) = Self::push_small(self, e, 32) {
                roots.push(id);
            } else {
                let mut m = HashMap::default();
                let id = self.push_expr_memo(e, &mut m);
                roots.push(id);
                memo = Some(m);
            }
        }
        roots
    }

    fn push_small(tape: &mut Self, e: &Expr, depth: u8) -> Option<u32> {
        match e {
            Expr::Const(x) => Some(tape.push(TNode::Const(*x))),
            Expr::Slot(s) => Some(tape.push(TNode::Slot(*s))),
            Expr::Hole => Some(tape.push(TNode::Hole)),
            Expr::Un(op, a) => {
                if depth == 0 || Arc::strong_count(a) > 1 {
                    return None;
                }
                let aid = Self::push_small(tape, a, depth - 1)?;
                Some(tape.push(TNode::Un(*op, aid)))
            }
            Expr::Bin(op, a, b) => {
                if depth == 0 || Arc::strong_count(a) > 1 || Arc::strong_count(b) > 1 {
                    return None;
                }
                let aid = Self::push_small(tape, a, depth - 1)?;
                let bid = Self::push_small(tape, b, depth - 1)?;
                Some(tape.push(TNode::Bin(*op, aid, bid)))
            }
        }
    }

    fn push_expr_memo(&mut self, e: &Expr, memo: &mut HashMap<*const Expr, u32, NodeHash>) -> u32 {
        enum Frame<'a> {
            Enter(&'a Expr),
            ExitUn(&'a Expr, UnOp, &'a Expr),
            ExitBin(&'a Expr, BinOp, &'a Expr, &'a Expr),
        }
        let root_key = std::ptr::from_ref(e);
        if let Some(&id) = memo.get(&root_key) {
            return id;
        }
        let mut stack = vec![Frame::Enter(e)];
        while let Some(frame) = stack.pop() {
            match frame {
                Frame::Enter(cur) => {
                    let key = std::ptr::from_ref(cur);
                    if memo.contains_key(&key) {
                        continue;
                    }
                    match cur {
                        Expr::Const(x) => {
                            let id = self.push(TNode::Const(*x));
                            memo.insert(key, id);
                        }
                        Expr::Slot(s) => {
                            let id = self.push(TNode::Slot(*s));
                            memo.insert(key, id);
                        }
                        Expr::Hole => {
                            let id = self.push(TNode::Hole);
                            memo.insert(key, id);
                        }
                        Expr::Un(op, a) => {
                            stack.push(Frame::ExitUn(cur, *op, a));
                            stack.push(Frame::Enter(a));
                        }
                        Expr::Bin(op, a, b) => {
                            stack.push(Frame::ExitBin(cur, *op, a, b));
                            stack.push(Frame::Enter(b));
                            stack.push(Frame::Enter(a));
                        }
                    }
                }
                Frame::ExitUn(cur, op, a) => {
                    let aid = memo[&std::ptr::from_ref::<Expr>(a)];
                    let id = self.push(TNode::Un(op, aid));
                    memo.insert(std::ptr::from_ref(cur), id);
                }
                Frame::ExitBin(cur, op, a, b) => {
                    let aid = memo[&std::ptr::from_ref::<Expr>(a)];
                    let bid = memo[&std::ptr::from_ref::<Expr>(b)];
                    let id = self.push(TNode::Bin(op, aid, bid));
                    memo.insert(std::ptr::from_ref(cur), id);
                }
            }
        }
        memo[&root_key]
    }

    /// Append a binary node.
    pub fn push_bin(&mut self, op: BinOp, a: u32, b: u32) -> u32 {
        self.push(TNode::Bin(op, a, b))
    }

    /// Append a unary node.
    pub fn push_un(&mut self, op: UnOp, a: u32) -> u32 {
        self.push(TNode::Un(op, a))
    }

    /// Copy the reachable subgraph rooted at `root` from `other` into `self` with full
    /// structural CSE deduplication (preserving DAG sharing without building intermediate
    /// `Arc<Expr>` trees).
    pub fn push_subtape(&mut self, other: &Self, root: u32) -> u32 {
        match other.nodes[root as usize] {
            TNode::Const(x) => return self.push(TNode::Const(x)),
            TNode::Slot(s) => return self.push(TNode::Slot(s)),
            TNode::Hole => return self.push(TNode::Hole),
            TNode::Un(..) | TNode::Bin(..) => {}
        }
        let n = root as usize + 1;
        let mut need = vec![false; n];
        need[root as usize] = true;
        for i in (0..n).rev() {
            if !need[i] {
                continue;
            }
            match other.nodes[i] {
                TNode::Un(_, a) => need[a as usize] = true,
                TNode::Bin(_, a, b) => {
                    need[a as usize] = true;
                    need[b as usize] = true;
                }
                TNode::Const(_) | TNode::Slot(_) | TNode::Hole => {}
            }
        }
        let mut map = vec![0u32; n];
        for i in 0..n {
            if !need[i] {
                continue;
            }
            let mapped = match other.nodes[i] {
                TNode::Const(x) => TNode::Const(x),
                TNode::Slot(s) => TNode::Slot(s),
                TNode::Hole => TNode::Hole,
                TNode::Un(op, a) => TNode::Un(op, map[a as usize]),
                TNode::Bin(op, a, b) => TNode::Bin(op, map[a as usize], map[b as usize]),
            };
            map[i] = self.push(mapped);
        }
        map[root as usize]
    }

    /// `true` if node `id` is a literal constant.
    pub(crate) fn is_const(&self, id: u32) -> bool {
        matches!(self.nodes[id as usize], TNode::Const(_))
    }

    /// Distinct slots referenced by the tape.
    #[must_use]
    pub fn slots(&self) -> Vec<usize> {
        let mut v: Vec<usize> = self
            .nodes
            .iter()
            .filter_map(|n| {
                if let TNode::Slot(s) = n {
                    Some(*s)
                } else {
                    None
                }
            })
            .collect();
        v.sort_unstable();
        v.dedup();
        v
    }

    /// Evaluate every node generically.
    ///
    /// # Errors
    /// Returns [`IrError::InvalidGraph`] if a hole is evaluated without a binding.
    pub fn eval<T: Real>(&self, src: &dyn SlotSource<T>, hole: Option<&T>) -> IrResult<Vec<T>> {
        let mut vals: Vec<T> = Vec::with_capacity(self.nodes.len());
        for n in &self.nodes {
            let v = match *n {
                TNode::Const(x) => T::cst(x),
                TNode::Slot(s) => src.slot(s),
                TNode::Hole => hole
                    .cloned()
                    .ok_or_else(|| IrError::InvalidGraph("unbound hole in tape".into()))?,
                TNode::Un(op, a) => apply_un(op, &vals[a as usize]),
                TNode::Bin(op, a, b) => {
                    apply_bin(op, vals[a as usize].clone(), vals[b as usize].clone())
                }
            };
            vals.push(v);
        }
        Ok(vals)
    }

    /// Evaluate every node in `f64` into a caller-reused buffer `vals` (zero heap allocations
    /// once `vals.capacity() >= self.len()`).
    ///
    /// # Errors
    /// Returns [`IrError::InvalidGraph`] if the tape contains an unbound [`TNode::Hole`].
    pub fn eval_f64_into(&self, src: &dyn SlotSource<f64>, vals: &mut Vec<f64>) -> IrResult<()> {
        let n = self.nodes.len();
        vals.clear();
        vals.resize(n, 0.0);
        for (i, node) in self.nodes.iter().enumerate() {
            vals[i] = match *node {
                TNode::Const(x) => x,
                TNode::Slot(s) => src.slot(s),
                TNode::Hole => {
                    return Err(IrError::InvalidGraph("unbound hole in tape".into()));
                }
                TNode::Bin(BinOp::Add, a, b) => vals[a as usize] + vals[b as usize],
                TNode::Bin(BinOp::Sub, a, b) => vals[a as usize] - vals[b as usize],
                TNode::Bin(BinOp::Mul, a, b) => vals[a as usize] * vals[b as usize],
                TNode::Bin(BinOp::Div, a, b) => vals[a as usize] / vals[b as usize],
                TNode::Un(UnOp::Neg, a) => -vals[a as usize],
                TNode::Un(UnOp::Square, a) => {
                    let x = vals[a as usize];
                    x * x
                }
                TNode::Un(UnOp::Sqrt, a) => vals[a as usize].sqrt(),
                TNode::Un(UnOp::Exp, a) => vals[a as usize].exp(),
                TNode::Un(UnOp::Ln, a) => vals[a as usize].ln(),
                TNode::Un(UnOp::Recip, a) => vals[a as usize].recip(),
                TNode::Un(op, a) => apply_un(op, &vals[a as usize]),
                TNode::Bin(op, a, b) => apply_bin(op, vals[a as usize], vals[b as usize]),
            };
        }
        Ok(())
    }

    /// Zero-allocation reverse-mode adjoint propagation with a custom slot-gradient callback.
    #[inline]
    pub fn reverse_grad_with(
        &self,
        vals: &[f64],
        adj: &mut [f64],
        mut add_slot: impl FnMut(usize, f64),
    ) {
        for (i, n) in self.nodes.iter().enumerate().rev() {
            let g = adj[i];
            if g == 0.0 {
                continue;
            }
            match *n {
                TNode::Const(_) | TNode::Hole => {}
                TNode::Slot(s) => add_slot(s, g),
                TNode::Bin(BinOp::Add, a, b) => {
                    adj[a as usize] += g;
                    adj[b as usize] += g;
                }
                TNode::Bin(BinOp::Sub, a, b) => {
                    adj[a as usize] += g;
                    adj[b as usize] -= g;
                }
                TNode::Bin(BinOp::Mul, a, b) => {
                    adj[a as usize] += g * vals[b as usize];
                    adj[b as usize] += g * vals[a as usize];
                }
                TNode::Bin(BinOp::Div, a, b) => {
                    // Scale `g` by `1 / vb` before multiplying by `vals[i] = va / vb` so tiny
                    // denominators (e.g. `sigma = 1e-155`) never overflow `(va / vb) / vb`.
                    let t = g / vals[b as usize];
                    adj[a as usize] += t;
                    adj[b as usize] -= t * vals[i];
                }
                TNode::Un(UnOp::Neg, a) => adj[a as usize] -= g,
                TNode::Un(UnOp::Exp, a) => adj[a as usize] += g * vals[i],
                TNode::Un(UnOp::Square, a) => adj[a as usize] += g * (2.0 * vals[a as usize]),
                TNode::Un(UnOp::Sqrt, a) => {
                    let vi = vals[i];
                    if vi != 0.0 {
                        adj[a as usize] += g * (0.5 / vi);
                    }
                }
                TNode::Un(UnOp::Ln, a) => adj[a as usize] += g / vals[a as usize],
                TNode::Un(UnOp::Recip, a) => {
                    let vi = vals[i];
                    adj[a as usize] -= g * (vi * vi);
                }
                TNode::Un(op, a) => {
                    let va = vals[a as usize];
                    let vi = vals[i];
                    let d = un_derivative(op, va, vi);
                    adj[a as usize] += g * d;
                }
                TNode::Bin(op, a, b) => {
                    let va = vals[a as usize];
                    let vb = vals[b as usize];
                    let (da, db) = bin_derivatives(op, va, vb);
                    adj[a as usize] += g * da;
                    adj[b as usize] += g * db;
                }
            }
        }
    }

    /// Zero-allocation reverse-mode adjoint propagation into `slot_grad`: given primal values
    /// `vals` from [`LocalTape::eval_f64_into`] and mutable node adjoints `adj` (length
    /// `>= self.len()`), propagates adjoints backward and accumulates slot gradients directly
    /// into `slot_grad`.
    #[inline]
    pub fn reverse_grad_into(&self, vals: &[f64], adj: &mut [f64], slot_grad: &mut [f64]) {
        self.reverse_grad_with(vals, adj, |s, g| {
            slot_grad[s] += g;
        });
    }

    /// Reverse-mode adjoint propagation: given primal values `vals` from [`LocalTape::eval`]
    /// and mutable node adjoints `adj` (length `self.len()`), propagates adjoints backward
    /// and accumulates slot gradients into `slot_grad`.
    #[inline]
    pub fn reverse_grad(&self, vals: &[f64], adj: &mut [f64], slot_grad: &mut [f64]) {
        self.reverse_grad_into(vals, adj, slot_grad);
    }

    /// Rewrite slot references: `map(s)` returns `Some(new_slot)` or `None` to replace the
    /// slot by the constant `0` (used for eliminated coordinates, which by construction only
    /// feed nodes that the marginal factor never reads).
    pub fn remap_slots(&mut self, map: &dyn Fn(usize) -> Option<usize>) {
        for n in &mut self.nodes {
            if let TNode::Slot(s) = *n {
                *n = map(s).map_or(TNode::Const(0.0), TNode::Slot);
            }
        }
        if !self.cse_cache.is_empty() {
            self.cse_cache.clear();
            for (i, n) in self.nodes.iter().enumerate() {
                self.cse_cache
                    .entry(n.key())
                    .or_insert(u32::try_from(i).unwrap_or(u32::MAX));
            }
        }
    }

    /// Replace references to slot `s` by the evaluation-time hole.
    pub fn bind_hole(&mut self, s: usize) {
        for n in &mut self.nodes {
            if *n == TNode::Slot(s) {
                *n = TNode::Hole;
            }
        }
        self.cse_cache.remove(&TNodeKey::Slot(s));
    }

    /// Distinct slots reachable from `root`.
    #[must_use]
    pub fn slots_of(&self, root: u32) -> Vec<usize> {
        match self.nodes[root as usize] {
            TNode::Const(_) | TNode::Hole => return Vec::new(),
            TNode::Slot(s) => return vec![s],
            _ => {}
        }
        let mut out = Vec::new();
        let mut seen: HashSet<u32, NodeHash> = HashSet::default();
        let mut stack = vec![root];
        while let Some(id) = stack.pop() {
            match self.nodes[id as usize] {
                TNode::Slot(s) => out.push(s),
                TNode::Un(_, a) => {
                    if seen.insert(a) {
                        stack.push(a);
                    }
                }
                TNode::Bin(_, a, b) => {
                    if seen.insert(b) {
                        stack.push(b);
                    }
                    if seen.insert(a) {
                        stack.push(a);
                    }
                }
                TNode::Const(_) | TNode::Hole => {}
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Expand the sub-program rooted at `root` back into an expression. Tape nodes used more
    /// than once are shared, so the result has as many nodes as the reachable sub-program.
    #[must_use]
    pub fn to_expr(&self, root: u32) -> Expr {
        match self.nodes[root as usize] {
            TNode::Const(x) => return Expr::Const(x),
            TNode::Slot(s) => return Expr::Slot(s),
            TNode::Hole => return Expr::Hole,
            _ => {}
        }
        fn child(
            nodes: &[TNode],
            id: u32,
            memo: &mut HashMap<u32, Arc<Expr>, NodeHash>,
        ) -> Arc<Expr> {
            if let Some(e) = memo.get(&id) {
                return Arc::clone(e);
            }
            let e = Arc::new(build(nodes, id, memo));
            memo.insert(id, Arc::clone(&e));
            e
        }
        fn build(nodes: &[TNode], id: u32, memo: &mut HashMap<u32, Arc<Expr>, NodeHash>) -> Expr {
            match nodes[id as usize] {
                TNode::Const(x) => Expr::Const(x),
                TNode::Slot(s) => Expr::Slot(s),
                TNode::Hole => Expr::Hole,
                TNode::Un(op, a) => Expr::Un(op, child(nodes, a, memo)),
                TNode::Bin(op, a, b) => {
                    let a = child(nodes, a, memo);
                    Expr::Bin(op, a, child(nodes, b, memo))
                }
            }
        }
        build(&self.nodes, root, &mut HashMap::default())
    }

    /// Rebuild the tape substituting every slot `s` by the expression `f(s)`; returns the
    /// new tape and the old-to-new node map.
    #[must_use]
    pub fn rebuild(&self, f: &dyn Fn(usize) -> Expr) -> (Self, Vec<u32>) {
        let mut out = Self::new();
        out.nodes.reserve(self.nodes.len());
        let mut map = Vec::with_capacity(self.nodes.len());
        for n in &self.nodes {
            let id = match *n {
                TNode::Const(x) => out.push(TNode::Const(x)),
                TNode::Slot(s) => out.push_expr(&f(s)),
                TNode::Hole => out.push(TNode::Hole),
                TNode::Un(op, a) => out.push(TNode::Un(op, map[a as usize])),
                TNode::Bin(op, a, b) => out.push(TNode::Bin(op, map[a as usize], map[b as usize])),
            };
            map.push(id);
        }
        (out, map)
    }

    /// `true` if node `root` (transitively) reads any slot with `is_w(slot)`.
    #[must_use]
    pub fn depends_on(&self, root: u32, is_w: &dyn Fn(usize) -> bool) -> bool {
        match self.nodes[root as usize] {
            TNode::Const(_) | TNode::Hole => return false,
            TNode::Slot(s) => return is_w(s),
            TNode::Un(_, a) => match self.nodes[a as usize] {
                TNode::Const(_) | TNode::Hole => return false,
                TNode::Slot(s) => return is_w(s),
                TNode::Un(..) | TNode::Bin(..) => {}
            },
            TNode::Bin(..) => {}
        }
        let mut dep = vec![false; root as usize + 1];
        for (i, n) in self.nodes.iter().enumerate().take(root as usize + 1) {
            dep[i] = match *n {
                TNode::Slot(s) => is_w(s),
                TNode::Const(_) | TNode::Hole => false,
                TNode::Un(_, a) => dep[a as usize],
                TNode::Bin(_, a, b) => dep[a as usize] || dep[b as usize],
            };
        }
        dep[root as usize]
    }

    /// Symbolic affine decomposition of node `root` in the slots selected by `w_index`
    /// (`w_index(slot) = Some(k)` marks slot as eliminated coordinate `k`).
    ///
    /// Returns `None` if `root` is not affine in those slots. New coefficient nodes are
    /// appended to the tape and are guaranteed `W`-free.
    #[allow(clippy::float_cmp, clippy::too_many_lines)]
    pub fn affine(
        &mut self,
        root: u32,
        w_index: &dyn Fn(usize) -> Option<usize>,
    ) -> Option<AffineForm> {
        // O(1) zero-allocation fast paths for leaf nodes.
        match self.nodes[root as usize] {
            TNode::Const(_) | TNode::Hole => {
                return Some(AffineForm {
                    offset: root,
                    terms: Vec::new(),
                });
            }
            TNode::Slot(s) => {
                return Some(match w_index(s) {
                    Some(k) => {
                        let zero = self.push_const(0.0);
                        let one = self.push_const(1.0);
                        AffineForm {
                            offset: zero,
                            terms: vec![(k, one)],
                        }
                    }
                    None => AffineForm {
                        offset: root,
                        terms: Vec::new(),
                    },
                });
            }
            _ => {}
        }

        const HASH_THRESHOLD: usize = 16;

        #[derive(Clone)]
        enum AccTerms {
            Small(Vec<(usize, u32)>),
            Large(HashMap<usize, u32, NodeHash>),
        }

        impl AccTerms {
            fn len(&self) -> usize {
                match self {
                    Self::Small(v) => v.len(),
                    Self::Large(m) => m.len(),
                }
            }

            fn promote_if_needed(&mut self, incoming: usize) {
                if let Self::Small(v) = self
                    && v.len() + incoming >= HASH_THRESHOLD
                {
                    let mut map: HashMap<usize, u32, NodeHash> =
                        HashMap::with_capacity_and_hasher(v.len() + incoming, NodeHash::default());
                    for (k, c) in v.drain(..) {
                        map.insert(k, c);
                    }
                    *self = Self::Large(map);
                }
            }

            fn into_vec(self) -> Vec<(usize, u32)> {
                match self {
                    Self::Small(v) => v,
                    Self::Large(m) => {
                        let mut v: Vec<(usize, u32)> = m.into_iter().collect();
                        v.sort_unstable_by_key(|&(k, _)| k);
                        v
                    }
                }
            }
        }

        #[derive(Clone)]
        struct AffineAcc {
            offset: u32,
            terms: AccTerms,
        }

        // Exact algebraic identity push helpers (exact in f64, Dual, Taylor, and Interval).
        fn push_neg_exact(tape: &mut LocalTape, x: u32) -> u32 {
            match tape.nodes[x as usize] {
                TNode::Const(v) => tape.push_const(if v == 0.0 { 0.0 } else { -v }),
                TNode::Un(UnOp::Neg, inner) => inner,
                _ => tape.push_un(UnOp::Neg, x),
            }
        }
        fn push_mul_exact(tape: &mut LocalTape, a: u32, b: u32) -> u32 {
            match (tape.nodes[a as usize], tape.nodes[b as usize]) {
                (TNode::Const(1.0), _) => b,
                (_, TNode::Const(1.0)) => a,
                (TNode::Const(-1.0), _) => push_neg_exact(tape, b),
                (_, TNode::Const(-1.0)) => push_neg_exact(tape, a),
                (TNode::Const(0.0), _) => a,
                (_, TNode::Const(0.0)) => b,
                _ => tape.push_bin(BinOp::Mul, a, b),
            }
        }
        fn push_addsub_exact(tape: &mut LocalTape, op: BinOp, a: u32, b: u32) -> u32 {
            match (op, tape.nodes[a as usize], tape.nodes[b as usize]) {
                (BinOp::Add, TNode::Const(0.0), _) => b,
                (BinOp::Add | BinOp::Sub, _, TNode::Const(0.0)) => a,
                (BinOp::Sub, TNode::Const(0.0), _) => push_neg_exact(tape, b),
                _ => tape.push_bin(op, a, b),
            }
        }

        let n0 = root as usize + 1;
        // Pass 1 (backward): reachability and consumer counts for move-on-last-use.
        let mut need = vec![false; n0];
        let mut uses = vec![0u32; n0];
        need[root as usize] = true;
        uses[root as usize] = 1;
        for i in (0..n0).rev() {
            if !need[i] {
                continue;
            }
            match self.nodes[i] {
                TNode::Un(_, a) => {
                    let ai = a as usize;
                    need[ai] = true;
                    uses[ai] += 1;
                }
                TNode::Bin(_, a, b) => {
                    let ai = a as usize;
                    let bi = b as usize;
                    need[ai] = true;
                    need[bi] = true;
                    uses[ai] += 1;
                    uses[bi] += 1;
                }
                TNode::Const(_) | TNode::Slot(_) | TNode::Hole => {}
            }
        }

        // Pass 2 (forward): O(n0) W-dependency propagation without nested `depends_on`.
        let mut dep = vec![false; n0];
        let mut slot_k = vec![usize::MAX; n0];
        for i in 0..n0 {
            if !need[i] {
                continue;
            }
            dep[i] = match self.nodes[i] {
                TNode::Const(_) | TNode::Hole => false,
                TNode::Slot(s) => {
                    if let Some(k) = w_index(s) {
                        slot_k[i] = k;
                        true
                    } else {
                        false
                    }
                }
                TNode::Un(_, a) => dep[a as usize],
                TNode::Bin(_, a, b) => dep[a as usize] || dep[b as usize],
            };
        }

        if !dep[root as usize] {
            return Some(AffineForm {
                offset: root,
                terms: Vec::new(),
            });
        }

        let scale_acc = |this: &mut Self, acc: &mut AffineAcc, by: Option<u32>, negate: bool| {
            let mut apply = |x: u32| -> u32 {
                let y = match by {
                    Some(s) => push_mul_exact(this, s, x),
                    None => x,
                };
                if negate { push_neg_exact(this, y) } else { y }
            };
            acc.offset = apply(acc.offset);
            match &mut acc.terms {
                AccTerms::Small(v) => {
                    for (_, c) in v.iter_mut() {
                        *c = apply(*c);
                    }
                }
                AccTerms::Large(m) => {
                    for c in m.values_mut() {
                        *c = apply(*c);
                    }
                }
            }
        };

        let merge_acc =
            |this: &mut Self, op: BinOp, mut ra: AffineAcc, mut rb: AffineAcc| -> AffineAcc {
                let offset = push_addsub_exact(this, op, ra.offset, rb.offset);
                // Small-to-large merge for commutative `Add` once terms are hashed.
                if op == BinOp::Add
                    && ra.terms.len() < rb.terms.len()
                    && ra.terms.len() + rb.terms.len() >= HASH_THRESHOLD
                {
                    core::mem::swap(&mut ra, &mut rb);
                }
                ra.offset = offset;
                ra.terms.promote_if_needed(rb.terms.len());
                let mut insert_pair = |terms: &mut AccTerms, k: usize, c: u32| {
                    let c = if op == BinOp::Sub {
                        push_neg_exact(this, c)
                    } else {
                        c
                    };
                    match terms {
                        AccTerms::Small(v) => {
                            if let Some(t) = v.iter_mut().find(|t| t.0 == k) {
                                t.1 = push_addsub_exact(this, BinOp::Add, t.1, c);
                            } else {
                                v.push((k, c));
                            }
                        }
                        AccTerms::Large(m) => {
                            if let Some(prev) = m.get_mut(&k) {
                                *prev = push_addsub_exact(this, BinOp::Add, *prev, c);
                            } else {
                                m.insert(k, c);
                            }
                        }
                    }
                };
                match rb.terms {
                    AccTerms::Small(v) => {
                        for (k, c) in v {
                            insert_pair(&mut ra.terms, k, c);
                        }
                    }
                    AccTerms::Large(m) => {
                        for (k, c) in m {
                            insert_pair(&mut ra.terms, k, c);
                        }
                    }
                }
                ra
            };

        let mut reps: Vec<Option<AffineAcc>> = vec![None; n0];
        let take_or_clone =
            |reps: &mut [Option<AffineAcc>], uses: &mut [u32], idx: usize| -> Option<AffineAcc> {
                uses[idx] = uses[idx].saturating_sub(1);
                if uses[idx] == 0 {
                    reps[idx].take()
                } else {
                    reps[idx].clone()
                }
            };

        for i in 0..n0 {
            if !need[i] || !dep[i] {
                continue;
            }
            let node = self.nodes[i];
            let acc = match node {
                TNode::Const(_) | TNode::Hole => continue,
                TNode::Slot(_) => {
                    let zero = self.push_const(0.0);
                    let one = self.push_const(1.0);
                    AffineAcc {
                        offset: zero,
                        terms: AccTerms::Small(vec![(slot_k[i], one)]),
                    }
                }
                TNode::Un(op, a) => {
                    if op != UnOp::Neg {
                        return None;
                    }
                    let mut ra = take_or_clone(&mut reps, &mut uses, a as usize)?;
                    scale_acc(self, &mut ra, None, true);
                    ra
                }
                TNode::Bin(op, a, b) => {
                    let da = dep[a as usize];
                    let db = dep[b as usize];
                    match (da, db) {
                        (true, false) => {
                            let mut ra = take_or_clone(&mut reps, &mut uses, a as usize)?;
                            match op {
                                BinOp::Add | BinOp::Sub => {
                                    ra.offset = push_addsub_exact(self, op, ra.offset, b);
                                    ra
                                }
                                BinOp::Mul => {
                                    scale_acc(self, &mut ra, Some(b), false);
                                    ra
                                }
                                BinOp::Div => {
                                    let inv = self.push_un(UnOp::Recip, b);
                                    scale_acc(self, &mut ra, Some(inv), false);
                                    ra
                                }
                                BinOp::LogAddExp
                                | BinOp::LogDiffExp
                                | BinOp::Max
                                | BinOp::Min
                                | BinOp::Log1pSqDiv => {
                                    return None;
                                }
                            }
                        }
                        (false, true) => {
                            let mut rb = take_or_clone(&mut reps, &mut uses, b as usize)?;
                            match op {
                                BinOp::Add => {
                                    rb.offset = push_addsub_exact(self, BinOp::Add, a, rb.offset);
                                    rb
                                }
                                BinOp::Sub => {
                                    rb.offset = push_addsub_exact(self, BinOp::Sub, a, rb.offset);
                                    match &mut rb.terms {
                                        AccTerms::Small(v) => {
                                            for (_, c) in v.iter_mut() {
                                                *c = push_neg_exact(self, *c);
                                            }
                                        }
                                        AccTerms::Large(m) => {
                                            for c in m.values_mut() {
                                                *c = push_neg_exact(self, *c);
                                            }
                                        }
                                    }
                                    rb
                                }
                                BinOp::Mul => {
                                    scale_acc(self, &mut rb, Some(a), false);
                                    rb
                                }
                                BinOp::Div
                                | BinOp::LogAddExp
                                | BinOp::LogDiffExp
                                | BinOp::Max
                                | BinOp::Min
                                | BinOp::Log1pSqDiv => return None,
                            }
                        }
                        (true, true) => {
                            if !matches!(op, BinOp::Add | BinOp::Sub) {
                                return None;
                            }
                            let ra = take_or_clone(&mut reps, &mut uses, a as usize)?;
                            let rb = take_or_clone(&mut reps, &mut uses, b as usize)?;
                            merge_acc(self, op, ra, rb)
                        }
                        (false, false) => continue,
                    }
                }
            };
            reps[i] = Some(acc);
        }

        reps[root as usize].take().map(|acc| AffineForm {
            offset: acc.offset,
            terms: acc.terms.into_vec(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Vals(Vec<f64>);
    impl SlotSource<f64> for Vals {
        fn slot(&self, s: usize) -> f64 {
            self.0[s]
        }
        fn disc(&self, _s: usize) -> i64 {
            0
        }
    }

    #[test]
    fn affine_decomposition_is_exact() {
        // e = exp(s0) * (s1 * 3 - s2 / s3) + s0 ; affine in {s1, s2}.
        let e = Expr::slot(0).exp()
            * (Expr::slot(1) * Expr::c(3.0) - Expr::slot(2) / Expr::slot(3))
            + Expr::slot(0);
        let mut t = LocalTape::new();
        let root = t.push_expr(&e);
        let wi = |s: usize| match s {
            1 => Some(0),
            2 => Some(1),
            _ => None,
        };
        let form = t.affine(root, &wi).expect("affine");
        let v = Vals(vec![0.3, 1.7, -0.4, 2.5]);
        let vals = t.eval::<f64>(&v, None).unwrap();
        let mut recon = vals[form.offset as usize];
        let w = [1.7, -0.4];
        for &(k, c) in &form.terms {
            recon += vals[c as usize] * w[k];
        }
        // The offset is evaluated with the W slots still bound to their values, but it is
        // W-free by construction: verify by comparing with the direct value.
        assert!((recon - vals[root as usize]).abs() < 1e-14);
        // Non-affine: s1 * s2.
        let e2 = Expr::slot(1) * Expr::slot(2);
        let mut t2 = LocalTape::new();
        let r2 = t2.push_expr(&e2);
        assert!(t2.affine(r2, &wi).is_none());
        let e3 = Expr::slot(1).exp();
        let mut t3 = LocalTape::new();
        let r3 = t3.push_expr(&e3);
        assert!(t3.affine(r3, &wi).is_none());
    }

    #[test]
    fn sigmoid_derivative_avoids_cancellation_for_large_inputs() {
        for x in [-40.0, -20.0, 0.0, 20.0, 40.0] {
            let v = apply_un(UnOp::Sigmoid, &x);
            let d = un_derivative(UnOp::Sigmoid, x, v);
            let e = (-x.abs()).exp();
            let want = e / ((1.0 + e) * (1.0 + e));
            assert!(
                (d - want).abs() <= 2e-15 * want,
                "x={x}: got {d:e} want {want:e}"
            );
            assert!(d > 0.0, "x={x}: derivative underflowed to zero");
        }
    }

    #[test]
    fn log_add_exp_vmath_matches_scalar_ir_on_all_edge_cases() {
        let pairs = [
            (f64::INFINITY, f64::INFINITY),
            (f64::NEG_INFINITY, f64::NEG_INFINITY),
            (f64::INFINITY, f64::NEG_INFINITY),
            (f64::NEG_INFINITY, f64::INFINITY),
            (f64::INFINITY, 0.0),
            (0.0, f64::INFINITY),
            (f64::NEG_INFINITY, 0.0),
            (0.0, f64::NEG_INFINITY),
            (f64::NAN, 0.0),
            (0.0, f64::NAN),
            (f64::NAN, f64::INFINITY),
            (f64::INFINITY, f64::NAN),
            (f64::NAN, f64::NEG_INFINITY),
            (f64::NEG_INFINITY, f64::NAN),
            (f64::NAN, f64::NAN),
            (1000.0, 1000.0),
            (-1000.0, -1000.0),
            (1000.0, 999.0),
            (-1000.0, -1001.0),
        ];
        let a: Vec<f64> = pairs.iter().map(|p| p.0).collect();
        let b: Vec<f64> = pairs.iter().map(|p| p.1).collect();
        let (mut out, mut da, mut db) = (
            vec![0.0; pairs.len()],
            vec![0.0; pairs.len()],
            vec![0.0; pairs.len()],
        );
        numenomics_core::vmath::log_add_exp(&a, &b, &mut out, &mut da, &mut db);

        for (i, &(ai, bi)) in pairs.iter().enumerate() {
            let scalar_v = apply_bin(BinOp::LogAddExp, ai, bi);
            let (scalar_da, scalar_db) = bin_derivatives(BinOp::LogAddExp, ai, bi);

            if scalar_v.is_nan() {
                assert!(out[i].is_nan(), "({ai}, {bi}): vmath={} scalar=NaN", out[i]);
            } else if scalar_v.is_infinite() {
                assert_eq!(out[i], scalar_v, "({ai}, {bi}) value");
            } else {
                assert!(
                    (out[i] - scalar_v).abs() <= 2e-15 * scalar_v.abs().max(1.0),
                    "({ai}, {bi}): vmath={} scalar={scalar_v}",
                    out[i]
                );
            }

            if scalar_da.is_nan() {
                assert!(
                    da[i].is_nan(),
                    "({ai}, {bi}): vmath da={} scalar=NaN",
                    da[i]
                );
            } else {
                assert!(
                    (da[i] - scalar_da).abs() <= 2e-15,
                    "({ai}, {bi}): vmath da={} scalar={scalar_da}",
                    da[i]
                );
            }
            if scalar_db.is_nan() {
                assert!(
                    db[i].is_nan(),
                    "({ai}, {bi}): vmath db={} scalar=NaN",
                    db[i]
                );
            } else {
                assert!(
                    (db[i] - scalar_db).abs() <= 2e-15,
                    "({ai}, {bi}): vmath db={} scalar={scalar_db}",
                    db[i]
                );
            }
        }
    }
}
