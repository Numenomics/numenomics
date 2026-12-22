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
    /// `ln(1+x)`.
    Ln1p,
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
        _ => None,
    }
}

// Exact algebraic identities (`x + 0`, `x * 1`) are intentionally exact comparisons.
#[allow(clippy::float_cmp, clippy::redundant_guards)]
fn bin(op: BinOp, a: Expr, b: Expr) -> Expr {
    // Preserve special-function binary ops (e.g. LogAddExp / LogDiffExp) so outward interval
    // enclosures are never bypassed by point constant folding.
    if !matches!(op, BinOp::LogAddExp | BinOp::LogDiffExp)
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
        UnOp::Ln1p => x.ln_1p(),
        UnOp::Expm1 => x.exp_m1(),
        UnOp::Softplus => x.softplus(),
        UnOp::Sigmoid => x.sigmoid(),
        UnOp::LogSigmoid => x.log_sigmoid(),
        UnOp::Erf => x.erf(),
        UnOp::NormalLcdf => x.normal_lcdf(),
        UnOp::NormalLccdf => x.normal_lccdf(),
        UnOp::Lgamma => x.lgamma(),
        UnOp::PowI(n) => x.powi(n),
    }
}

fn apply_bin<T: Real>(op: BinOp, a: T, b: T) -> T {
    match op {
        BinOp::Add => a + b,
        BinOp::Sub => a - b,
        BinOp::Mul => a * b,
        BinOp::Div => a / b,
        BinOp::LogAddExp => T::log_add_exp(&a, &b),
        BinOp::LogDiffExp => T::log_diff_exp(&a, &b),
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
        let key = n.key();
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

    /// Compile an expression tree/DAG iteratively, memoizing shared `Un`/`Bin` nodes.
    pub fn push_expr(&mut self, e: &Expr) -> u32 {
        match e {
            Expr::Const(x) => return self.push(TNode::Const(*x)),
            Expr::Slot(s) => return self.push(TNode::Slot(*s)),
            Expr::Hole => return self.push(TNode::Hole),
            _ => {}
        }
        enum Frame<'a> {
            Enter(&'a Expr),
            ExitUn(&'a Expr, UnOp, &'a Expr),
            ExitBin(&'a Expr, BinOp, &'a Expr, &'a Expr),
        }
        let mut memo: HashMap<*const Expr, u32, NodeHash> = HashMap::default();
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
        memo[&std::ptr::from_ref(e)]
    }

    /// Append a binary node.
    pub fn push_bin(&mut self, op: BinOp, a: u32, b: u32) -> u32 {
        self.push(TNode::Bin(op, a, b))
    }

    /// Append a unary node.
    pub fn push_un(&mut self, op: UnOp, a: u32) -> u32 {
        self.push(TNode::Un(op, a))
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

    /// Reverse-mode adjoint propagation: given primal values `vals` from [`LocalTape::eval`]
    /// and mutable node adjoints `adj` (length `self.len()`), propagates adjoints backward
    /// and accumulates slot gradients into `slot_grad`.
    pub fn reverse_grad(&self, vals: &[f64], adj: &mut [f64], slot_grad: &mut [f64]) {
        for (i, n) in self.nodes.iter().enumerate().rev() {
            let g = adj[i];
            if g == 0.0 {
                continue;
            }
            match *n {
                TNode::Const(_) | TNode::Hole => {}
                TNode::Slot(s) => {
                    slot_grad[s] += g;
                }
                TNode::Un(op, a) => {
                    let va = vals[a as usize];
                    let vi = vals[i];
                    let d = match op {
                        UnOp::Neg => -1.0,
                        UnOp::Exp => vi,
                        UnOp::Ln => va.recip(),
                        UnOp::Sqrt => 0.5 / vi,
                        UnOp::Square | UnOp::PowI(2) => 2.0 * va,
                        UnOp::Recip => -(vi * vi),
                        UnOp::Abs => {
                            if va > 0.0 {
                                1.0
                            } else if va < 0.0 {
                                -1.0
                            } else {
                                0.0
                            }
                        }
                        UnOp::Sin => va.cos(),
                        UnOp::Cos => -va.sin(),
                        UnOp::Ln1p => (1.0 + va).recip(),
                        UnOp::Expm1 => vi + 1.0,
                        UnOp::Sigmoid => vi * (1.0 - vi),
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
                        UnOp::Erf | UnOp::NormalLcdf | UnOp::NormalLccdf | UnOp::Lgamma => {
                            apply_un(op, &Dual::seed(va, 1.0)).d
                        }
                    };
                    adj[a as usize] += g * d;
                }
                TNode::Bin(op, a, b) => {
                    let va = vals[a as usize];
                    let vb = vals[b as usize];
                    match op {
                        BinOp::Add => {
                            adj[a as usize] += g;
                            adj[b as usize] += g;
                        }
                        BinOp::Sub => {
                            adj[a as usize] += g;
                            adj[b as usize] -= g;
                        }
                        BinOp::Mul => {
                            adj[a as usize] += g * vb;
                            adj[b as usize] += g * va;
                        }
                        BinOp::Div => {
                            adj[a as usize] += g / vb;
                            adj[b as usize] -= (g * (va / vb)) / vb;
                        }
                        BinOp::LogAddExp => {
                            let (da, db) = if va.is_nan() || vb.is_nan() {
                                (f64::NAN, f64::NAN)
                            } else if va == f64::NEG_INFINITY {
                                (0.0, 1.0)
                            } else if vb == f64::NEG_INFINITY {
                                (1.0, 0.0)
                            } else if va >= vb {
                                let e = (vb - va).exp();
                                let inv = (1.0 + e).recip();
                                (inv, e * inv)
                            } else {
                                let e = (va - vb).exp();
                                let inv = (1.0 + e).recip();
                                (e * inv, inv)
                            };
                            adj[a as usize] += g * da;
                            adj[b as usize] += g * db;
                        }
                        BinOp::LogDiffExp => {
                            let da = apply_bin(op, Dual::seed(va, 1.0), Dual::cst(vb)).d;
                            let db = apply_bin(op, Dual::cst(va), Dual::seed(vb, 1.0)).d;
                            adj[a as usize] += g * da;
                            adj[b as usize] += g * db;
                        }
                    }
                }
            }
        }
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
        self.cse_cache.clear();
        for (i, n) in self.nodes.iter().enumerate() {
            self.cse_cache
                .entry(n.key())
                .or_insert(u32::try_from(i).unwrap_or(u32::MAX));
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
        let mut need = vec![false; root as usize + 1];
        need[root as usize] = true;
        let mut out = Vec::new();
        for i in (0..=root as usize).rev() {
            if !need[i] {
                continue;
            }
            match self.nodes[i] {
                TNode::Slot(s) => out.push(s),
                TNode::Un(_, a) => need[a as usize] = true,
                TNode::Bin(_, a, b) => {
                    need[a as usize] = true;
                    need[b as usize] = true;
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
    pub fn affine(
        &mut self,
        root: u32,
        w_index: &dyn Fn(usize) -> Option<usize>,
    ) -> Option<AffineForm> {
        let n0 = root as usize + 1;
        let mut reps: Vec<Option<Option<AffineForm>>> = vec![None; n0];
        let is_w = |s: usize| w_index(s).is_some();
        for i in 0..n0 {
            let node = self.nodes[i];
            let id = u32::try_from(i).unwrap_or(u32::MAX);
            let rep: Option<AffineForm> = match node {
                TNode::Const(_) | TNode::Hole => Some(AffineForm {
                    offset: id,
                    terms: vec![],
                }),
                TNode::Slot(s) => match w_index(s) {
                    Some(k) => {
                        let zero = self.push_const(0.0);
                        let one = self.push_const(1.0);
                        Some(AffineForm {
                            offset: zero,
                            terms: vec![(k, one)],
                        })
                    }
                    None => Some(AffineForm {
                        offset: id,
                        terms: vec![],
                    }),
                },
                TNode::Un(op, a) => {
                    let ra = reps[a as usize].clone().flatten();
                    match (op, ra) {
                        (UnOp::Neg, Some(r)) => Some(self.scale_form(&r, None, true)),
                        (_, _) if !self.depends_on(a, &is_w) => Some(AffineForm {
                            offset: id,
                            terms: vec![],
                        }),
                        _ => None,
                    }
                }
                TNode::Bin(op, a, b) => {
                    let ra = reps[a as usize].clone().flatten();
                    let rb = reps[b as usize].clone().flatten();
                    match (ra, rb) {
                        (Some(ra), Some(rb)) => self.combine(op, id, a, b, &ra, &rb),
                        _ => None,
                    }
                }
            };
            reps[i] = Some(rep);
        }
        reps[root as usize].clone().flatten()
    }

    fn scale_form(&mut self, r: &AffineForm, by: Option<u32>, negate: bool) -> AffineForm {
        let f = |this: &mut Self, x: u32| -> u32 {
            let y = match by {
                Some(s) => this.push_bin(BinOp::Mul, s, x),
                None => x,
            };
            if negate {
                this.push_un(UnOp::Neg, y)
            } else {
                y
            }
        };
        let offset = f(self, r.offset);
        let terms = r.terms.iter().map(|&(k, c)| (k, f(self, c))).collect();
        AffineForm { offset, terms }
    }

    fn combine(
        &mut self,
        op: BinOp,
        id: u32,
        a: u32,
        b: u32,
        ra: &AffineForm,
        rb: &AffineForm,
    ) -> Option<AffineForm> {
        let a_free = ra.terms.is_empty();
        let b_free = rb.terms.is_empty();
        if a_free && b_free {
            return Some(AffineForm {
                offset: id,
                terms: vec![],
            });
        }
        match op {
            BinOp::Add | BinOp::Sub => {
                let offset = self.push_bin(op, ra.offset, rb.offset);
                let mut terms: Vec<(usize, u32)> = ra.terms.clone();
                for &(k, c) in &rb.terms {
                    let c = if op == BinOp::Sub {
                        self.push_un(UnOp::Neg, c)
                    } else {
                        c
                    };
                    if let Some(t) = terms.iter_mut().find(|t| t.0 == k) {
                        t.1 = self.push_bin(BinOp::Add, t.1, c);
                    } else {
                        terms.push((k, c));
                    }
                }
                Some(AffineForm { offset, terms })
            }
            BinOp::Mul if a_free => Some(self.scale_form(rb, Some(a), false)),
            BinOp::Mul if b_free => Some(self.scale_form(ra, Some(b), false)),
            BinOp::Div if b_free => {
                let inv = self.push_un(UnOp::Recip, b);
                Some(self.scale_form(ra, Some(inv), false))
            }
            _ => None,
        }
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
}
