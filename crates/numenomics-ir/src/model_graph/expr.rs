//! Expression mapping, DAG symbolic simplification, sign proofs, and additive decomposition.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Arc;

use crate::graph::{BinOp, Expr, FactorGraph, LocalTape, TNode, UnOp};
use crate::scalar::Real;
use crate::schema::{SupportConstraint, VarType};

use super::scalar_expr::{CompiledScalarExpr, TapeScratch};

/// Guard against exponential expansion when distributing multipliers over large sums.
const MAX_ADDITIVE_TERMS: usize = 20_000;

// =======================================================================================
// Expression mapping & symbolic simplification
// =======================================================================================

/// Map a constrained slot expression into unconstrained coordinates `u`.
pub(super) fn slot_to_unc_expr(graph: &FactorGraph, s: usize) -> Option<Expr> {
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
pub(super) struct FastHasher(u64);

pub(super) type FastHash = BuildHasherDefault<FastHasher>;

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
pub(super) fn tape_root_to_unc_expr(
    graph: &FactorGraph,
    tape: &LocalTape,
    root: u32,
) -> Option<Expr> {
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
pub(super) fn simplify_expr(e: &Expr) -> Expr {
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
pub(super) fn simplify_ln(e: &Expr) -> Expr {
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

pub(super) fn prove_strictly_positive(e: &Expr) -> bool {
    prove_sign(e) == 1
}

pub(super) fn prove_strictly_negative(e: &Expr) -> bool {
    prove_sign(e) == -1
}

pub(super) fn expr_slots(e: &Expr) -> Vec<usize> {
    let mut out = Vec::new();
    e.collect_slots(&mut out);
    out.sort_unstable();
    out.dedup();
    out
}

fn is_mul_square(a: &Arc<Expr>, b: &Arc<Expr>) -> bool {
    Arc::ptr_eq(a, b) || a == b
}

pub(super) fn is_sum_node(e: &Expr) -> bool {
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
pub(super) struct AddTerm {
    pub(super) weight: Expr,
    pub(super) payload: Expr,
    pub(super) is_sq: bool,
}

pub(super) fn collect_additive(e: &Expr, mult: Expr, out: &mut Vec<AddTerm>) -> bool {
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
pub(super) fn looks_like_data_likelihood_residual(rest: &Expr) -> bool {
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
pub(super) fn tape_may_contain_square(tape: &LocalTape) -> bool {
    tape.nodes.iter().any(|n| match *n {
        TNode::Un(UnOp::Square | UnOp::PowI(2), _) => true,
        TNode::Bin(BinOp::Mul, a, b) => a == b || tape.nodes[a as usize] == tape.nodes[b as usize],
        _ => false,
    })
}

/// Probe finiteness and non-degeneracy of a candidate log-scale expression at two precomputed points.
pub(super) fn probe_phi_finite_with(
    phi: &CompiledScalarExpr,
    u1: &[f64],
    u2: &[f64],
    scratch: &mut TapeScratch,
) -> bool {
    let v1 = phi.eval_val(u1, scratch);
    let v2 = phi.eval_val(u2, scratch);
    v1.is_finite() && v2.is_finite()
}
