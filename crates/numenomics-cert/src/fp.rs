//! The floating-point identities behind the `fp_stabilize` certificate, as syntactic patterns.
//!
//! [`FpRewriteRule`] states each identity once: [`FpRewriteRule::match_lhs`] recognizes the
//! unstable form and [`FpRewriteRule::match_rhs`] its replacement. The optimizer finds its rewrites
//! with the first; the checker verifies them with both.

use numenomics_model::{
    Atom, CanonicalEncoder, Constrained, Density, DimId, Dtype, ExprId, ExprKind, Factor,
    FactorKind, LinOp, Literal, MapOp, ReduceOp, Support, VarId,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// A real identity whose right-hand side is stable where its left-hand side overflows or cancels.
///
/// The lemma names refer to `pudding/lean/src/NumenomicsPPL/FpRewrite.lean`. Both operands of an
/// addition or multiplication may be in either order.
///
/// Except for [`Self::LogMix`], the two sides of a rule are defined on the same set, so no side
/// condition is needed. `log(x / (1 - x))` and `logit(x)`, for example, both need `0 < x < 1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum FpRewriteRule {
    /// `log(1 + x) = log1p(x)` (`fp_log_one_add`, `fp_log_add_one`).
    LogOneAdd,
    /// `exp(x) - 1 = expm1(x)`, also as `exp(x) + -1` (`fp_exp_sub_one`).
    ExpSubOne,
    /// `log(1 + exp(x)) = log1p_exp(x)`, also from `log1p(exp(x))` (`fp_log_one_add_exp`,
    /// `fp_log_exp_add_one`, `fp_log1p_exp`).
    LogOneAddExp,
    /// `log(sigmoid(x)) = -log1p_exp(-x)` (`fp_log_sigmoid`).
    LogSigmoid,
    /// `log(1 - sigmoid(x)) = -log1p_exp(x)`, also from `log1p(-sigmoid(x))`
    /// (`fp_log_one_sub_sigmoid`).
    LogOneSubSigmoid,
    /// `log(exp(a) + exp(b)) = select(a > b, a + log1p_exp(b - a), b + log1p_exp(a - b))`
    /// (`fp_log_add_exp_select`, `fp_log_add_exp_arg_nonpos`).
    LogAddExpSelect,
    /// `log(exp(a) - exp(b)) = log_diff_exp(a, b)` (`fp_log_diff_exp_stable`).
    LogDiffExp,
    /// `log(x / (1 - x)) = logit(x)` (`fp_log_div_one_sub`).
    LogDivOneSub,
    /// `1 - exp(-exp(x)) = cloglog_inv(x)` (`fp_cloglog_inv`).
    CloglogInv,
    /// `log(p * exp(a) + (1 - p) * exp(b)) = log_mix(p, a, b)` (`fp_log_mix_stable`).
    ///
    /// Needs `0 < p < 1`: for `p > 1` the left-hand side can be finite where `log_mix` is not
    /// defined. The pattern therefore includes a proof of it from the form of `p`.
    LogMix,
}

impl FpRewriteRule {
    /// Every rule. Where two match one expression, the more specific is first.
    pub const ALL: [Self; 10] = [
        Self::LogOneAddExp,
        Self::LogSigmoid,
        Self::LogOneSubSigmoid,
        Self::LogAddExpSelect,
        Self::LogDiffExp,
        Self::LogMix,
        Self::LogDivOneSub,
        Self::LogOneAdd,
        Self::CloglogInv,
        Self::ExpSubOne,
    ];

    /// Name used in explanations.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LogOneAdd => "log_one_add",
            Self::ExpSubOne => "exp_sub_one",
            Self::LogOneAddExp => "log_one_add_exp",
            Self::LogSigmoid => "log_sigmoid",
            Self::LogOneSubSigmoid => "log_one_sub_sigmoid",
            Self::LogAddExpSelect => "log_add_exp_select",
            Self::LogDiffExp => "log_diff_exp",
            Self::LogDivOneSub => "log_div_one_sub",
            Self::CloglogInv => "cloglog_inv",
            Self::LogMix => "log_mix",
        }
    }

    pub(crate) fn encode_canonical(self, enc: &mut CanonicalEncoder) {
        enc.write_tag(match self {
            Self::LogOneAdd => 0,
            Self::ExpSubOne => 1,
            Self::LogOneAddExp => 2,
            Self::LogSigmoid => 3,
            Self::LogOneSubSigmoid => 4,
            Self::LogAddExpSelect => 5,
            Self::LogDiffExp => 6,
            Self::LogDivOneSub => 7,
            Self::CloglogInv => 8,
            Self::LogMix => 9,
        });
    }

    /// Matches `expr` against the left-hand side and returns the operands of the rule: `[x]`,
    /// `[a, b]`, or `[p, a, b]`.
    #[must_use]
    pub fn match_lhs(self, d: &Density<Constrained>, expr: ExprId) -> Option<Vec<ExprId>> {
        match self {
            Self::LogOneAdd => {
                let [sum] = map_args(d, expr, MapOp::Log)?;
                Some(vec![one_plus(d, sum)?])
            }
            Self::ExpSubOne => {
                let exp = if let Some([exp, one]) = map_args(d, expr, MapOp::Sub) {
                    is_const_one(d, one).then_some(exp)?
                } else {
                    let (exp, _) = commuted(map_args(d, expr, MapOp::Add)?)
                        .into_iter()
                        .find(|&(_, term)| is_const_neg_one(d, term))?;
                    exp
                };
                Some(vec![exp_arg(d, exp)?])
            }
            Self::LogOneAddExp => {
                let exp = if let Some([exp]) = map_args(d, expr, MapOp::Log1p) {
                    exp
                } else {
                    let [sum] = map_args(d, expr, MapOp::Log)?;
                    one_plus(d, sum)?
                };
                Some(vec![exp_arg(d, exp)?])
            }
            Self::LogSigmoid => {
                let [p] = map_args(d, expr, MapOp::Log)?;
                let [x] = map_args(d, p, MapOp::Sigmoid)?;
                is_real_expr(d, x).then(|| vec![x])
            }
            Self::LogOneSubSigmoid => {
                let p = if let Some([neg]) = map_args(d, expr, MapOp::Log1p) {
                    let [p] = map_args(d, neg, MapOp::Neg)?;
                    p
                } else {
                    let [difference] = map_args(d, expr, MapOp::Log)?;
                    one_minus(d, difference)?
                };
                map_args::<1>(d, p, MapOp::Sigmoid).map(Vec::from)
            }
            Self::LogAddExpSelect => {
                let [arg] = map_args(d, expr, MapOp::Log)?;
                let [lhs, rhs] = map_args(d, arg, MapOp::Add)?;
                let (a, b) = (exp_arg(d, lhs)?, exp_arg(d, rhs)?);
                // Require real operands (so inserted `Sub` cannot overflow `i64`) and
                // identical axis order (or scalar) so both `Select` branches share layout.
                if !is_real_expr(d, a) || !is_real_expr(d, b) {
                    return None;
                }
                let (da, db) = (expr_dims(d, a)?, expr_dims(d, b)?);
                if !(da == db || da.is_empty() || db.is_empty()) {
                    return None;
                }
                Some(vec![a, b])
            }
            Self::LogDiffExp => {
                let [arg] = map_args(d, expr, MapOp::Log)?;
                let [lhs, rhs] = map_args(d, arg, MapOp::Sub)?;
                Some(vec![exp_arg(d, lhs)?, exp_arg(d, rhs)?])
            }
            Self::LogDivOneSub => {
                let [odds] = map_args(d, expr, MapOp::Log)?;
                let [x, rest] = map_args(d, odds, MapOp::Div)?;
                same_expr(d, x, one_minus(d, rest)?).then(|| vec![x])
            }
            Self::CloglogInv => {
                let [neg] = map_args(d, exp_arg(d, one_minus(d, expr)?)?, MapOp::Neg)?;
                Some(vec![exp_arg(d, neg)?])
            }
            Self::LogMix => {
                let [sum] = map_args(d, expr, MapOp::Log)?;
                commuted(map_args(d, sum, MapOp::Add)?)
                    .into_iter()
                    .find_map(|(first, second)| match_mixture(d, first, second))
            }
        }
    }

    /// Matches `expr` against the right-hand side and returns the operands in the order of
    /// [`Self::match_lhs`].
    #[must_use]
    pub fn match_rhs(self, d: &Density<Constrained>, expr: ExprId) -> Option<Vec<ExprId>> {
        match self {
            Self::LogOneAdd => map_args::<1>(d, expr, MapOp::Log1p).map(Vec::from),
            Self::ExpSubOne => map_args::<1>(d, expr, MapOp::Expm1).map(Vec::from),
            Self::LogOneAddExp => map_args::<1>(d, expr, MapOp::Log1pExp).map(Vec::from),
            Self::LogSigmoid => {
                let [softplus] = map_args(d, expr, MapOp::Neg)?;
                let [neg] = map_args(d, softplus, MapOp::Log1pExp)?;
                map_args::<1>(d, neg, MapOp::Neg).map(Vec::from)
            }
            Self::LogOneSubSigmoid => {
                let [softplus] = map_args(d, expr, MapOp::Neg)?;
                map_args::<1>(d, softplus, MapOp::Log1pExp).map(Vec::from)
            }
            Self::LogAddExpSelect => {
                let [cond, above, below] = map_args(d, expr, MapOp::Select)?;
                let [a, b] = map_args(d, cond, MapOp::Gt)?;
                let is_shift = |branch, hi, lo| {
                    let [base, softplus] = map_args(d, branch, MapOp::Add)?;
                    let [difference] = map_args(d, softplus, MapOp::Log1pExp)?;
                    let operands: [ExprId; 2] = map_args(d, difference, MapOp::Sub)?;
                    (base == hi && operands == [lo, hi]).then_some(())
                };
                is_shift(above, a, b)?;
                is_shift(below, b, a)?;
                Some(vec![a, b])
            }
            Self::LogDiffExp => map_args::<2>(d, expr, MapOp::LogDiffExp).map(Vec::from),
            Self::LogDivOneSub => map_args::<1>(d, expr, MapOp::Logit).map(Vec::from),
            Self::CloglogInv => map_args::<1>(d, expr, MapOp::CloglogInv).map(Vec::from),
            Self::LogMix => map_args::<3>(d, expr, MapOp::LogMix).map(Vec::from),
        }
    }
}

/// Matches `p * exp(a)` and `(1 - p) * exp(b)` with `0 < p < 1`, returning `[p, a, b]`.
fn match_mixture(d: &Density<Constrained>, first: ExprId, second: ExprId) -> Option<Vec<ExprId>> {
    let first = commuted(map_args(d, first, MapOp::Mul)?);
    let second = commuted(map_args(d, second, MapOp::Mul)?);
    for (p, exp_a) in first {
        for (rest, exp_b) in second {
            if let (Some(a), Some(b), Some(q)) =
                (exp_arg(d, exp_a), exp_arg(d, exp_b), one_minus(d, rest))
                && same_expr(d, p, q)
                && is_probability(d, p)
                && dims_safe_for_log_mix(d, p, a, b)
            {
                return Some(vec![p, a, b]);
            }
        }
    }
    None
}

/// Operands of `expr` if it is `op` applied to `N` of them.
fn map_args<const N: usize>(
    d: &Density<Constrained>,
    expr: ExprId,
    op: MapOp,
) -> Option<[ExprId; N]> {
    match &d.exprs.get(expr)?.kind {
        ExprKind::Map { op: found, args } if *found == op => args.as_slice().try_into().ok(),
        _ => None,
    }
}

const fn commuted([lhs, rhs]: [ExprId; 2]) -> [(ExprId, ExprId); 2] {
    [(lhs, rhs), (rhs, lhs)]
}

fn exp_arg(d: &Density<Constrained>, expr: ExprId) -> Option<ExprId> {
    map_args(d, expr, MapOp::Exp).map(|[x]| x)
}

/// `x` if `expr` is `1 + x` or `x + 1`.
fn one_plus(d: &Density<Constrained>, expr: ExprId) -> Option<ExprId> {
    commuted(map_args(d, expr, MapOp::Add)?)
        .into_iter()
        .find_map(|(one, x)| is_const_one(d, one).then_some(x))
}

/// `x` if `expr` is `1 - x`.
fn one_minus(d: &Density<Constrained>, expr: ExprId) -> Option<ExprId> {
    let [one, x] = map_args(d, expr, MapOp::Sub)?;
    is_const_one(d, one).then_some(x)
}

/// Value of a scalar constant. A filled tensor is not one: dropping it would drop its dimensions.
#[allow(clippy::cast_precision_loss)]
fn const_value(d: &Density<Constrained>, expr: ExprId) -> Option<f64> {
    match &d.exprs.get(expr)?.kind {
        ExprKind::Atom {
            atom: Atom::Const(literal),
            dims,
        } if dims.is_empty() => match *literal {
            Literal::Real(v) => Some(v),
            Literal::Int(v) => Some(v as f64),
            Literal::Bool(_) => None,
        },
        _ => None,
    }
}

#[allow(clippy::float_cmp)]
fn is_const_one(d: &Density<Constrained>, expr: ExprId) -> bool {
    const_value(d, expr) == Some(1.0)
}

#[allow(clippy::float_cmp)]
fn is_const_neg_one(d: &Density<Constrained>, expr: ExprId) -> bool {
    const_value(d, expr) == Some(-1.0)
        || map_args(d, expr, MapOp::Neg).is_some_and(|[one]| is_const_one(d, one))
}

/// Collects every `VarId` bound by any `ExprKind::Scan { carry_var, .. }` in `d.exprs`.
///
/// During `Scan` evaluation (`eval.rs`), `carry_var` overwrites `self.vars[carry_var]` with the
/// dynamic carry value (and removes it afterwards), so declared support, dtype, and dimension
/// metadata on a shadowed variable ID cannot be trusted.
fn scan_carry_vars(d: &Density<Constrained>) -> BTreeSet<VarId> {
    d.exprs
        .nodes()
        .iter()
        .filter_map(|node| match node.kind {
            ExprKind::Scan { carry_var, .. } => Some(carry_var),
            _ => None,
        })
        .collect()
}

/// Whether the form of `expr` proves `0 < expr < 1`: a constant, a sigmoid, a **state**
/// parameter declared on that interval (never an unchecked data variable or a `Scan` carry-shadowed
/// variable), an entry of one of these, or a deterministic name for one.
#[allow(clippy::float_cmp)]
fn is_probability(d: &Density<Constrained>, mut expr: ExprId) -> bool {
    let shadowed = scan_carry_vars(d);
    // Each step goes to an operand or to a definition, so an acyclic density needs fewer steps.
    for _ in 0..=d.exprs.len() {
        if let Some(v) = const_value(d, expr) {
            return v > 0.0 && v < 1.0;
        }
        match d.exprs.get(expr).map(|n| &n.kind) {
            Some(ExprKind::Map {
                op: MapOp::Sigmoid, ..
            }) => return true,
            Some(ExprKind::Gather { source, .. }) => expr = *source,
            Some(ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            }) => {
                if shadowed.contains(vid) {
                    return false;
                }
                // Only `state_vars` have support enforced by Pass 6 bijectors and the
                // reference interpreter; `data_vars` are unchecked runtime inputs.
                if let Some(var) = d.state_vars.iter().find(|v| v.id == *vid) {
                    return matches!(
                        var.ty.support,
                        Support::Interval(lo, hi)
                            if const_value(d, lo) == Some(0.0) && const_value(d, hi) == Some(1.0)
                    );
                }
                let definition = d
                    .deterministic_vars
                    .iter()
                    .find(|v| v.id == *vid)
                    .and_then(|v| v.init);
                match definition {
                    Some(init) => expr = init,
                    None => return false,
                }
            }
            _ => return false,
        }
    }
    false
}

/// Conservatively checks that `expr` evaluates to `Dtype::Real` (never `Int` / `Bool` / `Index`),
/// so inserting `MapOp::Neg` or `MapOp::Sub` cannot introduce overflowing integer arithmetic.
fn is_real_expr(d: &Density<Constrained>, expr: ExprId) -> bool {
    let shadowed = scan_carry_vars(d);
    is_real_expr_depth(d, expr, &shadowed, d.exprs.len() + 1)
}

#[allow(clippy::too_many_lines)]
fn is_real_expr_depth(
    d: &Density<Constrained>,
    expr: ExprId,
    shadowed: &BTreeSet<VarId>,
    budget: usize,
) -> bool {
    if budget == 0 {
        return false;
    }
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    match &node.kind {
        ExprKind::Atom { atom, .. } => match atom {
            Atom::Const(Literal::Real(_))
            | Atom::Fill {
                value: Literal::Real(_),
                ..
            } => true,
            Atom::Const(Literal::Int(_) | Literal::Bool(_))
            | Atom::Fill {
                value: Literal::Int(_) | Literal::Bool(_),
                ..
            }
            | Atom::PlateIndex(_) => false,
            Atom::Ref(vid) => {
                if shadowed.contains(vid) {
                    return false;
                }
                if let Some(v) = d.state_vars.iter().find(|v| v.id == *vid) {
                    return v.ty.dtype == Dtype::Real
                        && !matches!(v.ty.support, Support::Finite(_));
                }
                if let Some(v) = d.data_vars.iter().find(|v| v.id == *vid) {
                    return v.ty.dtype == Dtype::Real;
                }
                // `eval_deterministics` binds `eval_expr(init)` verbatim without coercing to
                // the declared dtype, so we must verify the initializer recursively.
                if let Some(v) = d.deterministic_vars.iter().find(|v| v.id == *vid) {
                    return v
                        .init
                        .is_some_and(|init| is_real_expr_depth(d, init, shadowed, budget - 1));
                }
                false
            }
        },
        ExprKind::Map { op, args } => match op {
            MapOp::Exp
            | MapOp::Log
            | MapOp::Log1p
            | MapOp::Sqrt
            | MapOp::Tanh
            | MapOp::Sigmoid
            | MapOp::Softplus
            | MapOp::Logit
            | MapOp::Sin
            | MapOp::Cos
            | MapOp::Inv
            | MapOp::Div
            | MapOp::Pow
            | MapOp::Atan
            | MapOp::Expm1
            | MapOp::Lgamma
            | MapOp::Log1pExp
            | MapOp::NormalCdf
            | MapOp::PhiApprox
            | MapOp::Erfcx
            | MapOp::LogBesselI0
            | MapOp::CauchitInv
            | MapOp::CloglogInv
            | MapOp::TanHalfInv
            | MapOp::LogAddExp
            | MapOp::LogDiffExp
            | MapOp::LogMix
            | MapOp::Hypot
            | MapOp::Floor
            | MapOp::Ceil
            | MapOp::BesselIve => true,
            MapOp::Neg | MapOp::Abs | MapOp::Square | MapOp::Relu | MapOp::Expand(_) => {
                args.len() == 1 && is_real_expr_depth(d, args[0], shadowed, budget - 1)
            }
            MapOp::Add | MapOp::Sub | MapOp::Mul => {
                args.len() == 2
                    && (is_real_expr_depth(d, args[0], shadowed, budget - 1)
                        || is_real_expr_depth(d, args[1], shadowed, budget - 1))
            }
            MapOp::Select => {
                args.len() == 3
                    && is_real_expr_depth(d, args[1], shadowed, budget - 1)
                    && is_real_expr_depth(d, args[2], shadowed, budget - 1)
            }
            MapOp::Not
            | MapOp::Lt
            | MapOp::Le
            | MapOp::Gt
            | MapOp::Ge
            | MapOp::Eq
            | MapOp::Ne
            | MapOp::And
            | MapOp::Or => false,
        },
        ExprKind::Gather { source, .. } => is_real_expr_depth(d, *source, shadowed, budget - 1),
        ExprKind::Reduce { op, arg, .. } => match op {
            ReduceOp::LogSumExp | ReduceOp::Mean => true,
            ReduceOp::Sum | ReduceOp::Prod | ReduceOp::Max | ReduceOp::Min => {
                is_real_expr_depth(d, *arg, shadowed, budget - 1)
            }
        },
        ExprKind::Contract { inputs, .. } => inputs
            .iter()
            .all(|&(e, _)| is_real_expr_depth(d, e, shadowed, budget - 1)),
        ExprKind::Call { .. } | ExprKind::LinOp(_) | ExprKind::Scan { .. } => false,
    }
}

/// Conservatively infers the exact ordered dimension list of `expr`, mirroring the reference
/// interpreter (`numenomics-ref`), and returning `None` whenever the runtime layout is unknown
/// or depends on dynamic control flow.
fn expr_dims(d: &Density<Constrained>, expr: ExprId) -> Option<Vec<DimId>> {
    let shadowed = scan_carry_vars(d);
    expr_dims_depth(d, expr, &shadowed, d.exprs.len() + 1)
}

fn expr_dims_depth(
    d: &Density<Constrained>,
    expr: ExprId,
    shadowed: &BTreeSet<VarId>,
    budget: usize,
) -> Option<Vec<DimId>> {
    if budget == 0 {
        return None;
    }
    let node = d.exprs.get(expr)?;
    match &node.kind {
        ExprKind::Atom { atom, dims } => match atom {
            // `eval_expr` always produces a 0D scalar for `Atom::Const`, and uses `dims` for `Fill`.
            Atom::Const(_) | Atom::PlateIndex(_) => Some(Vec::new()),
            Atom::Fill { .. } => Some(dims.clone()),
            Atom::Ref(vid) => {
                if shadowed.contains(vid) {
                    return None;
                }
                if let Some(v) = d
                    .state_vars
                    .iter()
                    .chain(&d.data_vars)
                    .find(|v| v.id == *vid)
                {
                    return Some(v.ty.dims.clone());
                }
                // `eval_deterministics` binds `eval_expr(init)` verbatim without checking `v.ty.dims`.
                if let Some(v) = d.deterministic_vars.iter().find(|v| v.id == *vid) {
                    return expr_dims_depth(d, v.init?, shadowed, budget - 1);
                }
                None
            }
        },
        ExprKind::Map { op, args } => map_expr_dims(d, *op, args, shadowed, budget - 1),
        ExprKind::Reduce { arg, dims, .. } => {
            // Exact mirror of `Tensor::reduce`: remove one occurrence per entry in `dims`.
            let src = expr_dims_depth(d, *arg, shadowed, budget - 1)?;
            let mut red_remaining = dims.clone();
            let mut out = Vec::with_capacity(src.len());
            for dim in src {
                if let Some(pos) = red_remaining.iter().position(|&rd| rd == dim) {
                    red_remaining.remove(pos);
                } else {
                    out.push(dim);
                }
            }
            red_remaining.is_empty().then_some(out)
        }
        ExprKind::Gather {
            source,
            dim,
            axis,
            index,
        } => {
            // Exact mirror of `Tensor::gather`: `axis` indexes occurrences of `dim` in `source`.
            let src = expr_dims_depth(d, *source, shadowed, budget - 1)?;
            let idx = expr_dims_depth(d, *index, shadowed, budget - 1)?;
            let remove_pos = src
                .iter()
                .enumerate()
                .filter_map(|(pos, &d_id)| (d_id == *dim).then_some(pos))
                .nth(*axis)?;
            let mut out = Vec::with_capacity(src.len() - 1 + idx.len());
            out.extend_from_slice(&src[..remove_pos]);
            out.extend_from_slice(&idx);
            out.extend_from_slice(&src[remove_pos + 1..]);
            Some(out)
        }
        ExprKind::Contract { .. }
        | ExprKind::Call { .. }
        | ExprKind::LinOp(_)
        | ExprKind::Scan { .. } => None,
    }
}

fn map_expr_dims(
    d: &Density<Constrained>,
    op: MapOp,
    args: &[ExprId],
    shadowed: &BTreeSet<VarId>,
    budget: usize,
) -> Option<Vec<DimId>> {
    match op {
        MapOp::Expand(dim) => {
            if args.len() != 1 {
                return None;
            }
            let mut out = expr_dims_depth(d, args[0], shadowed, budget)?;
            if !out.contains(&dim) {
                out.push(dim);
            }
            Some(out)
        }
        MapOp::Select => {
            if args.len() != 3 {
                return None;
            }
            let cd = expr_dims_depth(d, args[0], shadowed, budget)?;
            let td = expr_dims_depth(d, args[1], shadowed, budget)?;
            let ed = expr_dims_depth(d, args[2], shadowed, budget)?;
            if cd.is_empty() {
                // Scalar condition selects dynamically between `then` and `else`.
                (td == ed).then_some(td)
            } else {
                // Tensor condition indexes `then`/`else` by flat element index and
                // preserves `then`'s dims.
                (td == cd && (ed == cd || ed.is_empty())).then_some(cd)
            }
        }
        MapOp::LogMix => {
            if args.len() != 3 {
                return None;
            }
            let ad = expr_dims_depth(d, args[0], shadowed, budget)?;
            let bd = expr_dims_depth(d, args[1], shadowed, budget)?;
            let cd = expr_dims_depth(d, args[2], shadowed, budget)?;
            if ad == bd && bd == cd {
                return Some(ad);
            }
            if !has_distinct_dims(&ad) || !has_distinct_dims(&bd) || !has_distinct_dims(&cd) {
                return None;
            }
            let mut out = ad;
            for other in [bd, cd] {
                if other.is_empty() {
                    continue;
                }
                if out.is_empty() || out.iter().all(|dim| other.contains(dim)) {
                    out = other;
                } else if !other.iter().all(|dim| out.contains(dim)) {
                    return None;
                }
            }
            Some(out)
        }
        other if other.arity() == 1 => {
            if args.len() != 1 {
                return None;
            }
            // Preserves exact axis list including repeated axes (e.g. `[N, N]`).
            expr_dims_depth(d, args[0], shadowed, budget)
        }
        other if other.arity() == 2 => {
            if args.len() != 2 {
                return None;
            }
            let lhs = expr_dims_depth(d, args[0], shadowed, budget)?;
            let rhs = expr_dims_depth(d, args[1], shadowed, budget)?;
            // Exact mirror of `Tensor::zip_map` axis resolution; refuse non-trivial
            // broadcasts involving repeated axes.
            if lhs == rhs || rhs.is_empty() {
                Some(lhs)
            } else if lhs.is_empty() {
                Some(rhs)
            } else if !has_distinct_dims(&lhs) || !has_distinct_dims(&rhs) {
                None
            } else if rhs.iter().all(|dim| lhs.contains(dim)) {
                Some(lhs)
            } else if lhs.iter().all(|dim| rhs.contains(dim)) {
                Some(rhs)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn has_distinct_dims(dims: &[DimId]) -> bool {
    let mut seen = BTreeSet::new();
    dims.iter().all(|&dim| seen.insert(dim))
}

/// Guards `LogMix` against repeated axes (`[N, N]`) and misaligned broadcasting layouts.
fn dims_safe_for_log_mix(d: &Density<Constrained>, p: ExprId, a: ExprId, b: ExprId) -> bool {
    let (Some(dp), Some(da), Some(db)) = (expr_dims(d, p), expr_dims(d, a), expr_dims(d, b)) else {
        return false;
    };
    if !has_distinct_dims(&dp) || !has_distinct_dims(&da) || !has_distinct_dims(&db) {
        return false;
    }
    let ab_ok = da == db || da.is_empty() || db.is_empty();
    let target = if da.is_empty() { &db } else { &da };
    let p_ok = dp.is_empty() || dp == *target;
    ab_ok && p_ok
}

/// Returns every expression reachable from an operand of any bitwise equality/inequality
/// (`MapOp::Eq` / `MapOp::Ne`) anywhere in `d.exprs` (including expressions stored for user ODE
/// right-hand sides that are not directly reachable from `Call.args`), following deterministic
/// variable aliases and `Scan` carry bindings.
///
/// When both an opaque `ExprKind::Call` (such as a user-defined ODE) and a bitwise `Eq`/`Ne`
/// appear in `d.exprs`, implicit dependencies can cross the `Call` boundary in either direction
/// (inputs into an RHS equality, or captured deterministic variables into a post-call equality),
/// so every expression in `d.exprs` is conservatively tainted.
///
/// The reference interpreter compares real operands of `Eq`/`Ne` by IEEE-754 bit pattern
/// (`f64::to_bits`), so even exact real-number identities that change signed zero (such as
/// `log(1 + -0.0) = +0.0` vs `log1p(-0.0) = -0.0` or `exp(-0.0) - 1 = +0.0` vs `expm1(-0.0) = -0.0`)
/// can flip a branch when applied inside an equality operand.
#[must_use]
pub fn bitwise_eq_tainted_exprs(d: &Density<Constrained>) -> BTreeSet<ExprId> {
    let mut scan_carries: Vec<(VarId, ExprId, ExprId)> = Vec::new();
    let mut taint_worklist = Vec::new();
    let mut has_call = false;
    let mut has_eq = false;
    for node in d.exprs.nodes() {
        match &node.kind {
            ExprKind::Map {
                op: MapOp::Eq | MapOp::Ne,
                args,
            } => {
                has_eq = true;
                taint_worklist.extend(args.iter().copied());
            }
            ExprKind::Scan {
                init,
                carry_var,
                body,
                ..
            } => scan_carries.push((*carry_var, *init, *body)),
            ExprKind::Call { .. } => has_call = true,
            _ => {}
        }
    }
    if has_call && has_eq {
        #[allow(clippy::cast_possible_truncation)]
        return (0..d.exprs.len()).map(|i| ExprId(i as u32)).collect();
    }

    let mut tainted = BTreeSet::new();
    while let Some(e) = taint_worklist.pop() {
        if !tainted.insert(e) {
            continue;
        }
        let Some(node) = d.exprs.get(e) else {
            continue;
        };
        if let ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } = &node.kind
        {
            if let Some(init) = d
                .deterministic_vars
                .iter()
                .find(|v| v.id == *vid)
                .and_then(|v| v.init)
            {
                taint_worklist.push(init);
            }
            for &(carry_var, init, body) in &scan_carries {
                if carry_var == *vid {
                    taint_worklist.push(init);
                    taint_worklist.push(body);
                }
            }
        }
        let _ = map_expr_children(&node.kind, &mut |child| {
            taint_worklist.push(child);
            child
        });
    }
    tainted
}

/// Bit-exact equality on [`ExprKind`], distinguishing `-0.0` from `+0.0` and distinct NaN
/// payloads on both scalar constants and constant-filled tensors.
#[must_use]
pub fn expr_kind_bits_eq(a: &ExprKind, b: &ExprKind) -> bool {
    match (a, b) {
        (
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(va)),
                dims: da,
            },
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(vb)),
                dims: db,
            },
        )
        | (
            ExprKind::Atom {
                atom: Atom::Fill {
                    value: Literal::Real(va),
                },
                dims: da,
            },
            ExprKind::Atom {
                atom: Atom::Fill {
                    value: Literal::Real(vb),
                },
                dims: db,
            },
        ) => va.to_bits() == vb.to_bits() && da == db,
        _ => a == b,
    }
}

/// Whether two expressions are the same term, node by node (with bit-exact real literals).
/// The arena does not share equal nodes: each mention of a variable in the source has its own.
fn same_expr(d: &Density<Constrained>, a: ExprId, b: ExprId) -> bool {
    let mut seen = BTreeSet::new();
    let mut pending = vec![(a, b)];
    while let Some((a, b)) = pending.pop() {
        if a == b || !seen.insert((a, b)) {
            continue;
        }
        let (Some(a), Some(b)) = (d.exprs.get(a), d.exprs.get(b)) else {
            return false;
        };
        match zip_expr_children(&a.kind, &b.kind) {
            Some(pairs) => pending.extend(pairs),
            None => return false,
        }
    }
    true
}

/// Pairs the expression children of `a` and `b` if the two [`ExprKind`] nodes are bit-identically
/// equal after child substitution.
pub(crate) fn zip_expr_children(a: &ExprKind, b: &ExprKind) -> Option<Vec<(ExprId, ExprId)>> {
    zip_children_with(a, b, map_expr_children, expr_kind_bits_eq)
}

/// Pairs the expressions that `a` and `b` refer to, if the two are otherwise equal.
///
/// `map` rebuilds a value with each expression it refers to replaced, in a fixed order.
pub(crate) fn zip_children<T: PartialEq>(
    a: &T,
    b: &T,
    map: fn(&T, &mut dyn FnMut(ExprId) -> ExprId) -> T,
) -> Option<Vec<(ExprId, ExprId)>> {
    zip_children_with(a, b, map, PartialEq::eq)
}

fn zip_children_with<T>(
    a: &T,
    b: &T,
    map: fn(&T, &mut dyn FnMut(ExprId) -> ExprId) -> T,
    eq: fn(&T, &T) -> bool,
) -> Option<Vec<(ExprId, ExprId)>> {
    let children = |t: &T| {
        let mut out = Vec::new();
        map(t, &mut |e| {
            out.push(e);
            e
        });
        out
    };
    let (of_a, of_b) = (children(a), children(b));
    if of_a.len() != of_b.len() {
        return None;
    }
    let mut next = of_b.iter().copied();
    let substituted = map(a, &mut |e| next.next().unwrap_or(e));
    eq(&substituted, b).then(|| of_a.into_iter().zip(of_b).collect())
}

/// Rebuilds `kind` with each operand `e` replaced by `f(e)`.
#[must_use]
pub fn map_expr_children(kind: &ExprKind, f: &mut dyn FnMut(ExprId) -> ExprId) -> ExprKind {
    let mut out = kind.clone();
    // No wildcard: a new kind or field must be considered here.
    match &mut out {
        ExprKind::Atom { atom: _, dims: _ } => {}
        ExprKind::Map { op: _, args } | ExprKind::Call { kernel: _, args } => map_all(args, f),
        ExprKind::Reduce {
            op: _,
            arg,
            dims: _,
        } => *arg = f(*arg),
        ExprKind::Gather {
            source,
            dim: _,
            axis: _,
            index,
        } => {
            *source = f(*source);
            *index = f(*index);
        }
        ExprKind::Contract { inputs, output: _ } => {
            for (e, _) in inputs {
                *e = f(*e);
            }
        }
        ExprKind::LinOp(op) => map_linop(op, f),
        ExprKind::Scan {
            seq_dim: _,
            init,
            carry_var: _,
            body,
            output: _,
        } => {
            *init = f(*init);
            *body = f(*body);
        }
    }
    out
}

/// Rebuilds `factor` with each expression `e` it refers to, modifier included, replaced by `f(e)`.
#[must_use]
pub fn map_factor_exprs(factor: &Factor, f: &mut dyn FnMut(ExprId) -> ExprId) -> Factor {
    let mut out = factor.clone();
    match &mut out.kind {
        FactorKind::Dist {
            family: _,
            value,
            args,
            role: _,
        } => {
            *value = f(*value);
            map_all(args, f);
        }
        FactorKind::LogQuad {
            block: _,
            precision,
            linear,
            constant,
        } => {
            map_linop(precision, f);
            *linear = f(*linear);
            *constant = f(*constant);
        }
        FactorKind::Table {
            finite_vars: _,
            logits,
        } => *logits = f(*logits),
        FactorKind::Potential {
            expr,
            scope: _,
            role,
        } => {
            *expr = f(*expr);
            match role {
                numenomics_model::PotentialRole::Observed { is_missing, value } => {
                    if let Some(miss) = is_missing {
                        *miss = f(*miss);
                    }
                    if let Some(val) = value {
                        *val = f(*val);
                    }
                }
                numenomics_model::PotentialRole::Prior { value, .. } => *value = f(*value),
                numenomics_model::PotentialRole::Raw
                | numenomics_model::PotentialRole::FlatPrior { .. } => {}
            }
        }
    }
    if let Some(m) = &mut out.modifier {
        m.map_exprs_mut(f);
    }
    out
}

fn map_all(exprs: &mut [ExprId], f: &mut dyn FnMut(ExprId) -> ExprId) {
    for e in exprs {
        *e = f(*e);
    }
}

fn map_linop(op: &mut LinOp, f: &mut dyn FnMut(ExprId) -> ExprId) {
    match op {
        LinOp::Diag { dim: _, diag: e }
        | LinOp::Dense { dim: _, matrix: e }
        | LinOp::Sparse {
            dim: _,
            rows: _,
            cols: _,
            values: e,
        } => *e = f(*e),
        LinOp::LowRank {
            dim: _,
            factor,
            diag,
        } => {
            *factor = f(*factor);
            *diag = f(*diag);
        }
        LinOp::Kron(a, b) => {
            map_linop(a, f);
            map_linop(b, f);
        }
        LinOp::BlockDiag { dim: _, block } => map_linop(block, f),
        LinOp::Kernel {
            dim: _,
            kernel: _,
            inputs,
            params,
        } => {
            *inputs = f(*inputs);
            map_all(params, f);
        }
        LinOp::StateSpace {
            seq_dim: _,
            transition,
            process_cov,
        } => {
            *transition = f(*transition);
            *process_cov = f(*process_cov);
        }
        LinOp::Sum(ops) => {
            for op in ops {
                map_linop(op, f);
            }
        }
        LinOp::Scale { scalar, op } => {
            *scalar = f(*scalar);
            map_linop(op, f);
        }
        LinOp::Congruence { design, inner } => {
            *design = f(*design);
            if let Some(m) = inner {
                map_linop(m, f);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_model::{FactorId, PotentialRole, SourceSpan};

    #[test]
    fn map_factor_exprs_renumbers_the_value_of_a_custom_prior() {
        let factor = |expr, value| Factor {
            id: FactorId(0),
            plates: Vec::new(),
            kind: FactorKind::Potential {
                expr: ExprId(expr),
                scope: vec![VarId(0)],
                role: PotentialRole::Prior {
                    target: VarId(0),
                    value: ExprId(value),
                },
            },
            modifier: None,
            span: SourceSpan::SYNTHETIC,
        };
        let mapped = map_factor_exprs(&factor(7, 3), &mut |e| ExprId(e.0 + 10));
        assert_eq!(mapped, factor(17, 13));
    }
}
