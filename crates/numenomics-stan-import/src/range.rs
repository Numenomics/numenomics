//! What is known about the value of an expression for *every* parameter draw.
//!
//! Stan rejects a draw when a constraint or a function argument is invalid.
//! `.num` has no such check inside an expression, so the importer has to prove
//! that the check cannot fail, and refuses the construct otherwise.

use crate::expr::{BinOp, Expr, Node};
use std::f64::consts::FRAC_PI_2;

/// Bounds that hold for every element of an expression.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Range {
    pub(crate) lo: f64,
    pub(crate) hi: f64,
    /// Zero is excluded (up to a set of measure zero).
    pub(crate) nonzero: bool,
}

impl Range {
    pub(crate) const ALL: Self = Self::new(f64::NEG_INFINITY, f64::INFINITY, false);
    pub(crate) const POSITIVE: Self = Self::new(0.0, f64::INFINITY, true);
    /// The interior of the unit interval.
    pub(crate) const UNIT: Self = Self::new(0.0, 1.0, true);
    const NONNEGATIVE: Self = Self::new(0.0, f64::INFINITY, false);

    pub(crate) const fn new(lo: f64, hi: f64, nonzero: bool) -> Self {
        Self { lo, hi, nonzero }
    }

    fn point(value: f64) -> Self {
        Self::new(value, value, value.abs() > 0.0)
    }

    /// The only value in the range, if there is just one.
    fn value(self) -> Option<f64> {
        (self.hi - self.lo <= 0.0).then_some(self.lo)
    }

    pub(crate) fn is_nonnegative(self) -> bool {
        self.lo >= 0.0
    }

    pub(crate) fn is_positive(self) -> bool {
        self.lo > 0.0 || (self.lo >= 0.0 && self.nonzero)
    }

    pub(crate) fn is_probability(self) -> bool {
        self.lo >= 0.0 && self.hi <= 1.0
    }

    /// Values that lie in both ranges.
    pub(crate) fn meet(self, other: Self) -> Self {
        Self::new(
            self.lo.max(other.lo),
            self.hi.min(other.hi),
            self.nonzero || other.nonzero,
        )
    }

    /// Values that lie in either range.
    fn join(self, other: Self) -> Self {
        Self::new(
            self.lo.min(other.lo),
            self.hi.max(other.hi),
            self.nonzero && other.nonzero,
        )
    }

    /// The larger of two values.
    fn max(self, other: Self) -> Self {
        let positive = self.is_positive() || other.is_positive();
        Self::new(
            self.lo.max(other.lo),
            self.hi.max(other.hi),
            positive || (self.nonzero && other.nonzero),
        )
    }

    fn neg(self) -> Self {
        Self::new(-self.hi, -self.lo, self.nonzero)
    }

    fn add(self, other: Self) -> Self {
        let signs_agree =
            (self.lo >= 0.0 && other.lo >= 0.0) || (self.hi <= 0.0 && other.hi <= 0.0);
        Self::new(
            self.lo + other.lo,
            self.hi + other.hi,
            signs_agree && (self.nonzero || other.nonzero),
        )
    }

    fn mul(self, other: Self) -> Self {
        // An infinite end is a limit, so `0 * inf` contributes zero.
        let corner = |a: f64, b: f64| if a == 0.0 || b == 0.0 { 0.0 } else { a * b };
        let corners = [
            corner(self.lo, other.lo),
            corner(self.lo, other.hi),
            corner(self.hi, other.lo),
            corner(self.hi, other.hi),
        ];
        Self::new(
            corners.into_iter().fold(f64::INFINITY, f64::min),
            corners.into_iter().fold(f64::NEG_INFINITY, f64::max),
            self.nonzero && other.nonzero,
        )
    }

    fn inverse(self) -> Self {
        if self.is_positive() {
            Self::new(1.0 / self.hi, 1.0 / self.lo.abs(), true)
        } else if self.neg().is_positive() {
            self.neg().inverse().neg()
        } else {
            Self::ALL
        }
    }

    fn abs(self) -> Self {
        if self.lo >= 0.0 {
            self
        } else if self.hi <= 0.0 {
            self.neg()
        } else {
            Self::new(0.0, self.hi.max(-self.lo), self.nonzero)
        }
    }

    fn square(self) -> Self {
        let a = self.abs();
        Self::new(a.lo * a.lo, a.hi * a.hi, a.nonzero)
    }

    /// An increasing function that maps zero to zero.
    fn through_zero(self, f: fn(f64) -> f64) -> Self {
        let clean = |v: f64, fallback: f64| if v.is_nan() { fallback } else { v };
        Self::new(
            clean(f(self.lo), f64::NEG_INFINITY),
            clean(f(self.hi), f64::INFINITY),
            self.nonzero,
        )
    }

    fn pow(self, exponent: Self) -> Self {
        let even = exponent.value().is_some_and(|n| n % 2.0 == 0.0);
        if self.lo >= 0.0 {
            let hi = if self.hi <= 1.0 && exponent.lo >= 0.0 {
                1.0
            } else {
                f64::INFINITY
            };
            Self::new(0.0, hi, self.is_positive())
        } else if even {
            Self::new(0.0, f64::INFINITY, self.nonzero)
        } else {
            Self::ALL
        }
    }

    /// Entry of a sum over any number of values from this range.
    fn total(self) -> Self {
        if self.lo >= 0.0 {
            Self::new(0.0, f64::INFINITY, self.is_positive())
        } else {
            Self::ALL
        }
    }
}

impl Expr {
    /// Bounds on every element, for every parameter draw.
    pub(crate) fn range(&self) -> Range {
        match &self.node {
            #[allow(clippy::cast_precision_loss)]
            Node::Int(n) => Range::point(*n as f64),
            Node::Real(v) => Range::point(*v),
            Node::Var { range, .. } => *range,
            Node::Plate(_) => Range::new(1.0, f64::INFINITY, true),
            Node::DimSize(_) => Range::NONNEGATIVE,
            Node::Neg(a) => a.range().neg(),
            Node::Not(_) => Range::new(0.0, 1.0, false),
            Node::Bin(op, a, b) => {
                let (x, y) = (a.range(), b.range());
                match op {
                    BinOp::Add => x.add(y),
                    BinOp::Sub => x.add(y.neg()),
                    BinOp::Mul if a == b => x.square(),
                    BinOp::Mul => x.mul(y),
                    // A divisor of zero without parameters is zero for every
                    // draw, so it cannot tell draws apart.
                    BinOp::Div if !b.depends_on_param() && y.is_nonnegative() => {
                        x.mul(y.meet(Range::POSITIVE).inverse())
                    }
                    BinOp::Div => x.mul(y.inverse()),
                    BinOp::Pow => x.pow(y),
                    _ => Range::new(0.0, 1.0, false),
                }
            }
            Node::Map(op, args) => map_range(op, args),
            Node::Reduce("sum", a) => a.range().total(),
            Node::Reduce("prod", a) if a.range().is_nonnegative() => Range::NONNEGATIVE,
            Node::Whole("softmax", _) => Range::UNIT,
            Node::MatMul { lhs, rhs, .. }
                if lhs.range().is_nonnegative() && rhs.range().is_nonnegative() =>
            {
                Range::NONNEGATIVE
            }
            Node::Reduce("max" | "min" | "mean", a)
            | Node::Fill(a, _)
            | Node::Index { base: a, .. }
            | Node::Transpose(a)
            | Node::Flat(a)
            | Node::Local { def: a, .. }
            | Node::Comp { body: a, .. } => a.range(),
            Node::Reduce(..)
            | Node::Whole(..)
            | Node::MatMul { .. }
            | Node::Kernel(..)
            | Node::Diag(..)
            | Node::Dense(_)
            | Node::Cholesky(_) => Range::ALL,
        }
    }

    /// Whether evaluating this can never fault. `.num` faults where Stan yields
    /// NaN or infinity, which matters if the value is not used for every draw.
    /// With `fixed_ok`, faults that do not depend on parameters are ignored.
    pub(crate) fn is_total(&self, fixed_ok: bool) -> bool {
        if fixed_ok && !self.depends_on_param() {
            return true;
        }
        let defined = match &self.node {
            Node::Bin(BinOp::Div, _, b) => {
                let divisor = b.range();
                divisor.is_positive()
                    || divisor.neg().is_positive()
                    || (fixed_ok && !b.depends_on_param())
            }
            Node::Bin(BinOp::Pow, a, b) => {
                let exponent = b.range();
                let whole = exponent.value().is_some_and(|n| n.fract() == 0.0);
                a.range().is_positive()
                    || (exponent.is_nonnegative() && (whole || a.range().is_nonnegative()))
            }
            Node::Map(op, args) => {
                let x = args[0].range();
                match *op {
                    "log" | "inv" | "lgamma" => x.is_positive(),
                    "sqrt" => x.is_nonnegative(),
                    "log1p" => x.lo > -1.0,
                    "logit" => x.is_probability() && x.nonzero,
                    "log_diff_exp" => false,
                    // A parameter that picks the branch makes a fault in it
                    // depend on parameters, whatever the branch reads.
                    "select" if fixed_ok && args[0].depends_on_param() => {
                        args[1..].iter().all(|a| a.is_total(false))
                    }
                    _ => true,
                }
            }
            // Stan rejects a matrix that is not positive definite.
            Node::Cholesky(_) => false,
            _ => true,
        };
        let mut total = defined;
        self.for_children(&mut |child| total = total && child.is_total(fixed_ok));
        total
    }

    /// Whether Stan's "must be positive" check gives the same answer for every
    /// draw. A factor without parameters has a fixed sign, and if that sign is
    /// wrong, Stan rejects every draw and there is no posterior to preserve.
    pub(crate) fn is_valid_scale(&self) -> bool {
        if !self.depends_on_param() || self.range().is_positive() {
            return true;
        }
        match &self.node {
            Node::Bin(BinOp::Mul | BinOp::Div, a, b) => a.is_valid_scale() && b.is_valid_scale(),
            Node::Local { def: a, .. } | Node::Fill(a, _) => a.is_valid_scale(),
            _ => false,
        }
    }

    /// The same for "must be nonnegative".
    pub(crate) fn is_valid_nonnegative(&self) -> bool {
        self.range().is_nonnegative() || self.is_valid_scale()
    }
}

fn map_range(op: &str, args: &[Expr]) -> Range {
    let x = args[0].range();
    match op {
        "exp" => Range::new(x.lo.exp(), x.hi.exp(), true),
        "sqrt" => Range::new(x.lo.max(0.0).sqrt(), x.hi.max(0.0).sqrt(), x.nonzero),
        "abs" => x.abs(),
        "square" => x.square(),
        "inv" => x.inverse(),
        "expm1" => x.through_zero(f64::exp_m1),
        "log1p" => x.through_zero(f64::ln_1p),
        "log" => Range::new(
            if x.lo > 0.0 {
                x.lo.ln()
            } else {
                f64::NEG_INFINITY
            },
            if x.hi > 0.0 { x.hi.ln() } else { f64::INFINITY },
            false,
        ),
        "log1p_exp" => Range::POSITIVE,
        "sigmoid" | "Phi" | "phi_approx" | "cloglog_inv" => Range::UNIT,
        "tanh" | "sin" | "cos" => Range::new(-1.0, 1.0, false),
        "atan" => x
            .through_zero(f64::atan)
            .meet(Range::new(-FRAC_PI_2, FRAC_PI_2, false)),
        "select" => {
            let (then, otherwise) = (args[1].range(), args[2].range());
            match &args[0].node {
                // `fmax` and `fmin`.
                Node::Bin(op @ (BinOp::Gt | BinOp::Lt), a, b)
                    if **a == args[1] && **b == args[2] =>
                {
                    match op {
                        BinOp::Gt => then.max(otherwise),
                        _ => then.neg().max(otherwise.neg()).neg(),
                    }
                }
                _ => then.join(otherwise),
            }
        }
        _ => Range::ALL,
    }
}
