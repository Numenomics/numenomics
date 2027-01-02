//! What is known about the value of an expression for *every* parameter draw.
//!
//! Stan rejects a draw when a constraint or a function argument is invalid.
//! `.num` has no such check inside an expression, so the importer has to prove
//! that the check cannot fail, and refuses the construct otherwise.

use crate::expr::{BinOp, Expr, Node, VarKind};

/// Bounds that hold for every element of an expression.
///
/// An end is open if no draw reaches it, up to a set of measure zero. Infinite
/// ends are always open: proofs start from finite parameters and data, and
/// [`Expr::is_defined`] refuses functions that would leave the finite numbers.
/// Overflow and rounding are ignored.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Range {
    pub(crate) lo: f64,
    pub(crate) hi: f64,
    lo_open: bool,
    hi_open: bool,
}

impl Range {
    pub(crate) const ALL: Self = Self::open(f64::NEG_INFINITY, f64::INFINITY);
    pub(crate) const POSITIVE: Self = Self::open(0.0, f64::INFINITY);
    pub(crate) const NONNEGATIVE: Self = Self::closed(0.0, f64::INFINITY);
    /// The interior of the unit interval.
    pub(crate) const UNIT: Self = Self::open(0.0, 1.0);
    /// An entry of a simplex, which is 1 if there is only one.
    pub(crate) const SIMPLEX: Self = Self {
        hi_open: false,
        ..Self::UNIT
    };

    pub(crate) const fn open(lo: f64, hi: f64) -> Self {
        Self {
            lo,
            hi,
            lo_open: true,
            hi_open: true,
        }
    }

    pub(crate) const fn closed(lo: f64, hi: f64) -> Self {
        Self {
            lo,
            hi,
            lo_open: false,
            hi_open: false,
        }
    }

    fn point(value: f64) -> Self {
        Self::closed(value, value)
    }

    /// The only value in the range, if there is just one.
    fn value(self) -> Option<f64> {
        (self.hi - self.lo <= 0.0).then_some(self.lo)
    }

    pub(crate) fn is_nonnegative(self) -> bool {
        self.lo >= 0.0
    }

    pub(crate) fn is_positive(self) -> bool {
        self.lo > 0.0 || (self.lo >= 0.0 && self.lo_open)
    }

    fn is_nonzero(self) -> bool {
        self.is_positive() || self.neg().is_positive()
    }

    pub(crate) fn is_probability(self) -> bool {
        self.lo >= 0.0 && self.hi <= 1.0
    }

    /// Whether every value here is above every value of `other`.
    pub(crate) fn is_above(self, other: Self) -> bool {
        self.add(other.neg()).is_positive()
    }

    /// The upper end of the larger of two values.
    fn larger_end(a: (f64, bool), b: (f64, bool)) -> (f64, bool) {
        if a.0 > b.0 {
            a
        } else if b.0 > a.0 {
            b
        } else {
            (a.0, a.1 && b.1)
        }
    }

    /// The same values, known to satisfy a declared constraint as well.
    pub(crate) fn within(self, declared: Self) -> Self {
        let mut out = self;
        if declared.lo > self.lo {
            (out.lo, out.lo_open) = (declared.lo, declared.lo_open);
        }
        if declared.hi < self.hi {
            (out.hi, out.hi_open) = (declared.hi, declared.hi_open);
        }
        out
    }

    /// Values that lie in either range.
    pub(crate) fn join(self, other: Self) -> Self {
        let (hi, hi_open) = Self::larger_end((self.hi, self.hi_open), (other.hi, other.hi_open));
        let (lo, lo_open) = Self::larger_end((-self.lo, self.lo_open), (-other.lo, other.lo_open));
        Self {
            lo: -lo,
            hi,
            lo_open,
            hi_open,
        }
    }

    /// The larger of two values.
    fn max(self, other: Self) -> Self {
        let (hi, hi_open) = Self::larger_end((self.hi, self.hi_open), (other.hi, other.hi_open));
        let (lo, lo_open) = if self.lo > other.lo {
            (self.lo, self.lo_open)
        } else if other.lo > self.lo {
            (other.lo, other.lo_open)
        } else {
            (self.lo, self.lo_open || other.lo_open)
        };
        Self {
            lo,
            hi,
            lo_open,
            hi_open,
        }
    }

    fn neg(self) -> Self {
        Self {
            lo: -self.hi,
            hi: -self.lo,
            lo_open: self.hi_open,
            hi_open: self.lo_open,
        }
    }

    fn add(self, other: Self) -> Self {
        Self {
            lo_open: self.lo_open || other.lo_open,
            hi_open: self.hi_open || other.hi_open,
            ..self.ends(self.lo + other.lo, self.hi + other.hi)
        }
    }

    fn mul(self, other: Self) -> Self {
        if self.hi <= 0.0 && self.lo < 0.0 {
            return self.neg().mul(other).neg();
        }
        if other.hi <= 0.0 && other.lo < 0.0 {
            return self.mul(other.neg()).neg();
        }
        // An infinite end is a limit, so `0 * inf` contributes zero.
        let corner = |a: f64, b: f64| if a == 0.0 || b == 0.0 { 0.0 } else { a * b };
        if self.lo >= 0.0 && other.lo >= 0.0 {
            let hi = corner(self.hi, other.hi);
            return Self {
                lo: corner(self.lo, other.lo),
                hi,
                lo_open: self.is_positive()
                    && other.is_positive()
                    && (self.lo_open || other.lo_open),
                hi_open: hi > 0.0 && (self.hi_open || other.hi_open),
            };
        }
        let corners = [
            corner(self.lo, other.lo),
            corner(self.lo, other.hi),
            corner(self.hi, other.lo),
            corner(self.hi, other.hi),
        ];
        Self::closed(
            corners.into_iter().fold(f64::INFINITY, f64::min),
            corners.into_iter().fold(f64::NEG_INFINITY, f64::max),
        )
    }

    fn inverse(self) -> Self {
        if self.is_positive() {
            Self {
                lo: 1.0 / self.hi,
                hi: 1.0 / self.lo.abs(),
                lo_open: self.hi_open || self.hi.is_infinite(),
                hi_open: self.lo_open,
            }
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
            Self {
                lo: 0.0,
                lo_open: false,
                ..self.max(self.neg())
            }
        }
    }

    /// The image under an increasing function.
    fn image(self, f: impl Fn(f64) -> f64) -> Self {
        self.ends(f(self.lo), f(self.hi))
    }

    /// Moves both ends; an undefined one becomes infinite.
    fn ends(self, lo: f64, hi: f64) -> Self {
        Self {
            lo: if lo.is_nan() { f64::NEG_INFINITY } else { lo },
            hi: if hi.is_nan() { f64::INFINITY } else { hi },
            lo_open: self.lo_open || self.lo.is_infinite(),
            hi_open: self.hi_open || self.hi.is_infinite(),
        }
    }

    fn square(self) -> Self {
        self.abs().image(|a| a * a)
    }

    fn pow(self, exponent: Self) -> Self {
        let even = exponent.value().is_some_and(|n| n % 2.0 == 0.0);
        if self.lo >= 0.0 {
            let (hi, hi_open) = if self.hi <= 1.0 && exponent.lo >= 0.0 {
                (1.0, self.hi_open && exponent.is_positive())
            } else {
                (f64::INFINITY, true)
            };
            Self {
                lo: 0.0,
                hi,
                lo_open: self.is_positive(),
                hi_open,
            }
        } else if even {
            Self::NONNEGATIVE
        } else {
            Self::ALL
        }
    }

    /// Entry of a sum over any number of values from this range.
    fn total(self) -> Self {
        if self.is_positive() {
            Self::POSITIVE
        } else if self.lo >= 0.0 {
            Self::NONNEGATIVE
        } else {
            Self::ALL
        }
    }
}

/// For whom a value has to be defined, that is, finite and without a failed
/// Stan check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Need {
    /// `.num` can evaluate it. Bindings are evaluated before they are read.
    Num,
    /// Failing or not, it does so for every draw alike. An expression without
    /// parameters qualifies if it is evaluated for every draw.
    EveryDraw,
    /// It is defined whatever the draw and the data are. A branch that depends
    /// on parameters needs this, even if the branch itself has none.
    Always,
}

impl Expr {
    /// Bounds on every element, for every parameter draw.
    pub(crate) fn range(&self) -> Range {
        match &self.node {
            #[allow(clippy::cast_precision_loss)]
            Node::Int(n) => Range::point(*n as f64),
            Node::Real(v) => Range::point(*v),
            Node::Var { range, .. } => *range,
            Node::Plate(_) => Range::closed(1.0, f64::INFINITY),
            Node::DimSize(_) => Range::NONNEGATIVE,
            Node::Neg(a) => a.range().neg(),
            Node::Not(_) => Range::closed(0.0, 1.0),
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
                        x.mul(Range { lo_open: true, ..y }.inverse())
                    }
                    BinOp::Div => x.mul(y.inverse()),
                    BinOp::Pow => x.pow(y),
                    _ => Range::closed(0.0, 1.0),
                }
            }
            Node::Map(op, args) => map_range(op, args),
            Node::Reduce("sum", a) => a.range().total(),
            Node::Reduce("prod", a) if a.range().is_nonnegative() => Range::NONNEGATIVE,
            Node::Whole("softmax", _) => Range::SIMPLEX,
            Node::MatMul { lhs, rhs, .. }
                if lhs.range().is_nonnegative() && rhs.range().is_nonnegative() =>
            {
                Range::NONNEGATIVE
            }
            Node::Reduce("max" | "min" | "mean", a)
            | Node::Fill(a, _)
            | Node::Expand(a, _)
            | Node::Index { base: a, .. }
            | Node::Slice { base: a, .. }
            | Node::PartitionSlice { base: a, .. }
            | Node::Transpose(a)
            | Node::Flat(a)
            | Node::Local { def: a, .. }
            | Node::Comp { body: a, .. } => a.range(),
            Node::VecLit(elems) => elems
                .iter()
                .map(Self::range)
                .reduce(Range::join)
                .unwrap_or(Range::ALL),
            Node::Scan {
                init,
                step,
                select_init,
                ..
            } => {
                if *select_init {
                    init.range().join(step.range())
                } else {
                    step.range()
                }
            }
            Node::Call("vec_like", args) => args
                .get(1..)
                .and_then(|elems| elems.iter().map(Self::range).reduce(Range::join))
                .unwrap_or(Range::ALL),
            Node::Call("scatter", args) if args.len() == 3 => args[0].range().join(args[2].range()),
            Node::Reduce(..)
            | Node::Whole(..)
            | Node::MatMul { .. }
            | Node::Call(..)
            | Node::Kernel(..)
            | Node::Diag(..)
            | Node::Dense(_)
            | Node::Cholesky(_)
            | Node::UserOde(_)
            | Node::UserAlgebra(_) => Range::ALL,
        }
    }

    /// Whether the value is defined for every draw, as `need` demands. `.num`
    /// faults and Stan yields NaN, an infinity or a rejection where it is not.
    pub(crate) fn is_defined(&self, need: Need) -> bool {
        let fixed = |e: &Self| need == Need::EveryDraw && !e.depends_on_param();
        if fixed(self) {
            return true;
        }
        let defined = match &self.node {
            Node::Var {
                kind: VarKind::Binding { defined, .. },
                ..
            } => *defined || need != Need::Always,
            // `.num` checks the values of an index when it is bound.
            Node::Index { subs, .. } => {
                need == Need::Num
                    || subs
                        .iter()
                        .flatten()
                        .all(|s| fixed(s) || matches!(s.node, Node::Plate(_)))
            }
            Node::Bin(BinOp::Div, _, b) => fixed(b) || b.range().is_nonzero(),
            Node::Bin(BinOp::Pow, a, b) => {
                let exponent = b.range();
                let whole = exponent.value().is_some_and(|n| n.fract() == 0.0);
                a.range().is_positive()
                    || (exponent.is_nonnegative() && (whole || a.range().is_nonnegative()))
            }
            // Stan skips the right operand if the left one decides.
            Node::Bin(BinOp::And | BinOp::Or, a, b)
                if need == Need::EveryDraw && a.depends_on_param() =>
            {
                return a.is_defined(need) && b.is_defined(Need::Always);
            }
            Node::Map("select", args) if need == Need::EveryDraw => {
                // A parameter that picks the branch makes a failure in it depend
                // on parameters, whatever the branch reads.
                let branch = if args[0].depends_on_param() {
                    Need::Always
                } else {
                    need
                };
                return args[0].is_defined(need) && args[1..].iter().all(|a| a.is_defined(branch));
            }
            Node::Map(op, args) => {
                let x = args[0].range();
                match *op {
                    "log" | "lgamma" => x.is_positive(),
                    "inv" => x.is_nonzero(),
                    "sqrt" => x.is_nonnegative(),
                    "log1p" => x.is_above(Range::point(-1.0)),
                    "logit" => x.is_positive() && Range::point(1.0).is_above(x),
                    "log_diff_exp" => x.is_above(args[1].range()),
                    "log_mix" => fixed(&args[0]) || x.is_probability(),
                    // Defined for every finite argument.
                    "exp" | "expm1" | "abs" | "square" | "tanh" | "sin" | "cos" | "atan"
                    | "sigmoid" | "log1p_exp" | "log_add_exp" | "Phi" | "phi_approx"
                    | "cloglog_inv" | "erfcx" | "log_bessel_i0" | "hypot" | "floor" | "ceil"
                    | "select" => true,
                    _ => false,
                }
            }
            // Stan rejects a matrix that is not positive definite / symmetric / positive-diagonal.
            // A sum of valid PSD covariance kernels and a strictly positive diagonal (e.g.
            // `rbf(...) + diag(1e-12, N)`) is provably SPD for every finite draw.
            Node::Cholesky(k) => is_provably_spd(k, need),
            Node::Call(
                "solve_lower" | "log_determinant" | "eigenvalues_sym" | "eigenvectors_sym",
                _,
            ) => false,
            Node::Call(
                "mv_normal_lpdf"
                | "mv_normal_chol_lpdf"
                | "mv_student_t_lpdf"
                | "mv_student_t_chol_lpdf"
                | "mv_normal_mix_lpdf"
                | "mv_student_t_mix_lpdf",
                args,
            ) => need != Need::Always || !args.iter().any(Self::depends_on_param),
            Node::Kernel(_, args) => args[1..].iter().all(|a| a.is_valid_scale(need)),
            _ => true,
        };
        let mut all = defined;
        self.for_children(&mut |child| all = all && child.is_defined(need));
        all
    }

    /// Whether Stan's "must be positive" check gives the same answer for every
    /// draw. A factor without parameters has a fixed sign, and if that sign is
    /// wrong, Stan rejects every draw and there is no posterior to preserve.
    pub(crate) fn is_valid_scale(&self, need: Need) -> bool {
        if (need == Need::EveryDraw && !self.depends_on_param()) || self.range().is_positive() {
            return true;
        }
        match &self.node {
            Node::Bin(BinOp::Mul | BinOp::Div, a, b) => {
                a.is_valid_scale(need) && b.is_valid_scale(need)
            }
            Node::Local { def: a, .. } | Node::Fill(a, _) => a.is_valid_scale(need),
            _ => false,
        }
    }

    /// The same for "must be nonnegative".
    pub(crate) fn is_valid_nonnegative(&self, need: Need) -> bool {
        self.range().is_nonnegative() || self.is_valid_scale(need)
    }
}

fn is_provably_psd(expr: &Expr, need: Need) -> bool {
    match &expr.node {
        Node::Kernel(_, args) => args[1..].iter().all(|a| a.is_valid_scale(need)),
        Node::Diag(v, _) => v.is_valid_nonnegative(need),
        Node::Bin(BinOp::Add, a, b) => is_provably_psd(a, need) && is_provably_psd(b, need),
        Node::Bin(BinOp::Mul, a, b) if a.ty.is_scalar() => {
            a.is_valid_nonnegative(need) && is_provably_psd(b, need)
        }
        Node::Bin(BinOp::Mul, a, b) if b.ty.is_scalar() => {
            b.is_valid_nonnegative(need) && is_provably_psd(a, need)
        }
        Node::Local { def, .. } => is_provably_psd(def, need),
        _ => false,
    }
}

fn is_provably_spd(expr: &Expr, need: Need) -> bool {
    match &expr.node {
        Node::Diag(v, _) => v.is_valid_scale(need),
        Node::Bin(BinOp::Add, a, b) => {
            (is_provably_spd(a, need) && is_provably_psd(b, need))
                || (is_provably_psd(a, need) && is_provably_spd(b, need))
        }
        Node::Bin(BinOp::Mul, a, b) if a.ty.is_scalar() => {
            a.is_valid_scale(need) && is_provably_spd(b, need)
        }
        Node::Bin(BinOp::Mul, a, b) if b.ty.is_scalar() => {
            b.is_valid_scale(need) && is_provably_spd(a, need)
        }
        Node::Local { def, .. } => is_provably_spd(def, need),
        _ => false,
    }
}

fn map_range(op: &str, args: &[Expr]) -> Range {
    let x = args[0].range();
    match op {
        "exp" => x.image(f64::exp),
        "sqrt" => x.max(Range::point(0.0)).image(f64::sqrt),
        "abs" => x.abs(),
        "square" => x.square(),
        "inv" => x.inverse(),
        "expm1" => x.image(f64::exp_m1),
        "log1p" => x.image(f64::ln_1p),
        "log" => x.image(f64::ln),
        "log1p_exp" => Range::POSITIVE,
        "log_add_exp" => Range::open(x.max(args[1].range()).lo, f64::INFINITY),
        "sigmoid" | "Phi" | "phi_approx" | "cloglog_inv" => Range::UNIT,
        "tanh" => Range::open(-1.0, 1.0),
        "sin" | "cos" => Range::closed(-1.0, 1.0),
        "atan" => x.image(f64::atan),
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

#[cfg(test)]
mod tests {
    use super::Range;

    const UNIT_CLOSED: Range = Range::closed(0.0, 1.0);

    #[test]
    fn open_ends_survive_arithmetic() {
        let one = Range::point(1.0);
        assert!(one.is_above(Range::UNIT));
        assert!(!one.is_above(UNIT_CLOSED));
        assert!(!one.is_above(Range::SIMPLEX));
        assert!(one.add(Range::UNIT.neg()).is_positive());
        assert!(!one.add(Range::SIMPLEX.neg()).is_positive());
        assert!(one.add(Range::UNIT.square().neg()).is_positive());
        // `min(p, 1)` reaches 1, and `max(p, 0)` reaches 0.
        let capped = Range::POSITIVE.neg().max(one.neg()).neg();
        assert!(capped.is_positive() && !one.is_above(capped));
        assert!(!Range::ALL.max(Range::point(0.0)).is_positive());
        assert!(Range::ALL.max(Range::POSITIVE).is_positive());
    }

    #[test]
    fn products_and_powers_bound_every_corner() {
        let wide = Range::closed(-2.0, 3.0);
        assert_eq!((wide.mul(wide).lo, wide.mul(wide).hi), (-6.0, 9.0));
        assert_eq!((wide.square().lo, wide.square().hi), (0.0, 9.0));
        assert!(Range::POSITIVE.mul(Range::UNIT).is_positive());
        assert!(!Range::POSITIVE.mul(UNIT_CLOSED).is_positive());
        assert!(Range::POSITIVE.neg().mul(Range::UNIT).neg().is_positive());
        assert!(Range::UNIT.inverse().is_above(Range::point(1.0)));
        assert!(Range::UNIT.pow(Range::point(2.0)).is_positive());
        // `p^0` is 1.
        let zeroth = Range::UNIT.pow(Range::point(0.0));
        assert!(!Range::point(1.0).is_above(zeroth));
        let declared = Range::ALL.within(Range::closed(0.0, 2.0));
        assert_eq!((declared.lo, declared.hi), (0.0, 2.0));
    }
}
