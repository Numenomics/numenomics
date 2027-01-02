//! Typed expressions between the Stan AST and `.num` text.
//!
//! An [`Expr`] knows its Stan shape (`array` / `vector` / `row_vector` /
//! `matrix`) and its named dimensions, so a vectorized Stan statement can be
//! turned into a plate by *indexing the expression*: [`Expr::at`] pushes an
//! index through elementwise operations and matrix products down to the
//! variables. Integer values stay 1-based here; [`crate::render`] converts.

use crate::dims::LinearForm;
use crate::range::Need;
use crate::range::Range;
use crate::refusal::{Refusal, refuse};

/// Name of a `.num` dimension.
pub(crate) type Dim = String;

/// One unwrapped masked slice on an axis: 1-based inclusive expressions and exact linear forms.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SliceBound {
    pub(crate) axis: usize,
    pub(crate) lo: Option<Expr>,
    pub(crate) hi: Option<Expr>,
    pub(crate) lo_form: Option<LinearForm>,
    pub(crate) hi_form: Option<LinearForm>,
}

/// Data-only index partition slice `J_k[1:N_k]` recognized from a `transformed data`
/// counting loop `for (n in 1:N) { if (P_k(n)) { N_k += 1; J_k[N_k] = n; } }`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct DataPartition {
    pub(crate) id: usize,
    pub(crate) dim: Dim,
    pub(crate) plate: Plate,
    pub(crate) pred: Box<Expr>,
}

type Res<T> = Result<T, Refusal>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Scalar {
    Int,
    Real,
    Bool,
}

/// What is known about the part of a matrix above and on its diagonal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Tri {
    General,
    /// Zero above the diagonal.
    Lower,
    /// Lower-triangular with a positive diagonal.
    Cholesky,
}

/// Element ordering of a flattened 2D container produced by Stan's `to_vector(...)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FlatOrder {
    /// `to_vector(matrix[R, C])`: column-major order in Stan.
    ColMajor,
    /// `to_vector(array[R] vector[C])` / `to_vector(array[R] row_vector[C])`: row-major order in Stan.
    RowMajor,
}

/// Stan element type inside any `array` dimensions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Shape {
    Scalar,
    Vector(Dim),
    RowVector(Dim),
    Matrix(Dim, Dim),
    /// `to_vector(matrix)` or `to_vector(array[R] vector[C])`: one Stan axis over two `.num` dimensions.
    Flat(Dim, Dim, FlatOrder),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Ty {
    pub(crate) scalar: Scalar,
    pub(crate) array: Vec<Dim>,
    pub(crate) shape: Shape,
    pub(crate) tri: Tri,
    /// Structurally proven simplex vector (declared `simplex[K]` or `softmax(...)`).
    pub(crate) simplex: bool,
    /// Structurally proven symmetric matrix (declared `cov_matrix[D]` or `corr_matrix[D]`).
    pub(crate) symmetric: bool,
}

impl Ty {
    pub(crate) const fn new(scalar: Scalar, array: Vec<Dim>, shape: Shape) -> Self {
        Self {
            scalar,
            array,
            shape,
            tri: Tri::General,
            simplex: false,
            symmetric: false,
        }
    }

    pub(crate) const fn scalar(scalar: Scalar) -> Self {
        Self::new(scalar, Vec::new(), Shape::Scalar)
    }

    pub(crate) const fn vector(dim: Dim) -> Self {
        Self::new(Scalar::Real, Vec::new(), Shape::Vector(dim))
    }

    pub(crate) const fn matrix(rows: Dim, cols: Dim) -> Self {
        Self::new(Scalar::Real, Vec::new(), Shape::Matrix(rows, cols))
    }

    pub(crate) fn dims(&self) -> Vec<Dim> {
        let mut dims = self.array.clone();
        match &self.shape {
            Shape::Scalar => {}
            Shape::Vector(d) | Shape::RowVector(d) => dims.push(d.clone()),
            Shape::Matrix(r, c) | Shape::Flat(r, c, _) => dims.extend([r.clone(), c.clone()]),
        }
        dims
    }

    pub(crate) fn rank(&self) -> usize {
        self.array.len()
            + match self.shape {
                Shape::Scalar => 0,
                Shape::Vector(_) | Shape::RowVector(_) => 1,
                Shape::Matrix(..) | Shape::Flat(..) => 2,
            }
    }

    pub(crate) const fn flat_order(&self) -> Option<FlatOrder> {
        match self.shape {
            Shape::Flat(_, _, order) => Some(order),
            _ => None,
        }
    }

    pub(crate) fn is_scalar(&self) -> bool {
        self.rank() == 0
    }

    const fn is_plain_matrix(&self) -> bool {
        self.array.is_empty() && matches!(self.shape, Shape::Matrix(..))
    }

    /// The element type along the first axis.
    pub(crate) fn first_removed(&self) -> Self {
        self.index(0, None)
    }

    /// Replaces `axis` with `new_dim` (public wrapper for slices).
    pub(crate) fn replace_axis(&self, axis: usize, new_dim: &Dim) -> Self {
        self.index(axis, Some(new_dim))
    }

    /// The type after replacing `axis` by `with` (`None` removes it).
    fn index(&self, axis: usize, with: Option<&Dim>) -> Self {
        let mut ty = self.clone();
        if axis < ty.array.len() {
            match with {
                Some(d) => ty.array[axis].clone_from(d),
                None => {
                    ty.array.remove(axis);
                }
            }
            return ty;
        }
        ty.tri = Tri::General;
        ty.simplex = false;
        ty.symmetric = false;
        ty.shape = match (ty.shape, axis - ty.array.len(), with) {
            (Shape::Vector(_), _, Some(d)) => Shape::Vector(d.clone()),
            (Shape::RowVector(_), _, Some(d)) => Shape::RowVector(d.clone()),
            (Shape::Matrix(r, _) | Shape::Flat(r, _, _), 1, None) => Shape::Vector(r),
            (Shape::Matrix(_, c) | Shape::Flat(_, c, _), _, None) => Shape::RowVector(c),
            (Shape::Matrix(r, _) | Shape::Flat(r, _, _), 1, Some(d)) => Shape::Matrix(r, d.clone()),
            (Shape::Matrix(_, c) | Shape::Flat(_, c, _), _, Some(d)) => Shape::Matrix(d.clone(), c),
            _ => Shape::Scalar,
        };
        ty
    }
}

/// A `.num` plate (or Stan loop) variable and the dimension it runs over.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Plate {
    pub(crate) var: String,
    pub(crate) dim: Dim,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

impl Tri {
    /// The structure after multiplying or dividing by a scalar.
    fn scaled_by(self, scale: &Expr) -> Self {
        if scale.range().is_nonnegative() {
            self
        } else {
            self.min(Self::Lower)
        }
    }
}

impl BinOp {
    pub(crate) const fn is_comparison(self) -> bool {
        matches!(
            self,
            Self::Eq | Self::Ne | Self::Lt | Self::Le | Self::Gt | Self::Ge
        )
    }

    const fn is_boolean(self) -> bool {
        self.is_comparison() || matches!(self, Self::And | Self::Or)
    }
}

/// How a variable came to be, as far as indexing and staging need to know.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VarKind {
    Data,
    /// Integer data, which may be stored as a 0-based `index[D]`.
    IntData,
    Param,
    /// Top-level binding, with what its definition says.
    Binding {
        /// It depends on a parameter.
        param: bool,
        /// It is defined for all data and every draw.
        defined: bool,
        /// It is provably symmetric for every draw.
        symmetric: bool,
    },
    /// Carry binder inside `scan_all`.
    Carry {
        /// Whether the recurrence depends on a parameter.
        param: bool,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Node {
    Int(i64),
    Real(f64),
    Var {
        name: String,
        kind: VarKind,
        range: Range,
    },
    /// Value of a loop variable (1-based, as in Stan).
    Plate(Plate),
    /// Size of a dimension, used as a number.
    DimSize(Dim),
    Neg(Box<Expr>),
    Not(Box<Expr>),
    /// Elementwise, broadcasting scalars.
    Bin(BinOp, Box<Expr>, Box<Expr>),
    /// `.num` `@`; `dot` selects the `dot(a, b)` spelling.
    MatMul {
        lhs: Box<Expr>,
        rhs: Box<Expr>,
        dot: bool,
    },
    /// Elementwise function.
    Map(&'static str, Vec<Expr>),
    /// Full reduction to a scalar.
    Reduce(&'static str, Box<Expr>),
    /// Vector-valued function that mixes elements (`softmax`).
    Whole(&'static str, Box<Expr>),
    /// `rep_vector` and friends.
    Fill(Box<Expr>, Vec<Dim>),
    /// `expand(v, dim)` — appends a singleton/broadcast axis.
    Expand(Box<Expr>, Dim),
    /// Fixed-length literal `[a, b, c]` or `{a, b, c}` (elements along axis 0).
    VecLit(Vec<Expr>),
    /// One entry per axis of `base`; `None` keeps the axis.
    Index {
        base: Box<Expr>,
        subs: Vec<Option<Expr>>,
    },
    /// Masked slice `base[lo:hi]` along `axis` keeping original dimension `D`
    /// without introducing an unbound derived dimension. Bounds are 1-based inclusive.
    Slice {
        base: Box<Expr>,
        axis: usize,
        lo: Option<Box<Expr>>,
        hi: Option<Box<Expr>>,
        lo_form: Option<LinearForm>,
        hi_form: Option<LinearForm>,
    },
    /// Data-only index-partition slice `base[J_k[1:N_k]]` along `axis`, keeping original
    /// dimension `D` until lowered to a `| mi(!P_k(i))` masked observation plate.
    PartitionSlice {
        base: Box<Expr>,
        axis: usize,
        partition: DataPartition,
    },
    Transpose(Box<Expr>),
    Flat(Box<Expr>),
    /// Built-in `.num` kernel call (`mv_normal_lpdf`, `mv_student_t_lpdf`, `vec_like`, etc.).
    Call(&'static str, Vec<Expr>),
    /// Covariance function call.
    Kernel(&'static str, Vec<Expr>),
    /// `diag(v, dim)`.
    Diag(Box<Expr>, Dim),
    Dense(Box<Expr>),
    /// `cholesky_decompose`, only valid as a covariance factor.
    Cholesky(Box<Expr>),
    /// Loop-local variable, bound inside the plate that uses it.
    Local {
        name: String,
        def: Box<Expr>,
    },
    /// Loop-assigned container: element `vars` is `body`.
    Comp {
        vars: Vec<Plate>,
        body: Box<Expr>,
    },
    /// First-order 1D recurrence or comprehension lowered to `scan_all`.
    Scan {
        plate: Plate,
        init: Box<Expr>,
        carry: String,
        step: Box<Expr>,
        /// True for `for (t in 2:T)` recurrences (`select(t == 0, init, step)`),
        /// false for pure 1..N map comprehensions (`step` for every index).
        select_init: bool,
    },
    /// User-defined ODE solution `ode_{rk45,bdf}[_tol](y0, t0, ts[, ...]) with |t, y| { rhs }`.
    UserOde(Box<UserOdeNode>),
    /// User-defined algebraic root-finder `algebra_solver(y_guess[, ...]) with |y| { residual }`.
    UserAlgebra(Box<UserAlgebraNode>),
}

/// Boxed payload for [`Node::UserOde`] to keep [`Node`] and [`Expr`] compact.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct UserOdeNode {
    pub(crate) stiff: bool,
    pub(crate) y0: Expr,
    pub(crate) t0: Expr,
    pub(crate) ts: Expr,
    pub(crate) tols: Option<[Expr; 3]>,
    pub(crate) time_var: String,
    pub(crate) state_var: String,
    pub(crate) rhs: Expr,
}

/// Boxed payload for [`Node::UserAlgebra`] to keep [`Node`] and [`Expr`] compact.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct UserAlgebraNode {
    pub(crate) y_guess: Expr,
    pub(crate) tols: Option<[Expr; 3]>,
    pub(crate) state_var: String,
    pub(crate) residual: Expr,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Expr {
    pub(crate) node: Node,
    pub(crate) ty: Ty,
}

impl Expr {
    pub(crate) const fn new(node: Node, ty: Ty) -> Self {
        Self { node, ty }
    }

    pub(crate) const fn int(value: i64) -> Self {
        Self::new(Node::Int(value), Ty::scalar(Scalar::Int))
    }

    pub(crate) const fn real(value: f64) -> Self {
        Self::new(Node::Real(value), Ty::scalar(Scalar::Real))
    }

    pub(crate) fn plate(plate: &Plate) -> Self {
        Self::new(Node::Plate(plate.clone()), Ty::scalar(Scalar::Int))
    }

    pub(crate) fn dim_size(dim: Dim) -> Self {
        Self::new(Node::DimSize(dim), Ty::scalar(Scalar::Int))
    }

    pub(crate) const fn literal(&self) -> Option<f64> {
        match self.node {
            #[allow(clippy::cast_precision_loss)]
            Node::Int(n) => Some(n as f64),
            Node::Real(v) => Some(v),
            _ => None,
        }
    }

    pub(crate) fn is_literal(&self, value: f64) -> bool {
        self.literal().is_some_and(|v| v - value == 0.0)
    }

    /// Evaluates a compile-time scalar integer expression to its exact Stan 32-bit `i32` value.
    ///
    /// Returns `None` for any runtime expression (data, parameters, loop variables,
    /// dynamic dimensions, containers, or expressions whose evaluation overflows 32-bit Stan `int`).
    pub(crate) fn const_int(&self) -> Option<i32> {
        if !self.ty.is_scalar() || self.ty.scalar == Scalar::Real {
            return None;
        }
        match &self.node {
            Node::Int(n) => i32::try_from(*n).ok(),
            Node::Neg(a) => a.const_int()?.checked_neg(),
            Node::Not(a) => Some(i32::from(!a.const_bool()?)),
            Node::Local { def, .. } => def.const_int(),
            Node::Map("abs", args) if args.len() == 1 => args[0].const_int()?.checked_abs(),
            Node::Map("select", args) if args.len() == 3 => {
                if args[0].const_bool()? {
                    args[1].const_int()
                } else {
                    args[2].const_int()
                }
            }
            Node::Bin(op, lhs, rhs) => match op {
                BinOp::Add => lhs.const_int()?.checked_add(rhs.const_int()?),
                BinOp::Sub => lhs.const_int()?.checked_sub(rhs.const_int()?),
                BinOp::Mul => lhs.const_int()?.checked_mul(rhs.const_int()?),
                BinOp::Eq
                | BinOp::Ne
                | BinOp::Lt
                | BinOp::Le
                | BinOp::Gt
                | BinOp::Ge
                | BinOp::And
                | BinOp::Or => Some(i32::from(self.const_bool()?)),
                _ => None,
            },
            _ => None,
        }
    }

    /// Evaluates a compile-time scalar boolean/integer condition to `bool`.
    pub(crate) fn const_bool(&self) -> Option<bool> {
        if !self.ty.is_scalar() {
            return None;
        }
        match &self.node {
            Node::Int(n) => Some(*n != 0),
            Node::Not(a) => Some(!a.const_bool()?),
            Node::Local { def, .. } => def.const_bool(),
            Node::Bin(op, lhs, rhs) => match op {
                BinOp::And => Some(lhs.const_bool()? && rhs.const_bool()?),
                BinOp::Or => Some(lhs.const_bool()? || rhs.const_bool()?),
                BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                    if let (Some(a), Some(b)) = (lhs.const_int(), rhs.const_int()) {
                        Some(match op {
                            BinOp::Eq => a == b,
                            BinOp::Ne => a != b,
                            BinOp::Lt => a < b,
                            BinOp::Le => a <= b,
                            BinOp::Gt => a > b,
                            BinOp::Ge => a >= b,
                            _ => unreachable!(),
                        })
                    } else {
                        None
                    }
                }
                _ => None,
            },
            _ => None,
        }
    }

    /// Exact Stan truncating-toward-zero integer division (`int / int` and `int %/% int`).
    ///
    /// Constant integer quotients evaluate exactly (`1 / 2 == 0`, `-3 / 2 == -1`,
    /// `3 / -2 == -1`, `-3 / -2 == 1`); division by zero, overflow, and runtime integer
    /// quotients are refused cleanly because `.num` has no runtime truncating integer division.
    pub(crate) fn int_div(lhs: &Self, rhs: &Self) -> Res<Self> {
        if !lhs.ty.is_scalar()
            || !rhs.ty.is_scalar()
            || lhs.ty.scalar == Scalar::Real
            || rhs.ty.scalar == Scalar::Real
        {
            return refuse(
                "integer division `%/%`",
                "Stan `%/%` applies to scalar integers only",
            );
        }
        if let (Some(a), Some(b)) = (lhs.const_int(), rhs.const_int()) {
            if b == 0 {
                return refuse(
                    "integer division by zero",
                    "division by zero is undefined in Stan",
                );
            }
            let Some(q) = a.checked_div(b) else {
                return refuse(
                    "integer division overflow",
                    "integer quotient overflows 32-bit Stan `int` range",
                );
            };
            return Ok(Self::int(i64::from(q)));
        }
        refuse(
            "integer division",
            "Stan truncates `int / int` toward zero (e.g. `1 / 2 == 0`, `-3 / 2 == -1`), which `.num` cannot represent for runtime integers; write `1.0 * a / b` for real division, or pass the quotient as data",
        )
    }

    /// Promotes an `Int`-typed expression to `Real` when `target == Scalar::Real`.
    pub(crate) fn promote_scalar(self, target: Scalar) -> Res<Self> {
        if target != Scalar::Real || self.ty.scalar != Scalar::Int {
            return Ok(self);
        }
        if let Some(n) = self.const_int() {
            return Ok(Self::real(f64::from(n)));
        }
        if let Node::VecLit(elems) = self.node {
            let mut ty = self.ty;
            ty.scalar = Scalar::Real;
            let promoted = elems
                .into_iter()
                .map(|e| e.promote_scalar(Scalar::Real))
                .collect::<Res<Vec<_>>>()?;
            return Ok(Self::new(Node::VecLit(promoted), ty));
        }
        Self::bin(BinOp::Mul, Self::real(1.0), self)
    }

    pub(crate) fn fill(value: Self, ty: Ty) -> Self {
        let dims = ty.dims();
        Self::new(Node::Fill(Box::new(value), dims), ty)
    }

    pub(crate) fn diag(value: Self, dim: Dim) -> Self {
        let mut ty = Ty::matrix(dim.clone(), dim.clone());
        // A zero entry makes Stan and `.num` reject alike.
        ty.tri = if value.range().is_nonnegative() {
            Tri::Cholesky
        } else {
            Tri::Lower
        };
        Self::new(Node::Diag(Box::new(value), dim), ty)
    }

    pub(crate) fn reduce(op: &'static str, arg: Self) -> Self {
        let scalar = match (op, arg.ty.scalar) {
            ("sum" | "prod" | "max" | "min", Scalar::Int) => Scalar::Int,
            _ => Scalar::Real,
        };
        Self::new(Node::Reduce(op, Box::new(arg)), Ty::scalar(scalar))
    }

    /// Elementwise function of one or more broadcast arguments.
    pub(crate) fn map(op: &'static str, args: Vec<Self>) -> Res<Self> {
        let ints = |args: &[Self]| args.iter().all(|a| a.ty.scalar == Scalar::Int);
        let scalar = match op {
            "select" if ints(&args[1..]) => Scalar::Int,
            _ => Scalar::Real,
        };
        elementwise(args, scalar, |args| Node::Map(op, args))
    }

    pub(crate) fn map1(op: &'static str, arg: Self) -> Self {
        // `abs(int)` is the one elementwise function that returns an integer.
        let scalar = match op {
            "abs" if arg.ty.scalar == Scalar::Int => Scalar::Int,
            _ => Scalar::Real,
        };
        Self::unary(arg, scalar, |a| Node::Map(op, vec![*a]))
    }

    pub(crate) fn neg(arg: Self) -> Self {
        let scalar = arg.ty.scalar;
        Self::unary(arg, scalar, Node::Neg)
    }

    /// Whether this expression references any enclosing plate / loop variable.
    pub(crate) fn has_plate(&self) -> bool {
        self.any(&|n| matches!(n, Node::Plate(_)))
    }

    /// Logical negation of a boolean expression, simplifying double negations and comparisons.
    pub(crate) fn simplify_not(self) -> Self {
        let bool_expr = self.into_bool();
        match bool_expr.node {
            Node::Not(inner) => *inner,
            Node::Bin(op, lhs, rhs) => {
                let flipped = match op {
                    BinOp::Eq => Some(BinOp::Ne),
                    BinOp::Ne => Some(BinOp::Eq),
                    BinOp::Lt => Some(BinOp::Ge),
                    BinOp::Le => Some(BinOp::Gt),
                    BinOp::Gt => Some(BinOp::Le),
                    BinOp::Ge => Some(BinOp::Lt),
                    _ => None,
                };
                if let Some(flipped) = flipped {
                    Self::new(Node::Bin(flipped, lhs, rhs), bool_expr.ty)
                } else {
                    Self::not(Self::new(Node::Bin(op, lhs, rhs), bool_expr.ty))
                }
            }
            node => Self::not(Self::new(node, bool_expr.ty)),
        }
    }

    pub(crate) fn not(arg: Self) -> Self {
        Self::unary(arg.into_bool(), Scalar::Bool, Node::Not)
    }

    fn unary(arg: Self, scalar: Scalar, make: impl FnOnce(Box<Self>) -> Node) -> Self {
        let mut ty = arg.ty.clone();
        ty.scalar = scalar;
        ty.tri = Tri::General;
        ty.simplex = false;
        ty.symmetric = false;
        match arg.node {
            // Keep a transpose or data-partition slice outermost, where products and densities use it.
            Node::Transpose(inner) => {
                let inner = Self::unary(*inner, scalar, make);
                Self::new(Node::Transpose(Box::new(inner)), ty)
            }
            Node::PartitionSlice {
                base,
                axis,
                partition,
            } => {
                let inner = Self::unary(*base, scalar, make);
                Self::new(
                    Node::PartitionSlice {
                        base: Box::new(inner),
                        axis,
                        partition,
                    },
                    ty,
                )
            }
            _ => Self::new(make(Box::new(arg)), ty),
        }
    }

    /// Stan treats nonzero integers as true.
    pub(crate) fn into_bool(self) -> Self {
        if self.ty.scalar == Scalar::Bool {
            return self;
        }
        let mut ty = self.ty.clone();
        ty.scalar = Scalar::Bool;
        let zero = Box::new(Self::int(0));
        Self::new(Node::Bin(BinOp::Ne, Box::new(self), zero), ty)
    }

    /// Stan comparisons are the integers 0 and 1; `.num` has a separate type.
    pub(crate) fn into_number(self) -> Self {
        if self.ty.scalar != Scalar::Bool {
            return self;
        }
        let ty = Ty {
            scalar: Scalar::Int,
            ..self.ty.clone()
        };
        Self::new(
            Node::Map("select", vec![self, Self::int(1), Self::int(0)]),
            ty,
        )
    }

    /// Promote an integer expression to real so subsequent division performs exact real
    /// division rather than Stan's truncating integer division.
    pub(crate) fn into_real(self) -> Res<Self> {
        if self.ty.scalar == Scalar::Real {
            return Ok(self);
        }
        if let Node::Int(k) = self.node {
            #[allow(clippy::cast_precision_loss)]
            return Ok(Self::real(k as f64));
        }
        Self::bin(BinOp::Mul, Self::real(1.0), self)
    }

    /// Exact real division `lhs / rhs` that promotes integer operands to real first (used for
    /// Stan distribution reparameterizations and density formulas where Stan promotes ints to real).
    pub(crate) fn real_div(lhs: Self, rhs: Self) -> Res<Self> {
        let lhs = lhs.into_real()?;
        let rhs = if matches!(rhs.node, Node::Int(_)) {
            rhs.into_real()?
        } else {
            rhs
        };
        Self::bin(BinOp::Div, lhs, rhs)
    }

    /// Elementwise binary operation with scalar broadcasting.
    pub(crate) fn bin(op: BinOp, lhs: Self, rhs: Self) -> Res<Self> {
        let ints = lhs.ty.scalar != Scalar::Real && rhs.ty.scalar != Scalar::Real;
        let scalar = match op {
            _ if op.is_boolean() => Scalar::Bool,
            BinOp::Add | BinOp::Sub | BinOp::Mul if ints => Scalar::Int,
            BinOp::Div if ints => {
                if lhs.ty.is_scalar() && rhs.ty.is_scalar() {
                    return Self::int_div(&lhs, &rhs);
                }
                return refuse(
                    "integer division",
                    "Stan truncates `int / int` toward zero (e.g. `1 / 2 == 0`, `-3 / 2 == -1`), which `.num` cannot represent for runtime integers; write `1.0 * a / b` for real division, or pass the quotient as data",
                );
            }
            _ => Scalar::Real,
        };
        let (lhs, rhs) = match op {
            BinOp::Sub => {
                if let (Node::Bin(BinOp::Add, inner, c1), Node::Int(c2)) = (&lhs.node, &rhs.node)
                    && let Node::Int(c1_val) = c1.node
                    && c1_val == *c2
                    && inner.ty.scalar == Scalar::Int
                {
                    return Ok((**inner).clone());
                }
                (lhs, rhs)
            }
            BinOp::And | BinOp::Or => (lhs.into_bool(), rhs.into_bool()),
            BinOp::Add if lhs.is_covariance() != rhs.is_covariance() => {
                if lhs.is_covariance() {
                    let rhs = rhs.into_covariance(&lhs);
                    (lhs, rhs)
                } else {
                    let lhs = lhs.into_covariance(&rhs);
                    (lhs, rhs)
                }
            }
            _ => (lhs, rhs),
        };
        elementwise(vec![lhs, rhs], scalar, |mut args| {
            let rhs = args.pop().expect("two operands");
            let lhs = args.pop().expect("two operands");
            Node::Bin(op, Box::new(lhs), Box::new(rhs))
        })
    }

    /// Whether `.num` treats this as a structured `LinOp`.
    pub(crate) fn is_covariance(&self) -> bool {
        match &self.node {
            Node::Kernel(..) | Node::Diag(..) | Node::Dense(_) => true,
            Node::Bin(BinOp::Add, a, b) => a.is_covariance() && b.is_covariance(),
            Node::Bin(BinOp::Mul, a, b) => {
                (a.ty.is_scalar() && b.is_covariance()) || (a.is_covariance() && b.ty.is_scalar())
            }
            _ => false,
        }
    }

    /// Lifts a scalar or plain matrix so that it adds to the covariance `like`.
    fn into_covariance(self, like: &Self) -> Self {
        if self.ty.is_scalar() {
            let ones = Self::fill(Self::int(1), like.ty.clone());
            let ty = like.ty.clone();
            let dense = Self::new(Node::Dense(Box::new(ones)), ty.clone());
            Self::new(Node::Bin(BinOp::Mul, Box::new(self), Box::new(dense)), ty)
        } else {
            let ty = self.ty.clone();
            Self::new(Node::Dense(Box::new(self)), ty)
        }
    }

    /// Stan `*`.
    pub(crate) fn mul(lhs: Self, rhs: Self) -> Res<Self> {
        if lhs.ty.is_scalar() || rhs.ty.is_scalar() {
            let tri = if lhs.ty.is_scalar() {
                rhs.ty.tri.scaled_by(&lhs)
            } else {
                lhs.ty.tri.scaled_by(&rhs)
            };
            let mut out = Self::bin(BinOp::Mul, lhs, rhs)?;
            out.ty.tri = tri;
            return Ok(out);
        }
        if lhs.ty.is_plain_matrix()
            && matches!(lhs.node, Node::PartitionSlice { axis: 0, .. })
            && !rhs.any(&|n| matches!(n, Node::PartitionSlice { .. }))
        {
            let Node::PartitionSlice {
                base,
                axis: 0,
                partition,
            } = lhs.node
            else {
                unreachable!("matched above");
            };
            let prod = Self::mul(*base, rhs)?;
            let ty = prod.ty.clone();
            return Ok(Self::new(
                Node::PartitionSlice {
                    base: Box::new(prod),
                    axis: 0,
                    partition,
                },
                ty,
            ));
        }
        if lhs.any(&|n| matches!(n, Node::PartitionSlice { .. }))
            || rhs.any(&|n| matches!(n, Node::PartitionSlice { .. }))
        {
            return refuse(
                "matrix product on data partition slice",
                "only row-partitioned `X[J[1:N_k], ] * b` or elementwise expressions are supported on partition slices",
            );
        }
        if !lhs.ty.array.is_empty() || !rhs.ty.array.is_empty() {
            return refuse("array product", "Stan arrays have no `*` operator");
        }
        let (inner, ty) = match (&lhs.ty.shape, &rhs.ty.shape) {
            (Shape::RowVector(a), Shape::Vector(b)) => ((a, b), Ty::scalar(Scalar::Real)),
            (Shape::Matrix(r, a), Shape::Vector(b)) => ((a, b), Ty::vector(r.clone())),
            (Shape::RowVector(a), Shape::Matrix(b, c)) => (
                (a, b),
                Ty::new(Scalar::Real, Vec::new(), Shape::RowVector(c.clone())),
            ),
            (Shape::Matrix(r, a), Shape::Matrix(b, c)) => {
                let mut ty = Ty::matrix(r.clone(), c.clone());
                ty.tri = lhs.ty.tri.min(rhs.ty.tri);
                ((a, b), ty)
            }
            _ => {
                return refuse(
                    "outer product",
                    "`.num` has no `vector * row_vector`; write the elements in a loop",
                );
            }
        };
        same_dim(inner.0, inner.1)?;
        let product = |lhs, rhs| Node::MatMul {
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
            dot: false,
        };
        // `.num` has no transpose, but `x @ A` contracts the rows of `A`.
        let node = match (lhs, rhs) {
            (
                Self {
                    node: Node::Transpose(a),
                    ..
                },
                Self {
                    node: Node::Transpose(b),
                    ..
                },
            ) => Node::Transpose(Box::new(Self::mul(*b, *a)?)),
            (
                Self {
                    node: Node::Transpose(a),
                    ..
                },
                b,
            ) if b.ty.rank() == 1 => product(b, *a),
            (
                a,
                Self {
                    node: Node::Transpose(b),
                    ..
                },
            ) if a.ty.rank() == 1 => product(*b, a),
            (a, b) => product(a, b),
        };
        Ok(Self::new(node, ty))
    }

    /// The expression `dot_product(a, b)`.
    pub(crate) fn dot_node(lhs: Self, rhs: Self) -> Res<Self> {
        if lhs.ty.rank() != 1 || rhs.ty.rank() != 1 {
            return refuse("dot_product", "both arguments must be vectors");
        }
        same_dim(&lhs.ty.dims()[0], &rhs.ty.dims()[0])?;
        Ok(Self::new(
            Node::MatMul {
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
                dot: true,
            },
            Ty::scalar(Scalar::Real),
        ))
    }

    /// Stan `/`.
    pub(crate) fn div(lhs: Self, rhs: Self) -> Res<Self> {
        if !rhs.ty.is_scalar() {
            return refuse(
                "matrix division",
                "`.num` has no linear solve; use `./` for elementwise division",
            );
        }
        if lhs.is_covariance() {
            return Self::bin(BinOp::Mul, Self::map1("inv", rhs), lhs);
        }
        let tri = lhs.ty.tri.scaled_by(&rhs);
        let mut out = Self::bin(BinOp::Div, lhs, rhs)?;
        out.ty.tri = tri;
        Ok(out)
    }

    /// Whether Stan's symmetry check on a covariance matrix always passes.
    pub(crate) fn is_symmetric(&self) -> bool {
        if self.ty.symmetric || !self.depends_on_param() {
            return true;
        }
        match &self.node {
            Node::Kernel(..)
            | Node::Diag(..)
            | Node::Var {
                kind: VarKind::Binding {
                    symmetric: true, ..
                },
                ..
            }
            | Node::Call("lower_self_transpose" | "tcrossprod" | "crossprod", _) => true,
            Node::Dense(a) => a.is_symmetric(),
            Node::Call("quad_form", args) if args.len() == 2 && args[1].ty.dims().len() == 2 => {
                args[0].is_symmetric()
            }
            Node::Fill(value, _) => value.ty.is_scalar(),
            Node::Bin(_, a, b) => {
                (a.ty.is_scalar() || a.is_symmetric()) && (b.ty.is_scalar() || b.is_symmetric())
            }
            Node::Local { def, .. } => def.is_symmetric(),
            _ => false,
        }
    }

    /// Postfix `'`.
    pub(crate) fn transpose(self) -> Res<Self> {
        if !self.ty.array.is_empty() {
            return refuse("array transpose", "Stan arrays have no `'` operator");
        }
        let mut ty = self.ty.clone();
        ty.tri = Tri::General;
        ty.simplex = false;
        ty.symmetric = false;
        ty.shape = match ty.shape {
            Shape::Vector(d) => Shape::RowVector(d),
            Shape::RowVector(d) => Shape::Vector(d),
            Shape::Matrix(r, c) => {
                let node = match self.node {
                    Node::Transpose(inner) => inner.node,
                    // Covariance functions are symmetric.
                    _ if self.is_covariance() => self.node,
                    _ => Node::Transpose(Box::new(self)),
                };
                ty.shape = Shape::Matrix(c, r);
                return Ok(Self::new(node, ty));
            }
            Shape::Scalar | Shape::Flat(..) => {
                return refuse("transpose", "`'` applies to vectors and matrices");
            }
        };
        Ok(Self::new(self.node, ty))
    }

    /// `to_vector(x)`.
    pub(crate) fn flattened(self) -> Res<Self> {
        let mut ty = Ty::scalar(Scalar::Real);
        match (self.ty.array.as_slice(), &self.ty.shape) {
            ([], Shape::Vector(d) | Shape::RowVector(d)) | ([d], Shape::Scalar) => {
                ty.shape = Shape::Vector(d.clone());
            }
            ([], Shape::Flat(..)) => return Ok(self),
            ([], Shape::Matrix(r, c)) => {
                ty.shape = Shape::Flat(r.clone(), c.clone(), FlatOrder::ColMajor);
                return Ok(Self::new(Node::Flat(Box::new(self)), ty));
            }
            ([r], Shape::Vector(c) | Shape::RowVector(c)) => {
                ty.shape = Shape::Flat(r.clone(), c.clone(), FlatOrder::RowMajor);
                return Ok(Self::new(Node::Flat(Box::new(self)), ty));
            }
            _ => {
                return refuse(
                    "to_vector of a nested array",
                    "only vectors, matrices and one-dimensional arrays can be flattened",
                );
            }
        }
        Ok(Self::new(self.node, ty))
    }

    /// Indexes logical `axis` by a scalar or one-dimensional 1-based index.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn at(self, axis: usize, idx: Self) -> Res<Self> {
        let dims = self.ty.dims();
        let Some(dim) = dims.get(axis) else {
            return refuse("index", "too many indices for this expression");
        };
        if let Node::Plate(p) = &idx.node {
            same_dim(&p.dim, dim)?;
        }
        if idx.ty.scalar != Scalar::Int || idx.ty.rank() > 1 {
            return refuse(
                "index expression",
                "an index must be an integer or a one-dimensional integer array",
            );
        }
        let kept = idx.ty.dims().pop();
        let ty = self.ty.index(axis, kept.as_ref());
        // Indexing by an integer array literal `{i1, i2, ...}` unrolls elementwise.
        if let Node::VecLit(idx_elems) = idx.node {
            let mut out = Vec::with_capacity(idx_elems.len());
            for elem in idx_elems {
                out.push(self.clone().at(axis, elem)?);
            }
            return Ok(Self::new(Node::VecLit(out), ty));
        }
        let node = match self.node {
            Node::PartitionSlice {
                base,
                axis: part_axis,
                partition,
            } => {
                if axis == part_axis {
                    return refuse(
                        "index into a data partition slice",
                        "a data partition slice `x[J[1:N_k]]` cannot be indexed again along the partitioned axis",
                    );
                }
                let base = base.at(axis, idx)?;
                let new_axis = if axis < part_axis && kept.is_none() {
                    part_axis - 1
                } else {
                    part_axis
                };
                Node::PartitionSlice {
                    base: Box::new(base),
                    axis: new_axis,
                    partition,
                }
            }
            Node::Slice {
                base,
                axis: slice_axis,
                lo,
                hi,
                lo_form,
                hi_form,
            } => {
                // Never silently consume or discard a masked slice's lower/upper bounds
                // (prevents both nested-slice mis-imports like `square(x[:K])` and
                // chained-index bugs like `x[L:N][g]`).
                if axis == slice_axis {
                    return refuse(
                        "index into a masked slice",
                        "a slice with non-static bounds can only be used directly as a sampling/target argument or 1D reduction (`sum`/`prod`/`mean`), not nested inside another expression or chained index",
                    );
                }
                let base = base.at(axis, idx)?;
                let new_axis = if axis < slice_axis && kept.is_none() {
                    slice_axis - 1
                } else {
                    slice_axis
                };
                Node::Slice {
                    base: Box::new(base),
                    axis: new_axis,
                    lo,
                    hi,
                    lo_form,
                    hi_form,
                }
            }
            Node::Index { base, mut subs } => {
                let mut open = 0;
                for sub in &mut subs {
                    if sub.as_ref().is_some_and(|s| s.ty.is_scalar()) {
                        continue;
                    }
                    if open == axis {
                        *sub = Some(match sub.take() {
                            Some(multi) => multi.at(0, idx)?,
                            None => idx,
                        });
                        break;
                    }
                    open += 1;
                }
                return Self::resolve_index(*base, subs, ty);
            }
            Node::Comp { mut vars, body } if kept.is_none() => {
                // Stan factorizes the other elements too, and can reject them.
                if !matches!(idx.node, Node::Plate(_))
                    && body.depends_on_param()
                    && body.any(&|node| matches!(node, Node::Cholesky(_)))
                {
                    return refuse(
                        "one element of an array of factors",
                        "read the array in a loop over its full size",
                    );
                }
                if axis >= vars.len() {
                    let body = Box::new(body.at(axis - vars.len(), idx)?);
                    Node::Comp { vars, body }
                } else {
                    let var = vars.remove(axis);
                    let body = body.replace_plates(&[(var, idx)])?;
                    if vars.is_empty() {
                        return body.promote_scalar(ty.scalar);
                    }
                    Node::Comp {
                        vars,
                        body: Box::new(body),
                    }
                }
            }
            Node::Transpose(inner) => {
                let inner = inner.at(1 - axis, idx)?;
                if kept.is_none() {
                    return Ok(Self::new(inner.node, ty));
                }
                Node::Transpose(Box::new(inner))
            }
            Node::Neg(arg) => Node::Neg(Box::new(arg.at(axis, idx)?)),
            Node::Not(arg) => Node::Not(Box::new(arg.at(axis, idx)?)),
            Node::Bin(op, lhs, rhs) => {
                let lhs = lhs.at_broadcast(axis, &idx)?;
                let rhs = rhs.at_broadcast(axis, &idx)?;
                Node::Bin(op, Box::new(lhs), Box::new(rhs))
            }
            Node::Map(op, args) => Node::Map(
                op,
                args.into_iter()
                    .map(|a| a.at_broadcast(axis, &idx))
                    .collect::<Res<_>>()?,
            ),
            Node::MatMul { lhs, rhs, dot } => {
                let from_lhs = usize::from(lhs.ty.rank() == 2);
                if axis < from_lhs {
                    if let Node::Diag(v, _) = lhs.node {
                        let scale = v.at_broadcast(0, &idx)?;
                        return Self::bin(BinOp::Mul, scale, rhs.at(0, idx)?);
                    }
                    if matches!(lhs.node, Node::Cholesky(_)) {
                        let mut subs = vec![None; self.ty.rank()];
                        subs[axis] = Some(idx);
                        return Ok(Self::new(
                            Node::Index {
                                base: Box::new(Self::new(Node::MatMul { lhs, rhs, dot }, self.ty)),
                                subs,
                            },
                            ty,
                        ));
                    }
                    Node::MatMul {
                        lhs: Box::new(lhs.at(0, idx)?),
                        rhs,
                        dot,
                    }
                } else {
                    if let Node::Diag(v, _) = rhs.node {
                        let scale = v.at_broadcast(0, &idx)?;
                        let last = lhs.ty.rank() - 1;
                        return Self::bin(BinOp::Mul, lhs.at(last, idx)?, scale);
                    }
                    Node::MatMul {
                        lhs,
                        rhs: Box::new(rhs.at(1, idx)?),
                        dot,
                    }
                }
            }
            Node::Fill(value, mut dims) => {
                match kept {
                    Some(d) => dims[axis] = d,
                    None => {
                        dims.remove(axis);
                    }
                }
                if dims.is_empty() {
                    return value.promote_scalar(ty.scalar);
                }
                Node::Fill(value, dims)
            }
            Node::Expand(inner, dim) => {
                if axis == self.ty.rank() - 1 {
                    if let Some(d) = kept {
                        Node::Expand(inner, d)
                    } else {
                        return inner.promote_scalar(ty.scalar);
                    }
                } else {
                    let inner = inner.at(axis, idx)?;
                    if inner.ty.is_scalar() {
                        Node::Fill(Box::new(inner), vec![dim])
                    } else {
                        Node::Expand(Box::new(inner), dim)
                    }
                }
            }
            Node::VecLit(mut elems) => {
                if axis == 0 && kept.is_none() {
                    if let Node::Int(k) = idx.node {
                        let Ok(pos) = usize::try_from(k - 1) else {
                            return refuse("out-of-bounds literal index", "index must be >= 1");
                        };
                        if pos >= elems.len() {
                            return refuse(
                                "out-of-bounds literal index",
                                format!("index {k} exceeds literal length {}", elems.len()),
                            );
                        }
                        return elems.swap_remove(pos).promote_scalar(ty.scalar);
                    }
                    let mut subs = vec![None; self.ty.rank()];
                    subs[0] = Some(idx);
                    Node::Index {
                        base: Box::new(Self::new(Node::VecLit(elems), self.ty)),
                        subs,
                    }
                } else if axis > 0 {
                    let mapped = elems
                        .into_iter()
                        .map(|e| e.at(axis - 1, idx.clone()))
                        .collect::<Res<Vec<_>>>()?;
                    Node::VecLit(mapped)
                } else {
                    let mut subs = vec![None; self.ty.rank()];
                    subs[axis] = Some(idx);
                    Node::Index {
                        base: Box::new(Self::new(Node::VecLit(elems), self.ty)),
                        subs,
                    }
                }
            }
            node @ (Node::Var { .. }
            | Node::Local { .. }
            | Node::Whole(..)
            | Node::Call(..)
            | Node::Comp { .. }
            | Node::Scan { .. }
            | Node::UserOde(_)
            | Node::UserAlgebra(_)) => {
                if axis == 1
                    && kept.is_none()
                    && self.ty.is_plain_matrix()
                    && !matches!(
                        &idx.node,
                        Node::Plate(p) if p.dim == *dim && dims[0] != *dim
                    )
                    && !matches!(
                        &idx.node,
                        Node::Var { kind: VarKind::IntData, .. } if dims[0] != *dim
                    )
                {
                    let transposed = Self::new(node, self.ty).transpose()?;
                    return Ok(Self::new(
                        Node::Index {
                            base: Box::new(transposed),
                            subs: vec![Some(idx), None],
                        },
                        ty,
                    ));
                }
                let mut subs = vec![None; self.ty.rank()];
                subs[axis] = Some(idx);
                Node::Index {
                    base: Box::new(Self::new(node, self.ty)),
                    subs,
                }
            }
            Node::Flat(_) => {
                return refuse(
                    "index into to_vector(matrix)",
                    "index the matrix by row and column instead",
                );
            }
            _ => {
                return refuse(
                    "row or element of a covariance matrix",
                    "`.num` covariance functions can only be used whole, as a multivariate normal argument",
                );
            }
        };
        Ok(Self::new(node, ty))
    }

    /// Re-applies `subs` once a loop-assigned base has only scalar indices.
    fn resolve_index(base: Self, subs: Vec<Option<Self>>, ty: Ty) -> Res<Self> {
        let pending = |sub: &Option<Self>| sub.as_ref().is_some_and(|s| !s.ty.is_scalar());
        if matches!(base.node, Node::Comp { .. }) && !subs.iter().any(pending) {
            let mut out = base;
            let mut axis = 0;
            for sub in subs {
                match sub {
                    Some(idx) => out = out.at(axis, idx)?,
                    None => axis += 1,
                }
            }
            return Ok(out);
        }
        Ok(Self::new(
            Node::Index {
                base: Box::new(base),
                subs,
            },
            ty,
        ))
    }

    fn at_broadcast(self, axis: usize, idx: &Self) -> Res<Self> {
        if self.ty.is_scalar() {
            Ok(self)
        } else {
            self.at(axis, idx.clone())
        }
    }

    /// The scalar (or event) at `plates`, one plate per leading axis. Scalars
    /// broadcast; a flattened matrix takes both of its axes.
    pub(crate) fn at_plates(self, plates: &[Plate]) -> Res<Self> {
        if self.ty.is_scalar() || plates.is_empty() {
            return Ok(self);
        }
        if let Shape::Flat(r, c, _) = &self.ty.shape {
            let [row, col] = plates else {
                return refuse(
                    "mismatched sizes",
                    "a flattened matrix only combines with scalars or matrices flattened the same way",
                );
            };
            same_dim(&row.dim, r)?;
            same_dim(&col.dim, c)?;
            let ty = Ty::scalar(self.ty.scalar);
            let both = |e: Self| e.at_plates(plates);
            let node = match self.node {
                Node::Flat(m) => return m.at_plates(plates),
                Node::Neg(a) => Node::Neg(Box::new(both(*a)?)),
                Node::Not(a) => Node::Not(Box::new(both(*a)?)),
                Node::Bin(op, a, b) => Node::Bin(op, Box::new(both(*a)?), Box::new(both(*b)?)),
                Node::Map(op, args) => {
                    Node::Map(op, args.into_iter().map(both).collect::<Res<_>>()?)
                }
                _ => {
                    return refuse(
                        "to_vector",
                        "this use of a flattened matrix has no `.num` form",
                    );
                }
            };
            return Ok(Self::new(node, ty));
        }
        plates.iter().try_fold(self, |e, p| e.at(0, Self::plate(p)))
    }

    /// Unwraps an outer [`Node::PartitionSlice`] layer, refusing nested partition slices.
    pub(crate) fn unwrap_partition_slice(self) -> Res<(Self, Option<(usize, DataPartition)>)> {
        if let Node::PartitionSlice {
            base,
            axis,
            partition,
        } = self.node
        {
            if base.any(&|n| matches!(n, Node::PartitionSlice { .. })) {
                return refuse(
                    "nested data partition slice",
                    "a data partition slice cannot be nested inside another partition slice",
                );
            }
            Ok((*base, Some((axis, partition))))
        } else {
            if self.any(&|n| matches!(n, Node::PartitionSlice { .. })) {
                return refuse(
                    "nested data partition slice",
                    "a data partition slice `J[1:N_k]` can only appear at the top level of elementwise arguments to a density statement",
                );
            }
            Ok((self, None))
        }
    }

    /// Unwraps any outer [`Node::Slice`] layers, returning `(base, slices)` where
    /// each entry carries 1-based inclusive expressions and affine forms.
    pub(crate) fn unwrap_slices(self) -> (Self, Vec<SliceBound>) {
        let mut slices = Vec::new();
        let mut cur = self;
        while let Node::Slice {
            base,
            axis,
            lo,
            hi,
            lo_form,
            hi_form,
        } = cur.node
        {
            slices.push(SliceBound {
                axis,
                lo: lo.map(|b| *b),
                hi: hi.map(|b| *b),
                lo_form,
                hi_form,
            });
            cur = *base;
        }
        slices.reverse();
        (cur, slices)
    }

    /// Rebuilds the node with `f` applied to every direct child.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn map_children(self, f: &mut dyn FnMut(Self) -> Res<Self>) -> Res<Self> {
        let mut one = |e: Box<Self>| f(*e).map(Box::new);
        let node = match self.node {
            Node::Neg(a) => Node::Neg(one(a)?),
            Node::Not(a) => Node::Not(one(a)?),
            Node::Bin(op, a, b) => Node::Bin(op, one(a)?, one(b)?),
            Node::MatMul { lhs, rhs, dot } => Node::MatMul {
                lhs: one(lhs)?,
                rhs: one(rhs)?,
                dot,
            },
            Node::Map(op, args) => Node::Map(op, args.into_iter().map(f).collect::<Res<_>>()?),
            Node::Call(op, args) => Node::Call(op, args.into_iter().map(f).collect::<Res<_>>()?),
            Node::Kernel(op, args) => {
                Node::Kernel(op, args.into_iter().map(f).collect::<Res<_>>()?)
            }
            Node::Reduce(op, a) => Node::Reduce(op, one(a)?),
            Node::Whole(op, a) => Node::Whole(op, one(a)?),
            Node::Fill(a, dims) => Node::Fill(one(a)?, dims),
            Node::Expand(a, dim) => Node::Expand(one(a)?, dim),
            Node::VecLit(elems) => Node::VecLit(elems.into_iter().map(f).collect::<Res<_>>()?),
            Node::Index { base, subs } => Node::Index {
                base: one(base)?,
                subs: subs
                    .into_iter()
                    .map(|s| s.map(&mut *f).transpose())
                    .collect::<Res<_>>()?,
            },
            Node::Slice {
                base,
                axis,
                lo,
                hi,
                lo_form,
                hi_form,
            } => Node::Slice {
                base: one(base)?,
                axis,
                lo: lo.map(&mut one).transpose()?,
                hi: hi.map(&mut one).transpose()?,
                lo_form,
                hi_form,
            },
            Node::PartitionSlice {
                base,
                axis,
                partition,
            } => Node::PartitionSlice {
                base: one(base)?,
                axis,
                partition,
            },
            Node::Transpose(a) => Node::Transpose(one(a)?),
            Node::Flat(a) => Node::Flat(one(a)?),
            Node::Diag(a, dim) => Node::Diag(one(a)?, dim),
            Node::Dense(a) => Node::Dense(one(a)?),
            Node::Cholesky(a) => Node::Cholesky(one(a)?),
            Node::Local { name, def } => Node::Local {
                name,
                def: one(def)?,
            },
            Node::Comp { vars, body } => Node::Comp {
                vars,
                body: one(body)?,
            },
            Node::Scan {
                plate,
                init,
                carry,
                step,
                select_init,
            } => Node::Scan {
                plate,
                init: one(init)?,
                carry,
                step: one(step)?,
                select_init,
            },
            Node::UserOde(ode) => {
                let UserOdeNode {
                    stiff,
                    y0,
                    t0,
                    ts,
                    tols,
                    time_var,
                    state_var,
                    rhs,
                } = *ode;
                Node::UserOde(Box::new(UserOdeNode {
                    stiff,
                    y0: f(y0)?,
                    t0: f(t0)?,
                    ts: f(ts)?,
                    tols: match tols {
                        Some([a, b, c]) => Some([f(a)?, f(b)?, f(c)?]),
                        None => None,
                    },
                    time_var,
                    state_var,
                    rhs: f(rhs)?,
                }))
            }
            Node::UserAlgebra(alg) => {
                let UserAlgebraNode {
                    y_guess,
                    tols,
                    state_var,
                    residual,
                } = *alg;
                Node::UserAlgebra(Box::new(UserAlgebraNode {
                    y_guess: f(y_guess)?,
                    tols: match tols {
                        Some([a, b, c]) => Some([f(a)?, f(b)?, f(c)?]),
                        None => None,
                    },
                    state_var,
                    residual: f(residual)?,
                }))
            }
            leaf @ (Node::Int(_)
            | Node::Real(_)
            | Node::Var { .. }
            | Node::Plate(_)
            | Node::DimSize(_)) => leaf,
        };
        Ok(Self::new(node, self.ty))
    }

    /// Calls `f` on every direct child.
    pub(crate) fn for_children<'a>(&'a self, f: &mut dyn FnMut(&'a Self)) {
        match &self.node {
            Node::Int(_) | Node::Real(_) | Node::Var { .. } | Node::Plate(_) | Node::DimSize(_) => {
            }
            Node::Neg(a)
            | Node::Not(a)
            | Node::Reduce(_, a)
            | Node::Whole(_, a)
            | Node::Fill(a, _)
            | Node::Expand(a, _)
            | Node::Transpose(a)
            | Node::Flat(a)
            | Node::Diag(a, _)
            | Node::Dense(a)
            | Node::Cholesky(a)
            | Node::Local { def: a, .. }
            | Node::Comp { body: a, .. } => f(a),
            Node::Bin(_, a, b)
            | Node::MatMul { lhs: a, rhs: b, .. }
            | Node::Scan {
                init: a, step: b, ..
            } => {
                f(a);
                f(b);
            }
            Node::UserOde(ode) => {
                f(&ode.y0);
                f(&ode.t0);
                f(&ode.ts);
                if let Some(t) = &ode.tols {
                    for e in t {
                        f(e);
                    }
                }
                f(&ode.rhs);
            }
            Node::UserAlgebra(alg) => {
                f(&alg.y_guess);
                if let Some(t) = &alg.tols {
                    for e in t {
                        f(e);
                    }
                }
                f(&alg.residual);
            }
            Node::Map(_, args)
            | Node::Call(_, args)
            | Node::Kernel(_, args)
            | Node::VecLit(args) => args.iter().for_each(f),
            Node::Index { base, subs } => {
                f(base);
                subs.iter().flatten().for_each(f);
            }
            Node::Slice { base, lo, hi, .. } => {
                f(base);
                if let Some(lo) = lo {
                    f(lo);
                }
                if let Some(hi) = hi {
                    f(hi);
                }
            }
            Node::PartitionSlice { base, .. } => f(base),
        }
    }

    /// Whether any node in the tree satisfies `pred`.
    pub(crate) fn any(&self, pred: &dyn Fn(&Node) -> bool) -> bool {
        if pred(&self.node) {
            return true;
        }
        let mut found = false;
        self.for_children(&mut |child| found = found || child.any(pred));
        found
    }

    pub(crate) fn depends_on_param(&self) -> bool {
        self.any(&|node| {
            matches!(
                node,
                Node::Var {
                    kind: VarKind::Param
                        | VarKind::Binding { param: true, .. }
                        | VarKind::Carry { param: true },
                    ..
                }
            )
        })
    }

    pub(crate) fn mentions(&self, var: &str) -> bool {
        self.any(&|node| matches!(node, Node::Plate(p) if p.var == var))
    }

    /// Simultaneously replaces loop variables by index expressions.
    pub(crate) fn replace_plates(self, with: &[(Plate, Self)]) -> Res<Self> {
        if let Node::Plate(p) = &self.node
            && let Some((_, idx)) = with.iter().find(|(from, _)| from.var == p.var)
        {
            return Ok(idx.clone());
        }
        if let Node::Scan {
            plate,
            init,
            carry,
            step,
            select_init,
        } = self.node
        {
            let inner: Vec<(Plate, Self)> = with
                .iter()
                .filter(|(from, _)| from.var != plate.var)
                .cloned()
                .collect();
            return Ok(Self::new(
                Node::Scan {
                    plate,
                    init: Box::new(init.replace_plates(with)?),
                    carry,
                    step: Box::new(step.replace_plates(&inner)?),
                    select_init,
                },
                self.ty,
            ));
        }
        self.map_children(&mut |child| child.replace_plates(with))
    }

    /// Whether this expression contains any `<family>_rng(...)` generated-quantity draw.
    pub(crate) fn has_rng(&self) -> bool {
        self.any(&|n| matches!(n, Node::Call(name, _) if name.ends_with("_rng")))
    }

    /// Rewrites every loop-assigned container that is used whole as a vector
    /// expression (or a `scan_all` comprehension when elementwise lifting does
    /// not apply, e.g. loop-built `lps` vectors for `log_sum_exp`).
    pub(crate) fn lift_comps(self) -> Res<Self> {
        if let Node::Comp { vars, body } = self.node {
            let [var] = vars.as_slice() else {
                return Err(not_liftable());
            };
            let (body, ty) = (body.lift_comps()?, self.ty);
            if body.mentions(&var.var) {
                if let Ok(lifted) = body.clone().lift(var)
                    && lifted.ty.dims() == ty.dims()
                {
                    return Ok(Self::new(lifted.node, ty));
                }
            } else if body.ty.is_scalar() && !body.has_rng() {
                return Ok(Self::fill(body, ty));
            }
            if (body.ty.is_scalar() || (body.ty.rank() == 1 && !body.depends_on_param()))
                && !body
                    .any(&|n| matches!(n, Node::Flat(_) | Node::Cholesky(_) | Node::Comp { .. }))
            {
                let clean_var = var.var.replace('#', "_c");
                let clean_plate = Plate {
                    var: clean_var.clone(),
                    dim: var.dim.clone(),
                };
                let renamed = body.replace_plates(&[(var.clone(), Self::plate(&clean_plate))])?;
                let init = if renamed.ty.is_scalar() {
                    if renamed.ty.scalar == Scalar::Int {
                        Self::int(0)
                    } else {
                        Self::real(0.0)
                    }
                } else {
                    Self::fill(Self::real(0.0), renamed.ty.clone())
                };
                return Ok(Self::new(
                    Node::Scan {
                        plate: clean_plate,
                        init: Box::new(init),
                        carry: format!("s_{clean_var}"),
                        step: Box::new(renamed),
                        select_init: false,
                    },
                    ty,
                ));
            }
            return Err(not_liftable());
        }
        self.map_children(&mut Self::lift_comps)
    }

    /// Public wrapper around [`Self::lift`] for pattern recognition (e.g. `mv_*_mix_lpdf`).
    pub(crate) fn lift_over(self, var: &Plate) -> Res<Self> {
        self.lift(var)
    }

    /// Turns the element at loop variable `var` into the whole vector, adding
    /// `var`'s dimension as the first axis.
    fn lift(self, var: &Plate) -> Res<Self> {
        if !self.mentions(&var.var) {
            // A loop-invariant `*_rng` subexpression (e.g. `normal_rng(0, 1)` inside
            // `y_rep[n] = mu[n] + normal_rng(0, 1)`) must NOT be lifted to a scalar and
            // broadcast across all loop iterations; force `scan_all` so every step draws
            // an independent variate.
            if self.has_rng() {
                return Err(not_liftable());
            }
            return Ok(self);
        }
        let mut ty = self.ty.clone();
        ty.tri = Tri::General;
        ty.simplex = false;
        ty.symmetric = false;
        ty.shape = match ty.shape {
            _ if !ty.array.is_empty() => return Err(not_liftable()),
            Shape::Scalar => Shape::Vector(var.dim.clone()),
            Shape::RowVector(d) | Shape::Vector(d) => Shape::Matrix(var.dim.clone(), d),
            Shape::Matrix(..) | Shape::Flat(..) => return Err(not_liftable()),
        };
        let node = match self.node {
            Node::Local { def, .. } => return def.lift(var),
            Node::Index { base, mut subs } if !base.mentions(&var.var) => {
                let mut hits = subs
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| s.as_ref().is_some_and(|s| s.mentions(&var.var)));
                let (Some((axis, _)), None) = (hits.next(), hits.next()) else {
                    return Err(not_liftable());
                };
                // The new axis must come out first.
                if subs[..axis].iter().any(Option::is_none) {
                    return Err(not_liftable());
                }
                let sub = subs[axis].take().ok_or_else(not_liftable)?;
                if !matches!(sub.node, Node::Plate(_)) {
                    subs[axis] = Some(sub.lift(var)?);
                }
                if subs.iter().all(Option::is_none) {
                    return Ok(Self::new(base.node, ty));
                }
                // After removing `axis`, any remaining `Some(other)` after a `None` must be
                // a typed plate index of a distinct dimension (otherwise `.num` refuses it
                // as an ambiguous column index, so let `lift_comps` fall back to `scan_all`).
                let base_dims = base.ty.dims();
                let mut has_none_before = false;
                for (i, s) in subs.iter().enumerate() {
                    match s {
                        None => has_none_before = true,
                        Some(other) if has_none_before => {
                            let ok = matches!(
                                &other.node,
                                Node::Plate(p)
                                    if base_dims.get(i) == Some(&p.dim)
                                        && base_dims[..i].iter().all(|d| *d != p.dim)
                            );
                            if !ok {
                                return Err(not_liftable());
                            }
                        }
                        Some(_) => {}
                    }
                }
                Node::Index { base, subs }
            }
            // Only a scalar `select` skips the branch it does not take.
            Node::Map("select", ref args) if !args.iter().all(|a| a.is_defined(Need::Num)) => {
                return Err(not_liftable());
            }
            // A `select` has the shape of its branches, not of its condition.
            Node::Map(op @ "select", mut args)
                if self.ty.is_scalar()
                    && !args[1..].iter().any(|a| a.mentions(&var.var))
                    && !args[1..].iter().any(Self::has_rng) =>
            {
                let shape = Ty {
                    scalar: args[1].ty.scalar,
                    ..ty.clone()
                };
                let (cond, then) = (args.remove(0).lift(var)?, args.remove(0));
                args.splice(0..0, [cond, Self::fill(then, shape)]);
                Node::Map(op, args)
            }
            Node::Neg(_) | Node::Not(_) | Node::Bin(..) | Node::Map(..) if self.ty.is_scalar() => {
                return Ok(Self::new(self.map_children(&mut |c| c.lift(var))?.node, ty));
            }
            Node::Call(op, args) if self.ty.is_scalar() && is_vectorizable_rng(op) => {
                let lifted_args: Vec<Self> =
                    args.into_iter().map(|c| c.lift(var)).collect::<Res<_>>()?;
                Node::Call(op, lifted_args)
            }
            Node::MatMul { lhs, rhs, .. } if self.ty.is_scalar() => {
                let (varying, fixed) = match (lhs.mentions(&var.var), rhs.mentions(&var.var)) {
                    (true, false) => (lhs, rhs),
                    (false, true) => (rhs, lhs),
                    _ => return Err(not_liftable()),
                };
                if fixed.has_rng() {
                    return Err(not_liftable());
                }
                Node::MatMul {
                    lhs: Box::new(varying.lift(var)?),
                    rhs: fixed,
                    dot: false,
                }
            }
            _ => return Err(not_liftable()),
        };
        Ok(Self::new(node, ty))
    }
}

fn not_liftable() -> Refusal {
    Refusal::new(
        "whole use of a loop-assigned container",
        "its elements have no vectorized `.num` form; use the container element by element, or write it as one vector expression",
    )
}

/// Whether a `<family>_rng` call takes only scalar arguments and evaluates elementwise in
/// `.num`'s `eval_rng_call` over a shared 1D vector dimension (avoiding unnecessary `scan_all`).
fn is_vectorizable_rng(name: &str) -> bool {
    let Some(base) = name.strip_suffix("_rng") else {
        return false;
    };
    let Some(family) = numenomics_model::DistFamily::from_name(base) else {
        return false;
    };
    family.event_rank() == 0
        && !matches!(
            family,
            numenomics_model::DistFamily::Categorical
                | numenomics_model::DistFamily::CategoricalLogit
                | numenomics_model::DistFamily::OrderedLogistic
                | numenomics_model::DistFamily::OrderedProbit
                | numenomics_model::DistFamily::OrderedSratio
                | numenomics_model::DistFamily::OrderedCratio
                | numenomics_model::DistFamily::OrderedAcat
        )
}

fn same_dim(a: &Dim, b: &Dim) -> Res<()> {
    if a == b {
        return Ok(());
    }
    refuse(
        "mismatched sizes",
        format!(
            "`{a}` and `{b}` are different dimensions in `.num`, even if they have equal sizes; use one size variable for both"
        ),
    )
}

fn elementwise(args: Vec<Expr>, scalar: Scalar, make: impl FnOnce(Vec<Expr>) -> Node) -> Res<Expr> {
    let has_partition = args
        .iter()
        .any(|a| matches!(a.node, Node::PartitionSlice { .. }));
    if has_partition {
        let mut common: Option<(usize, DataPartition)> = None;
        let mut unwrapped = Vec::with_capacity(args.len());
        for arg in args {
            if arg.ty.is_scalar() {
                unwrapped.push(arg);
                continue;
            }
            let Node::PartitionSlice {
                base,
                axis,
                partition,
            } = arg.node
            else {
                return refuse(
                    "mixing partitioned and unpartitioned containers",
                    "all non-scalar operands in an expression over a data partition slice `J[1:N_k]` must use the exact same partition slice",
                );
            };
            if let Some((prev_axis, ref prev_part)) = common {
                if prev_axis != axis || prev_part.id != partition.id {
                    return refuse(
                        "mismatched data partition slices",
                        "all non-scalar operands in an expression must use the exact same data partition slice `J_k[1:N_k]`",
                    );
                }
            } else {
                common = Some((axis, partition));
            }
            unwrapped.push(*base);
        }
        let inner = elementwise(unwrapped, scalar, make)?;
        let ty = inner.ty.clone();
        let (axis, partition) = common.expect("has_partition implies at least one");
        return Ok(Expr::new(
            Node::PartitionSlice {
                base: Box::new(inner),
                axis,
                partition,
            },
            ty,
        ));
    }
    let containers: Vec<&Expr> = args.iter().filter(|a| !a.ty.is_scalar()).collect();
    let Some(first) = containers.first() else {
        return Ok(Expr::new(make(args), Ty::scalar(scalar)));
    };
    let mut ty = first.ty.clone();
    ty.scalar = scalar;
    ty.tri = Tri::General;
    ty.simplex = false;
    for other in &containers[1..] {
        let (a, b) = (ty.dims(), other.ty.dims());
        if a.len() != b.len() || ty.flat_order() != other.ty.flat_order() {
            return refuse(
                "mismatched shapes",
                "elementwise operands must both be scalars or have the same shape and flatten order",
            );
        }
        for (x, y) in a.iter().zip(&b) {
            same_dim(x, y)?;
        }
    }
    let transposed = |e: &Expr| matches!(e.node, Node::Transpose(_));
    if first.ty.is_plain_matrix() && containers.iter().all(|e| transposed(e)) {
        let mut inner_ty = ty.clone();
        if let Shape::Matrix(r, c) = ty.shape.clone() {
            inner_ty.shape = Shape::Matrix(c, r);
        }
        let args = args
            .into_iter()
            .map(|e| match e.node {
                Node::Transpose(inner) => *inner,
                _ => e,
            })
            .collect();
        let inner = Expr::new(make(args), inner_ty);
        return Ok(Expr::new(Node::Transpose(Box::new(inner)), ty));
    }
    Ok(Expr::new(make(args), ty))
}
