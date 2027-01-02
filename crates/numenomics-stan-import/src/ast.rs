//! Minimal AST for the directly supported Stan / `brms` subset.

use std::collections::{BTreeMap, BTreeSet};

/// Parameter type signature for a parsed pure Stan function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StanFnParam {
    pub(crate) base: StanBaseType,
    /// Number of `array[...]` dimensions (`0` for non-array parameters).
    pub(crate) array_rank: usize,
}

/// A pure straight-line function parsed from the `functions {}` block
/// (supporting ODE RHS functions for `integrate_ode_rk45`/`ode_rk45` and pure helpers/densities).
#[derive(Debug, Clone)]
pub(crate) struct StanFnDef {
    pub(crate) name: String,
    /// Declared return type (`None` for `void`).
    pub(crate) ret_ty: Option<StanFnParam>,
    pub(crate) params: Vec<(String, StanFnParam)>,
    /// Straight-line local declarations (`Some(ty)`) or reassignments (`None`) preceding `return`.
    pub(crate) locals: Vec<(String, Option<StanFnParam>, StanExpr)>,
    pub(crate) ret: StanExpr,
    pub(crate) line: usize,
}

/// A structured function definition parsed from `functions {}` (supporting `if`/`else`,
/// `for` loops, and early `return`s), retained solely for structurally-verified recognition
/// of canonical `brms` helpers (never matched by name alone).
#[derive(Debug, Clone)]
pub(crate) struct ParsedFn {
    pub(crate) name: String,
    pub(crate) ret_ty: Option<StanFnParam>,
    pub(crate) params: Vec<(String, StanFnParam)>,
    pub(crate) body: Vec<StanStmt>,
}

/// A loop-bearing helper retained only for structural reduction checks.
/// These functions are never eligible for general inlining.
#[derive(Debug)]
pub(crate) struct LoopHelper {
    pub(crate) params: Vec<(String, StanFnParam)>,
    pub(crate) ret_ty: StanFnParam,
    pub(crate) body: Vec<StanStmt>,
    pub(crate) result: StanExpr,
}

/// Parsed Stan program organized into standard blocks.
#[derive(Debug, Default)]
pub(crate) struct StanProgram {
    /// All names defined in the `functions` block.
    pub(crate) functions: BTreeSet<String>,
    /// Names with more than one definition in `functions {}` (overloaded; always refused).
    pub(crate) overloaded_functions: BTreeSet<String>,
    /// Pure straight-line functions eligible for ODE RHS or inline expansion.
    pub(crate) pure_functions: BTreeMap<String, StanFnDef>,
    /// Structured functions eligible for AST-verified `brms` helper recognition.
    pub(crate) parsed_functions: BTreeMap<String, ParsedFn>,
    pub(crate) loop_helpers: BTreeMap<String, LoopHelper>,
    pub(crate) data: Vec<StanDecl>,
    pub(crate) transformed_data: Vec<StanStmt>,
    pub(crate) parameters: Vec<StanDecl>,
    pub(crate) transformed_parameters: Vec<StanStmt>,
    pub(crate) model: Vec<StanStmt>,
    pub(crate) generated_quantities: Vec<StanStmt>,
}

/// Optional `<lower=..., upper=...>` constraint on a Stan scalar/vector type.
#[derive(Debug, Clone, Default)]
pub(crate) struct StanConstraint {
    pub(crate) lower: Option<StanExpr>,
    pub(crate) upper: Option<StanExpr>,
    /// Neither `offset` nor `multiplier` changes the density.
    pub(crate) offset: Option<StanExpr>,
    pub(crate) multiplier: Option<StanExpr>,
}

/// Stan variable type specification (covers both `array[N] T x;` and legacy `T x[N];`).
#[derive(Debug, Clone)]
pub(crate) struct StanType {
    pub(crate) base: StanBaseType,
    pub(crate) constraint: StanConstraint,
    /// Dimensions from `vector[N]`, `matrix[R, C]`, `simplex[K]`, etc.
    pub(crate) type_dims: Vec<StanExpr>,
    /// Outer array dimensions from `array[D1, D2] ...` or legacy `name[D1, D2]`.
    pub(crate) array_dims: Vec<StanExpr>,
}

impl StanType {
    /// Returns all dimensions in outer-to-inner order (`array_dims` followed by `type_dims`).
    pub(crate) fn all_dims(&self) -> Vec<&StanExpr> {
        self.array_dims
            .iter()
            .chain(self.type_dims.iter())
            .collect()
    }

    /// Whether Stan checks values of this type against a constraint.
    pub(crate) fn is_constrained(&self) -> bool {
        self.constraint.lower.is_some()
            || self.constraint.upper.is_some()
            || matches!(
                self.base,
                StanBaseType::Simplex
                    | StanBaseType::Ordered
                    | StanBaseType::PositiveOrdered
                    | StanBaseType::SumToZeroVector
                    | StanBaseType::UnitVector
                    | StanBaseType::CholeskyFactorCorr
                    | StanBaseType::CovMatrix
                    | StanBaseType::CorrMatrix
                    | StanBaseType::CholeskyFactorCov
            )
    }

    pub(crate) fn is_scalar(&self) -> bool {
        self.array_dims.is_empty() && self.type_dims.is_empty()
    }
}

/// Base Stan scalar/container type keyword.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StanBaseType {
    Int,
    Real,
    Vector,
    RowVector,
    Matrix,
    Simplex,
    Ordered,
    PositiveOrdered,
    SumToZeroVector,
    UnitVector,
    CholeskyFactorCorr,
    CovMatrix,
    CorrMatrix,
    CholeskyFactorCov,
}

/// Variable declaration with optional initializer.
#[derive(Debug, Clone)]
pub(crate) struct StanDecl {
    pub(crate) ty: StanType,
    pub(crate) name: String,
    pub(crate) init: Option<StanExpr>,
    pub(crate) line: usize,
}

/// Optional Stan truncation suffix `T[lower, upper]`.
#[derive(Debug, Clone)]
pub(crate) struct StanTrunc {
    pub(crate) lower: Option<StanExpr>,
    pub(crate) upper: Option<StanExpr>,
}

/// Statement inside `transformed data`, `transformed parameters`, `model`, or `generated quantities`.
#[derive(Debug, Clone)]
pub(crate) enum StanStmt {
    Decl(StanDecl),
    Assign {
        target: String,
        indices: Vec<StanIndex>,
        value: StanExpr,
        line: usize,
    },
    Sample {
        target: StanExpr,
        dist: String,
        args: Vec<StanExpr>,
        trunc: Option<StanTrunc>,
        line: usize,
    },
    /// Data validity check retained when serializing a threaded likelihood.
    CheckGrainsize {
        expr: StanExpr,
        line: usize,
    },
    TargetPlusEq {
        expr: StanExpr,
        line: usize,
    },
    VarPlusEq {
        name: String,
        expr: StanExpr,
        line: usize,
    },
    IndexPlusEq {
        target: String,
        indices: Vec<StanIndex>,
        value: StanExpr,
        line: usize,
    },
    For {
        var: String,
        start: StanExpr,
        end: StanExpr,
        body: Vec<StanStmt>,
        line: usize,
    },
    If {
        cond: StanExpr,
        then_body: Vec<StanStmt>,
        else_body: Vec<StanStmt>,
        line: usize,
    },
    /// `return expr;` inside a `functions {}` body (refused in model/data blocks).
    Return {
        expr: StanExpr,
        line: usize,
    },
    /// Control flow outside the subset. `body` is kept to see what it assigns.
    Unsupported {
        construct: &'static str,
        hint: &'static str,
        body: Vec<StanStmt>,
        line: usize,
    },
}

/// Numeric literal preserving whether it was written as an integer or float.
#[derive(Debug, Clone)]
pub(crate) enum StanNum {
    Int(i64),
    Float(f64),
}

impl StanNum {
    pub(crate) fn is_zero(&self) -> bool {
        match self {
            Self::Int(n) => *n == 0,
            Self::Float(v) => *v == 0.0,
        }
    }

    pub(crate) fn is_one(&self) -> bool {
        match self {
            Self::Int(n) => *n == 1,
            Self::Float(v) => *v - 1.0 == 0.0,
        }
    }
}

/// Binary operator in Stan expressions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StanBinOp {
    Add,
    Sub,
    Mul,
    ElMul,
    Div,
    ElDiv,
    Pow,
    ElPow,
    /// `%`
    Mod,
    /// `%/%`
    IntDiv,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

/// Unary operator in Stan expressions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StanUnOp {
    Neg,
    Not,
}

/// Stan expression node.
#[derive(Debug, Clone)]
pub(crate) enum StanExpr {
    Num(StanNum),
    Ident(String),
    Unary {
        op: StanUnOp,
        expr: Box<StanExpr>,
    },
    Binary {
        op: StanBinOp,
        lhs: Box<StanExpr>,
        rhs: Box<StanExpr>,
    },
    Call {
        name: String,
        args: Vec<StanExpr>,
    },
    /// Stan `foo_lpdf(y | mu, sigma)` conditioning bar syntax.
    DistCall {
        name: String,
        value: Box<StanExpr>,
        args: Vec<StanExpr>,
    },
    Index {
        base: Box<StanExpr>,
        indices: Vec<StanIndex>,
    },
    Paren(Box<StanExpr>),
    Transpose(Box<StanExpr>),
    Ternary {
        cond: Box<StanExpr>,
        then: Box<StanExpr>,
        otherwise: Box<StanExpr>,
    },
    /// `[a, b, c]` (row-vector / matrix literal) or `{a, b, c}` (array literal).
    Literal {
        elements: Vec<StanExpr>,
        bracketed: bool,
    },
}

/// One position inside `x[...]`.
#[derive(Debug, Clone)]
pub(crate) enum StanIndex {
    At(StanExpr),
    /// Empty position or bare `:`, keeping the whole axis.
    All,
    /// `a:b`, `a:` or `:b` (1-based inclusive bounds; `None` = 1 or axis length).
    Range {
        start: Option<StanExpr>,
        end: Option<StanExpr>,
    },
}
