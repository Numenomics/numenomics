//! Minimal AST for the directly supported Stan / `brms` subset.

/// Parsed Stan program organized into standard blocks.
#[derive(Debug, Default)]
pub(crate) struct StanProgram {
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

    pub(crate) fn is_scalar(&self) -> bool {
        self.array_dims.is_empty() && self.type_dims.is_empty()
    }

    pub(crate) fn is_matrix(&self) -> bool {
        matches!(self.base, StanBaseType::Matrix) && self.array_dims.is_empty()
    }

    pub(crate) fn is_row_vector(&self) -> bool {
        matches!(self.base, StanBaseType::RowVector) && self.array_dims.is_empty()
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
    CholeskyFactorCorr,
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
        indices: Vec<StanExpr>,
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
    TargetPlusEq {
        expr: StanExpr,
        line: usize,
    },
    VarPlusEq {
        name: String,
        expr: StanExpr,
        line: usize,
    },
    For {
        var: String,
        start: StanExpr,
        end: StanExpr,
        body: Vec<StanStmt>,
        line: usize,
    },
}

/// Numeric literal preserving whether it was written as an integer or float.
#[derive(Debug, Clone)]
pub(crate) enum StanNum {
    Int(i64),
    Float(f64, String),
}

impl StanNum {
    pub(crate) fn is_zero(&self) -> bool {
        match self {
            Self::Int(n) => *n == 0,
            Self::Float(v, _) => v.abs() <= f64::EPSILON,
        }
    }

    pub(crate) fn is_one(&self) -> bool {
        match self {
            Self::Int(n) => *n == 1,
            Self::Float(v, _) => (v - 1.0).abs() <= f64::EPSILON,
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
        indices: Vec<StanExpr>,
    },
    Paren(Box<StanExpr>),
}
