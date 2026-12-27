//! Surface AST for the standalone `.num` modeling language.

use numenomics_model::SourceSpan;

/// Parsed `.num` source file.
#[derive(Debug, Clone, PartialEq)]
pub struct SourceFile {
    /// Optional `module foo.bar` header.
    pub module: Option<ModulePath>,
    /// `import ...` declarations.
    pub imports: Vec<ImportDecl>,
    /// `model ...` definitions in declaration order.
    pub models: Vec<ModelDef>,
    /// Full file span.
    pub span: SourceSpan,
}

/// Dotted module path such as `stats.priors`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModulePath {
    /// Path segments.
    pub segments: Vec<String>,
    /// Span covering the path.
    pub span: SourceSpan,
}

impl ModulePath {
    /// Formats the path with `.` separators.
    #[must_use]
    pub fn joined(&self) -> String {
        self.segments.join(".")
    }
}

/// `import path [as alias]` declaration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportDecl {
    /// Imported module path.
    pub path: ModulePath,
    /// Optional local alias (`as alias`).
    pub alias: Option<String>,
    /// Full import statement span.
    pub span: SourceSpan,
}

/// Dimension kind modifier in a model's `[...]` dimension parameter list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DimParamKind {
    /// Unordered set (`DimKind::Set`, the default).
    Set,
    /// Ordered sequence (`DimKind::Seq`).
    Seq,
    /// Nested child dimension referencing parent dim and index map parameter name.
    Nested {
        /// Parent dimension name.
        parent: String,
        /// Data parameter name carrying the `index[Parent][Self]` map.
        map_var: String,
    },
}

/// Dimension parameter declaration in `model name[DimParams](...)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DimParam {
    /// Dimension name.
    pub name: String,
    /// Structural kind (`Set`, `Seq`, or `Nested`).
    pub kind: DimParamKind,
    /// Optional static size (`= 8`).
    pub static_size: Option<usize>,
    /// Source span.
    pub span: SourceSpan,
}

/// Support / scalar type specification in `.num` syntax.
#[derive(Debug, Clone, PartialEq)]
pub enum SupportSpec {
    /// `real`
    Real,
    /// `positive` (`lower(0)`)
    Positive,
    /// `unit` (`interval(0, 1)`)
    Unit,
    /// `lower(expr)`
    Lower(Box<Expr>),
    /// `upper(expr)`
    Upper(Box<Expr>),
    /// `interval(lo, hi)`
    Interval(Box<Expr>, Box<Expr>),
    /// `ordered[Dim]`
    Ordered(String),
    /// `simplex[Dim]`
    Simplex(String),
    /// `zero_sum[Dim]`
    ZeroSum(String),
    /// `chol_corr[Dim]`
    CholCorr(String),
    /// `spd[Dim]`
    Spd(String),
    /// `unit_vector[Dim]`
    UnitVector(String),
    /// `finite[Dim]`
    Finite(String),
    /// `int`
    Int,
    /// `bool`
    Bool,
    /// `index[TargetDim]`
    Index(String),
}

/// Type expression such as `real[Obs]`, `positive`, `index[School][Obs]`, or `simplex[State]`.
#[derive(Debug, Clone, PartialEq)]
pub struct TypeExpr {
    /// Scalar / support / intrinsic-event specification.
    pub support: SupportSpec,
    /// Trailing array dimension names `[D1, D2]`.
    pub dims: Vec<String>,
    /// Source span.
    pub span: SourceSpan,
}

/// Data or submodel input parameter: `name: TypeExpr [| mi(mask)]`.
#[derive(Debug, Clone, PartialEq)]
pub struct ParamDecl {
    /// Parameter name.
    pub name: String,
    /// Parameter type annotation.
    pub ty: TypeExpr,
    /// Optional missing-data indicator parameter name (`| mi(is_missing)`).
    pub missing_mask: Option<String>,
    /// Source span.
    pub span: SourceSpan,
}

/// Top-level `model name[Dims](Params) { Stmts }` definition.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelDef {
    /// Model or submodel name.
    pub name: String,
    /// Named dimension parameters.
    pub dims: Vec<DimParam>,
    /// Data (or submodel input) parameters.
    pub params: Vec<ParamDecl>,
    /// Statements in the blockless model body.
    pub body: Vec<Stmt>,
    /// Source span.
    pub span: SourceSpan,
}

/// Left-hand side of a `~` sample statement: `alpha` or `alpha[g]` or `trans[s]`.
#[derive(Debug, Clone, PartialEq)]
pub struct LValue {
    /// Base variable name.
    pub name: String,
    /// Index expressions (usually active plate variables like `[g]`).
    pub indices: Vec<Expr>,
    /// Source span.
    pub span: SourceSpan,
}

/// Distribution call syntax `normal(mu, sigma)`.
#[derive(Debug, Clone, PartialEq)]
pub struct DistCall {
    /// Distribution family name.
    pub name: String,
    /// Argument expressions.
    pub args: Vec<Expr>,
    /// Source span.
    pub span: SourceSpan,
}

/// Distribution modifier attached to a sample or observe statement.
#[derive(Debug, Clone, PartialEq)]
pub enum DistModifierAst {
    /// Truncation modifier `| trunc(lo, hi)` (`None` represents `_`).
    Trunc {
        /// Optional lower truncation bound.
        lo: Option<Box<Expr>>,
        /// Optional upper truncation bound.
        hi: Option<Box<Expr>>,
    },
    /// Censoring modifier `| cens(lo, hi)` (`None` represents `_`).
    Cens {
        /// Optional lower censoring bound.
        lo: Option<Box<Expr>>,
        /// Optional upper censoring bound.
        hi: Option<Box<Expr>>,
    },
    /// Missing-data indicator modifier `| mi(is_missing)`.
    Mi {
        /// Boolean missingness indicator expression.
        is_missing: Box<Expr>,
    },
    /// Case-weight modifier `| weight(w)`.
    Weight(Box<Expr>),
}

/// Statements inside a `model` or `plate` block.
#[derive(Debug, Clone, PartialEq)]
pub enum Stmt {
    /// Latent random variable declaration: `alpha[g]: positive ~ normal(mu, tau) [| trunc(lo, hi)]`.
    Sample {
        /// Variable target (optionally indexed by plate vars).
        target: LValue,
        /// Optional explicit type/support annotation.
        ty: Option<TypeExpr>,
        /// Prior distribution.
        dist: DistCall,
        /// Optional sampling modifier (`| trunc(...)`, `| cens(...)`, `| mi(...)`).
        modifier: Option<DistModifierAst>,
        /// Source span.
        span: SourceSpan,
    },
    /// Observed likelihood statement: `observe y[i] ~ normal(mu, sigma) [| trunc/cens/mi]`.
    Observe {
        /// Observed expression.
        value: Expr,
        /// Likelihood distribution.
        dist: DistCall,
        /// Optional observation modifier (`| trunc(...)`, `| cens(...)`, `| mi(...)`).
        modifier: Option<DistModifierAst>,
        /// Source span.
        span: SourceSpan,
    },
    /// Deterministic binding or submodel call: `x = expr` or `a = submodel[Dim](args)`.
    Bind {
        /// Bound variable name.
        name: String,
        /// Optional type annotation.
        ty: Option<TypeExpr>,
        /// Right-hand expression (may be a submodel instantiation).
        value: Expr,
        /// Source span.
        span: SourceSpan,
    },
    /// Plate loop over a declared dimension: `plate g in Group { ... }`.
    Plate {
        /// Loop index variable name.
        var: String,
        /// Declared dimension name.
        dim: String,
        /// Body statements.
        body: Vec<Stmt>,
        /// Source span.
        span: SourceSpan,
    },
    /// Emitted generated quantity: `emit school_mean = a`.
    Emit {
        /// Emitted output name.
        name: String,
        /// Emitted expression.
        value: Expr,
        /// Source span.
        span: SourceSpan,
    },
    /// Submodel return value: `return alpha`.
    Return {
        /// Returned expression.
        value: Expr,
        /// Source span.
        span: SourceSpan,
    },
    /// Explicit potential escape hatch: `potential(x, y) += expr`.
    Potential {
        /// Explicit variable scope names.
        scope: Vec<String>,
        /// Log-potential expression.
        expr: Expr,
        /// Source span.
        span: SourceSpan,
    },
}

/// Binary operator in `.num` expressions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    /// `+`
    Add,
    /// `-`
    Sub,
    /// `*`
    Mul,
    /// `/`
    Div,
    /// `^`
    Pow,
    /// `@` (tensor/matrix contraction)
    MatMul,
    /// `==`
    Eq,
    /// `!=`
    Ne,
    /// `<`
    Lt,
    /// `<=`
    Le,
    /// `>`
    Gt,
    /// `>=`
    Ge,
    /// `&&`
    And,
    /// `||`
    Or,
}

impl BinOp {
    /// Canonical `.num` operator token.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Add => "+",
            Self::Sub => "-",
            Self::Mul => "*",
            Self::Div => "/",
            Self::Pow => "^",
            Self::MatMul => "@",
            Self::Eq => "==",
            Self::Ne => "!=",
            Self::Lt => "<",
            Self::Le => "<=",
            Self::Gt => ">",
            Self::Ge => ">=",
            Self::And => "&&",
            Self::Or => "||",
        }
    }
}

/// Unary operator in `.num` expressions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnOp {
    /// `-`
    Neg,
    /// `!`
    Not,
}

/// Surface expression with span.
#[derive(Debug, Clone, PartialEq)]
pub struct Expr {
    /// Expression payload.
    pub kind: ExprKind,
    /// Source span.
    pub span: SourceSpan,
}

/// Surface expression variants.
#[derive(Debug, Clone, PartialEq)]
pub enum ExprKind {
    /// Real number literal.
    Float(f64),
    /// Integer literal.
    Int(i64),
    /// Boolean literal.
    Bool(bool),
    /// Simple identifier.
    Ident(String),
    /// Qualified path (`alias.item`).
    Path(Vec<String>),
    /// Unary operation.
    Unary {
        /// Unary operator.
        op: UnOp,
        /// Operand.
        expr: Box<Expr>,
    },
    /// Binary operation.
    Binary {
        /// Binary operator.
        op: BinOp,
        /// Left operand.
        lhs: Box<Expr>,
        /// Right operand.
        rhs: Box<Expr>,
    },
    /// Function, kernel, reduction, or submodel call: `f(a, b)` or `sub[Dim1, Dim2](a, b)`.
    Call {
        /// Callee path (`["exp"]` or `["hierarchy", "varying_intercept"]`).
        callee: Vec<String>,
        /// Optional explicit dimension arguments `[School]`.
        dim_args: Vec<String>,
        /// Value arguments.
        args: Vec<Expr>,
    },
    /// Indexing expression: `a[i]` or `a[i, j]`.
    Index {
        /// Base expression.
        base: Box<Expr>,
        /// Index arguments.
        indices: Vec<Expr>,
    },
    /// Ordered scan expression: `scan t in Time init e0 with |carry| { body }` (or `scan_all`).
    Scan {
        /// Loop index variable name.
        var: String,
        /// Sequence dimension name.
        seq_dim: String,
        /// Initial carry expression.
        init: Box<Expr>,
        /// Carry binder name.
        carry: String,
        /// Body expression.
        body: Box<Expr>,
        /// `true` for `scan_all`, `false` for `scan` (final).
        collect_all: bool,
    },
    /// Parenthesized expression (preserved for clean precedence formatting).
    Paren(Box<Expr>),
}
