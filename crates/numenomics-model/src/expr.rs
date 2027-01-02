//! Expression DAG (the 8 canonical expression ops) and structured `LinOp` algebra.

use crate::hash::CanonicalEncoder;
use crate::span::SourceSpan;
use crate::types::{DimId, ExprId, KernelId, VarId};
use serde::{Deserialize, Serialize};

/// Compile-time scalar literal value.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Literal {
    /// Real-valued constant (`f64`).
    Real(f64),
    /// Signed integer constant.
    Int(i64),
    /// Boolean constant.
    Bool(bool),
}

impl Literal {
    pub(crate) fn encode_canonical(self, enc: &mut CanonicalEncoder) {
        match self {
            Self::Real(v) => {
                enc.write_tag(0);
                enc.write_f64(v);
            }
            Self::Int(v) => {
                enc.write_tag(1);
                enc.write_i64(v);
            }
            Self::Bool(v) => {
                enc.write_tag(2);
                enc.write_bool(v);
            }
        }
    }
}

/// Atomic expression leaf (Op 1 of 8: `Const/Ref`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Atom {
    /// Compile-time scalar literal.
    Const(Literal),
    /// Reference to a declared variable.
    Ref(VarId),
    /// Current loop index of an enclosing plate.
    ///
    /// Reading the numeric value of `PlateIndex(dim)` is statically forbidden
    /// when `dim.kind == DimKind::Set` (enforcing permutation symmetry by typing).
    PlateIndex(DimId),
    /// Constant tensor filled with `value` over explicit `dims`.
    Fill {
        /// Scalar fill literal.
        value: Literal,
    },
}

/// Elementwise map operator (Op 2 of 8: `Map`).
///
/// Broadcasting is strictly by `DimId` identity; new dimensions are introduced
/// only via `plate` or explicit `Expand(DimId)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MapOp {
    // Unary numeric
    /// Arithmetic negation `-x`.
    Neg,
    /// Exponential `exp(x)`.
    Exp,
    /// Natural logarithm `ln(x)`.
    Log,
    /// Numerically stable `ln(1 + x)`.
    Log1p,
    /// Square root `sqrt(x)`.
    Sqrt,
    /// Absolute value `|x|`.
    Abs,
    /// Hyperbolic tangent `tanh(x)`.
    Tanh,
    /// Logistic sigmoid `1 / (1 + exp(-x))`.
    Sigmoid,
    /// Softplus `ln(1 + exp(x))`.
    Softplus,
    /// Logit `ln(x / (1 - x))`.
    Logit,
    /// Sine `sin(x)`.
    Sin,
    /// Cosine `cos(x)`.
    Cos,
    /// Square `x^2`.
    Square,
    /// Reciprocal `1 / x`.
    Inv,
    /// Rectified linear unit `max(0, x)`.
    Relu,
    /// Logical negation `!x`.
    Not,
    /// Explicit dimension broadcast introducing `DimId`.
    Expand(DimId),

    // Binary numeric
    /// Addition `a + b`.
    Add,
    /// Subtraction `a - b`.
    Sub,
    /// Multiplication `a * b`.
    Mul,
    /// Division `a / b`.
    Div,
    /// Power `a ^ b`.
    Pow,

    // Comparisons & logical
    /// Less than `a < b`.
    Lt,
    /// Less than or equal `a <= b`.
    Le,
    /// Greater than `a > b`.
    Gt,
    /// Greater than or equal `a >= b`.
    Ge,
    /// Equality `a == b`.
    Eq,
    /// Inequality `a != b`.
    Ne,
    /// Logical conjunction `a && b`.
    And,
    /// Logical disjunction `a || b`.
    Or,

    // Guarded conditional (RFC §8 Rule 2: never evaluates untaken branch)
    /// Guarded ternary `select(cond, then_expr, else_expr)`.
    Select,

    // Extended special / link / numerically stable ops (Gate 5a)
    /// Inverse tangent `atan(x)`.
    Atan,
    /// Numerically stable `exp(x) - 1`.
    Expm1,
    /// Log-gamma function `ln Γ(x)`.
    Lgamma,
    /// Numerically stable `ln(1 + exp(x))` (alias of `Softplus`).
    Log1pExp,
    /// Standard normal CDF `Φ(x)`.
    NormalCdf,
    /// Bowling et al. (2009) logistic approximation to `Φ(x)`.
    PhiApprox,
    /// Scaled complementary error function `exp(x^2) * erfc(x)`.
    Erfcx,
    /// Natural log of modified Bessel function `ln I₀(x)`.
    LogBesselI0,
    /// Inverse Cauchy link `0.5 + atan(x) / π`.
    CauchitInv,
    /// Inverse complementary log-log link `1 - exp(-exp(x))`.
    CloglogInv,
    /// Inverse tangent-half circular link `2 * atan(x)`.
    TanHalfInv,
    /// Numerically stable `ln(exp(a) + exp(b))`.
    LogAddExp,
    /// Numerically stable `ln(exp(a) - exp(b))` for `a >= b`.
    LogDiffExp,
    /// Numerically stable `ln(p * exp(lp1) + (1 - p) * exp(lp2))`.
    LogMix,
    /// Overflow/underflow-safe Euclidean hypotenuse `hypot(a, b) = sqrt(a^2 + b^2)`.
    Hypot,
    /// Piecewise-constant integer floor `floor(x)`.
    Floor,
    /// Piecewise-constant integer ceiling `ceil(x)`.
    Ceil,
    /// Exponentially scaled modified Bessel function of the first kind `exp(-|x|) * I_v(x)`.
    BesselIve,
}

impl MapOp {
    /// Expected number of operand expressions.
    #[must_use]
    pub const fn arity(self) -> usize {
        match self {
            Self::Neg
            | Self::Exp
            | Self::Log
            | Self::Log1p
            | Self::Sqrt
            | Self::Abs
            | Self::Tanh
            | Self::Sigmoid
            | Self::Softplus
            | Self::Logit
            | Self::Sin
            | Self::Cos
            | Self::Square
            | Self::Inv
            | Self::Relu
            | Self::Not
            | Self::Expand(_)
            | Self::Atan
            | Self::Expm1
            | Self::Lgamma
            | Self::Log1pExp
            | Self::NormalCdf
            | Self::PhiApprox
            | Self::Erfcx
            | Self::LogBesselI0
            | Self::CauchitInv
            | Self::CloglogInv
            | Self::TanHalfInv
            | Self::Floor
            | Self::Ceil => 1,
            Self::Add
            | Self::Sub
            | Self::Mul
            | Self::Div
            | Self::Pow
            | Self::Lt
            | Self::Le
            | Self::Gt
            | Self::Ge
            | Self::Eq
            | Self::Ne
            | Self::And
            | Self::Or
            | Self::LogAddExp
            | Self::LogDiffExp
            | Self::Hypot
            | Self::BesselIve => 2,
            Self::Select | Self::LogMix => 3,
        }
    }

    pub(crate) fn encode_canonical(self, enc: &mut CanonicalEncoder) {
        let tag: u8 = match self {
            Self::Neg => 0,
            Self::Exp => 1,
            Self::Log => 2,
            Self::Log1p => 3,
            Self::Sqrt => 4,
            Self::Abs => 5,
            Self::Tanh => 6,
            Self::Sigmoid => 7,
            Self::Softplus => 8,
            Self::Logit => 9,
            Self::Sin => 10,
            Self::Cos => 11,
            Self::Square => 12,
            Self::Inv => 13,
            Self::Relu => 14,
            Self::Not => 15,
            Self::Expand(dim) => {
                enc.write_tag(16);
                enc.write_u32(dim.0);
                return;
            }
            Self::Add => 17,
            Self::Sub => 18,
            Self::Mul => 19,
            Self::Div => 20,
            Self::Pow => 21,
            Self::Lt => 22,
            Self::Le => 23,
            Self::Gt => 24,
            Self::Ge => 25,
            Self::Eq => 26,
            Self::Ne => 27,
            Self::And => 28,
            Self::Or => 29,
            Self::Select => 30,
            Self::Atan => 31,
            Self::Expm1 => 32,
            Self::Lgamma => 33,
            Self::Log1pExp => 34,
            Self::NormalCdf => 35,
            Self::PhiApprox => 36,
            Self::Erfcx => 37,
            Self::LogBesselI0 => 38,
            Self::CauchitInv => 39,
            Self::CloglogInv => 40,
            Self::TanHalfInv => 41,
            Self::LogDiffExp => 42,
            Self::LogMix => 43,
            Self::LogAddExp => 44,
            Self::Hypot => 45,
            Self::Floor => 46,
            Self::Ceil => 47,
            Self::BesselIve => 48,
        };
        enc.write_tag(tag);
    }
}

/// Associative reduction monoid (Op 3 of 8: `Reduce`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ReduceOp {
    /// Arithmetic sum `∑ x`.
    Sum,
    /// Arithmetic product `∏ x`.
    Prod,
    /// Numerically stable `log(∑ exp(x))`.
    LogSumExp,
    /// Maximum element.
    Max,
    /// Minimum element.
    Min,
    /// Arithmetic mean.
    Mean,
}

impl ReduceOp {
    pub(crate) fn encode_canonical(self, enc: &mut CanonicalEncoder) {
        let tag: u8 = match self {
            Self::Sum => 0,
            Self::Prod => 1,
            Self::LogSumExp => 2,
            Self::Max => 3,
            Self::Min => 4,
            Self::Mean => 5,
        };
        enc.write_tag(tag);
    }
}

/// Built-in covariance kernel family for [`LinOp::Kernel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GpKernel {
    /// Squared-exponential / RBF: `α² exp(-‖x - x'‖² / (2 ℓ²))`.
    Rbf,
    /// Matérn 3/2: `α² (1 + √3 r/ℓ) exp(-√3 r/ℓ)`.
    Matern32,
    /// Matérn 5/2: `α² (1 + √5 r/ℓ + 5 r²/(3 ℓ²)) exp(-√5 r/ℓ)`.
    Matern52,
    /// Linear dot-product kernel: `α² (x · x')`.
    Linear,
    /// White-noise diagonal kernel: `σ² δ_{ij}`.
    WhiteNoise,
    /// Ornstein-Uhlenbeck (Matérn 1/2): `α² exp(-d / ρ)`.
    OrnsteinUhlenbeck,
    /// Periodic kernel: `α² exp(-2 sin²(π d / period) / ρ²)`.
    Periodic,
}

impl GpKernel {
    /// Expected number of hyperparameter expressions (`params`).
    #[must_use]
    pub const fn param_count(self) -> usize {
        match self {
            Self::Rbf | Self::Matern32 | Self::Matern52 | Self::OrnsteinUhlenbeck => 2, // (alpha, lengthscale)
            Self::Linear | Self::WhiteNoise => 1, // (scale/variance)
            Self::Periodic => 3,                  // (alpha, lengthscale, period)
        }
    }

    /// Stable canonical integer tag for this kernel family.
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::Rbf => 0,
            Self::Matern32 => 1,
            Self::Matern52 => 2,
            Self::Linear => 3,
            Self::WhiteNoise => 4,
            Self::OrnsteinUhlenbeck => 5,
            Self::Periodic => 6,
        }
    }

    /// Reconstructs a [`GpKernel`] from its canonical [`Self::tag`].
    #[must_use]
    pub const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::Rbf),
            1 => Some(Self::Matern32),
            2 => Some(Self::Matern52),
            3 => Some(Self::Linear),
            4 => Some(Self::WhiteNoise),
            5 => Some(Self::OrnsteinUhlenbeck),
            6 => Some(Self::Periodic),
            _ => None,
        }
    }

    pub(crate) fn encode_canonical(self, enc: &mut CanonicalEncoder) {
        enc.write_tag(self.tag());
    }
}

/// Algebraic positive-semidefinite / positive-definite witness for a [`LinOp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PsdStatus {
    /// Guaranteed symmetric positive definite by algebraic closure.
    GuaranteedPd,
    /// Guaranteed symmetric positive semidefinite by algebraic closure.
    GuaranteedPsd,
    /// Requires runtime / explicit PSD verification (e.g., arbitrary dense matrix).
    RequiresCheck,
}

/// Structured linear-operator algebra (Op 6 of 8: `LinOp`).
///
/// Regression, random effects, GPs, ICAR, and Kalman models all normalize into
/// `LogQuad` over `LinOp`. Dense Cholesky, Schur, Woodbury, and Kalman become
/// solver choices for one elimination rule.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LinOp {
    /// Diagonal operator from a 1D vector expression `diag(v)` on `[dim]`.
    Diag {
        /// Dimension on which the diagonal operator acts.
        dim: DimId,
        /// Diagonal entries expression (shape `[dim]` or scalar).
        diag: ExprId,
    },
    /// General dense square operator on `[dim, dim]`.
    Dense {
        /// Dimension on which the dense operator acts.
        dim: DimId,
        /// Matrix expression of shape `[dim, dim]`.
        matrix: ExprId,
    },
    /// Sparse coordinate-list operator on `[dim, dim]`.
    Sparse {
        /// Dimension on which the sparse operator acts.
        dim: DimId,
        /// Row indices.
        rows: Vec<usize>,
        /// Column indices.
        cols: Vec<usize>,
        /// Nonzero values expression.
        values: ExprId,
    },
    /// Low-rank plus diagonal operator `U D U^T` (or `U U^T + diag(d)`).
    LowRank {
        /// Outer dimension.
        dim: DimId,
        /// Low-rank factor `U` of shape `[dim, rank]`.
        factor: ExprId,
        /// Diagonal term `d` of shape `[dim]` (or scalar).
        diag: ExprId,
    },
    /// Kronecker product `A ⊗ B`.
    Kron(Box<Self>, Box<Self>),
    /// Block-diagonal operator indexed across a plate `dim`.
    BlockDiag {
        /// Outer plate dimension.
        dim: DimId,
        /// Inner block operator.
        block: Box<Self>,
    },
    /// Positive-definite GP covariance kernel `K(x, x; θ)` over `[dim, dim]`.
    Kernel {
        /// Dimension of input points.
        dim: DimId,
        /// Kernel family.
        kernel: GpKernel,
        /// Input locations `x` of shape `[dim]` or `[dim, features]`.
        inputs: ExprId,
        /// Hyperparameter expressions (e.g., `[alpha, ell]`).
        params: Vec<ExprId>,
    },
    /// Linear-Gaussian state-space operator over a `Seq` dimension.
    StateSpace {
        /// Ordered sequence dimension (`DimKind::Seq`).
        seq_dim: DimId,
        /// State transition expression.
        transition: ExprId,
        /// Process noise covariance expression.
        process_cov: ExprId,
    },
    /// Sum of conformable linear operators `A_1 + ... + A_k`.
    Sum(Vec<Self>),
    /// Scalar multiple `c · A`.
    Scale {
        /// Scalar multiplier expression.
        scalar: ExprId,
        /// Inner linear operator.
        op: Box<Self>,
    },
    /// Symmetric congruence `A^T · M · A` (or `A^T · A` when `inner` is `None`).
    Congruence {
        /// Design matrix `A`.
        design: ExprId,
        /// Optional inner symmetric operator `M`.
        inner: Option<Box<Self>>,
    },
}

impl LinOp {
    /// Collects all direct `ExprId` children inside this linear operator.
    pub fn collect_exprs(&self, out: &mut Vec<ExprId>) {
        match self {
            Self::Diag { diag, .. } => out.push(*diag),
            Self::Dense { matrix, .. } => out.push(*matrix),
            Self::Sparse { values, .. } => out.push(*values),
            Self::LowRank { factor, diag, .. } => {
                out.push(*factor);
                out.push(*diag);
            }
            Self::Kron(a, b) => {
                a.collect_exprs(out);
                b.collect_exprs(out);
            }
            Self::BlockDiag { block, .. } => block.collect_exprs(out),
            Self::Kernel { inputs, params, .. } => {
                out.push(*inputs);
                out.extend_from_slice(params);
            }
            Self::StateSpace {
                transition,
                process_cov,
                ..
            } => {
                out.push(*transition);
                out.push(*process_cov);
            }
            Self::Sum(ops) => {
                for op in ops {
                    op.collect_exprs(out);
                }
            }
            Self::Scale { scalar, op } => {
                out.push(*scalar);
                op.collect_exprs(out);
            }
            Self::Congruence { design, inner } => {
                out.push(*design);
                if let Some(m) = inner {
                    m.collect_exprs(out);
                }
            }
        }
    }

    /// Returns the primary dimension this operator acts on, if single-dim.
    #[must_use]
    pub fn primary_dim(&self) -> Option<DimId> {
        match self {
            Self::Diag { dim, .. }
            | Self::Dense { dim, .. }
            | Self::Sparse { dim, .. }
            | Self::LowRank { dim, .. }
            | Self::BlockDiag { dim, .. }
            | Self::Kernel { dim, .. } => Some(*dim),
            Self::StateSpace { seq_dim, .. } => Some(*seq_dim),
            Self::Sum(ops) => ops.first().and_then(Self::primary_dim),
            Self::Scale { op, .. } => op.primary_dim(),
            Self::Kron(_, _) | Self::Congruence { .. } => None,
        }
    }

    /// Structural algebraic PSD analysis via closure rules (`Sum`, `Congruence`,
    /// `Kernel`, `Diag` with positive support).
    #[must_use]
    pub fn structural_psd(&self, is_strictly_positive: &dyn Fn(ExprId) -> bool) -> PsdStatus {
        match self {
            Self::Diag { diag, .. } | Self::LowRank { diag, .. } => {
                if is_strictly_positive(*diag) {
                    PsdStatus::GuaranteedPd
                } else {
                    PsdStatus::RequiresCheck
                }
            }
            Self::Kernel { kernel, params, .. } => match kernel {
                GpKernel::WhiteNoise => {
                    if params.first().is_some_and(|&p| is_strictly_positive(p)) {
                        PsdStatus::GuaranteedPd
                    } else {
                        PsdStatus::RequiresCheck
                    }
                }
                GpKernel::Rbf
                | GpKernel::Matern32
                | GpKernel::Matern52
                | GpKernel::Linear
                | GpKernel::OrnsteinUhlenbeck => PsdStatus::GuaranteedPsd,
                // `exp(-2 sin²(π‖x-y‖/p)/ℓ²)` is PSD for scalar inputs only: it lifts `x` to a
                // circle. With a Euclidean distance in two or more dimensions it is indefinite,
                // and `inputs` carries no static feature dimension to tell the cases apart.
                GpKernel::Periodic => PsdStatus::RequiresCheck,
            },
            Self::Sum(ops) => {
                let mut any_pd = false;
                for op in ops {
                    match op.structural_psd(is_strictly_positive) {
                        PsdStatus::GuaranteedPd => any_pd = true,
                        PsdStatus::GuaranteedPsd => {}
                        PsdStatus::RequiresCheck => return PsdStatus::RequiresCheck,
                    }
                }
                if any_pd {
                    PsdStatus::GuaranteedPd
                } else {
                    PsdStatus::GuaranteedPsd
                }
            }
            Self::Scale { scalar, op } => {
                if !is_strictly_positive(*scalar) {
                    return PsdStatus::RequiresCheck;
                }
                op.structural_psd(is_strictly_positive)
            }
            Self::BlockDiag { block, .. } => block.structural_psd(is_strictly_positive),
            Self::Kron(a, b) => {
                match (
                    a.structural_psd(is_strictly_positive),
                    b.structural_psd(is_strictly_positive),
                ) {
                    (PsdStatus::GuaranteedPd, PsdStatus::GuaranteedPd) => PsdStatus::GuaranteedPd,
                    (
                        PsdStatus::GuaranteedPd | PsdStatus::GuaranteedPsd,
                        PsdStatus::GuaranteedPd | PsdStatus::GuaranteedPsd,
                    ) => PsdStatus::GuaranteedPsd,
                    _ => PsdStatus::RequiresCheck,
                }
            }
            Self::Congruence { inner, .. } => match inner {
                None => PsdStatus::GuaranteedPsd,
                Some(m) => match m.structural_psd(is_strictly_positive) {
                    PsdStatus::GuaranteedPd | PsdStatus::GuaranteedPsd => PsdStatus::GuaranteedPsd,
                    PsdStatus::RequiresCheck => PsdStatus::RequiresCheck,
                },
            },
            Self::Dense { .. } | Self::Sparse { .. } | Self::StateSpace { .. } => {
                PsdStatus::RequiresCheck
            }
        }
    }

    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        match self {
            Self::Diag { dim, diag } => {
                enc.write_tag(0);
                enc.write_u32(dim.0);
                enc.write_u32(diag.0);
            }
            Self::Dense { dim, matrix } => {
                enc.write_tag(1);
                enc.write_u32(dim.0);
                enc.write_u32(matrix.0);
            }
            Self::Sparse {
                dim,
                rows,
                cols,
                values,
            } => {
                enc.write_tag(2);
                enc.write_u32(dim.0);
                enc.write_slice(rows, |e, &r| e.write_usize(r));
                enc.write_slice(cols, |e, &c| e.write_usize(c));
                enc.write_u32(values.0);
            }
            Self::LowRank { dim, factor, diag } => {
                enc.write_tag(3);
                enc.write_u32(dim.0);
                enc.write_u32(factor.0);
                enc.write_u32(diag.0);
            }
            Self::Kron(a, b) => {
                enc.write_tag(4);
                a.encode_canonical(enc);
                b.encode_canonical(enc);
            }
            Self::BlockDiag { dim, block } => {
                enc.write_tag(5);
                enc.write_u32(dim.0);
                block.encode_canonical(enc);
            }
            Self::Kernel {
                dim,
                kernel,
                inputs,
                params,
            } => {
                enc.write_tag(6);
                enc.write_u32(dim.0);
                kernel.encode_canonical(enc);
                enc.write_u32(inputs.0);
                enc.write_slice(params, |e, p| e.write_u32(p.0));
            }
            Self::StateSpace {
                seq_dim,
                transition,
                process_cov,
            } => {
                enc.write_tag(7);
                enc.write_u32(seq_dim.0);
                enc.write_u32(transition.0);
                enc.write_u32(process_cov.0);
            }
            Self::Sum(ops) => {
                enc.write_tag(8);
                enc.write_slice(ops, |e, op| op.encode_canonical(e));
            }
            Self::Scale { scalar, op } => {
                enc.write_tag(9);
                enc.write_u32(scalar.0);
                op.encode_canonical(enc);
            }
            Self::Congruence { design, inner } => {
                enc.write_tag(10);
                enc.write_u32(design.0);
                enc.write_bool(inner.is_some());
                if let Some(m) = inner {
                    m.encode_canonical(enc);
                }
            }
        }
    }
}

/// Output mode of an ordered [`ExprKind::Scan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ScanOutput {
    /// Emit only the final carry value after the last sequence step.
    Final,
    /// Collect every step's carry value along `seq_dim`.
    All,
}

/// The 8 canonical expression operations of `ModelGraph` v2 (RFC §4.2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ExprKind {
    /// 1. Atomic constant, variable reference, plate index, or constant tensor fill.
    Atom {
        /// Leaf atom value.
        atom: Atom,
        /// Explicit dimensions for [`Atom::Fill`]; empty for scalar atoms.
        dims: Vec<DimId>,
    },
    /// 2. Elementwise operation (including guarded `Select` and explicit `Expand`).
    Map {
        /// Pointwise operator.
        op: MapOp,
        /// Operand expressions.
        args: Vec<ExprId>,
    },
    /// 3. Monoidal reduction over one or more named dimensions.
    Reduce {
        /// Reduction operator.
        op: ReduceOp,
        /// Input expression.
        arg: ExprId,
        /// Named dimensions to reduce out.
        dims: Vec<DimId>,
    },
    /// 4. Typed index lookup (`source` indexed along `dim` / `axis` by `index`).
    Gather {
        /// Source tensor expression.
        source: ExprId,
        /// Target dimension being indexed.
        dim: DimId,
        /// Which axis of `source` (0-based occurrence of `dim`) to gather along.
        axis: usize,
        /// Index expression (typed `Index(dim)`, `Finite(dim)`, or `Seq` index).
        index: ExprId,
    },
    /// 5. Einstein tensor contraction over matching `DimId` axes.
    Contract {
        /// List of `(expr, axis_labels)` operands. Shared labels must bind to identical `DimId`s.
        inputs: Vec<(ExprId, Vec<u8>)>,
        /// Output axis labels in order.
        output: Vec<u8>,
    },
    /// 6. Structured linear operator expression.
    LinOp(LinOp),
    /// 7. Ordered recurrence over a `DimKind::Seq` dimension.
    Scan {
        /// Sequence dimension (`DimKind::Seq`).
        seq_dim: DimId,
        /// Initial carry value before step 0.
        init: ExprId,
        /// Variable bound to the previous carry inside `body`.
        carry_var: VarId,
        /// Step body expression producing the next carry.
        body: ExprId,
        /// Whether to emit only the final carry or all steps along `seq_dim`.
        output: ScanOutput,
    },
    /// 8. Registered mathematical/numerical kernel invocation.
    Call {
        /// Registered kernel identifier.
        kernel: KernelId,
        /// Argument expressions. In a `<dist>_rng` call, the [`Atom::PlateIndex`] of each `scan`
        /// around the call follows them: the call draws anew at each step of these scans, and
        /// keeps one value over the steps of any other scan that reads it.
        args: Vec<ExprId>,
    },
}

/// Registered kernel name for Dormand-Prince RK4(5) Lotka-Volterra ODE solver.
pub const ODE_RK45_LOTKA_VOLTERRA: &str = "ode_rk45_lotka_volterra";
/// Explicit canonical default relative tolerance (`rtol`) used when a 4-argument
/// `ode_rk45_*` call omits `(rtol, atol, max_steps)`.
///
/// Shared across compiled lowering (`numenomics-passes`) and the independent reference
/// interpreter (`numenomics-ref`). Callers needing custom or Stan-matching tolerances
/// (e.g. `1e-5, 1e-3, 500`) should pass the explicit 7-argument form
/// `ode_rk45_lotka_volterra(y0, t0, ts, theta, rtol, atol, max_steps)`.
pub const ODE_RK45_DEFAULT_RTOL: f64 = 1e-10;
/// Explicit canonical default absolute tolerance (`atol`) for 4-argument `ode_rk45_*` calls.
pub const ODE_RK45_DEFAULT_ATOL: f64 = 1e-12;
/// Explicit canonical default per-output-interval step budget (`max_steps`) for 4-argument
/// `ode_rk45_*` calls.
pub const ODE_RK45_DEFAULT_MAX_STEPS: usize = 100_000;
/// Registered kernel name for Dormand-Prince RK4(5) SIR epidemiological ODE solver.
pub const ODE_RK45_SIR: &str = "ode_rk45_sir";
/// Registered kernel name for Dormand-Prince RK4(5) 1-compartment Michaelis-Menten ODE solver.
pub const ODE_RK45_ONE_COMP_MM: &str = "ode_rk45_one_comp_mm";
/// Registered kernel name for stiff BDF two-pool soil incubation ODE solver.
pub const ODE_BDF_TWO_POOL: &str = "ode_bdf_two_pool";
/// Explicit canonical default relative tolerance (`rtol`) for stiff `ode_bdf` calls.
pub const ODE_BDF_DEFAULT_RTOL: f64 = 1e-10;
/// Explicit canonical default absolute tolerance (`atol`) for stiff `ode_bdf` calls.
pub const ODE_BDF_DEFAULT_ATOL: f64 = 1e-12;
/// Explicit canonical default per-output-interval step budget (`max_steps`) for stiff `ode_bdf` calls.
pub const ODE_BDF_DEFAULT_MAX_STEPS: usize = 200_000;
/// Explicit canonical default relative step tolerance (`rel_tol`) for `algebra_solver` calls.
pub const ALGEBRA_SOLVER_DEFAULT_REL_TOL: f64 = 1e-10;
/// Explicit canonical default residual infinity-norm tolerance (`f_tol`) for `algebra_solver` calls.
pub const ALGEBRA_SOLVER_DEFAULT_F_TOL: f64 = 1e-10;
/// Explicit canonical default Newton iteration budget (`max_steps`) for `algebra_solver` calls.
pub const ALGEBRA_SOLVER_DEFAULT_MAX_STEPS: usize = 1_000;
/// Registered kernel name for constructing a 1D vector matching a template tensor's named dim.
pub const VEC_LIKE_KERNEL: &str = "vec_like";
/// Registered kernel name for declarative 1D scatter `scatter(base, indices, values) -> real[N]`.
pub const SCATTER_KERNEL: &str = "scatter";
/// Registered kernel name for `Stage::Data` thin QR orthonormal factor `qr_thin_Q(X) -> real[M, N]`.
pub const QR_THIN_Q_KERNEL: &str = "qr_thin_Q";
/// Registered kernel name for `Stage::Data` thin QR upper-triangular factor `qr_thin_R(X) -> real[N, N]`.
pub const QR_THIN_R_KERNEL: &str = "qr_thin_R";
/// Registered kernel name for `Stage::Data` dense square matrix inverse `inverse(A) -> real[N, N]`.
pub const MATRIX_INVERSE_KERNEL: &str = "inverse";
/// Registered kernel name for Stan-scaled thin-QR factor `Q_ast = sqrt(N - 1) * Q` (`real[N, P]`).
pub const THIN_QR_Q_AST_KERNEL: &str = "thin_qr.q_ast";
/// Registered kernel name for Stan-scaled thin-QR inverse factor `R_ast^{-1} = sqrt(N - 1) * R^{-1}` (`real[P, P]`).
pub const THIN_QR_R_AST_INV_KERNEL: &str = "thin_qr.r_ast_inv";
/// Registered kernel name for Stan-scaled thin-QR exact log-Jacobian `-sum_i ln |R_ast[i, i]|` (scalar).
pub const THIN_QR_LOG_ABS_DET_INV_KERNEL: &str = "thin_qr.log_abs_det_inv";
/// Registered kernel name for Helmert intercept-mean collapsed joint prior
/// `N(mu_eff | mu_0, tau_0^2 + sigma^2 / K) * N(v | 0, sigma^2 I_{K-1})`.
pub const HELMERT_COLLAPSED_PRIOR_KERNEL: &str = "helmert.intercept_mean_prior";
/// Registered kernel name for standalone Helmert zero-mean contrast prior
/// `N(v | 0, sigma^2 I_{K-1})` (`NumenomicsPPL.helmert_isoGaussian_factorization`).
pub const HELMERT_ZERO_MEAN_PRIOR_KERNEL: &str = "helmert.zero_mean_prior";
/// Registered kernel name for partial-centering forward diffeomorphism
/// `theta[g] = mu_g + sigma_g^(alpha_g) * z[g]` (`NumenomicsPPL.partialCenterFwd`).
pub const PARTIAL_CENTER_FWD_KERNEL: &str = "partial_center.fwd";
/// Registered kernel name for partial-centering latent prior
/// `z[g] ~ N(0, sigma_g^(2 * (1 - alpha_g)))` (`NumenomicsPPL.partialCenter_hierarchical_sound`).
pub const PARTIAL_CENTER_PRIOR_KERNEL: &str = "partial_center.prior";
/// Registered kernel name for Pass 5 exact 1D/2D circulant-embedding spectral whitening
/// `f = mu + P Q diag(sqrt(lambda)) w`
/// (`NumenomicsPPL.V011CirculantSkewT.circulantWhitening_posterior_soundRewrite`).
pub const CIRCULANT_GP_WHITEN_KERNEL: &str = "circulant_gp.whiten_forward";
/// Kernel name prefix for user-defined explicit RK4(5) symbolic ODE RHS definitions.
pub const ODE_RK45_USER_PREFIX: &str = "ode_rk45.user:";
/// Kernel name prefix for user-defined stiff BDF symbolic ODE RHS definitions.
pub const ODE_BDF_USER_PREFIX: &str = "ode_bdf.user:";
/// Kernel name prefix for user-defined nonlinear algebraic system definitions (`algebra_solver`).
pub const ALGEBRA_SOLVER_USER_PREFIX: &str = "algebra_solver.user:";

/// Built-in log-density kernel callable via [`ExprKind::Call`].
///
/// Single canonical source of truth shared across `.num` lowering (`numenomics-syntax`),
/// Pass 0 static checking (`numenomics-model::check`), reference evaluation (`numenomics-ref`),
/// and compiled density lowering (`numenomics-passes`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DensityKernel {
    /// `normal_lpdf(x, mu, sigma)` — scalar or matching-dim Normal log-density sum.
    NormalLpdf,
    /// `mv_normal_lpdf(x, mu, Sigma)` — multivariate Normal log-density with covariance `Sigma`.
    MvNormalLpdf,
    /// `mv_normal_chol_lpdf(x, mu, L)` — multivariate Normal log-density with Cholesky factor `L`.
    MvNormalCholLpdf,
    /// `mv_student_t_lpdf(x, nu, mu, Sigma)` — multivariate Student-t log-density.
    MvStudentTLpdf,
    /// `mv_student_t_chol_lpdf(x, nu, mu, L)` — multivariate Student-t log-density with Cholesky factor `L`.
    MvStudentTCholLpdf,
    /// `mv_normal_mix_lpdf(x, log_w, mu, Sigma)` — K-component multivariate Normal mixture log-density.
    MvNormalMixLpdf,
    /// `mv_student_t_mix_lpdf(x, log_w, nu, mu, Sigma)` — K-component multivariate Student-t mixture log-density.
    MvStudentTMixLpdf,
    /// `wiener_lccdf(y, alpha, tau, beta, delta)` — right-censored two-boundary Wiener first-passage log-survival.
    WienerLccdf,
}

impl DensityKernel {
    /// All registered built-in density kernels in canonical order.
    pub const ALL: &'static [Self] = &[
        Self::NormalLpdf,
        Self::MvNormalLpdf,
        Self::MvNormalCholLpdf,
        Self::MvStudentTLpdf,
        Self::MvStudentTCholLpdf,
        Self::MvNormalMixLpdf,
        Self::MvStudentTMixLpdf,
        Self::WienerLccdf,
    ];

    /// Canonical kernel identifier string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NormalLpdf => "normal_lpdf",
            Self::MvNormalLpdf => "mv_normal_lpdf",
            Self::MvNormalCholLpdf => "mv_normal_chol_lpdf",
            Self::MvStudentTLpdf => "mv_student_t_lpdf",
            Self::MvStudentTCholLpdf => "mv_student_t_chol_lpdf",
            Self::MvNormalMixLpdf => "mv_normal_mix_lpdf",
            Self::MvStudentTMixLpdf => "mv_student_t_mix_lpdf",
            Self::WienerLccdf => "wiener_lccdf",
        }
    }

    /// Resolves a kernel name to a registered [`DensityKernel`].
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "normal_lpdf" => Some(Self::NormalLpdf),
            "mv_normal_lpdf" => Some(Self::MvNormalLpdf),
            "mv_normal_chol_lpdf" => Some(Self::MvNormalCholLpdf),
            "mv_student_t_lpdf" => Some(Self::MvStudentTLpdf),
            "mv_student_t_chol_lpdf" => Some(Self::MvStudentTCholLpdf),
            "mv_normal_mix_lpdf" => Some(Self::MvNormalMixLpdf),
            "mv_student_t_mix_lpdf" => Some(Self::MvStudentTMixLpdf),
            "wiener_lccdf" => Some(Self::WienerLccdf),
            _ => None,
        }
    }

    /// Exact expected argument count.
    #[must_use]
    pub const fn arity(self) -> usize {
        match self {
            Self::NormalLpdf | Self::MvNormalLpdf | Self::MvNormalCholLpdf => 3,
            Self::MvStudentTLpdf | Self::MvStudentTCholLpdf | Self::MvNormalMixLpdf => 4,
            Self::MvStudentTMixLpdf | Self::WienerLccdf => 5,
        }
    }

    /// Human-readable argument signature for diagnostics.
    #[must_use]
    pub const fn signature(self) -> &'static str {
        match self {
            Self::NormalLpdf => "(x, mu, sigma)",
            Self::MvNormalLpdf => "(x, mu, Sigma)",
            Self::MvNormalCholLpdf => "(x, mu, L)",
            Self::MvStudentTLpdf => "(x, nu, mu, Sigma)",
            Self::MvStudentTCholLpdf => "(x, nu, mu, L)",
            Self::MvNormalMixLpdf => "(x, log_w, mu, Sigma)",
            Self::MvStudentTMixLpdf => "(x, log_w, nu, mu, Sigma)",
            Self::WienerLccdf => "(y, alpha, tau, beta, delta)",
        }
    }
}

/// Built-in linear-algebra and structured array kernel callable via [`ExprKind::Call`].
///
/// Single canonical source of truth shared across `.num` lowering (`numenomics-syntax`),
/// Pass 0 static checking (`numenomics-model::check`), reference evaluation (`numenomics-ref`),
/// compiled density lowering (`numenomics-passes`), and `numenomics-stan-import`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LinalgKernel {
    /// `cholesky(A)` — lower-triangular Cholesky factor `L` with `A = L L^T`.
    Cholesky,
    /// `solve_lower(L, b)` — lower-triangular solve `L^{-1} b` (1D vector or 2D matrix RHS).
    SolveLower,
    /// `lower_self_transpose(L)` — symmetric `L L^T` using lower triangle of `L`.
    LowerSelfTranspose,
    /// `eigenvalues_sym(A)` — ascending eigenvalues of symmetric `A`.
    EigenvaluesSym,
    /// `eigenvectors_sym(A)` — orthonormal eigenvectors (by column) of symmetric `A`.
    EigenvectorsSym,
    /// `log_determinant(A)` — `ln det(A) = 2 sum ln L_ii` for SPD `A`.
    LogDeterminant,
    /// `quad_form(A, B)` — `B^T A B` for square `A` and vector or matrix `B`.
    QuadForm,
    /// `tcrossprod(A)` — `A A^T` for 2D matrix `A`.
    Tcrossprod,
    /// `crossprod(A)` — `A^T A` for 2D matrix `A`.
    Crossprod,
    /// `diag_pre_multiply(v, M)` — `diag(v) M` for 1D `v` and 2D `M`.
    DiagPreMultiply,
    /// `diag_post_multiply(M, v)` — `M diag(v)` for 2D `M` and 1D `v`.
    DiagPostMultiply,
    /// `trace(A)` — sum of diagonal entries of square matrix `A`.
    Trace,
    /// `diagonal(A)` — diagonal vector of square matrix `A`.
    Diagonal,
    /// `cumulative_sum(x)` — 1D prefix sums of `x`.
    CumulativeSum,
    /// `variance(x)` — sample variance `sum((x - mean(x))^2) / max(n - 1, 1)`.
    Variance,
    /// `sd(x)` — sample standard deviation `sqrt(variance(x))`.
    Sd,
}

impl LinalgKernel {
    /// All registered built-in linalg/array kernels in canonical order.
    pub const ALL: &'static [Self] = &[
        Self::Cholesky,
        Self::SolveLower,
        Self::LowerSelfTranspose,
        Self::EigenvaluesSym,
        Self::EigenvectorsSym,
        Self::LogDeterminant,
        Self::QuadForm,
        Self::Tcrossprod,
        Self::Crossprod,
        Self::DiagPreMultiply,
        Self::DiagPostMultiply,
        Self::Trace,
        Self::Diagonal,
        Self::CumulativeSum,
        Self::Variance,
        Self::Sd,
    ];

    /// Canonical kernel identifier string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cholesky => "cholesky",
            Self::SolveLower => "solve_lower",
            Self::LowerSelfTranspose => "lower_self_transpose",
            Self::EigenvaluesSym => "eigenvalues_sym",
            Self::EigenvectorsSym => "eigenvectors_sym",
            Self::LogDeterminant => "log_determinant",
            Self::QuadForm => "quad_form",
            Self::Tcrossprod => "tcrossprod",
            Self::Crossprod => "crossprod",
            Self::DiagPreMultiply => "diag_pre_multiply",
            Self::DiagPostMultiply => "diag_post_multiply",
            Self::Trace => "trace",
            Self::Diagonal => "diagonal",
            Self::CumulativeSum => "cumulative_sum",
            Self::Variance => "variance",
            Self::Sd => "sd",
        }
    }

    /// Resolves a kernel name to a registered [`LinalgKernel`].
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "cholesky" => Some(Self::Cholesky),
            "solve_lower" => Some(Self::SolveLower),
            "lower_self_transpose" => Some(Self::LowerSelfTranspose),
            "eigenvalues_sym" => Some(Self::EigenvaluesSym),
            "eigenvectors_sym" => Some(Self::EigenvectorsSym),
            "log_determinant" => Some(Self::LogDeterminant),
            "quad_form" => Some(Self::QuadForm),
            "tcrossprod" => Some(Self::Tcrossprod),
            "crossprod" => Some(Self::Crossprod),
            "diag_pre_multiply" => Some(Self::DiagPreMultiply),
            "diag_post_multiply" => Some(Self::DiagPostMultiply),
            "trace" => Some(Self::Trace),
            "diagonal" => Some(Self::Diagonal),
            "cumulative_sum" => Some(Self::CumulativeSum),
            "variance" => Some(Self::Variance),
            "sd" => Some(Self::Sd),
            _ => None,
        }
    }

    /// Exact expected argument count.
    #[must_use]
    pub const fn arity(self) -> usize {
        match self {
            Self::Cholesky
            | Self::LowerSelfTranspose
            | Self::EigenvaluesSym
            | Self::EigenvectorsSym
            | Self::LogDeterminant
            | Self::Tcrossprod
            | Self::Crossprod
            | Self::Trace
            | Self::Diagonal
            | Self::CumulativeSum
            | Self::Variance
            | Self::Sd => 1,
            Self::SolveLower | Self::QuadForm | Self::DiagPreMultiply | Self::DiagPostMultiply => 2,
        }
    }

    /// Human-readable argument signature for diagnostics.
    #[must_use]
    pub const fn signature(self) -> &'static str {
        match self {
            Self::Cholesky
            | Self::EigenvaluesSym
            | Self::EigenvectorsSym
            | Self::LogDeterminant
            | Self::Tcrossprod
            | Self::Crossprod
            | Self::Trace
            | Self::Diagonal => "(A)",
            Self::SolveLower => "(L, b)",
            Self::LowerSelfTranspose => "(L)",
            Self::QuadForm => "(A, B)",
            Self::DiagPreMultiply => "(v, M)",
            Self::DiagPostMultiply => "(M, v)",
            Self::CumulativeSum | Self::Variance | Self::Sd => "(x)",
        }
    }

    /// Infers output dimensions from argument dimensions, returning an actionable error string
    /// on any rank or `DimId` mismatch.
    ///
    /// # Errors
    /// Returns an error message when the argument count or tensor dimensions violate the
    /// kernel's shape contract.
    #[allow(clippy::too_many_lines)]
    pub fn infer_dims(self, arg_dims: &[&[DimId]]) -> Result<Vec<DimId>, String> {
        let name = self.as_str();
        if arg_dims.len() != self.arity() {
            return Err(format!(
                "`{name}` expects {} argument(s) {}, got {}",
                self.arity(),
                self.signature(),
                arg_dims.len()
            ));
        }
        match self {
            Self::Cholesky | Self::LowerSelfTranspose | Self::EigenvectorsSym => {
                let d = arg_dims[0];
                if d.len() == 2 && d[0] == d[1] {
                    Ok(vec![d[0], d[0]])
                } else {
                    Err(format!(
                        "`{name}` expects a square 2D matrix `[D, D]`, got dims {d:?}"
                    ))
                }
            }
            Self::EigenvaluesSym | Self::Diagonal => {
                let d = arg_dims[0];
                if d.len() == 2 && d[0] == d[1] {
                    Ok(vec![d[0]])
                } else {
                    Err(format!(
                        "`{name}` expects a square 2D matrix `[D, D]`, got dims {d:?}"
                    ))
                }
            }
            Self::LogDeterminant | Self::Trace => {
                let d = arg_dims[0];
                if d.len() == 2 && d[0] == d[1] {
                    Ok(Vec::new())
                } else {
                    Err(format!(
                        "`{name}` expects a square 2D matrix `[D, D]`, got dims {d:?}"
                    ))
                }
            }
            Self::SolveLower => {
                let (l, b) = (arg_dims[0], arg_dims[1]);
                if l.len() != 2 || l[0] != l[1] {
                    return Err(format!(
                        "`{name}` expects a square 2D matrix `L: [D, D]`, got dims {l:?}"
                    ));
                }
                let d = l[0];
                match b {
                    [b0] if *b0 == d => Ok(vec![d]),
                    [b0, b1] if *b0 == d => Ok(vec![d, *b1]),
                    _ => Err(format!(
                        "`{name}` expects `b: [{d:?}]` or `[{d:?}, C]`, got dims {b:?}"
                    )),
                }
            }
            Self::QuadForm => {
                let (a, b) = (arg_dims[0], arg_dims[1]);
                if a.len() != 2 || a[0] != a[1] {
                    return Err(format!(
                        "`{name}` expects a square 2D matrix `A: [D, D]`, got dims {a:?}"
                    ));
                }
                let d = a[0];
                match b {
                    [b0] if *b0 == d => Ok(Vec::new()),
                    [b0, b1] if *b0 == d => Ok(vec![*b1, *b1]),
                    _ => Err(format!(
                        "`{name}` expects `B: [{d:?}]` or `[{d:?}, C]`, got dims {b:?}"
                    )),
                }
            }
            Self::Tcrossprod => {
                let a = arg_dims[0];
                if a.len() == 2 {
                    Ok(vec![a[0], a[0]])
                } else {
                    Err(format!(
                        "`{name}` expects a 2D matrix `[R, C]`, got dims {a:?}"
                    ))
                }
            }
            Self::Crossprod => {
                let a = arg_dims[0];
                if a.len() == 2 {
                    Ok(vec![a[1], a[1]])
                } else {
                    Err(format!(
                        "`{name}` expects a 2D matrix `[R, C]`, got dims {a:?}"
                    ))
                }
            }
            Self::DiagPreMultiply => {
                let (v, m) = (arg_dims[0], arg_dims[1]);
                if v.len() == 1 && m.len() == 2 && v[0] == m[0] {
                    Ok(vec![m[0], m[1]])
                } else {
                    Err(format!(
                        "`{name}` expects `v: [R]` and `M: [R, C]` with matching `R`, got {v:?} and {m:?}"
                    ))
                }
            }
            Self::DiagPostMultiply => {
                let (m, v) = (arg_dims[0], arg_dims[1]);
                if m.len() == 2 && v.len() == 1 && m[1] == v[0] {
                    Ok(vec![m[0], m[1]])
                } else {
                    Err(format!(
                        "`{name}` expects `M: [R, C]` and `v: [C]` with matching `C`, got {m:?} and {v:?}"
                    ))
                }
            }
            Self::CumulativeSum => {
                let x = arg_dims[0];
                if x.len() == 1 {
                    Ok(vec![x[0]])
                } else {
                    Err(format!(
                        "`{name}` expects a 1D vector `[D]`, got dims {x:?}"
                    ))
                }
            }
            Self::Variance | Self::Sd => {
                let x = arg_dims[0];
                if x.is_empty() {
                    Err(format!(
                        "`{name}` expects a non-scalar vector or tensor, got scalar"
                    ))
                } else {
                    Ok(Vec::new())
                }
            }
        }
    }
}

/// Returns `true` if `name` is one of the registered ODE solver kernels callable via [`ExprKind::Call`].
#[must_use]
pub fn is_ode_kernel(name: &str) -> bool {
    matches!(
        name,
        ODE_RK45_LOTKA_VOLTERRA | ODE_RK45_SIR | ODE_RK45_ONE_COMP_MM | ODE_BDF_TWO_POOL
    )
}

/// Returns `true` if `name` is one of the registered explicit RK4(5) ODE kernels accepting
/// optional `(rtol, atol, max_steps)` tolerance arguments in the 7-argument form
/// `(y0, t0, ts, theta, rtol, atol, max_steps)`.
#[must_use]
pub fn is_rk45_ode_kernel(name: &str) -> bool {
    matches!(
        name,
        ODE_RK45_LOTKA_VOLTERRA | ODE_RK45_SIR | ODE_RK45_ONE_COMP_MM
    )
}

/// Returns `true` if `name` is one of the registered ODE kernels accepting optional
/// `(rtol, atol, max_steps)` tolerance arguments in the 7-argument form
/// `(y0, t0, ts, theta, rtol, atol, max_steps)`.
#[must_use]
pub fn ode_kernel_accepts_tol(name: &str) -> bool {
    is_ode_kernel(name)
}

/// Parses a user-defined symbolic ODE kernel name (`"ode_rk45.user:<id>"` or `"ode_bdf.user:<id>"`),
/// returning `(stiff, id)`.
#[must_use]
pub fn parse_user_ode_kernel(name: &str) -> Option<(bool, u32)> {
    if let Some(rest) = name.strip_prefix(ODE_RK45_USER_PREFIX) {
        rest.parse::<u32>().ok().map(|id| (false, id))
    } else if let Some(rest) = name.strip_prefix(ODE_BDF_USER_PREFIX) {
        rest.parse::<u32>().ok().map(|id| (true, id))
    } else {
        None
    }
}

/// Parses a user-defined algebraic solver kernel name (`"algebra_solver.user:<id>"`),
/// returning its `id`.
#[must_use]
pub fn parse_user_algebra_kernel(name: &str) -> Option<u32> {
    name.strip_prefix(ALGEBRA_SOLVER_USER_PREFIX)
        .and_then(|rest| rest.parse::<u32>().ok())
}

impl ExprKind {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        match self {
            Self::Atom { atom, dims } => {
                enc.write_tag(0);
                match *atom {
                    Atom::Const(lit) => {
                        enc.write_tag(0);
                        lit.encode_canonical(enc);
                    }
                    Atom::Ref(var) => {
                        enc.write_tag(1);
                        enc.write_u32(var.0);
                    }
                    Atom::PlateIndex(dim) => {
                        enc.write_tag(2);
                        enc.write_u32(dim.0);
                    }
                    Atom::Fill { value } => {
                        enc.write_tag(3);
                        value.encode_canonical(enc);
                    }
                }
                enc.write_slice(dims, |e, d| e.write_u32(d.0));
            }
            Self::Map { op, args } => {
                enc.write_tag(1);
                op.encode_canonical(enc);
                enc.write_slice(args, |e, id| e.write_u32(id.0));
            }
            Self::Reduce { op, arg, dims } => {
                enc.write_tag(2);
                op.encode_canonical(enc);
                enc.write_u32(arg.0);
                enc.write_slice(dims, |e, d| e.write_u32(d.0));
            }
            Self::Gather {
                source,
                dim,
                axis,
                index,
            } => {
                enc.write_tag(3);
                enc.write_u32(source.0);
                enc.write_u32(dim.0);
                enc.write_usize(*axis);
                enc.write_u32(index.0);
            }
            Self::Contract { inputs, output } => {
                enc.write_tag(4);
                enc.write_slice(inputs, |e, (id, labels)| {
                    e.write_u32(id.0);
                    e.write_slice(labels, |e2, &l| e2.write_tag(l));
                });
                enc.write_slice(output, |e, &l| e.write_tag(l));
            }
            Self::LinOp(op) => {
                enc.write_tag(5);
                op.encode_canonical(enc);
            }
            Self::Scan {
                seq_dim,
                init,
                carry_var,
                body,
                output,
            } => {
                enc.write_tag(6);
                enc.write_u32(seq_dim.0);
                enc.write_u32(init.0);
                enc.write_u32(carry_var.0);
                enc.write_u32(body.0);
                enc.write_tag(match output {
                    ScanOutput::Final => 0,
                    ScanOutput::All => 1,
                });
            }
            Self::Call { kernel, args } => {
                enc.write_tag(7);
                enc.write_str(&kernel.0);
                enc.write_slice(args, |e, id| e.write_u32(id.0));
            }
        }
    }
}

/// Arena-stored expression node pairing an [`ExprKind`] with its [`SourceSpan`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExprNode {
    /// Semantic expression operation.
    pub kind: ExprKind,
    /// Source provenance span.
    pub span: SourceSpan,
}

/// Append-only DAG arena for expressions indexed by [`ExprId`].
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ExprStore {
    nodes: Vec<ExprNode>,
}

impl ExprStore {
    /// Creates an empty expression arena.
    #[must_use]
    pub const fn new() -> Self {
        Self { nodes: Vec::new() }
    }

    /// Inserts an expression node and returns its [`ExprId`].
    #[allow(clippy::cast_possible_truncation)]
    pub fn push(&mut self, kind: ExprKind, span: SourceSpan) -> ExprId {
        let id = ExprId(self.nodes.len() as u32);
        self.nodes.push(ExprNode { kind, span });
        id
    }

    /// Retrieves a node by [`ExprId`].
    #[must_use]
    pub fn get(&self, id: ExprId) -> Option<&ExprNode> {
        self.nodes.get(id.0 as usize)
    }

    /// Returns all stored expression nodes in allocation order.
    #[must_use]
    pub fn nodes(&self) -> &[ExprNode] {
        &self.nodes
    }

    /// Number of expression nodes stored.
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Returns `true` if the arena has no nodes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_slice(&self.nodes, |e, node| node.kind.encode_canonical(e));
    }
}
