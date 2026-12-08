//! Error type shared by every `numenomics-ir` module.

use thiserror::Error;

/// Errors raised while building, lifting, planning, or evaluating a factor graph.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum IrError {
    /// A structural invariant of the graph or a plan was violated.
    #[error("invalid graph: {0}")]
    InvalidGraph(String),
    /// Input slice length did not match the declared dimension.
    #[error("dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch {
        /// Expected length.
        expected: usize,
        /// Actual length.
        actual: usize,
    },
    /// A factor in scope cannot provide the requested evaluation semantics
    /// (for example an [`crate::graph::FactorKind::OpaqueLeaf`] without an interval extension).
    #[error("semantics `{semantics}` unavailable for factor `{factor}`: {reason}")]
    SemanticsUnavailable {
        /// Requested semantics (`log_density`, `gradient`, `taylor_jet`, `interval`).
        semantics: &'static str,
        /// Offending factor label.
        factor: String,
        /// Explanation.
        reason: String,
    },
    /// An interval argument was empty, `NaN`, or otherwise invalid.
    #[error("invalid interval: {0}")]
    InvalidInterval(String),
    /// A dense matrix that must be symmetric positive definite was not.
    #[error("matrix not positive definite: {0}")]
    NotPositiveDefinite(String),
    /// S-expression or JSON parse failure.
    #[error("parse error at byte {offset}: {message}")]
    Parse {
        /// Byte offset of the failure.
        offset: usize,
        /// Explanation.
        message: String,
    },
    /// The `stanc3` MIR uses a construct outside the supported lifting contract.
    #[error("unsupported MIR construct: {0}")]
    UnsupportedMir(String),
    /// Missing or ill-typed data required for L2 lifting.
    #[error("data error: {0}")]
    Data(String),
    /// A planner request could not be honoured exactly.
    #[error("planner refused: {0}")]
    PlannerRefused(String),
}

/// Convenience alias.
pub type IrResult<T> = Result<T, IrError>;
