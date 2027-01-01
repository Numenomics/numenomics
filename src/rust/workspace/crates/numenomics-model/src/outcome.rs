//! Pure oracle seam (`Outcome`, `Evaluator`, `Posterior`) from RFC §4.4.

use crate::span::SourceSpan;
use crate::types::DimId;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;

/// Explicit runtime/numerical fault category.
///
/// Faults are NEVER silently disguised as `-inf` (`Outcome::OutsideSupport`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FaultKind {
    /// Non-finite `NaN` value produced during evaluation.
    NaN,
    /// Non-finite `±∞` produced inside an expression where finite values were expected.
    Infinity,
    /// Division by zero.
    DivisionByZero,
    /// Non-positive-definite matrix encountered during Cholesky/linear solve.
    NonPositiveDefinite,
    /// Index out of bounds for a dimension.
    IndexOutOfBounds,
    /// Mathematical domain error (e.g., `log(x)` for `x <= 0`, `sqrt(x)` for `x < 0`).
    DomainError,
    /// Numerical solver failure or non-convergence.
    SolverFailed,
    /// Runtime tensor dimension or shape mismatch against bound data.
    DimensionMismatch,
    /// Required data or parameter binding missing from environment.
    MissingBinding,
    /// Discrete state space exceeds configured enumeration/treewidth budget.
    BudgetExceeded,
    /// Operation not supported by this evaluator.
    UnsupportedOperation,
}

impl fmt::Display for FaultKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::NaN => "NaN",
            Self::Infinity => "Infinity",
            Self::DivisionByZero => "DivisionByZero",
            Self::NonPositiveDefinite => "NonPositiveDefinite",
            Self::IndexOutOfBounds => "IndexOutOfBounds",
            Self::DomainError => "DomainError",
            Self::SolverFailed => "SolverFailed",
            Self::DimensionMismatch => "DimensionMismatch",
            Self::MissingBinding => "MissingBinding",
            Self::BudgetExceeded => "BudgetExceeded",
            Self::UnsupportedOperation => "UnsupportedOperation",
        };
        f.write_str(label)
    }
}

/// Result of a pure log-density / gradient evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Outcome {
    /// Valid finite log-density value.
    Finite(f64),
    /// Parameter point lies outside the declared mathematical support (zero measure / `-∞`).
    OutsideSupport,
    /// Explicit numerical or contract fault carrying exact source provenance.
    Fault {
        /// Originating IR source span.
        site: SourceSpan,
        /// Fault classification.
        kind: FaultKind,
        /// Human-readable diagnostic message.
        message: String,
    },
}

impl Outcome {
    /// Extracts the finite value if `Outcome::Finite`.
    #[must_use]
    pub const fn as_finite(&self) -> Option<f64> {
        match *self {
            Self::Finite(v) => Some(v),
            Self::OutsideSupport | Self::Fault { .. } => None,
        }
    }

    /// Returns `true` if the outcome is `Outcome::OutsideSupport`.
    #[must_use]
    pub const fn is_outside_support(&self) -> bool {
        matches!(self, Self::OutsideSupport)
    }

    /// Returns `true` if the outcome is `Outcome::Fault`.
    #[must_use]
    pub const fn is_fault(&self) -> bool {
        matches!(self, Self::Fault { .. })
    }
}

/// Layout entry for a single parameter in a flattened coordinate vector.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VarLayout {
    /// Original user-facing variable name (with hygienic submodel prefix if any).
    pub name: String,
    /// Dimension IDs of the variable.
    pub dims: Vec<DimId>,
    /// Concrete shape after data binding.
    pub shape: Vec<usize>,
    /// Start offset in the flattened `q` coordinate vector.
    pub offset: usize,
    /// Flattened scalar length in `q`.
    pub len: usize,
}

/// Coordinate layout of a bound posterior target.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Layout {
    /// Ordered parameter layout entries.
    pub vars: Vec<VarLayout>,
    /// Total number of scalar continuous coordinates.
    pub total_dim: usize,
    /// Whether coordinates are in constrained or unconstrained space.
    pub unconstrained: bool,
}

/// Advisory structural metadata exposed to samplers without altering target semantics.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Facts {
    /// Number of declared plates preserved in the model.
    pub plate_count: usize,
    /// Whether the target has discrete finite latents requiring elimination or enumeration.
    pub has_discrete_latents: bool,
    /// Human-readable summary notes for runtime adaptation.
    pub notes: Vec<String>,
}

/// Optional evaluator capabilities beyond `value_grad`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Caps {
    /// Supports batched SIMD evaluation of multiple points simultaneously.
    pub supports_batch: bool,
    /// Supports Hessian-vector products.
    pub supports_hvp: bool,
    /// Supports per-factor log-density evaluation (e.g., for pointwise LOO).
    pub supports_factor_subset: bool,
}

/// Reconstructed parameter draw in the original user-named model space.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Draw {
    /// Constrained continuous and emitted values keyed by original variable name.
    pub values: BTreeMap<String, Vec<f64>>,
    /// Discrete finite latent assignments keyed by original variable name.
    pub discrete: BTreeMap<String, Vec<usize>>,
}

/// Pure, stateless-across-calls log-density and gradient evaluator (RFC §4.4).
pub trait Evaluator: Send {
    /// Number of continuous coordinates expected in `q` and `g`.
    fn dim(&self) -> usize;

    /// Evaluates log-density at `q` and writes its gradient into `g`.
    fn value_grad(&mut self, q: &[f64], g: &mut [f64]) -> Outcome;

    /// Declares optional capabilities supported by this evaluator.
    fn capability(&self) -> Caps {
        Caps::default()
    }
}

/// Sampler-facing posterior interface separating pure evaluation from structural hints.
pub trait Posterior: Send + Sync {
    /// Parameter coordinate layout and naming metadata.
    fn layout(&self) -> &Layout;

    /// Allocates a worker-local evaluator with no cross-call state.
    fn evaluator(&self) -> Box<dyn Evaluator>;

    /// Advisory structural metadata (plates, charts, symmetries).
    fn facts(&self) -> &Facts;

    /// Reconstructs a full constrained model draw (including eliminated vars & emits)
    /// from a sampled coordinate vector `q` and deterministic seed.
    ///
    /// # Errors
    /// Returns an error string if reconstruction fails (e.g. out-of-support or fault).
    fn reconstruct(&self, q: &[f64], seed: u64) -> Result<Draw, String>;
}
