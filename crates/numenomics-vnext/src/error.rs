//! Error type of the vNext engine.

use thiserror::Error;

/// Errors returned by `numenomics-vnext` entry points.
///
/// Budget exhaustion is **not** an error: the default [`crate::infer`] reports it as
/// [`crate::InferenceOutcome::Incomplete`] naming every unresolved claim.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum VNextError {
    /// Invalid configuration, contract, or input dimensions.
    #[error("invalid input: {0}")]
    InvalidInput(String),
    /// The model has no evaluable density (e.g. a pure simulator was passed to
    /// [`crate::infer`]); use [`crate::infer_sbi`] instead.
    #[error("simulator-only model: use `infer_sbi` (typestate-separated T4/T5 result)")]
    SimulatorRequiresSbi,
    /// The requested route needs a capability the input does not provide.
    #[error("unsupported: {0}")]
    Unsupported(String),
    /// No finite starting point / all evaluations outside the support.
    #[error("no finite point: {0}")]
    NoFinitePoint(String),
    /// Numerical failure (singular system, non-finite weights, ...).
    #[error("numerical failure: {0}")]
    Numerical(String),
    /// Structural failure of a Feynman-PoE model (improper `2S - d <= 0` mixture, singular
    /// `sum alpha_k P_k / n_k`, ...); distinct from zero-weight regions of the target.
    #[error(transparent)]
    Poe(#[from] crate::tce::poe::PoeError),
    /// Propagated IR error.
    #[error("ir: {0}")]
    Ir(String),
    /// Propagated oracle error.
    #[error("oracle: {0}")]
    Oracle(String),
    /// Propagated SBI error.
    #[error("sbi: {0}")]
    Sbi(String),
}

impl From<numenomics_ir::IrError> for VNextError {
    fn from(e: numenomics_ir::IrError) -> Self {
        Self::Ir(e.to_string())
    }
}

impl From<numenomics_core::oracle::OracleError> for VNextError {
    fn from(e: numenomics_core::oracle::OracleError) -> Self {
        Self::Oracle(e.to_string())
    }
}

impl From<numenomics_sbi::SbiError> for VNextError {
    fn from(e: numenomics_sbi::SbiError) -> Self {
        Self::Sbi(e.to_string())
    }
}
