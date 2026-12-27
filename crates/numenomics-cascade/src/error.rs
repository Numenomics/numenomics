//! Error type of the Cascade inference engine.

use thiserror::Error;

/// Errors returned by `numenomics-cascade` entry points.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum VNextError {
    /// Invalid configuration, contract, or input dimensions.
    #[error("invalid input: {0}")]
    InvalidInput(String),
    /// The model has no evaluable density (e.g. a pure simulator).
    #[error("simulator-only model: density evaluation required")]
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
