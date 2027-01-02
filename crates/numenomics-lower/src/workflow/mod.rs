//! Canonical, WASM-portable PPL workflow orchestration seam (`numenomics_lower::workflow`).
//!
//! Centralizes the shared `.num` compilation, data/parameter binding, certificate replay,
//! Mermaid/decision formatting, and JSON-marshaled PPL operations (`check`, `format`, `explain`,
//! `audit`, `sample`, `optimize`, `laplace`, `pathfinder`, `import_stan`, `log_density`,
//! `log_likelihood`, `predict`, `loo`, `loo_compare`, `priorsense`, `sbc`, and
//! `prior_predictive`) so all five frontends (CLI/MCP, C-FFI, Python `PyO3`, R `extendr`, and
//! browser WASM) act as thin transport adapters with zero duplicated orchestration logic.
//!
//! Strictly WASM-portable: zero `std::fs` calls and zero `std::time::Instant::now()` calls on
//! `wasm32-unknown-unknown`.

#![forbid(unsafe_code)]

use core::fmt;

pub mod compile;
pub mod data;
pub mod ops;
#[cfg(test)]
mod tests;

pub use compile::{
    CompiledBinding, PlanDecision, build_verification_receipt, checked_count_sampling_coords,
    checked_count_state_coords, collect_plan_decisions, compile_and_bind,
    compile_error_diagnostics, compile_error_json, compile_error_message, model_check_summary_json,
    normalized_explain_text, normalized_explain_text_for_dims, plan_to_mermaid,
    plan_to_mermaid_compact, short_hex, verify_plan_proven_entries,
};
pub use data::{
    bound_into_ref_data, bound_to_ref_data, parse_bound_data, parse_param_env, parse_primed_bounds,
    parse_primed_bounds_inclusive, parse_primed_bounds_value, parse_sbc_mode,
};
pub use ops::{
    PplSampleJsonOptions, SampleRunResult, StanImportOutput, audit_json, build_target_ess_config,
    check_json, explain_json, format_source_str, import_stan_binding_json, import_stan_output,
    laplace_json, laplace_model, log_density_eval, log_likelihood_json, loo_compare_json,
    loo_compare_summary, loo_json, optimize_json, optimize_model, parse_sample_mode_and_options,
    pathfinder_json, pathfinder_model, predict_json, prior_predictive_sample, priorsense_json,
    sample_json, sample_model_fit, sbc_json,
};

/// Typed workflow failure distinguishing invalid user input from runtime evaluation errors.
///
/// Frontends map [`WorkflowError::InvalidInput`] to their argument-validation error category
/// (e.g. `NUMENOMICS_ERR_INVALID_ARG`, `PyValueError`) and [`WorkflowError::Runtime`] to their
/// runtime/evaluation error category (e.g. `NUMENOMICS_ERR_ORACLE_EVAL`, `PyRuntimeError`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkflowError {
    /// Invalid user input: parse/check error, malformed JSON, unknown flag/mode, or invalid bounds.
    InvalidInput(String),
    /// Runtime compilation, certificate replay, inference, or serialization error.
    Runtime(String),
}

impl WorkflowError {
    /// Construct an [`Self::InvalidInput`] error.
    #[must_use]
    pub fn invalid(msg: impl Into<String>) -> Self {
        Self::InvalidInput(msg.into())
    }

    /// Construct a [`Self::Runtime`] error.
    #[must_use]
    pub fn runtime(msg: impl Into<String>) -> Self {
        Self::Runtime(msg.into())
    }

    /// Borrow the underlying diagnostic message.
    #[must_use]
    pub fn message(&self) -> &str {
        match self {
            Self::InvalidInput(msg) | Self::Runtime(msg) => msg,
        }
    }

    /// Consume the error and return its diagnostic message.
    #[must_use]
    pub fn into_message(self) -> String {
        match self {
            Self::InvalidInput(msg) | Self::Runtime(msg) => msg,
        }
    }
}

impl fmt::Display for WorkflowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for WorkflowError {}

impl From<WorkflowError> for String {
    fn from(err: WorkflowError) -> Self {
        err.into_message()
    }
}

/// Portable monotonic timer that avoids calling `std::time::Instant::now()` on `wasm32`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PortableTimer {
    #[cfg(not(target_arch = "wasm32"))]
    start: std::time::Instant,
}

impl PortableTimer {
    #[must_use]
    pub(crate) fn start() -> Self {
        Self {
            #[cfg(not(target_arch = "wasm32"))]
            start: std::time::Instant::now(),
        }
    }

    #[must_use]
    pub(crate) fn elapsed_us(self) -> u128 {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.start.elapsed().as_micros()
        }
        #[cfg(target_arch = "wasm32")]
        {
            0
        }
    }

    #[must_use]
    pub(crate) fn elapsed_us_u64(self) -> u64 {
        u64::try_from(self.elapsed_us()).unwrap_or(u64::MAX)
    }
}
