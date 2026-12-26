//! Fixed pass stack (Passes 0..6) for `ModelGraph` v2 (RFC-000).
//!
//! Untrusted optimization passes emit minimal structural certificates replayed
//! by `numenomics-cert::verify_certificate` before any rewrite is marked `Proved`.

pub mod logquad;
pub mod plan;
pub mod runtime;

pub use logquad::{BlockDiagElimination, derive_bijectors, eliminate_block_diag_logquad};
pub use numenomics_cert::{
    CertError, CertWitness, LogQuadBlockDiagWitness, ObsIndexSpec, RULE_LOGQUAD_BLOCK_DIAG,
    RewriteCertificate, THEOREM_LOGQUAD_BLOCK_DIAG, verify_certificate,
};
pub use plan::{CompileOptions, CompiledPlan, PassError, compile_plan};
pub use runtime::{BoundData, ReducedEvaluator, ReducedPosterior};
