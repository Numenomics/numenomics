//! Minimal trusted certificate format and replay verifier for `ModelGraph` v2.
//!
//! Designed under the RFC-000 Gate 2 Stop Condition: this crate is the small
//! trusted verification kernel replayed on every compile, strictly smaller and
//! simpler than the untrusted optimizer passes that emit its certificates.

pub mod cert;
pub mod checker;

pub use cert::{
    CertWitness, LogQuadBlockDiagWitness, ObsIndexSpec, RULE_LOGQUAD_BLOCK_DIAG,
    RewriteCertificate, THEOREM_LOGQUAD_BLOCK_DIAG,
};
pub use checker::{CertError, verify_certificate};
