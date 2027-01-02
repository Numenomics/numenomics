//! Layer 0 (`numenomics-core`): Native pure-Rust core traits, bound plan validation,
//! portable `Philox-4x32-10` RNG, type-paired results, sealed pure-Rust certificate
//! verifiers, and exact-truth golden targets.
//!
//! Zero OS threads, filesystem, sockets, `libloading`, GPU runtimes, BLAS/LAPACK, or `std::time`.

pub mod cert;
pub mod circulant_gp;
pub mod dense;
pub mod golden;
pub mod hmm;
pub mod norm;
pub mod oracle;
pub mod plan;
pub mod result;
pub mod rng;
pub mod simd;
pub mod special;
pub mod stats;
pub mod vmath;

pub use norm::{
    AbsoluteEvidence, ExactNorm, ExactNormalized, ExactProof, HasNormalization, NormGuard, NormTag,
    NormalizationError, RelativeLogZ, TaggedLogZ, UpToConstant,
};
