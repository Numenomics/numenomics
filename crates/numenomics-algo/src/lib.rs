//! Layer 2a (`numenomics-algo`): Native Rust probabilistic inference algorithms for Numenomics.
//!
//! SIMD (`faer`, sequential `Par::Seq`) + Rayon multi-core parallel by default
//! (`parallel = ["dep:rayon"]`),
//! with an optional single-threaded `wasm32-unknown-unknown` build via `default-features = false`
//! (zero OS threads, filesystem, sockets, `libloading`, GPU runtimes, BLAS/LAPACK, or `std::time`).
//! Every entry point accepts a bound [`numenomics_core::plan::PreparedRun`] or
//! [`numenomics_core::plan::PreparedParallelRun`] using concrete lifetime bounds (no HRTB `E0521`)
//! and returns a type-paired [`numenomics_core::result::InferenceResult`].

mod math;

#[cfg(feature = "cascade-opt")]
pub mod cascade_opt;
#[cfg(feature = "cascade-pde")]
pub mod cascade_pde;
pub mod cascade_pdmp;
#[cfg(feature = "cascade-sbi")]
pub mod cascade_sbi;
pub use numenomics_core::circulant_gp;
pub mod coalescence;
pub mod crown_os;
pub mod importance;
pub mod jet_sheaf;
pub mod mams;
pub mod mams_lockstep4;
pub mod nuts;
pub mod polished_inla;
pub mod stein_sos;
pub mod transform;

pub use nuts::{
    DenseSpdFactor, LowRankDiagMetric, MAX_DENSE_SPD_DIM, MetricAdaptation,
    run_nuts_chain_with_pretrained_metric_until,
};
