//! Layer 2a (`numenomics-algo`): WASM-clean probabilistic inference algorithms for Numenomics.
//!
//! Zero OS threads, filesystem, sockets, `libloading`, GPU runtimes, BLAS/LAPACK, or `std::time`.
//! Every entry point accepts a bound [`numenomics_core::plan::PreparedRun`] using concrete
//! lifetime bounds (no HRTB `E0521`) and returns a type-paired
//! [`numenomics_core::result::InferenceResult`].

mod math;

pub mod coalescence;
pub mod crown_os;
pub mod fep_graph;
pub mod genbayes;
pub mod importance;
pub mod jet_sheaf;
pub mod levy_curl;
pub mod nuts;
pub mod polished_inla;
pub mod stein_sos;
