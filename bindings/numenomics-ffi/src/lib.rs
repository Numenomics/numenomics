//! Layer 4 (`numenomics-ffi`): Panic-safe C ABI for Julia, C/C++, and foreign host runtimes.
//!
//! Implements the complete C ABI safety contract:
//! - Nullable function pointer slots (`Option<unsafe extern "C" fn(...)>`) in `NumenomicsOracleVTable`
//! - Strict sized-prefix reading (`struct_size` before `abi_version` and versioned fields)
//! - `retain_context` invoked before handle creation; failure returns `NUMENOMICS_ERR_RETAIN_FAILED`
//!   without calling `release_context`
//! - `Arc<FfiContextGuard>` retains context through the last active run
//! - OS `ThreadId` enforcement on BOTH `CallerThreadOnly` evaluation AND `numenomics_oracle_free`
//! - Run-owned `NumenomicsError*` out-parameter
//! - Immutable, independently ref-counted `NumenomicsBufferView` backed by a per-view `Arc<[f64]>` clone

pub use numenomics_engine::stan::{StanDomainAdapter, StanDomainEvaluator};

mod abi;
mod audit;
mod cascade;
mod error;
mod opt;
mod oracle;
mod pde;
mod prism;
mod result;
mod sampler;
mod sbi;
mod vulkan;

pub mod ppl;
pub mod sbi_v1;

#[cfg(test)]
mod tests;

pub use abi::*;
pub use audit::*;
pub use cascade::*;
pub use error::*;
pub use opt::*;
pub use oracle::*;
pub use pde::*;
pub use prism::*;
pub use result::*;
pub use sampler::*;
pub use sbi::*;
pub use vulkan::*;

pub(crate) use abi::{checked_slice, sbi_error_code};
pub(crate) use error::{clear_out_err, write_error, write_json_cstring};
