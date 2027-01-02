//! Consolidated integration test suite (single binary to eliminate redundant
//! LLVM codegen, linking, and target/ disk bloat across test targets).

#[cfg(feature = "legacy-pfn")]
mod pfn;
mod sbi_proofs;
mod sbi_runtime_parity;
mod win17_fast_runtime;
mod win32_pfn_nonlinear_adapter_parity;
