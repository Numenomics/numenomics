//! Consolidated integration test suite (single binary to eliminate redundant
//! LLVM codegen, linking, and target/ disk bloat across test targets).

mod gpu_tests;
mod vnext_soa_perf_and_invariance;
mod vnext_soa_tests;
