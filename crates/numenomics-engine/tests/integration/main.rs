//! Consolidated integration test suite (single binary to eliminate redundant
//! LLVM codegen, linking, and target/ disk bloat across test targets).

mod cascade_engine_tests;
mod engine_tests;
mod native_cascade;
#[cfg(unix)]
mod stan_lift;
#[cfg(unix)]
mod win42_worker_compiled_parallel;
#[cfg(unix)]
mod worker_protocol;
