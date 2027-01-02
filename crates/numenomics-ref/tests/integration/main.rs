//! Consolidated integration test suite (single binary to eliminate redundant
//! LLVM codegen, linking, and target/ disk bloat across test targets).

mod common;
mod conformance;
mod custom_extensions;
mod expressiveness;
mod solvers_and_timeseries;
