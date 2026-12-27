//! Consolidated integration test suite (single binary to eliminate redundant
//! LLVM codegen, linking, and target/ disk bloat across test targets).

mod common;
mod issue_195;
mod soundness;
mod stan_import_conformance;
