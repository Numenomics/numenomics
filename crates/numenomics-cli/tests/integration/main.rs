//! Consolidated integration test suite (single binary to eliminate redundant
//! LLVM codegen, linking, and target/ disk bloat across test targets).

mod cli_smoke;
mod fast_modes_cli;
mod issue_217_regressions;
mod issue_253_regressions;
mod mcp_smoke;
mod model_zoo;
mod plan_json;
mod tabular_cli;
