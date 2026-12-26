//! Consolidated integration test suite (single binary to eliminate redundant
//! LLVM codegen, linking, and target/ disk bloat across test targets).

mod aegis_abi_tests;
mod algo_tests;
mod bayes_afl_tests;
mod cascade_routing_bench;
mod cascade_tests;
mod compiler_reparam_tests;
mod parallel_parity_tests;
mod phase2_algo_tests;
