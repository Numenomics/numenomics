//! Consolidated integration test suite (single binary to eliminate redundant
//! LLVM codegen, linking, and target/ disk bloat across test targets).

mod algo_tests;
mod cascade_routing_bench;
mod cascade_tests;
mod parallel_parity_tests;
mod phase2_algo_tests;
mod win16_aegis_pde_pdmp_tests;
mod win20_algo_blas3_parity;
mod win34_curl_crown_stein_parity;
mod win35_cascade_sbi_perf_parity;
