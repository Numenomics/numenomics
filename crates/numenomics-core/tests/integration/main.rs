//! Consolidated integration test suite (single binary to eliminate redundant
//! LLVM codegen, linking, and target/ disk bloat across test targets).

mod win12_simd_rng_tests;
mod win23_crown_os_bsp_tests;
