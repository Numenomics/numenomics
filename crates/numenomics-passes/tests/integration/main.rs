//! Consolidated integration test suite (single binary to eliminate redundant
//! LLVM codegen, linking, and target/ disk bloat across test targets).

mod builtin_ode_rk45;
mod common;
mod compiled_cdfs_parity;
mod dense_gp;
mod differential_fuzzer;
mod dynamic_block;
mod fp_stabilize;
mod funnel_edge_parity;
mod golden_corpus;
mod hmm_marginal;
mod ieee754_ref_matrix;
mod issue_216;
mod issue_241;
mod issue_328;
mod issue_332;
mod issue_425;
mod issue_426;
mod pass4_conjugate_and_markov;
mod pass4_multi_obs_masked;
mod pass4_noncentered;
mod pass4_soundness;
mod pass5_hygiene_and_nesting;
mod pass_pipeline;
mod plan_cache;
mod plated_guard_hoisting;
mod positive_scale_normal_guards;
mod runtime_soundness;
mod stiff_ode_and_algebra_solver;
mod user_ode_rk45;
mod v010_t1_5_bijectors;
mod v010_t1_6_t1_7_parity;
mod v010_wave1b_passes;
mod varying_slopes;
mod wave3_stability_and_opts;
mod wiener_lccdf;
