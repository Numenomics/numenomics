//! Consolidated integration test suite (single binary to eliminate redundant
//! LLVM codegen, linking, and target/ disk bloat across test targets).

mod bayes_factor_sbc;
mod common;
mod effects_loo_priorsense_regression;
mod fast_modes_and_cascade;
mod hmm_sbc;
mod issue_216_prior_predictive;
mod issue_217_regressions;
mod issue_269_270;
mod issue_480;
mod model_comparison;
mod numfit_contract;
mod pass4_dense_gp_audit;
mod pass4_dynamic_block_audit;
mod pass4_multi_obs_audit;
mod pass4_v010_wave1a_audit;
mod pass5_hygiene_end_to_end;
mod posterior_sbc;
mod prior_sbc;
mod rng_53_and_ppc;
mod sampling_and_effects;
mod sbc_certified_passes;
mod seq_posterior_sbc;
mod target_ess_auto_topology;
mod v010_t1_5_sampling;
mod v010_t1_6_rng_and_emit;
mod v010_wave1b_ablations;
mod v080_rc_blockers;
