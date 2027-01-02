//! Consolidated integration test suite (single binary to eliminate redundant
//! LLVM codegen, linking, and target/ disk bloat across test targets).

mod brms_421_functions;
mod brms_423_cens_ar_arma;
mod brms_pass4_collapse;
mod brms_unblockers;
mod common;
mod generated_quantities;
mod issue_195;
mod lpmf_and_2d_recurrences;
mod soundness;
mod stan_import_conformance;
mod v010_t1_5_bijectors;
mod v010_t1_6_t1_7_stan_roundtrip;
