//! Consolidated integration test suite (single binary to eliminate redundant
//! LLVM codegen, linking, and target/ disk bloat across test targets).

mod common;
mod compiled_density;
mod ddm_mir;
mod funnel_guards;
mod funnel_map;
mod gradient_paths;
mod ir_adjoints_gp_parity;
mod lifter_v063;
mod lifter_v070;
mod model_graph;
mod perf_parity;
mod planner;
mod semantics;
mod stan_density;
mod stan_mir_sarray_simplex;
mod wiener;
mod win15_perf_parity;
mod win22_ir_lifting_planner_coloring;
mod win30_gaussian_fast_paths_parity;
mod win33_ir_quadrature_interval_cellagg;
mod win44_graph_oracle_compiled;
mod win45_stan_mir_startup_perf;
mod win46_stan_mir_glm_mvn_chol_ops;
mod win52_program_fast_eval;
