//! Consolidated integration test suite (single binary to eliminate redundant
//! LLVM codegen, linking, and target/ disk bloat across test targets).

mod bnn_symmetry_stability;
mod cascade_bijections;
mod cascade_bridge;
mod cascade_discovery;
mod cascade_harmonic;
mod cascade_plan;
mod cdo_kinetic;
mod common;
mod ddm;
mod discovery;
mod eight_schools;
mod gp_models;
mod heavy_tail_ablation;
mod laws_state_graph;
mod metric_and_sbi;
mod multimodal;
mod multimodal_basin_discovery;
mod pilot_proposal;
mod poe_surrogate;
mod routes;
mod scout_mode_loss;
mod track1b_sampling_parity;
mod typestate;
mod warmup_divergence_guards;
mod win24_v08_envelope_and_sym_metric;
mod win25_aniso_warmup_explorers;
mod win42_compiled_parallel_chains;
mod win44_graph_target_compiled;
mod win51_progressive_basin_screen;
