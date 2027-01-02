//! Consolidated integration test suite (shard B of 2, paired with `integration_a`
//! so CI `test-cascade-int-1`/`2` compile and run in parallel with minimal link overhead).

mod common;
mod ess_asis_uncollapsed_gp;
mod fisher_spectral_damping;
mod frozen_transport_bridge;
mod heavy_tail_ablation;
mod quadratic_shear_transport;
mod schur_sparse_takahashi;
mod scout_mode_loss;
mod squeeze_rejection_1d;
mod track1b_sampling_parity;
mod warmup_divergence_guards;
mod win24_v08_envelope_and_sym_metric;
mod win25_aniso_warmup_explorers;
mod win30_stage0_v06_e2e;
mod win42_compiled_parallel_chains;
mod win43_warmup_deadline_step_guard;
mod win44_graph_target_compiled;
