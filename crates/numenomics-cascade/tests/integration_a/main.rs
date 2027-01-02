//! Consolidated integration test suite (shard A of 2, paired with `integration_b`
//! so CI `test-cascade-int-1`/`2` compile and run in parallel with minimal link overhead).

mod bnn_symmetry_stability;
mod cascade_bijections;
mod cascade_bridge;
mod cascade_discovery;
mod cascade_harmonic;
mod common;
mod funnel_pullback_perf;
mod multichart_and_integral;
mod multimodal_basin_discovery;
mod win18_budget_pathfinder_basin;
mod win41_warmup_split_deadline;
mod win51_progressive_basin_screen;
