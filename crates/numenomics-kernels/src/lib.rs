//! Zero-dependency `#![no_std]` discrete and bit-level primitives verified against
//! colocated Anneal MIR specifications (`proofs/`).
#![no_std]
#![allow(
    clippy::cast_possible_truncation,
    clippy::doc_markdown,
    clippy::implicit_saturating_sub,
    clippy::let_and_return,
    clippy::manual_abs_diff,
    clippy::manual_is_multiple_of,
    clippy::many_single_char_names,
    clippy::must_use_candidate
)]

pub mod basin_evidence;
pub mod cascade;
pub mod child_funnels;
pub mod coordinate_symmetry;
pub mod heavy_tail;
pub mod pfn;
pub mod philox;
pub mod slot_pool;
pub mod soa_index;
pub mod stage;
pub mod v06_checkers;
pub mod v06_density_gate;
pub mod v06_schedule;
pub mod v08_envelope;
pub mod v09_sparse_gaussian;
pub mod walnuts;
pub mod warmup_split;
