//! Layer 1 (`numenomics-ir`): typed factor-graph IR, `stanc3` MIR lifting, exact
//! Navarro–Fuss / Girsanov Wiener mathematics, and the Stage-0 exact structural compiler of
//! Numenomics Cascade vNext.
//!
//! * [`interval`] — outward-rounded [`interval::Interval`] arithmetic,
//!   [`interval::TaylorJet2`], and 1D ray Taylor models [`interval::RayTaylor1`].
//! * [`schema`] / [`graph`] — typed variable blocks with exact transforms, whitelisted
//!   factors, plates, Hessian sparsity, star / distance-2 colorings, and four evaluation
//!   semantics (log-density, gradient, Taylor jet, interval enclosure).
//! * [`stan_mir`] — zero-dependency `--debug-mir` / `--info` lifting at levels L0, L1, L2.
//! * [`wiener`] — exact Wiener first-passage densities and the Girsanov drift collapse.
//! * [`planner`] — Stage-0 exact elimination producing a serializable
//!   [`planner::CompiledModelPlan`] with a reduced [`oracle::GraphOracle`] and an exact
//!   [`planner::BackSampler`].
//!
//! The crate is pure Rust (no OS threads, filesystem, or `std::time`) and builds for
//! `wasm32`.

// Numerical-kernel style (workspace convention, cf. `numenomics-algo`): index-heavy linear
// algebra, single-letter mathematical names, NaN-robust negated comparisons (`!(x > 0.0)`
// deliberately rejects NaN), and usize -> f64 conversions of small counts.
#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    clippy::items_after_statements,
    clippy::struct_excessive_bools,
    clippy::type_complexity
)]

mod algebra_solver;
mod array_map;
pub mod compiled_density;
pub mod density_builder;
pub mod error;
mod funnel_map;
mod fused_mlp;
pub mod graph;
pub mod interval;
pub mod linalg;
pub mod model_graph;
mod ode;
mod ode_bdf;
pub mod oracle;
pub mod planner;
mod program;
pub mod quadrature;
pub mod scalar;
pub mod schema;
pub mod sparse_gaussian;
mod sparse_rows;
pub mod stan_mir;
pub mod wiener;

pub use array_map::CirculantFaultKind;
pub use compiled_density::{
    CompiledDensity, CompiledDensityStats, CondBranchSummary, DensityScratch, DensityScratch4Wide,
};
pub use density_builder::{
    BranchCmp, CompiledAlgSystem, CompiledOdeRhs, CompiledVectorMap, NativeDensityBuilder,
    packed_lower_idx,
};
pub use error::{IrError, IrResult};
pub use funnel_map::{FunnelMap, FunnelMapScratch};
pub use graph::{FactorGraph, FactorKind, Plate};
pub use interval::{Interval, RayTaylor1, TaylorJet2};
pub use model_graph::{
    Bym2GuardedTransportSpec, Bym2LikelihoodSpec, CertifiedSchurBlock, CompiledScalarExpr,
    DensityAuditProvenance, EssAsisGpSpec, EssAsisKernelSpec, EssAsisLikelihoodSpec,
    EssAsisPriorParam, EssAsisProvenance, ModelGraph, StructuralFunnelEdge, SvLatentParam,
    SvTridiagTransportSpec, SymbolicQuadFactor, SymbolicSparsePrec, TapeScratch,
    WoodburyLinearBlock, apply_funnel_forward, apply_funnel_inverse, apply_funnel_vjp,
    apply_funnel_vjp_with_mask,
};
pub use oracle::GraphOracle;
pub use planner::{BackSampler, CompiledModelPlan, PlannerConfig, compile};
pub use program::{ExprBatch, ExprBatchScratch, ProgramOptFlags, ProgramScratch};
pub use schema::{SupportConstraint, VarType};
pub use stan_mir::{
    AffinePeel, LiftLevel, LiftOptions, LiftedModel, lift_stan_mir, lift_stan_mir_with_options,
};
