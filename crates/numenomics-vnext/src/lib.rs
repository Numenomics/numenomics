//! **Numenomics Cascade** (`numenomics-vnext`) — unified inference crate tying together
//! `numenomics-core` (oracles, Philox RNG), `numenomics-ir` (factor-graph IR + Stage-0
//! exact elimination), `numenomics-diag` (R-hat, ESS, PSIS), `numenomics-algo` (pooled
//! `BdLr`-NUTS, MAMS), `numenomics-cert-pdmp` (`CertifiedCore`, `AutoHorizon-SPDMP`) and
//! `numenomics-sbi` (`CAP`, `TailFlow-SBI`).
//!
//! # Architecture
//!
//! * [`cascade`] — **Cascade v0.5**: two-phase posterior sampler combining multi-driver CGTT
//!   with rotation-equivariant subspace discovery, split-harmonic `ROW-MHMC`, WALNUTS-NUTS,
//!   and the `C^2` multi-chart DEO residual bridge ([`cascade::run_cascade`],
//!   [`cascade::CascadePlan`]).
//! * [`laws`] — user-contract equations `(epsilon, alpha, B, M_mem)` and theorem boundaries.
//! * [`state_graph`] — self-consistent MBAR over state collections plus weighted GLS
//!   reconciliation of pairwise log-ratios with cycle-residual (holonomy) diagnostics.
//! * [`tce`] — **Cascade v0.3** Tempered Coupled Ensemble (`T >= 0`, free width `W`).
//! * [`ilt_csir`] — Wall-Chart ∘ SoftAbs Implicit Laplace Transport with Block Conditional SIR.
//! * [`types`] / [`dispatcher`] — structural dispatcher and typestate API ([`infer`],
//!   [`infer_fast_approx`], [`infer_sbi`]).
//!
//! # Portability
//! With `--no-default-features` the crate uses zero OS threads, filesystem, sockets, or
//! `std::time` and builds for `wasm32`. All randomness comes from counter-based
//! `Philox-4x32-10` substreams keyed by `(seed, phase, lane, step)`, so serial and
//! parallel builds are bit-identical.

// Numerical-kernel style (workspace convention shared with `numenomics-ir`): index-heavy
// linear algebra, single-letter mathematical names, NaN-rejecting negated comparisons,
// usize <-> f64 conversions of counts, and math-heavy docs.
#![allow(
    unknown_lints,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::collapsible_if,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::manual_is_multiple_of,
    clippy::manual_midpoint,
    clippy::many_single_char_names,
    clippy::needless_for_each,
    clippy::needless_pass_by_value,
    clippy::similar_names,
    clippy::single_match_else,
    clippy::unreadable_literal,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::items_after_statements,
    clippy::struct_excessive_bools,
    clippy::type_complexity,
    clippy::module_name_repetitions,
    clippy::must_use_candidate,
    clippy::doc_markdown,
    clippy::missing_panics_doc,
    clippy::suboptimal_flops
)]

pub mod cascade;
pub mod dispatcher;
pub mod error;
pub mod ilt_csir;
pub mod laws;
pub mod linalg;
pub mod nrpt;
pub mod num;
pub mod par;
pub mod sampling;
pub mod state_graph;

/// Compatibility aliases for callers pinned to the pre-rename `sota` module paths.
/// Prefer [`cascade`] (`CascadePlan`, `CascadeRunConfig`, `run_cascade`, `fit_cascade_plan`).
pub mod sota {
    pub use crate::cascade::{
        AntitheticWindowKernel, BridgeBuildConfig, BridgeChart, BridgeRun, BridgeRunConfig,
        BridgeState, BudgetedTarget, CascadeDiagnostics as SotaDiagnostics,
        CascadeKernel as SotaKernel, CascadePlan as SotaPlan, CascadeRunConfig as SotaRunConfig,
        CascadeRunOutput as SotaRunOutput, CgttChild, CgttTarget, CoupledBurnInCertification,
        Deadline, DiscoveryConfig, DiscoveryReport, EvalBudget, FrozenDplrHarmonic, LatentGeometry,
        LatentTarget, MultiChartResidualBridge, MultiDriverCgtt, PlanKernel, RadialF2,
        RadialProfile, RowIntegrator, RowMhmcConfig, RowMhmcSampler, RowState, RowTransition,
        Stopwatch, WindowOrigin, certify_uncensored_coupled_burnin, cgtt, discover,
        discover_conditional_subspace, discover_conditional_subspace_with_cancel,
        fit_cascade_plan as fit_sota_plan, harmonic_window, multichart_tail, plan,
        run_cascade as run_sota, run_cascade_with_plan as run_sota_with_plan,
    };
}
pub mod symmetry;
pub mod target;
pub mod tce;
pub mod types;

pub use dispatcher::{RouteDecision, dispatch, infer, infer_fast_approx, infer_sbi};
pub use error::VNextError;
pub use laws::{CertifiedScope, HardwareProfile, RequestedTier, UserContract};
pub use state_graph::{GlsSolution, MbarSolution, StateGraph};
pub use target::{FnTarget, GraphTarget, MixedTarget, Target};
pub use tce::stationary::{SoaBackend, SoaCheesOutput};
pub use tce::{TceConfig, TceOutput};
pub use types::{
    ClaimDomain, ClaimKind, ClaimResult, EvidenceTier, FastApproxResult, IncompleteResult,
    InferenceOutcome, ModelInput, Route, TvSubject, UnresolvedClaim, VNextResult,
};
