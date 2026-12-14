//! **Numenomics Cascade vNext** — the unified inference crate tying together
//! `numenomics-core` (oracles, Philox RNG), `numenomics-ir` (factor-graph IR + Stage-0
//! exact elimination), `numenomics-diag` (R-hat, ESS, PSIS), `numenomics-algo` (pooled
//! `BdLr`-NUTS, MAMS), `numenomics-cert-pdmp` (`CertifiedCore`, `AutoHorizon-SPDMP`) and
//! `numenomics-sbi` (`CAP`, `TailFlow-SBI`).
//!
//! # Architecture (design doc `docs/CASCADE_VNEXT_DESIGN.md`)
//!
//! * [`laws`] — every former magic number as an equation of user prices
//!   `(epsilon, alpha, B, M_mem)`, measured facts, or theorem boundaries (§4).
//! * [`state_graph`] — one `StateGraph`: self-consistent MBAR over arbitrary state
//!   collections plus weighted GLS reconciliation of pairwise log-ratios with the exact
//!   cycle-residual (holonomy) chi-square diagnostic.
//! * [`tce`] — the Ensemble Engine with temperature count `T >= 0` and free width `W`:
//!   Depth-1 IS (`T = 0`), waste-free tempered SMC with a frozen-ladder production pass,
//!   stationary continuation (branchless ChEES-HMC vs pooled `BdLr`-NUTS), the optional
//!   `T0` Heng–Jacob coupled tail, the mixed-measure `CDO-Kinetic` kernel, the
//!   `Feynman-PoE-Bridge` learned rung and the `MegaKernel Surrogate-SMC` accelerator.
//! * [`ilt_csir`] — Wall-Chart ∘ SoftAbs Implicit Laplace Transport with Block
//!   Conditional SIR (Sampler A, many small plate blocks) and joint ensemble HMC on
//!   `(phi, epsilon)` (Sampler B, one large coupled block).
//! * [`sota`] — composable machine-checked mechanisms: multi-driver CGTT with
//!   rotation-equivariant subspace discovery, split-harmonic `ROW-MHMC`, and the `C^2`
//!   multi-chart residual bridge.
//! * [`types`] / [`dispatcher`] — the deterministic structural dispatcher and the strict
//!   typestate API: [`infer`], [`infer_fast_approx`], [`infer_sbi`].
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

pub mod dispatcher;
pub mod error;
pub mod ilt_csir;
pub mod laws;
pub mod linalg;
pub mod nrpt;
pub mod num;
pub mod par;
pub mod sampling;
pub mod sota;
pub mod state_graph;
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
